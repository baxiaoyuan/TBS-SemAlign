from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from .blocks import ConvNormAct, DepthwiseResidual, PyramidEncoder


class GradientReversal(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * grad_output, None


class CytologyEncoder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.encoder = PyramidEncoder(48)
        self.projection = nn.Sequential(
            ConvNormAct(192, embedding_dim, 1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.encoder(x)[-1])


class TimmEncoder(nn.Module):
    def __init__(self, name: str, embedding_dim: int, pretrained: bool) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError("Install timm to use the configured pretrained backbone") from exc
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="avg")
        output_dim = int(getattr(self.backbone, "num_features"))
        self.projection = nn.Sequential(nn.Linear(output_dim, embedding_dim), nn.LayerNorm(embedding_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.backbone(x))


class PrototypeBank(nn.Module):
    def __init__(self, count: int, dimension: int, temperature: float = 0.07) -> None:
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(count, dimension) * 0.02)
        self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        temperature = self.log_temperature.exp().clamp(0.02, 0.5)
        return z @ p.transpose(-1, -2) / temperature


class GatedClinicalAggregator(nn.Module):
    def __init__(
        self,
        dimension: int,
        use_clinical_quality_gate: bool = True,
        use_confounder_gate: bool = True,
    ) -> None:
        super().__init__()
        self.use_clinical_quality_gate = use_clinical_quality_gate
        self.use_confounder_gate = use_confounder_gate
        self.tanh = nn.Linear(dimension, dimension // 2)
        self.sigmoid = nn.Linear(dimension, dimension // 2)
        self.score = nn.Linear(dimension // 2, 1)

    def forward(
        self,
        embeddings: torch.Tensor,
        roi_mask: torch.Tensor,
        clinical_quality: torch.Tensor,
        confounder_probability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.tanh(self.tanh(embeddings)) * torch.sigmoid(self.sigmoid(embeddings))
        logits = self.score(gate).squeeze(-1)
        if self.use_clinical_quality_gate:
            logits = logits + torch.log(clinical_quality.clamp_min(1e-5))
        if self.use_confounder_gate:
            logits = logits + torch.log((1.0 - confounder_probability).clamp_min(1e-5))
        logits = logits.masked_fill(~roi_mask.bool(), -1e4)
        attention = torch.softmax(logits, dim=1)
        pooled = torch.sum(attention.unsqueeze(-1) * embeddings, dim=1)
        return pooled, attention


class TBSSemProto(nn.Module):
    """Four-layer TBS semantic prototype model with clinical ROI ranking."""

    def __init__(
        self,
        embedding_dim: int = 384,
        backbone: str = "internal",
        pretrained: bool = False,
        domain_count: int = 8,
        use_clinical_quality_gate: bool = True,
        use_confounder_gate: bool = True,
        use_diagnosis_prototypes: bool = True,
        use_topk_case_evidence: bool = True,
    ) -> None:
        super().__init__()
        self.use_diagnosis_prototypes = use_diagnosis_prototypes
        self.use_topk_case_evidence = use_topk_case_evidence
        self.encoder = (
            CytologyEncoder(embedding_dim)
            if backbone == "internal"
            else TimmEncoder(backbone, embedding_dim, pretrained)
        )
        self.diagnosis_prototypes = PrototypeBank(len(DIAGNOSES), embedding_dim)
        self.roi_classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(embedding_dim, len(DIAGNOSES)),
        )
        self.phenotype_prototypes = PrototypeBank(len(CELL_PHENOTYPES), embedding_dim)
        self.evidence_prototypes = PrototypeBank(len(MORPHOLOGY_EVIDENCE), embedding_dim)
        self.confounder_prototypes = PrototypeBank(len(CONFOUNDERS), embedding_dim)
        self.clinical_quality = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )
        self.aggregator = GatedClinicalAggregator(
            embedding_dim,
            use_clinical_quality_gate=use_clinical_quality_gate,
            use_confounder_gate=use_confounder_gate,
        )
        self.case_diagnosis = nn.Linear(embedding_dim, len(DIAGNOSES))
        self.case_evidence = nn.Sequential(
            nn.Linear(2 * len(DIAGNOSES), embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(embedding_dim // 2, len(DIAGNOSES)),
        )
        self.binary = nn.Linear(embedding_dim, 2)
        self.ordinal = nn.Linear(embedding_dim, 1)
        self.domain = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, domain_count),
        )

    def forward(
        self,
        rois: torch.Tensor,
        roi_mask: torch.Tensor | None = None,
        domain_reversal_scale: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if rois.ndim != 5:
            raise ValueError("rois must have shape [B, N, C, H, W]")
        batch, roi_count = rois.shape[:2]
        if roi_mask is None:
            roi_mask = torch.ones(batch, roi_count, dtype=torch.bool, device=rois.device)
        embeddings = self.encoder(rois.flatten(0, 1)).reshape(batch, roi_count, -1)
        diagnosis_prototype_logits = self.diagnosis_prototypes(embeddings)
        diagnosis_roi_logits = self.roi_classifier(embeddings)
        if self.use_diagnosis_prototypes:
            diagnosis_roi_logits = diagnosis_roi_logits + diagnosis_prototype_logits
        phenotype_logits = self.phenotype_prototypes(embeddings)
        evidence_logits = self.evidence_prototypes(embeddings)
        confounder_logits = self.confounder_prototypes(embeddings)
        clinical_quality_logits = self.clinical_quality(embeddings).squeeze(-1)
        confounder_probability = torch.sigmoid(confounder_logits).amax(dim=-1)
        pooled, attention = self.aggregator(
            embeddings,
            roi_mask,
            torch.sigmoid(clinical_quality_logits),
            confounder_probability,
        )
        roi_probability = torch.softmax(diagnosis_roi_logits.float(), dim=-1)
        roi_probability = roi_probability.masked_fill(~roi_mask[..., None].bool(), 0.0)
        topk_count = min(4, roi_count)
        class_topk = roi_probability.transpose(1, 2).topk(topk_count, dim=-1).values
        topk_mean = class_topk.mean(dim=-1)
        class_max = class_topk[..., 0]
        case_logits = self.case_diagnosis(pooled)
        if self.use_topk_case_evidence:
            case_logits = case_logits + self.case_evidence(
                torch.cat([topk_mean, class_max], dim=-1)
            )
        reversed_embedding = GradientReversal.apply(pooled, float(domain_reversal_scale))
        return {
            "embeddings": embeddings,
            "attention": attention,
            "diagnosis_roi_logits": diagnosis_roi_logits,
            "diagnosis_prototype_logits": diagnosis_prototype_logits,
            "diagnosis_logits": case_logits,
            "binary_logits": self.binary(pooled),
            "phenotype_logits": phenotype_logits,
            "evidence_logits": evidence_logits,
            "confounder_logits": confounder_logits,
            "clinical_quality_logits": clinical_quality_logits,
            "ordinal_severity": self.ordinal(pooled).squeeze(-1),
            "domain_logits": self.domain(reversed_embedding),
        }
