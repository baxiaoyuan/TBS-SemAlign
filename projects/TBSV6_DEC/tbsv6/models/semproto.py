from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from .blocks import ConvNormAct, DepthwiseResidual, PyramidEncoder
from .tbs_mil_aggregators import (
    SUPPORTED_TBS_CASE_AGGREGATORS,
    build_tbs_case_aggregator,
)
from .text_anchors import load_fixed_text_anchors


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


class TorchvisionEfficientNetV2SEncoder(nn.Module):
    """EfficientNetV2-S encoder backed by torchvision's public ImageNet weights."""

    def __init__(self, embedding_dim: int, pretrained: bool) -> None:
        super().__init__()
        try:
            from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
        except ImportError as exc:
            raise RuntimeError("Install torchvision to use torchvision_efficientnet_v2_s") from exc
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = efficientnet_v2_s(weights=weights)
        output_dim = int(model.classifier[1].in_features)
        model.classifier = nn.Identity()
        self.backbone = model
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


class FixedTextPrototypeBank(nn.Module):
    """Cosine classifier whose anchors are immutable pretrained-text geometry."""

    def __init__(self, anchors: torch.Tensor, temperature: float = 0.07) -> None:
        super().__init__()
        self.register_buffer("anchors", anchors.detach().clone().float(), persistent=True)
        self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, dim=-1)
        temperature = self.log_temperature.exp().clamp(0.02, 0.5)
        return z @ self.anchors.transpose(-1, -2) / temperature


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
        case_prototype_weight: float = 0.0,
        use_grade_specialists: bool = False,
        semantic_head_mode: str = "prototype",
        text_anchor_path: str | None = None,
        text_anchor_sha256: str | None = None,
        case_aggregator: str = "clinical_gated",
        mil_conv_topk: int = 4,
        mil_clam_k_sample: int = 8,
        mil_clam_subtyping: bool = True,
    ) -> None:
        super().__init__()
        if semantic_head_mode not in {"independent", "prototype", "fixed_text"}:
            raise ValueError(
                "semantic_head_mode must be 'independent', 'prototype', or 'fixed_text'"
            )
        if case_aggregator not in SUPPORTED_TBS_CASE_AGGREGATORS:
            if case_aggregator in {"clam", "dsmil"}:
                raise ValueError(
                    f"use {case_aggregator + '_style'!r}, not {case_aggregator!r}: "
                    "the shared TBS case head makes this an adapter rather than the "
                    f"unaltered {case_aggregator.upper()} architecture"
                )
            supported = ", ".join(SUPPORTED_TBS_CASE_AGGREGATORS)
            raise ValueError(
                f"unsupported TBS case aggregator {case_aggregator!r}; "
                f"choose one of {supported}"
            )
        self.semantic_head_mode = semantic_head_mode
        self.case_aggregator_name = case_aggregator
        self.use_diagnosis_prototypes = use_diagnosis_prototypes
        self.use_topk_case_evidence = use_topk_case_evidence
        self.case_prototype_weight = float(case_prototype_weight)
        self.use_grade_specialists = bool(use_grade_specialists)
        if backbone == "internal":
            self.encoder = CytologyEncoder(embedding_dim)
        elif backbone == "torchvision_efficientnet_v2_s":
            self.encoder = TorchvisionEfficientNetV2SEncoder(embedding_dim, pretrained)
        else:
            self.encoder = TimmEncoder(backbone, embedding_dim, pretrained)
        fixed_anchors: dict[str, torch.Tensor] | None = None
        if self.semantic_head_mode == "fixed_text":
            if not text_anchor_path or not text_anchor_sha256:
                raise ValueError(
                    "fixed_text mode requires text_anchor_path and text_anchor_sha256"
                )
            fixed_anchors, self.text_anchor_metadata = load_fixed_text_anchors(
                text_anchor_path,
                expected_sha256=text_anchor_sha256,
                embedding_dim=embedding_dim,
            )
            # Match the shared-module RNG stream of learned-prototype mode.
            _legacy_diagnosis_rng_advance = PrototypeBank(len(DIAGNOSES), embedding_dim)
            del _legacy_diagnosis_rng_advance
            self.diagnosis_prototypes = FixedTextPrototypeBank(fixed_anchors["diagnosis"])
        else:
            self.text_anchor_metadata = None
            self.diagnosis_prototypes = PrototypeBank(len(DIAGNOSES), embedding_dim)
        self.roi_classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(embedding_dim, len(DIAGNOSES)),
        )
        if self.semantic_head_mode == "prototype":
            # Keep the historical module names unchanged so existing prototype-mode
            # checkpoints continue to load strictly.
            self.phenotype_prototypes = PrototypeBank(len(CELL_PHENOTYPES), embedding_dim)
            self.evidence_prototypes = PrototypeBank(len(MORPHOLOGY_EVIDENCE), embedding_dim)
            self.confounder_prototypes = PrototypeBank(len(CONFOUNDERS), embedding_dim)
            self.phenotype_head = None
            self.evidence_head = None
            self.confounder_head = None
        elif self.semantic_head_mode == "independent":
            # Advance the legacy prototype-mode RNG stream before constructing shared
            # modules. Matched seeds therefore initialize the encoder, aggregator and
            # case heads identically in both modes; the independent heads are created
            # only after every shared module below.
            _legacy_rng_advance = (
                PrototypeBank(len(CELL_PHENOTYPES), embedding_dim),
                PrototypeBank(len(MORPHOLOGY_EVIDENCE), embedding_dim),
                PrototypeBank(len(CONFOUNDERS), embedding_dim),
            )
            del _legacy_rng_advance
            self.phenotype_prototypes = None
            self.evidence_prototypes = None
            self.confounder_prototypes = None
        else:
            assert fixed_anchors is not None
            # Match the learned-prototype RNG stream before shared modules are built.
            _legacy_semantic_rng_advance = (
                PrototypeBank(len(CELL_PHENOTYPES), embedding_dim),
                PrototypeBank(len(MORPHOLOGY_EVIDENCE), embedding_dim),
                PrototypeBank(len(CONFOUNDERS), embedding_dim),
            )
            del _legacy_semantic_rng_advance
            self.phenotype_prototypes = FixedTextPrototypeBank(fixed_anchors["phenotype"])
            self.evidence_prototypes = FixedTextPrototypeBank(fixed_anchors["evidence"])
            self.confounder_prototypes = FixedTextPrototypeBank(fixed_anchors["confounder"])
            self.phenotype_head = None
            self.evidence_head = None
            self.confounder_head = None
        self.clinical_quality = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )
        if self.case_aggregator_name == "clinical_gated":
            # Keep the historical class and state-dict prefix unchanged. This path
            # must remain bitwise/checkpoint compatible with pre-adapter models.
            self.aggregator = GatedClinicalAggregator(
                embedding_dim,
                use_clinical_quality_gate=use_clinical_quality_gate,
                use_confounder_gate=use_confounder_gate,
            )
        else:
            self.aggregator = build_tbs_case_aggregator(
                self.case_aggregator_name,
                dimension=embedding_dim,
                class_count=len(DIAGNOSES),
                conv_topk=mil_conv_topk,
                clam_k_sample=mil_clam_k_sample,
                clam_subtyping=mil_clam_subtyping,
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
        self.high_grade = (
            nn.Linear(embedding_dim, 2) if self.use_grade_specialists else None
        )
        self.scc = nn.Linear(embedding_dim, 2) if self.use_grade_specialists else None
        self.domain = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, domain_count),
        )
        if self.semantic_head_mode == "independent":
            self.phenotype_head = nn.Linear(embedding_dim, len(CELL_PHENOTYPES))
            self.evidence_head = nn.Linear(embedding_dim, len(MORPHOLOGY_EVIDENCE))
            self.confounder_head = nn.Linear(embedding_dim, len(CONFOUNDERS))

    def predict_phenotype(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return phenotype logits through the configured semantic head."""
        if self.semantic_head_mode in {"prototype", "fixed_text"}:
            assert self.phenotype_prototypes is not None
            return self.phenotype_prototypes(embeddings)
        assert self.phenotype_head is not None
        return self.phenotype_head(embeddings)

    def predict_evidence(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return morphology-evidence logits through the configured semantic head."""
        if self.semantic_head_mode in {"prototype", "fixed_text"}:
            assert self.evidence_prototypes is not None
            return self.evidence_prototypes(embeddings)
        assert self.evidence_head is not None
        return self.evidence_head(embeddings)

    def predict_confounder(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return confounder logits through the configured semantic head."""
        if self.semantic_head_mode in {"prototype", "fixed_text"}:
            assert self.confounder_prototypes is not None
            return self.confounder_prototypes(embeddings)
        assert self.confounder_head is not None
        return self.confounder_head(embeddings)

    def forward(
        self,
        rois: torch.Tensor,
        roi_mask: torch.Tensor | None = None,
        domain_reversal_scale: float = 0.0,
        diagnosis_target: torch.Tensor | None = None,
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
        phenotype_logits = self.predict_phenotype(embeddings)
        evidence_logits = self.predict_evidence(embeddings)
        confounder_logits = self.predict_confounder(embeddings)
        clinical_quality_logits = self.clinical_quality(embeddings).squeeze(-1)
        confounder_probability = torch.sigmoid(confounder_logits).amax(dim=-1)
        aggregation_auxiliary: dict[str, torch.Tensor] = {}
        if self.case_aggregator_name == "clinical_gated":
            pooled, attention = self.aggregator(
                embeddings,
                roi_mask,
                torch.sigmoid(clinical_quality_logits),
                confounder_probability,
            )
        else:
            aggregation = self.aggregator(
                embeddings,
                roi_mask,
                diagnosis_target=diagnosis_target,
            )
            pooled = aggregation.pooled
            attention = aggregation.attention
            aggregation_auxiliary = aggregation.auxiliary
        roi_probability = torch.softmax(diagnosis_roi_logits.float(), dim=-1)
        roi_probability = roi_probability.masked_fill(~roi_mask[..., None].bool(), 0.0)
        topk_count = min(4, roi_count)
        class_topk = roi_probability.transpose(1, 2).topk(topk_count, dim=-1).values
        topk_mean = class_topk.mean(dim=-1)
        class_max = class_topk[..., 0]
        case_logits = self.case_diagnosis(pooled)
        if self.use_diagnosis_prototypes and self.case_prototype_weight != 0.0:
            case_logits = case_logits + self.case_prototype_weight * self.diagnosis_prototypes(
                pooled
            )
        if self.use_topk_case_evidence:
            case_logits = case_logits + self.case_evidence(
                torch.cat([topk_mean, class_max], dim=-1)
            )
        reversed_embedding = GradientReversal.apply(pooled, float(domain_reversal_scale))
        result = {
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
        if self.high_grade is not None and self.scc is not None:
            result["high_grade_logits"] = self.high_grade(pooled)
            result["scc_logits"] = self.scc(pooled)
        result.update(aggregation_auxiliary)
        return result
