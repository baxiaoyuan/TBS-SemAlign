from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TBSAggregationOutput:
    """Common output contract for interchangeable TBS case aggregators."""

    pooled: torch.Tensor
    attention: torch.Tensor
    auxiliary: dict[str, torch.Tensor] = field(default_factory=dict)


def _check_inputs(embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if embeddings.ndim != 3:
        raise ValueError("embeddings must have shape [B, N, D]")
    if mask.shape != embeddings.shape[:2]:
        raise ValueError("mask must have shape [B, N]")
    mask = mask.bool()
    if not bool(mask.any(dim=1).all()):
        raise ValueError("every case must contain at least one valid ROI")
    return mask


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
    return masked.amax(dim=1)


def _uniform_attention(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    weights = mask.to(dtype)
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)


class MeanTBSMILAggregator(nn.Module):
    """Parameter-free masked mean pooling over the shared TBS ROI embeddings."""

    method_name = "mean_mil"

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        diagnosis_target: torch.Tensor | None = None,
    ) -> TBSAggregationOutput:
        del diagnosis_target
        mask = _check_inputs(embeddings, mask)
        return TBSAggregationOutput(
            pooled=_masked_mean(embeddings, mask),
            attention=_uniform_attention(mask, embeddings.dtype),
        )


class ABMILTBSMILAggregator(nn.Module):
    """Gated-attention pooling following attention-based deep MIL."""

    method_name = "abmil"

    def __init__(self, dimension: int) -> None:
        super().__init__()
        attention_dim = max(32, dimension // 2)
        self.tanh = nn.Linear(dimension, attention_dim)
        self.sigmoid = nn.Linear(dimension, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        diagnosis_target: torch.Tensor | None = None,
    ) -> TBSAggregationOutput:
        del diagnosis_target
        mask = _check_inputs(embeddings, mask)
        gate = torch.tanh(self.tanh(embeddings)) * torch.sigmoid(
            self.sigmoid(embeddings)
        )
        logits = self.score(gate).squeeze(-1).masked_fill(~mask, -1e4)
        attention = torch.softmax(logits, dim=1) * mask.to(logits.dtype)
        pooled = torch.sum(attention.unsqueeze(-1) * embeddings, dim=1)
        return TBSAggregationOutput(pooled=pooled, attention=attention)


class ConvTBSMILAggregator(nn.Module):
    """Conv-MIL pooling with masked mean/max/top-k summaries.

    The convolution operates on the existing candidate order. A projection maps
    the three bag summaries back to the shared TBS embedding dimension so all
    downstream hierarchical diagnosis and semantic heads remain unchanged.
    """

    method_name = "conv_mil"

    def __init__(self, dimension: int, topk: int = 4) -> None:
        super().__init__()
        if topk < 1:
            raise ValueError("topk must be at least 1")
        self.topk = int(topk)
        self.convolution = nn.Sequential(
            nn.Conv1d(dimension, dimension, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(dimension, dimension, 3, padding=1),
            nn.GELU(),
        )
        self.instance_score = nn.Linear(dimension, 1)
        self.output_projection = nn.Sequential(
            nn.LayerNorm(3 * dimension),
            nn.Linear(3 * dimension, dimension),
            nn.GELU(),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        diagnosis_target: torch.Tensor | None = None,
    ) -> TBSAggregationOutput:
        del diagnosis_target
        mask = _check_inputs(embeddings, mask)
        values = embeddings * mask.unsqueeze(-1).to(embeddings.dtype)
        values = self.convolution(values.transpose(1, 2)).transpose(1, 2)
        values = values * mask.unsqueeze(-1).to(values.dtype)
        score_logits = self.instance_score(values).squeeze(-1).masked_fill(~mask, -1e4)
        attention = torch.softmax(score_logits, dim=1) * mask.to(score_logits.dtype)

        count = min(self.topk, values.shape[1])
        top_indices = score_logits.topk(count, dim=1).indices
        top_values = values.gather(
            1, top_indices.unsqueeze(-1).expand(-1, -1, values.shape[-1])
        )
        top_mask = mask.gather(1, top_indices)
        summaries = torch.cat(
            [
                _masked_mean(values, mask),
                _masked_max(values, mask),
                _masked_mean(top_values, top_mask),
            ],
            dim=-1,
        )
        return TBSAggregationOutput(
            pooled=self.output_projection(summaries), attention=attention
        )


class CLAMStyleTBSMILAggregator(nn.Module):
    """CLAM-SB-style pooling with its class-specific clustering objective.

    This adapter retains the common TBS case head rather than CLAM's own bag
    classifier. Consequently it is deliberately named ``clam_style``. When a
    diagnosis target is supplied, ``mil_instance_loss`` contains the standard
    top-positive/bottom-negative pseudo-label objective.
    """

    method_name = "clam_style"

    def __init__(
        self,
        dimension: int,
        class_count: int,
        *,
        k_sample: int = 8,
        subtyping: bool = True,
    ) -> None:
        super().__init__()
        if k_sample < 1:
            raise ValueError("k_sample must be at least 1")
        self.class_count = int(class_count)
        self.k_sample = int(k_sample)
        self.subtyping = bool(subtyping)
        attention_dim = max(32, dimension // 2)
        self.tanh = nn.Linear(dimension, attention_dim)
        self.sigmoid = nn.Linear(dimension, attention_dim)
        self.score = nn.Linear(attention_dim, 1)
        self.instance_classifiers = nn.ModuleList(
            nn.Linear(dimension, 2) for _ in range(class_count)
        )

    def _instance_loss(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        attention_logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if target.shape != (embeddings.shape[0],):
            raise ValueError("diagnosis_target must have shape [B]")
        losses: list[torch.Tensor] = []
        for bag_index in range(embeddings.shape[0]):
            valid_count = int(mask[bag_index].sum().item())
            if valid_count < 2:
                continue
            valid_embeddings = embeddings[bag_index, mask[bag_index]]
            valid_attention = attention_logits[bag_index, mask[bag_index]]
            sample_count = min(self.k_sample, valid_count // 2)
            top = valid_attention.topk(sample_count, largest=True).indices
            bottom = valid_attention.topk(sample_count, largest=False).indices
            target_class = int(target[bag_index].item())
            if not 0 <= target_class < self.class_count:
                raise ValueError("diagnosis_target contains an out-of-range class")
            in_features = torch.cat(
                [valid_embeddings[top], valid_embeddings[bottom]], dim=0
            )
            in_targets = torch.cat(
                [
                    torch.ones(sample_count, dtype=torch.long, device=target.device),
                    torch.zeros(sample_count, dtype=torch.long, device=target.device),
                ]
            )
            losses.append(
                F.cross_entropy(
                    self.instance_classifiers[target_class](in_features), in_targets
                )
            )
            if self.subtyping:
                negative_targets = torch.zeros(
                    sample_count, dtype=torch.long, device=target.device
                )
                for class_index in range(self.class_count):
                    if class_index != target_class:
                        losses.append(
                            F.cross_entropy(
                                self.instance_classifiers[class_index](
                                    valid_embeddings[top]
                                ),
                                negative_targets,
                            )
                        )
        if not losses:
            return embeddings.sum() * 0.0
        return torch.stack(losses).mean()

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        diagnosis_target: torch.Tensor | None = None,
    ) -> TBSAggregationOutput:
        mask = _check_inputs(embeddings, mask)
        gate = torch.tanh(self.tanh(embeddings)) * torch.sigmoid(
            self.sigmoid(embeddings)
        )
        logits = self.score(gate).squeeze(-1).masked_fill(~mask, -1e4)
        attention = torch.softmax(logits, dim=1) * mask.to(logits.dtype)
        pooled = torch.sum(attention.unsqueeze(-1) * embeddings, dim=1)
        auxiliary: dict[str, torch.Tensor] = {}
        if diagnosis_target is not None:
            auxiliary["mil_instance_loss"] = self._instance_loss(
                embeddings, mask, logits, diagnosis_target
            )
        return TBSAggregationOutput(
            pooled=pooled, attention=attention, auxiliary=auxiliary
        )


class DSMILStyleTBSMILAggregator(nn.Module):
    """DSMIL-style dual-stream selection adapted to the common TBS case head.

    DSMIL forms one bag representation per diagnosis class. Their soft mixture
    supplies the single embedding required by the unchanged TBS hierarchical
    heads. The unmodified dual-stream logits are also returned for an optional
    auxiliary diagnosis loss. Because of the soft reduction to one shared bag
    embedding, this is named ``dsmil_style`` rather than full DSMIL.
    """

    method_name = "dsmil_style"

    def __init__(self, dimension: int, class_count: int) -> None:
        super().__init__()
        self.class_count = int(class_count)
        query_dim = min(128, max(32, dimension))
        self.instance_classifier = nn.Linear(dimension, class_count)
        self.query = nn.Sequential(
            nn.Linear(dimension, query_dim),
            nn.ReLU(),
            nn.Linear(query_dim, query_dim),
            nn.Tanh(),
        )
        self.bag_classifier_weight = nn.Parameter(
            torch.empty(class_count, dimension)
        )
        self.bag_classifier_bias = nn.Parameter(torch.zeros(class_count))
        nn.init.kaiming_uniform_(self.bag_classifier_weight, a=5**0.5)
        self.query_scale = float(query_dim) ** -0.5

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        diagnosis_target: torch.Tensor | None = None,
    ) -> TBSAggregationOutput:
        del diagnosis_target
        mask = _check_inputs(embeddings, mask)
        instance_logits = self.instance_classifier(embeddings)
        masked_instance_logits = instance_logits.masked_fill(
            ~mask.unsqueeze(-1), torch.finfo(instance_logits.dtype).min
        )
        critical_indices = masked_instance_logits.argmax(dim=1)
        queries = self.query(embeddings)
        critical_queries = queries.gather(
            1, critical_indices.unsqueeze(-1).expand(-1, -1, queries.shape[-1])
        )
        attention_logits = torch.einsum(
            "bnq,bcq->bnc", queries, critical_queries
        ) * self.query_scale
        attention_logits = attention_logits.masked_fill(~mask.unsqueeze(-1), -1e4)
        class_attention = torch.softmax(attention_logits, dim=1)
        class_bag_embeddings = torch.einsum(
            "bnc,bnd->bcd", class_attention, embeddings
        )
        bag_logits = (
            class_bag_embeddings * self.bag_classifier_weight.unsqueeze(0)
        ).sum(dim=-1) + self.bag_classifier_bias
        critical_logits = masked_instance_logits.gather(
            1, critical_indices.unsqueeze(1)
        ).squeeze(1)
        auxiliary_logits = 0.5 * (bag_logits + critical_logits)
        class_weights = torch.softmax(auxiliary_logits, dim=-1)
        pooled = torch.sum(
            class_weights.unsqueeze(-1) * class_bag_embeddings, dim=1
        )
        attention = torch.sum(
            class_attention * class_weights.unsqueeze(1), dim=-1
        ) * mask.to(class_attention.dtype)
        return TBSAggregationOutput(
            pooled=pooled,
            attention=attention,
            auxiliary={
                "mil_bag_logits": bag_logits,
                "mil_critical_instance_logits": critical_logits,
                "mil_auxiliary_diagnosis_logits": auxiliary_logits,
            },
        )


SUPPORTED_TBS_CASE_AGGREGATORS = (
    "clinical_gated",
    "mean_mil",
    "abmil",
    "conv_mil",
    "clam_style",
    "dsmil_style",
)


def build_tbs_case_aggregator(
    name: str,
    *,
    dimension: int,
    class_count: int,
    conv_topk: int = 4,
    clam_k_sample: int = 8,
    clam_subtyping: bool = True,
) -> nn.Module:
    """Build a non-legacy TBS aggregator by its auditable method name."""

    if name == "mean_mil":
        return MeanTBSMILAggregator()
    if name == "abmil":
        return ABMILTBSMILAggregator(dimension)
    if name == "conv_mil":
        return ConvTBSMILAggregator(dimension, topk=conv_topk)
    if name == "clam_style":
        return CLAMStyleTBSMILAggregator(
            dimension,
            class_count,
            k_sample=clam_k_sample,
            subtyping=clam_subtyping,
        )
    if name == "dsmil_style":
        return DSMILStyleTBSMILAggregator(dimension, class_count)
    if name in {"clam", "dsmil"}:
        raise ValueError(
            f"{name!r} is intentionally not accepted: use {name + '_style'!r} "
            "because the shared TBS case head makes this an adapter, not the "
            f"unaltered {name.upper()} architecture"
        )
    supported = ", ".join(SUPPORTED_TBS_CASE_AGGREGATORS)
    raise ValueError(f"unsupported TBS case aggregator {name!r}; choose one of {supported}")
