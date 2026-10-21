from __future__ import annotations

import torch
from torch import nn


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
    return masked.amax(dim=1)


def _uniform_instance_scores(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    weights = mask.to(dtype)
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)


def _max_pool_instance_scores(
    values: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Attribute max-pooled dimensions to the valid instances that supplied them."""

    masked = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
    winning_instances = masked.argmax(dim=1)
    scores = values.new_zeros(values.shape[:2])
    dimension_weight = values.new_full(
        winning_instances.shape, 1.0 / max(1, values.shape[-1])
    )
    scores.scatter_add_(1, winning_instances, dimension_weight)
    return scores * mask.to(scores.dtype)


class MeanMIL(nn.Module):
    """Diagnosis-only MIL with masked mean pooling."""

    instance_score_kind = "uniform_mean_pooling_weight"

    def __init__(self, input_dim: int, hidden_dim: int, class_count: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(0.2), nn.Linear(hidden_dim, class_count)
        )

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_instance_scores(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values = self.project(features)
        logits = self.classifier(_masked_mean(values, mask))
        return logits, _uniform_instance_scores(mask, values.dtype)


class MaxMIL(nn.Module):
    """Diagnosis-only MIL with masked max pooling."""

    instance_score_kind = "fraction_of_max_pooled_dimensions"

    def __init__(self, input_dim: int, hidden_dim: int, class_count: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(0.2), nn.Linear(hidden_dim, class_count)
        )

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_instance_scores(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values = self.project(features)
        logits = self.classifier(_masked_max(values, mask))
        return logits, _max_pool_instance_scores(values, mask)


class FrozenPretrainedMLP(nn.Module):
    """Mean/max pooling followed by a diagnosis-only MLP."""

    instance_score_kind = "equal_mean_max_pooling_contribution"

    def __init__(self, input_dim: int, hidden_dim: int, class_count: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(2 * hidden_dim, class_count),
        )

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_instance_scores(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values = self.project(features)
        logits = self.classifier(
            torch.cat([_masked_mean(values, mask), _masked_max(values, mask)], dim=-1)
        )
        scores = 0.5 * _uniform_instance_scores(mask, values.dtype)
        scores = scores + 0.5 * _max_pool_instance_scores(values, mask)
        return logits, scores


class ConvMIL(nn.Module):
    """Rank-ordered 1-D convolution with mean/max/Top-k bag pooling."""

    instance_score_kind = "softmax_conv_topk_instance_score"

    def __init__(
        self, input_dim: int, hidden_dim: int, class_count: int, topk: int = 4
    ) -> None:
        super().__init__()
        self.topk = int(topk)
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
        )
        self.convolution = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
        )
        self.instance_score = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(3 * hidden_dim, class_count),
        )

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_instance_scores(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values = self.project(features) * mask.unsqueeze(-1).to(features.dtype)
        values = self.convolution(values.transpose(1, 2)).transpose(1, 2)
        values = values * mask.unsqueeze(-1).to(values.dtype)
        score = self.instance_score(values).squeeze(-1).masked_fill(~mask, -1e4)
        count = min(self.topk, values.shape[1])
        top_indices = score.topk(count, dim=1).indices
        top_values = values.gather(
            1, top_indices.unsqueeze(-1).expand(-1, -1, values.shape[-1])
        )
        top_mask = mask.gather(1, top_indices)
        pooled = torch.cat(
            [
                _masked_mean(values, mask),
                _masked_max(values, mask),
                _masked_mean(top_values, top_mask),
            ],
            dim=-1,
        )
        return self.classifier(pooled), torch.softmax(score, dim=1) * mask.to(score.dtype)


class ABMIL(nn.Module):
    """Gated-attention MIL following Ilse et al."""

    instance_score_kind = "gated_attention_weight"

    def __init__(self, input_dim: int, hidden_dim: int, class_count: int) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim))
        attention_dim = max(32, hidden_dim // 2)
        self.attention_tanh = nn.Linear(hidden_dim, attention_dim)
        self.attention_sigmoid = nn.Linear(hidden_dim, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(0.2), nn.Linear(hidden_dim, class_count)
        )

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_instance_scores(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values = self.project(features)
        gate = torch.tanh(self.attention_tanh(values)) * torch.sigmoid(
            self.attention_sigmoid(values)
        )
        logits = self.attention_score(gate).squeeze(-1).masked_fill(~mask, -1e4)
        attention = torch.softmax(logits, dim=1)
        pooled = torch.sum(attention.unsqueeze(-1) * values, dim=1)
        return self.classifier(pooled), attention * mask.to(attention.dtype)


class DSMIL(nn.Module):
    """Masked multiclass adaptation of the official DSMIL dual-stream aggregator.

    One stream classifies every instance and selects one critical instance per
    class.  The second stream compares all instance queries with those critical
    queries, aggregates class-specific bag representations, and produces bag
    logits.  Inference averages the two streams as in DSMIL; training can use
    :meth:`forward_with_stream_logits` to supervise both streams separately.
    """

    instance_score_kind = "dsmil_predicted_class_dual_stream_attention"

    def __init__(self, input_dim: int, hidden_dim: int, class_count: int) -> None:
        super().__init__()
        self.class_count = int(class_count)
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.instance_classifier = nn.Linear(hidden_dim, class_count)
        query_dim = 128
        self.query = nn.Sequential(
            nn.Linear(hidden_dim, query_dim),
            nn.ReLU(),
            nn.Linear(query_dim, query_dim),
            nn.Tanh(),
        )
        self.value = nn.Identity()
        self.bag_classifier = nn.Conv1d(
            class_count, class_count, kernel_size=hidden_dim
        )
        self.query_scale = float(query_dim) ** -0.5

    def _streams(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = self.project(features)
        instance_logits = self.instance_classifier(values)
        masked_instance_logits = instance_logits.masked_fill(
            ~mask.unsqueeze(-1), torch.finfo(instance_logits.dtype).min
        )
        critical_indices = masked_instance_logits.argmax(dim=1)
        queries = self.query(values)
        query_indices = critical_indices.unsqueeze(-1).expand(
            -1, -1, queries.shape[-1]
        )
        critical_queries = queries.gather(1, query_indices)
        attention_logits = torch.einsum(
            "bnq,bcq->bnc", queries, critical_queries
        ) * self.query_scale
        attention_logits = attention_logits.masked_fill(~mask.unsqueeze(-1), -1e4)
        attention = torch.softmax(attention_logits, dim=1)
        bag_features = torch.einsum("bnc,bnh->bch", attention, self.value(values))
        bag_logits = self.bag_classifier(bag_features).squeeze(-1)
        critical_instance_logits = masked_instance_logits.gather(
            1, critical_indices.unsqueeze(1)
        ).squeeze(1)
        return bag_logits, critical_instance_logits, attention

    def forward_with_stream_logits(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del coordinates
        bag_logits, critical_instance_logits, _ = self._streams(features, mask)
        prediction_logits = 0.5 * (bag_logits + critical_instance_logits)
        return prediction_logits, bag_logits, critical_instance_logits

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_stream_logits(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        bag_logits, critical_instance_logits, attention = self._streams(features, mask)
        prediction_logits = 0.5 * (bag_logits + critical_instance_logits)
        predicted_class = prediction_logits.argmax(dim=-1)
        score_indices = predicted_class[:, None, None].expand(-1, attention.shape[1], 1)
        scores = attention.gather(2, score_indices).squeeze(-1)
        return prediction_logits, scores * mask.to(scores.dtype)


class CLAMSB(nn.Module):
    """Single-branch CLAM with class-specific instance classifiers.

    Bag prediction uses gated attention. During training, ``forward_with_instance_loss``
    adds the standard top-positive/bottom-negative pseudo-label objective for the
    target class and optional out-of-class top-instance negatives.
    """

    instance_score_kind = "clam_gated_attention_weight"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        class_count: int,
        *,
        k_sample: int = 8,
        subtyping: bool = True,
    ) -> None:
        super().__init__()
        self.class_count = int(class_count)
        self.k_sample = int(k_sample)
        self.subtyping = bool(subtyping)
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
        )
        attention_dim = max(32, hidden_dim // 2)
        self.attention_tanh = nn.Linear(hidden_dim, attention_dim)
        self.attention_sigmoid = nn.Linear(hidden_dim, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1)
        self.bag_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(0.25), nn.Linear(hidden_dim, class_count)
        )
        self.instance_classifiers = nn.ModuleList(
            nn.Linear(hidden_dim, 2) for _ in range(class_count)
        )

    def _encode_attention(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = self.project(features)
        gate = torch.tanh(self.attention_tanh(values)) * torch.sigmoid(
            self.attention_sigmoid(values)
        )
        attention_logits = self.attention_score(gate).squeeze(-1).masked_fill(~mask, -1e4)
        return values, attention_logits

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_with_instance_scores(features, mask, coordinates)[0]

    def forward_with_instance_scores(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values, attention_logits = self._encode_attention(features, mask)
        attention = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(attention.unsqueeze(-1) * values, dim=1)
        return self.bag_classifier(pooled), attention * mask.to(attention.dtype)

    def forward_with_instance_loss(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        coordinates: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del coordinates
        values, attention_logits = self._encode_attention(features, mask)
        attention = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(attention.unsqueeze(-1) * values, dim=1)
        bag_logits = self.bag_classifier(pooled)
        instance_features: list[list[torch.Tensor]] = [
            [] for _ in range(self.class_count)
        ]
        instance_targets: list[list[torch.Tensor]] = [
            [] for _ in range(self.class_count)
        ]
        for bag_index in range(features.shape[0]):
            valid_count = int(mask[bag_index].sum().item())
            # A single instance cannot provide disjoint top-positive and
            # bottom-negative pseudo labels, so omit its clustering term.
            if valid_count < 2:
                continue
            valid_values = values[bag_index, mask[bag_index]]
            valid_attention = attention_logits[bag_index, mask[bag_index]]
            sample_count = min(self.k_sample, valid_count // 2)
            top_indices = valid_attention.topk(sample_count, largest=True).indices
            bottom_indices = valid_attention.topk(sample_count, largest=False).indices
            target_class = int(target[bag_index].item())
            instance_features[target_class].append(
                torch.cat(
                    [valid_values[top_indices], valid_values[bottom_indices]], dim=0
                )
            )
            in_class_targets = torch.cat(
                [
                    torch.ones(sample_count, dtype=torch.long, device=features.device),
                    torch.zeros(sample_count, dtype=torch.long, device=features.device),
                ]
            )
            instance_targets[target_class].append(in_class_targets)
            if self.subtyping:
                out_targets = torch.zeros(
                    sample_count, dtype=torch.long, device=features.device
                )
                for class_index in range(self.class_count):
                    if class_index == target_class:
                        continue
                    instance_features[class_index].append(valid_values[top_indices])
                    instance_targets[class_index].append(out_targets)
        losses = []
        for class_index, classifier in enumerate(self.instance_classifiers):
            if not instance_features[class_index]:
                continue
            class_features = torch.cat(instance_features[class_index], dim=0)
            class_targets = torch.cat(instance_targets[class_index], dim=0)
            losses.append(
                nn.functional.cross_entropy(
                    classifier(class_features).float(), class_targets
                )
            )
        if losses:
            instance_loss = torch.stack(losses).mean()
        else:
            instance_loss = bag_logits.sum() * 0.0
        return bag_logits, instance_loss


class TransformerMIL(nn.Module):
    """Coordinate-aware Transformer MIL with a learned class token."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        class_count: int,
        layers: int = 2,
        heads: int = 8,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim))
        self.coordinate_embedding = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=4 * hidden_dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=layers, norm=nn.LayerNorm(hidden_dim)
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(0.2), nn.Linear(hidden_dim, class_count)
        )
        nn.init.normal_(self.class_token, std=0.02)

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        values = self.project(features) + self.coordinate_embedding(coordinates.float())
        token = self.class_token.expand(features.shape[0], -1, -1)
        sequence = torch.cat([token, values], dim=1)
        padding_mask = torch.cat(
            [torch.zeros(mask.shape[0], 1, dtype=torch.bool, device=mask.device), ~mask],
            dim=1,
        )
        encoded = self.transformer(sequence, src_key_padding_mask=padding_mask)
        return self.classifier(encoded[:, 0])


def build_mil_baseline(
    name: str,
    input_dim: int,
    hidden_dim: int,
    class_count: int,
    *,
    clam_k_sample: int = 8,
    clam_subtyping: bool = True,
) -> nn.Module:
    normalized = name.lower().replace("-", "_")
    if normalized == "mean_mil":
        return MeanMIL(input_dim, hidden_dim, class_count)
    if normalized == "max_mil":
        return MaxMIL(input_dim, hidden_dim, class_count)
    if normalized == "conv_mil":
        return ConvMIL(input_dim, hidden_dim, class_count)
    if normalized == "abmil":
        return ABMIL(input_dim, hidden_dim, class_count)
    if normalized == "dsmil":
        return DSMIL(input_dim, hidden_dim, class_count)
    if normalized in {"clam", "clam_sb"}:
        return CLAMSB(
            input_dim,
            hidden_dim,
            class_count,
            k_sample=clam_k_sample,
            subtyping=clam_subtyping,
        )
    if normalized == "transformer_mil":
        return TransformerMIL(input_dim, hidden_dim, class_count)
    if normalized in {"frozen_mlp", "frozen_pretrained_mlp"}:
        return FrozenPretrainedMLP(input_dim, hidden_dim, class_count)
    raise ValueError(f"Unknown MIL baseline: {name}")
