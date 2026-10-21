from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tbsv6.models import TBSSemProto


@pytest.mark.parametrize("mode", ("prototype", "independent"))
def test_semantic_head_modes_preserve_prediction_contract(mode: str) -> None:
    model = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        semantic_head_mode=mode,
    ).eval()
    with torch.inference_mode():
        output = model(torch.randn(2, 5, 3, 64, 64))
    assert output["phenotype_logits"].shape == (2, 5, 12)
    assert output["evidence_logits"].shape == (2, 5, 8)
    assert output["confounder_logits"].shape == (2, 5, 10)


def test_default_prototype_mode_preserves_historical_state_keys() -> None:
    implicit = TBSSemProto(embedding_dim=64, backbone="internal", domain_count=3)
    explicit = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        semantic_head_mode="prototype",
    )
    explicit.load_state_dict(implicit.state_dict(), strict=True)
    assert set(implicit.state_dict()) == set(explicit.state_dict())
    assert "phenotype_prototypes.prototypes" in implicit.state_dict()
    assert "phenotype_head.weight" not in implicit.state_dict()


def test_independent_mode_uses_conventional_linear_heads() -> None:
    model = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        semantic_head_mode="independent",
    )
    keys = set(model.state_dict())
    assert "phenotype_head.weight" in keys
    assert "evidence_head.weight" in keys
    assert "confounder_head.weight" in keys
    assert "phenotype_prototypes.prototypes" not in keys


def test_matched_seeds_preserve_shared_parameter_initialization() -> None:
    torch.manual_seed(260854)
    prototype = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        semantic_head_mode="prototype",
    )
    torch.manual_seed(260854)
    independent = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        semantic_head_mode="independent",
    )
    independent_state = independent.state_dict()
    semantic_prefixes = (
        "phenotype_prototypes.",
        "evidence_prototypes.",
        "confounder_prototypes.",
    )
    for name, value in prototype.state_dict().items():
        if name.startswith(semantic_prefixes):
            continue
        torch.testing.assert_close(value, independent_state[name])


def test_invalid_semantic_head_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="semantic_head_mode"):
        TBSSemProto(
            embedding_dim=64,
            backbone="internal",
            domain_count=3,
            semantic_head_mode="textual",
        )
