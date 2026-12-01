"""Tests for missing-value handling in the PyG converter utilities."""

import pytest

from ams_gfn.data import CircuitStage
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import MissingValuePolicy

COMPONENTS_MODEL_VOCAB: dict[str, int] = {}


def test_mask_missing_values_accepts_flat_features() -> None:
    """Normalize flat features and mark unavailable values."""
    values, mask = CircuitHeteroDataConverter(
        COMPONENTS_MODEL_VOCAB
    )._mask_missing_values(
        [1.0, None, 3.0],
        CircuitStage.ROUTING,
    )

    assert values == [[1.0, 0.0, 3.0]]
    assert mask == [[False, True, False]]


def test_mask_missing_values_accepts_tuple_features() -> None:
    """Normalize flat and nested tuple feature sequences."""
    values, mask = CircuitHeteroDataConverter(
        COMPONENTS_MODEL_VOCAB
    )._mask_missing_values(
        ((1.0, None), (3.0, 4.0)),
        CircuitStage.ROUTING,
    )

    assert values == [[1.0, 0.0], [3.0, 4.0]]
    assert mask == [[False, True], [False, False]]


def test_mask_missing_values_masks_stage_feature_during_placement() -> None:
    """Mask a routing-only feature when converting placement data."""
    values, mask = CircuitHeteroDataConverter(
        COMPONENTS_MODEL_VOCAB
    )._mask_missing_values(
        [[1.0, 2.0], [3.0, 4.0]],
        CircuitStage.PLACEMENT,
        stage_indexes=[1],
    )

    assert values == [[1.0, 0.0], [3.0, 0.0]]
    assert mask == [[False, True], [False, True]]


def test_mask_missing_values_masks_all_features_without_stage_indexes() -> None:
    """Treat every feature as stage-dependent when placement indexes are omitted."""
    values, mask = CircuitHeteroDataConverter(
        COMPONENTS_MODEL_VOCAB
    )._mask_missing_values(
        [1.0, 2.0],
        CircuitStage.PLACEMENT,
    )

    assert values == [[0.0, 0.0]]
    assert mask == [[True, True]]


def test_mask_missing_values_does_not_force_masking_during_routing() -> None:
    """Keep stage-indexed features available once routing data exists."""
    values, mask = CircuitHeteroDataConverter(
        COMPONENTS_MODEL_VOCAB
    )._mask_missing_values(
        [1.0, 2.0],
        CircuitStage.ROUTING,
        stage_indexes=[1],
    )

    assert values == [[1.0, 2.0]]
    assert mask == [[False, False]]


def test_zero_policy_replaces_missing_values_and_preserves_the_mask() -> None:
    """Zero-fill missing values while retaining their availability mask."""
    values, mask = CircuitHeteroDataConverter(
        COMPONENTS_MODEL_VOCAB,
        missing_value_policy=MissingValuePolicy.ZERO,
    )._mask_missing_values(
        [1.0, None],
        CircuitStage.ROUTING,
    )

    assert values == [[1.0, 0.0]]
    assert mask == [[False, True]]


def test_mask_missing_values_rejects_an_invalid_stage_index() -> None:
    """Reject a stage index that is outside a feature row."""
    with pytest.raises(IndexError, match="stage_index=2"):
        CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB)._mask_missing_values(
            [1.0, 2.0],
            CircuitStage.PLACEMENT,
            stage_indexes=[2],
        )


def test_error_policy_rejects_missing_values() -> None:
    """Raise when the error policy encounters unavailable data."""
    with pytest.raises(ValueError, match="Missing feature"):
        CircuitHeteroDataConverter(
            COMPONENTS_MODEL_VOCAB,
            missing_value_policy=MissingValuePolicy.ERROR,
        )._mask_missing_values(
            [None],
            CircuitStage.ROUTING,
        )
