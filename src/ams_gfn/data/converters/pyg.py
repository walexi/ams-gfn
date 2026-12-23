"""Convert project circuit data into PyTorch Geometric representations."""

import logging
from logging import Logger
from math import cos, hypot, log1p, radians, sin
from typing import Sequence, TypeAlias, cast

import torch
from torch_geometric.data.hetero_data import HeteroData

from ams_gfn.data.enum import CircuitStage, MissingValuePolicy
from ams_gfn.data.types import Circuit
from ams_gfn.utils.logging import (
    get_logger,
    rank_zero_log,
)

logger: Logger = get_logger(__name__)


FeatureValue: TypeAlias = float | int | None
FeatureInput: TypeAlias = Sequence[FeatureValue] | Sequence[Sequence[FeatureValue]]
EdgeIndexInput: TypeAlias = Sequence[Sequence[float | int]]


def _normalize_feature_rows(values: FeatureInput) -> list[list[FeatureValue]]:
    """Normalize flat or nested feature input into a list of rows."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError("values must be a flat or nested sequence")
    if not values:
        return []
    row_flags = [
        isinstance(value, Sequence) and not isinstance(value, (str, bytes))
        for value in values
    ]
    if not any(row_flags):
        return [cast(list[FeatureValue], list(values))]
    if not all(row_flags):
        raise TypeError("values must be a flat or nested sequence")
    return [
        cast(list[FeatureValue], list(cast(Sequence[FeatureValue], row)))
        for row in values
    ]


def _edge_index_tensor(edge_index: EdgeIndexInput) -> torch.Tensor:
    """Convert edge rows to a PyG ``[2, number_of_edges]`` tensor."""
    return torch.tensor(edge_index, dtype=torch.long).reshape(2, -1)


def _feature_tensor(rows: list[list[float | int]], num_features: int) -> torch.Tensor:
    """Convert normalized feature rows into a 2D float32 tensor."""
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, num_features)


def _mask_tensor(rows: list[list[bool]], num_features: int) -> torch.Tensor:
    """Convert normalized boolean mask rows into a 2D bool tensor."""
    return torch.tensor(rows, dtype=torch.bool).reshape(-1, num_features)


class CircuitHeteroDataConverter:
    """Convert placement-only or routed circuits into PyG HeteroData."""

    def __init__(
        self,
        components_model_vocab: dict[str, int],
        *,
        missing_value_policy: MissingValuePolicy = MissingValuePolicy.MASK,
        include_masks: bool = True,
    ) -> None:
        """Store the model vocabulary and missing-value handling options.

        Args:
            components_model_vocab: Component model names mapped to vocabulary IDs.
            missing_value_policy: How missing circuit features are represented.
            include_masks: Whether to include feature-presence masks in the graph.
        """
        self.missing_value_policy = missing_value_policy
        self.include_masks = include_masks
        self.components_model_vocab = components_model_vocab

    def _mask_missing_values(
        self,
        values: FeatureInput,
        circuit_stage: CircuitStage,
        stage_indexes: list[int] = [],
    ) -> tuple[list[list[float | int]], list[list[bool]]]:
        """Mask missing feature values according to the policy and circuit stage.

        The circuit stage indicates the amount of layout information available,
        which affects which features should be considered missing.

        Args:
            values: Raw feature values to be masked.
            circuit_stage: The current stage of the circuit.
            stage_indexes: Indexes of features not relevant to the current stage
                           and should be masked.

        Returns:
            A tuple containing the masked feature rows and the corresponding
            boolean masks.
        """
        rows = _normalize_feature_rows(values)
        rank_zero_log(
            logger,
            logging.DEBUG,
            "Masking %d feature row(s) for stage=%s with policy=%s",
            len(rows),
            circuit_stage.value,
            self.missing_value_policy.value,
        )
        if stage_indexes:
            for row in rows:
                for index in stage_indexes:
                    if not 0 <= index < len(row):
                        raise IndexError(
                            f"stage_index={index} is outside a feature row of "
                            f"length {len(row)}"
                        )

        masked_rows: list[list[float | int]] = []
        masks: list[list[bool]] = []
        for row in rows:
            masked_row: list[float | int] = []
            mask_row: list[bool] = []
            for index, value in enumerate(row):
                is_stage_missing = (
                    circuit_stage is CircuitStage.NONE and index in stage_indexes
                )
                is_missing = value is None or is_stage_missing
                # Consider the feature missing if it
                # is None or not relevant to the current stage.
                if (
                    value is None
                    and self.missing_value_policy is MissingValuePolicy.ERROR
                ):
                    rank_zero_log(
                        logger,
                        logging.ERROR,
                        "Missing feature at index %d for circuit stage %s",
                        index,
                        circuit_stage.value,
                    )
                    raise ValueError(
                        f"Missing feature at index {index} for "
                        f"circuit stage {circuit_stage.value}"
                    )
                masked_row.append(0.0 if is_missing else value)  # type: ignore[arg-type]
                mask_row.append(is_missing)
            masked_rows.append(masked_row)
            masks.append(mask_row)

        return masked_rows, masks

    def convert(self, circuit: Circuit) -> HeteroData:
        """Convert one Circuit into a heterogeneous graph."""
        rank_zero_log(
            logger,
            logging.DEBUG,
            "Converting circuit %s to PyG HeteroData: stage=%s, components=%d, "
            "nets=%d, pin_connections=%d",
            circuit.name,
            circuit.stage.value,
            len(circuit.components),
            len(circuit.nets),
            len(circuit.pin_connections),
        )
        data = HeteroData()
        data.name = circuit.name

        # 1. Component nodes (13 features; indices 5..12 are placement-only)
        comp_index_by_name: dict[str, int] = {}
        comp_rows: list[list[FeatureValue]] = []
        comp_device_types: list[int] = []
        comp_models: list[int] = []

        for idx, comp in enumerate(circuit.components):
            comp_index_by_name[comp.name] = idx
            comp_device_types.append(int(comp.device_type))
            # get the model index from the vocabulary,
            # defaulting to the UNKNOWN model if not found
            comp_models.append(
                self.components_model_vocab.get(
                    comp.model, self.components_model_vocab["unknown"]
                )
            )

            angle_rad = radians(comp.orientation.angle) if comp.orientation else None
            comp_rows.append(
                [
                    comp.width,
                    comp.length,
                    comp.nf,
                    comp.m,
                    log1p(comp.value) if comp.value is not None else None,
                    # Placement-only features start here
                    comp.x,
                    comp.y,
                    float(comp.orientation.x_reflection) if comp.orientation else None,
                    comp.bw,
                    comp.bh,
                    comp.split_count,
                    sin(angle_rad) if angle_rad is not None else None,
                    cos(angle_rad) if angle_rad is not None else None,
                ]
            )

        comp_x, comp_mask = self._mask_missing_values(
            comp_rows, circuit.stage, stage_indexes=list(range(5, 13))
        )
        data["component"].x = _feature_tensor(comp_x, num_features=13)
        data["component"].device_type = torch.tensor(
            comp_device_types, dtype=torch.long
        )
        data["component"].model = torch.tensor(comp_models, dtype=torch.long)
        if self.include_masks:
            data["component"].x_mask = _mask_tensor(comp_mask, num_features=13)

        # 2. Net nodes (12 features; indices 1..11 are routing-only)
        net_index_by_name: dict[str, int] = {}
        net_rows: list[list[FeatureValue]] = []

        for idx, net in enumerate(circuit.nets):
            net_index_by_name[net.name] = idx
            net_rows.append(
                [
                    float(net.is_port) if net.is_port is not None else None,
                    net.li1,
                    net.met1,
                    net.met2,
                    net.met3,
                    net.met4,
                    net.met5,
                    net.via_count,
                    net.span_x,
                    net.span_y,
                    log1p(net.r) if net.r is not None else None,
                    log1p(net.c) if net.c is not None else None,
                ]
            )

        net_x, net_mask = self._mask_missing_values(
            net_rows, circuit.stage, stage_indexes=list(range(1, 12))
        )
        data["net"].x = _feature_tensor(net_x, num_features=12)
        if self.include_masks:
            data["net"].x_mask = _mask_tensor(net_mask, num_features=12)

        # 3. Component <-> Net pin connections (2 features: dx, dy)
        fwd_src: list[int] = []
        fwd_dst: list[int] = []
        pin_rows: list[list[FeatureValue]] = []
        terminal_ids: list[int] = []

        for conn in circuit.pin_connections:
            if conn.component is None:
                raise ValueError("Pin connection has no component")
            if (
                conn.component.name not in comp_index_by_name
                or conn.pin.name not in net_index_by_name
            ):
                continue
            if conn.terminal is None:
                raise ValueError("Pin connection has no terminal")
            fwd_src.append(comp_index_by_name[conn.component.name])
            fwd_dst.append(net_index_by_name[conn.pin.name])
            pin_rows.append([conn.x, conn.y])
            terminal_ids.append(int(conn.terminal))

        pin_attr, pin_mask = self._mask_missing_values(
            pin_rows, circuit.stage, stage_indexes=list(range(2))
        )
        pin_attr_tensor = _feature_tensor(pin_attr, num_features=2)
        term_id_tensor = torch.tensor(terminal_ids, dtype=torch.long)

        data["component", "connects_to", "net"].edge_index = _edge_index_tensor(
            [fwd_src, fwd_dst]
        )
        data["component", "connects_to", "net"].edge_attr = pin_attr_tensor
        data["component", "connects_to", "net"].terminal_id = term_id_tensor

        data["net", "connected_by", "component"].edge_index = _edge_index_tensor(
            [fwd_dst, fwd_src]
        )
        data["net", "connected_by", "component"].edge_attr = pin_attr_tensor.clone()
        data["net", "connected_by", "component"].terminal_id = term_id_tensor.clone()

        if self.include_masks:
            pin_mask_tensor = _mask_tensor(pin_mask, num_features=2)
            data["component", "connects_to", "net"].edge_attr_mask = pin_mask_tensor
            data[
                "net", "connected_by", "component"
            ].edge_attr_mask = pin_mask_tensor.clone()

        # 4. Component <-> Component proximity edges (1 feature: log1p(distance))
        near_src: list[int] = []
        near_dst: list[int] = []
        near_rows: list[list[FeatureValue]] = []

        for idx, comp in enumerate(circuit.components):
            neighbor = comp.near
            if neighbor is not None:
                if neighbor.name not in comp_index_by_name:
                    continue
                n_idx = comp_index_by_name[neighbor.name]
                dist = (
                    hypot(comp.x - neighbor.x, comp.y - neighbor.y)
                    if comp.x is not None
                    and comp.y is not None
                    and neighbor.x is not None
                    and neighbor.y is not None
                    else None
                )
                near_src.append(idx)
                near_dst.append(n_idx)
                near_rows.append([log1p(dist) if dist is not None else None])

        near_attr, near_mask = self._mask_missing_values(
            near_rows, circuit.stage, stage_indexes=list(range(1))
        )
        data["component", "near", "component"].edge_index = _edge_index_tensor(
            [near_src, near_dst]
        )
        data["component", "near", "component"].edge_attr = _feature_tensor(
            near_attr, num_features=1
        )
        if self.include_masks:
            data["component", "near", "component"].edge_attr_mask = _mask_tensor(
                near_mask, num_features=1
            )

        return data
