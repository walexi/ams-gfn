"""Convert project circuit data into PyTorch Geometric representations."""

from logging import Logger
from math import cos, hypot, log1p, radians, sin
from typing import Sequence, TypeAlias, cast

import torch
from torch_geometric.data.hetero_data import HeteroData

from ams_gfn.data.enum import CircuitStage, MissingValuePolicy
from ams_gfn.data.types import Circuit
from ams_gfn.utils.logging import get_logger

logger: Logger = get_logger(__name__)


FeatureValue: TypeAlias = float | int | None
FeatureInput: TypeAlias = Sequence[FeatureValue] | Sequence[Sequence[FeatureValue]]
EdgeIndexInput: TypeAlias = list[list[float | int]]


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


class CircuitHeteroDataConverter:
    """Convert placement-only or routed circuits into PyG HeteroData.

    The converter preserves a stable feature order so downstream models can
    use the same input schema for placement-only and routed circuits. Values
    that are unavailable at the circuit stage are replaced according to
    ``missing_value_policy`` and can be exposed through boolean mask tensors.

    Feature schemas:

    * ``component.x``: ``width``, ``length``, ``nf``, ``m``, ``log1p(value)``,
      ``x``, ``y``, ``x_reflection``, ``bw``, ``bh``, ``split_count``,
      ``sin(angle)``, and ``cos(angle)``. At placement, the first seven
      features are not stage-masked; missing values still follow the configured
      policy. The remaining features are routing/layout features.
      Orientation angles are in degrees and are converted to radians for the
      trigonometric features.
    * ``net.x``: ``is_port``, ``li1``, ``met1``, ``met2``, ``met3``, ``met4``,
      ``met5``, ``via_count``, ``span_x``, ``span_y``, ``log1p(r)``, and
      ``log1p(c)``. ``is_port`` is not stage-masked at placement; missing
      values still follow the configured policy. The remaining features are
      routing features.
    * ``("component", "connects_to", "net").edge_attr``:
      connection ``x`` and ``y`` offsets. The same attributes are mirrored on
      the reverse ``connected_by`` relation. ``terminal_id`` stores the
      integer value of each :class:`TerminalType`.
    * ``("component", "near", "component").edge_attr``: ``log1p`` of the
      Euclidean distance between nearby component centres.

    When ``include_masks`` is true, ``x_mask`` and ``edge_attr_mask`` tensors
    use the same ordering as their corresponding feature tensors.
    """

    def __init__(
        self,
        components_model_vocab: dict[str, int],
        *,
        missing_value_policy: MissingValuePolicy = MissingValuePolicy.MASK,
        include_masks: bool = True,
    ) -> None:
        """Initialize the converter's missing-value handling policy.

        Args:
            components_model_vocab: Vocabulary for mapping component models to integers.
            missing_value_policy: Strategy used when circuit features are absent.
            include_masks: Whether to include feature-availability masks in the
                resulting PyG data object.
        """
        self.missing_value_policy = missing_value_policy
        self.include_masks = include_masks
        self.components_model_vocab = components_model_vocab

    def _mask_missing_values(
        self,
        values: FeatureInput,
        circuit_stage: CircuitStage,
        stage_indexes: list[int] | None = None,
    ) -> tuple[list[list[float | int]], list[list[bool]]]:
        """Apply the missing-value policy to flat or row-based features.

        Values are returned as rows so the result can be passed directly to a
        tensor constructor. Missing values are replaced with ``0.0`` and marked
        in the returned mask. During placement, ``stage_indexes`` is a list of
        indexes that identifies a feature that is only available after routing
        and is therefore masked even when its input value is not ``None``.
        During routing, the same index is
        left unchanged and only actual ``None`` values are masked.

        Args:
            values: A flat feature sequence or a sequence of feature rows.
            missing_value_policy: Policy to apply to unavailable values.
            circuit_stage: Physical-information stage represented by the values.
            stage_indexes: Optional indexes of routing-only features in each row.

        Returns:
            A tuple containing normalized feature rows and a boolean missing-value
            mask with the same shape.

        Raises:
            IndexError: If ``stage_index`` is outside any feature row.
            ValueError: If the policy is ``ERROR`` and a value is unavailable.
            TypeError: If ``values`` is not a flat or nested sequence.
        """
        rows = _normalize_feature_rows(values)
        logger.debug(
            "Masking %d feature row(s) for stage=%s with policy=%s",
            len(rows),
            circuit_stage.value,
            self.missing_value_policy.value,
        )
        if stage_indexes is not None:
            for row in rows:
                for index in stage_indexes:
                    if not 0 <= index < len(row):
                        raise IndexError(
                            f"stage_index={index} is outside a feature row of "
                            f"length {len(row)}"
                        )
        elif rows:
            stage_indexes = list(range(len(rows[0])))
        else:
            stage_indexes = []

        masked_rows: list[list[float | int]] = []
        masks: list[list[bool]] = []
        for row in rows:
            masked_row: list[float | int] = []
            mask_row: list[bool] = []
            for index, value in enumerate(row):
                is_stage_missing = (
                    circuit_stage is CircuitStage.PLACEMENT
                    and stage_indexes is not None
                    and index in stage_indexes
                )
                is_missing = value is None or is_stage_missing
                if is_missing and self.missing_value_policy is MissingValuePolicy.ERROR:
                    logger.error(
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
        """Convert one Circuit into a heterogeneous graph.

        The output contains component and net node stores, forward and reverse
        component-net relations, and component proximity relations. Feature
        ordering is defined in the class docstring and must remain stable for
        trained downstream models.
        """
        logger.info(
            "Converting circuit %s to PyG HeteroData: stage=%s, components=%d, "
            "nets=%d, pin_connections=%d",
            circuit.name or "<unnamed>",
            circuit.stage.value,
            len(circuit.components),
            len(circuit.nets),
            len(circuit.pin_connections),
        )
        if not circuit.components and not circuit.nets:
            logger.warning(
                "Converting an empty circuit %s", circuit.name or "<unnamed>"
            )
        component_name_to_id = {c.name: i for i, c in enumerate(circuit.components)}
        net_name_to_id = {n.name: i for i, n in enumerate(circuit.nets)}

        components_features_input: list[list[FeatureValue]] = [
            [
                c.width,
                c.length,
                c.nf,
                c.m,
                log1p(c.value),
                c.x,
                c.y,
                (
                    float(c.orientation.x_reflection)
                    if c.orientation is not None
                    else None
                ),
                c.bw,
                c.bh,
                c.split_count,
                sin(radians(c.orientation.angle))
                if c.orientation is not None
                else None,
                cos(radians(c.orientation.angle))
                if c.orientation is not None
                else None,
            ]
            for c in circuit.components
        ]

        components_features, components_features_mask = self._mask_missing_values(
            components_features_input,
            circuit.stage,
            [],
        )
        components_device_type = [c.device_type.value for c in circuit.components]
        components_model = [
            self.components_model_vocab.get(c.model, 0) for c in circuit.components
        ]
        net_features_input: list[list[FeatureValue]] = [
            [
                net.is_port,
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
            for net in circuit.nets
        ]

        net_features, net_features_mask = self._mask_missing_values(
            net_features_input,
            circuit.stage,
            list(range(1, len(net_features_input[0]))) if net_features_input else [],
        )
        components_to_nets_edge_index = list(
            map(
                list,
                zip(
                    *(
                        (
                            component_name_to_id[pin_connection.component.name],
                            net_name_to_id[pin_connection.pin.name],
                        )
                        for pin_connection in circuit.pin_connections
                        if pin_connection.component is not None
                    )
                ),
            )
        )
        components_to_nets_edge_attr_input: list[list[float | None]] = [
            [
                pin_connection.x,
                pin_connection.y,
            ]
            for pin_connection in circuit.pin_connections
        ]

        components_to_nets_edge_attr, components_to_nets_edge_attr_mask = (
            self._mask_missing_values(
                components_to_nets_edge_attr_input,
                circuit.stage,
            )
        )

        component_near_component_edge_index = list(
            map(
                list,
                zip(
                    *(
                        (
                            component_name_to_id[component.name],
                            component_name_to_id[component.near.name],
                        )
                        for component in circuit.components
                        if component.near is not None
                    )
                ),
            )
        )
        (
            component_near_component_edge_index,
            component_near_component_edge_index_mask,
        ) = self._mask_missing_values(
            component_near_component_edge_index, circuit.stage
        )

        component_near_component_edge_attr_input: list[float | None] = [
            (
                log1p(
                    hypot(
                        (component.near.x or 0.0) - (component.x or 0.0),
                        (component.near.y or 0.0) - (component.y or 0.0),
                    )
                )
                if component.near is not None
                else None
            )
            for component in circuit.components
        ]
        component_near_component_edge_attr, component_near_component_edge_attr_mask = (
            self._mask_missing_values(
                component_near_component_edge_attr_input,
                circuit.stage,
            )
        )

        circuit_graph = HeteroData()

        circuit_graph["component"].x = torch.tensor(
            components_features, dtype=torch.float
        )
        circuit_graph["component"].device_type = torch.tensor(
            components_device_type, dtype=torch.long
        )
        circuit_graph["component"].model = torch.tensor(
            components_model, dtype=torch.long
        )
        circuit_graph["net"].x = torch.tensor(net_features, dtype=torch.float)

        connection_edge_index = _edge_index_tensor(components_to_nets_edge_index)
        connection_edge_attr = torch.tensor(
            components_to_nets_edge_attr, dtype=torch.float
        ).reshape(-1, 2)
        connection_terminal_id = torch.tensor(
            [pin_connection.terminal for pin_connection in circuit.pin_connections],
            dtype=torch.long,
        )
        circuit_graph[
            "component", "connects_to", "net"
        ].edge_index = connection_edge_index
        circuit_graph[
            "component", "connects_to", "net"
        ].edge_attr = connection_edge_attr
        circuit_graph[
            "component", "connects_to", "net"
        ].terminal_id = connection_terminal_id
        circuit_graph[
            "net", "connected_by", "component"
        ].edge_index = connection_edge_index.flip(0)
        circuit_graph[
            "net", "connected_by", "component"
        ].edge_attr = connection_edge_attr
        circuit_graph[
            "net", "connected_by", "component"
        ].terminal_id = connection_terminal_id

        circuit_graph["component", "near", "component"].edge_index = _edge_index_tensor(
            component_near_component_edge_index
        )
        circuit_graph["component", "near", "component"].edge_attr = torch.tensor(
            component_near_component_edge_attr, dtype=torch.float
        ).reshape(-1, 1)

        if self.include_masks:
            circuit_graph["component"].x_mask = torch.tensor(
                components_features_mask, dtype=torch.bool
            )
            circuit_graph["net"].x_mask = torch.tensor(
                net_features_mask, dtype=torch.bool
            )
            circuit_graph[
                "component", "connects_to", "net"
            ].edge_attr_mask = torch.tensor(
                components_to_nets_edge_attr_mask, dtype=torch.bool
            )
            circuit_graph[
                "component", "near", "component"
            ].edge_index_mask = torch.tensor(
                component_near_component_edge_index_mask, dtype=torch.bool
            )
            circuit_graph[
                "component", "near", "component"
            ].edge_attr_mask = torch.tensor(
                component_near_component_edge_attr_mask, dtype=torch.bool
            )
        logger.debug(
            "Created PyG graph for %s: component_nodes=%d, net_nodes=%d, "
            "connection_edges=%d, proximity_edges=%d",
            circuit.name or "<unnamed>",
            len(circuit.components),
            len(circuit.nets),
            len(circuit.pin_connections),
            len(component_near_component_edge_index[0])
            if component_near_component_edge_index
            else 0,
        )
        return circuit_graph
