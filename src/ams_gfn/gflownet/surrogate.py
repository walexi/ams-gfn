"""Inference adapter for trained PEXGNN checkpoints in GFlowNet rewards."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Batch

from ams_gfn.data.builders.circuit import build_circuit
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.target_scaler import TargetScaler
from ams_gfn.gflownet.routing import RoutedLayout
from ams_gfn.models.pex_gnn import PEXGNN
from ams_gfn.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_surrogate_checkpoint(path: str | Path) -> Path:
    """Resolve a checkpoint file or a training output directory."""
    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_file():
        return checkpoint_path
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"PEXGNN checkpoint path not found: {checkpoint_path}")
    for candidate_name in ("best_model.ckpt", "final.ckpt"):
        candidate = checkpoint_path / candidate_name
        if candidate.is_file():
            return candidate
    candidates = sorted(
        checkpoint_path.glob("*.ckpt"), key=lambda item: item.stat().st_mtime
    )
    if not candidates:
        raise FileNotFoundError(f"No .ckpt files found in {checkpoint_path}")
    return candidates[-1]


class PEXGNNSurrogateScorer:
    """Restore a trained PEXGNN and score routed GDS layouts.

    Scores are ``log(1 + PEX)`` per band, the PEXGNN training target. When the
    checkpoint stores the target scaler, its standardization is undone first.
    """

    def __init__(
        self,
        model: PEXGNN,
        *,
        checkpoint_path: str | Path,
        spice_path: str | Path,
        components_model_vocab: dict[str, int],
        device: str | torch.device = "cpu",
    ) -> None:
        """Load the model checkpoint and prepare circuit graph conversion.

        Args:
            model: PEXGNN architecture to restore and use for inference.
            checkpoint_path: Checkpoint file or training output directory.
            spice_path: Source netlist used to build graphs from routed layouts.
            components_model_vocab: Component model names mapped to vocabulary IDs.
            device: Device for model inference and graph batches.
        """
        self.device = torch.device(device)
        self.spice_path = Path(spice_path)
        self.converter = CircuitHeteroDataConverter(components_model_vocab)
        self.model = model.to(self.device)
        resolved_checkpoint = resolve_surrogate_checkpoint(checkpoint_path)
        checkpoint = torch.load(
            resolved_checkpoint, map_location=self.device, weights_only=False
        )
        state_dict = checkpoint.get("model", checkpoint)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.scaler = _load_scaler(checkpoint.get("scaler"))
        logger.info("Loaded PEXGNN surrogate checkpoint %s", resolved_checkpoint)

    @torch.inference_mode()
    def score(self, layouts: Sequence[Any]) -> torch.Tensor:
        """Return ``(batch, 3)`` predicted ``log(1 + PEX)`` of routed layouts."""
        graphs = []
        routed_layouts = [
            layout for layout in layouts if isinstance(layout, RoutedLayout)
        ]
        try:
            for layout in layouts:
                gds_path = (
                    layout.gds_path
                    if isinstance(layout, RoutedLayout)
                    else Path(layout)
                )
                circuit = build_circuit(self.spice_path, gds_path)
                graphs.append(self.converter.convert(circuit))
            batch = Batch.from_data_list(graphs).to(self.device)
            prediction = self.model(batch)
            if self.scaler is not None:
                prediction = self.scaler.unscale(prediction)
            return prediction
        finally:
            for layout in routed_layouts:
                layout.cleanup()


def _load_scaler(saved: Any) -> TargetScaler | None:
    """Return the target scaler saved in a checkpoint, or ``None`` if absent."""
    if saved is None or isinstance(saved, TargetScaler):
        return saved
    scaler = TargetScaler()
    scaler.load_state_dict(saved)
    return scaler
