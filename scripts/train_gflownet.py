"""Train a placement GFlowNet using OSIRIS routing and a PEXGNN surrogate."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import torch
from gflownet.gflownet import GFlowNetAgent
from gflownet.losses.trajectorybalance import TrajectoryBalance
from gflownet.utils.logger import Logger as GFlowNetLogger
from lightning.pytorch import seed_everything
from omegaconf import DictConfig, OmegaConf

from ams_gfn.data.builders.circuit import build_circuit
from ams_gfn.gflownet.env import PlacementEnv
from ams_gfn.gflownet.policy import PlacementPolicy
from ams_gfn.gflownet.proxy import OsirisSurrogateProxy
from ams_gfn.gflownet.routing import OsirisRouter
from ams_gfn.gflownet.surrogate import PEXGNNSurrogateScorer
from ams_gfn.utils import load_yaml
from ams_gfn.utils.logging import get_logger, rank_zero_log
from ams_gfn.utils.wandb import build_wandb_logger

logger = get_logger(__name__)


class _WandbRunBridge:
    """Expose the subset of the W&B module API used by GFlowNet's logger."""

    def __init__(self, run: Any) -> None:
        self.run = run
        self._pending_step: int | None = None
        self._pending_metrics: dict[str, Any] = {}

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self._pending_metrics and step != self._pending_step:
            self.flush()
        if not self._pending_metrics:
            self._pending_step = step
        self._pending_metrics.update(metrics)

    def flush(self) -> None:
        """Commit all metric groups collected for the current training step."""
        if not self._pending_metrics:
            return
        self.run.log(self._pending_metrics, step=self._pending_step)
        self._pending_metrics = {}
        self._pending_step = None

    @staticmethod
    def Image(value: Any) -> Any:
        import wandb

        return wandb.Image(value)


class _SharedRunGFlowNetLogger(GFlowNetLogger):
    """Use GFlowNet checkpointing while forwarding metrics to the project run."""

    def __init__(
        self,
        *,
        config: DictConfig,
        output_dir: Path,
        wandb_logger: Any,
    ) -> None:
        do = OmegaConf.create({"online": False, "times": False})
        logdir = OmegaConf.create(
            {"root": str(output_dir), "ckpts": "checkpoints", "overwrite": True}
        )
        super().__init__(
            config=config,
            do=do,
            project_name="ams_gfn",
            logdir=logdir,
            lightweight=True,
            debug=False,
            run_name="gflownet-placement",
            run_name_date=False,
            run_name_job=False,
            progressbar={"skip": False, "n_iters_mean": 100},
        )
        experiment = getattr(wandb_logger, "experiment", None)
        self._run_bridge: _WandbRunBridge | None = None
        if experiment is not None and hasattr(experiment, "log"):
            self.do.online = True
            self._run_bridge = _WandbRunBridge(experiment)
            self.wandb = self._run_bridge
            self.run = experiment

    def end(self) -> None:
        """Leave finalization to the owning Lightning W&B/CSV logger."""
        if self._run_bridge is not None:
            self._run_bridge.flush()


class _TrainingEvaluator:
    """Disable costly distribution plots while retaining train logging/checkpoints."""

    def __init__(self, checkpoint_period: int) -> None:
        self.checkpoint_period = checkpoint_period

    def set_agent(self, agent: GFlowNetAgent) -> None:
        self.agent = agent

    def should_eval(self, iteration: int) -> bool:
        return False

    def should_eval_top_k(self, iteration: int) -> bool:
        return False

    def should_log_train(self, iteration: int) -> bool:
        return True

    def should_checkpoint(self, iteration: int) -> bool:
        return self.checkpoint_period > 0 and iteration % self.checkpoint_period == 0


def _member_path(data_dir: Path, member: Any) -> Path:
    path = Path(str(member)).expanduser()
    return path if path.is_absolute() else data_dir / path


def _select_circuit(cfg: DictConfig) -> tuple[Path, Path, Path]:
    """Select a circuit from the configured OSIRIS summary and return its files."""
    root = Path(str(cfg.data.root)).expanduser()
    data_dir = Path(str(cfg.data.src).replace("$root", str(root))).expanduser()
    if not data_dir.is_absolute():
        data_dir = (root / data_dir).resolve()
    summary_path = data_dir / str(cfg.data.summary_filename)
    if not summary_path.is_file():
        raise FileNotFoundError(f"OSIRIS summary not found: {summary_path}")

    table = pd.read_parquet(summary_path)
    family = str(cfg.data.circuit_family)
    if "circuit_family" in table.columns:
        table = table[table["circuit_family"] == family]
    if table.empty:
        raise ValueError(f"No OSIRIS rows found for circuit family {family!r}")

    if cfg.circuit_id is not None:
        circuit_id = str(cfg.circuit_id)
        matches = table[
            table["netlist_member"].map(
                lambda value: Path(str(value)).stem == circuit_id
            )
        ]
        if matches.empty:
            raise ValueError(
                f"No {family} netlist row matches circuit_id={circuit_id!r}"
            )
        row = matches.sort_values("netlist_member").iloc[0]
    else:
        row = table.sort_values("netlist_member").iloc[0]

    spice_path = _member_path(data_dir, row["netlist_member"])
    gds_path = _member_path(data_dir, row["layout_member"])
    vocab_path = data_dir / str(cfg.data.components_model_vocab_filename)
    for path in (spice_path, gds_path, vocab_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required OSIRIS input not found: {path}")
    return spice_path, gds_path, vocab_path


def _grid_dimensions(circuit, cell_um: float, margin_cells: int) -> tuple[int, int]:
    """Fit a grid around the circuit's baseline component extents plus margin."""
    if cell_um <= 0 or margin_cells < 0:
        raise ValueError("cell_um must be positive and grid_margin_cells non-negative")
    components = circuit.components
    min_x = min(float(comp.x) - float(comp.bw) / 2 for comp in components)
    max_x = max(float(comp.x) + float(comp.bw) / 2 for comp in components)
    min_y = min(float(comp.y) - float(comp.bh) / 2 for comp in components)
    max_y = max(float(comp.y) + float(comp.bh) / 2 for comp in components)
    width = int(torch.ceil(torch.tensor((max_x - min_x) / cell_um)).item())
    height = int(torch.ceil(torch.tensor((max_y - min_y) / cell_um)).item())
    return height + 2 * margin_cells, width + 2 * margin_cells


def _make_environment(cfg: DictConfig, circuit, vocab: dict[str, int]):
    env_config = OmegaConf.to_container(cfg.env, resolve=True)
    env_config.pop("_target_", None)
    cell_um = float(env_config.pop("cell_um"))
    margin_cells = int(env_config.pop("grid_margin_cells", 10))
    height = env_config.pop("height", None)
    width = env_config.pop("width", None)
    env_config["device"] = str(cfg.gflownet.device)
    env_config["float_precision"] = int(cfg.gflownet.float_precision)
    if height is None or width is None:
        height, width = _grid_dimensions(circuit, cell_um, margin_cells)
    env_config.pop("id", None)
    env_maker = partial(
        PlacementEnv.from_circuit,
        circuit=circuit,
        cell_um=cell_um,
        components_model_vocab=vocab,
        height=int(height),
        width=int(width),
        **env_config,
    )
    return env_maker, env_maker()


def _stage_osiris_template(cfg: DictConfig, spice_path: Path) -> tuple[Path, str]:
    """Generate an OSIRIS baseline workspace from this row's SPICE and constants."""
    family = str(cfg.data.circuit_family)
    const_path = spice_path.parent / f"{family}.const.json"
    if not const_path.is_file():
        raise FileNotFoundError(
            f"OSIRIS constants file not found beside the dataset netlist: {const_path}"
        )

    template_dir = (
        Path(str(cfg.gflownet.output_dir)) / "osiris_template" / spice_path.stem
    )
    template_dir.mkdir(parents=True, exist_ok=True)
    baseline_gds = f"{spice_path.stem.upper()}_0.gds"
    for source, target in (
        (spice_path, template_dir / spice_path.name),
        (const_path, template_dir / f"{spice_path.stem}.const.json"),
    ):
        shutil.copy2(source, target)

    router_config = cfg.proxy.router
    osiris_root = Path(str(router_config.osiris_root)).expanduser()
    pdk_dir = Path(str(router_config.pdk_dir)).expanduser()
    tools_bin_dir = Path(str(router_config.tools_bin_dir)).expanduser()
    executable = Path(str(router_config.schematic2layout)).expanduser()
    for path in (osiris_root, pdk_dir, tools_bin_dir, executable):
        if not path.exists():
            raise FileNotFoundError(f"Required OSIRIS path not found: {path}")
    command_env = os.environ.copy()
    command_env["PATH"] = os.pathsep.join(
        [str(tools_bin_dir), command_env.get("PATH", "")]
    )
    result = subprocess.run(
        [
            str(executable),
            str(template_dir),
            "-p",
            str(pdk_dir),
            "-w",
            str(template_dir),
        ],
        cwd=osiris_root,
        capture_output=True,
        text=True,
        timeout=int(router_config.timeout_seconds),
        check=False,
        env=command_env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "OSIRIS baseline generation failed: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    if not (template_dir / baseline_gds).is_file():
        raise FileNotFoundError(
            f"OSIRIS baseline generation did not produce {template_dir / baseline_gds}"
        )
    rank_zero_log(
        logger, logging.INFO, "Generated OSIRIS baseline workspace in %s", template_dir
    )
    return template_dir, baseline_gds


def _build_proxy(cfg: DictConfig, circuit, spice_path: Path, gds_path: Path, vocab):
    router_config = cfg.proxy.router
    osiris_root = router_config.osiris_root
    template_dir = router_config.template_dir
    pdk_dir = router_config.pdk_dir
    tools_bin_dir = router_config.tools_bin_dir
    if not osiris_root or not pdk_dir:
        raise ValueError(
            "Set proxy.router.osiris_root and proxy.router.pdk_dir in "
            "configs/gflownet/proxy/ams_pex_surrogate.yaml."
        )
    if not cfg.surrogate.checkpoint:
        raise ValueError(
            "Set surrogate.checkpoint in configs/gflownet_train.yaml to the trained "
            "PEXGNN checkpoint or its output directory."
        )

    if template_dir:
        template_dir = Path(str(template_dir)).expanduser()
        baseline_gds = router_config.baseline_gds or gds_path.name
    else:
        template_dir, baseline_gds = _stage_osiris_template(cfg, spice_path)
    router = OsirisRouter(
        circuit,
        template_dir=template_dir,
        baseline_gds=baseline_gds,
        osiris_root=osiris_root,
        pdk_dir=pdk_dir,
        tools_bin_dir=tools_bin_dir,
        schematic2layout=str(router_config.schematic2layout),
        timeout_seconds=int(router_config.timeout_seconds),
        require_lvs=bool(router_config.require_lvs),
    )
    model = hydra.utils.instantiate(
        cfg.model,
        num_component_models=len(vocab),
    )
    scorer = PEXGNNSurrogateScorer(
        model,
        checkpoint_path=str(cfg.surrogate.checkpoint),
        spice_path=spice_path,
        components_model_vocab=vocab,
        device=str(cfg.gflownet.device),
    )
    proxy_options = OmegaConf.to_container(cfg.proxy, resolve=True)
    for key in ("_target_", "router"):
        proxy_options.pop(key, None)
    proxy_options["device"] = str(cfg.gflownet.device)
    proxy_options["float_precision"] = int(cfg.gflownet.float_precision)
    return OsirisSurrogateProxy(router=router, scorer=scorer, **proxy_options)


def run_pipeline(cfg: DictConfig) -> None:
    """Build and train the GFlowNet for one OSIRIS circuit."""
    seed_everything(int(cfg.seed), workers=True)
    experiment_logger = None
    status = "failed"
    try:
        experiment_logger = build_wandb_logger(cfg.logger)
        if hasattr(experiment_logger, "log_hyperparams"):
            experiment_logger.log_hyperparams(
                OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
            )

        spice_path, gds_path, vocab_path = _select_circuit(cfg)
        circuit = build_circuit(spice_path, gds_path)
        vocab = load_yaml(vocab_path)
        env_maker, env = _make_environment(cfg, circuit, vocab)
        proxy = _build_proxy(cfg, circuit, spice_path, gds_path, vocab)

        device = str(cfg.gflownet.device)
        precision = int(cfg.gflownet.float_precision)
        forward_policy = PlacementPolicy(cfg.policy.forward, env, device, precision)
        backward_policy = PlacementPolicy(cfg.policy.backward, env, device, precision)
        loss = TrajectoryBalance(
            forward_policy=forward_policy,
            backward_policy=backward_policy,
            device=device,
            float_precision=precision,
        )
        gflownet_logger = _SharedRunGFlowNetLogger(
            config=cfg,
            output_dir=Path(str(cfg.gflownet.output_dir)),
            wandb_logger=experiment_logger,
        )
        evaluator = _TrainingEvaluator(int(cfg.gflownet.checkpoint_period))
        agent = GFlowNetAgent(
            env_maker=env_maker,
            proxy=proxy,
            seed=int(cfg.seed),
            device=device,
            float_precision=precision,
            loss=loss,
            optimizer=cfg.gflownet.optimizer,
            buffers={},
            forward_policy=forward_policy,
            backward_policy=backward_policy,
            mask_invalid_actions=bool(cfg.gflownet.mask_invalid_actions),
            temperature_logits=float(cfg.gflownet.temperature_logits),
            random_action_prob=float(cfg.gflownet.random_action_prob),
            logger=gflownet_logger,
            evaluator=evaluator,
        )
        rank_zero_log(
            logger,
            logging.INFO,
            "Starting GFlowNet training circuit=%s components=%d grid=%dx%d",
            circuit.name,
            env.n_components,
            env.height,
            env.width,
        )
        agent.train()

        output_dir = Path(str(cfg.gflownet.output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "forward_policy": agent.forward_policy.model.state_dict(),
                "step": agent.it,
                "circuit_name": circuit.name,
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            output_dir / "placement_policy.pt",
        )
        status = "success"
        rank_zero_log(
            logger, logging.INFO, "GFlowNet training completed: %s", output_dir
        )
    except Exception:
        logger.exception("GFlowNet training failed")
        raise
    finally:
        if experiment_logger is not None:
            experiment_logger.finalize(status)


@hydra.main(version_base=None, config_path="../configs", config_name="gflownet_train")
def main(cfg: DictConfig) -> None:
    """Run the configured OSIRIS-backed GFlowNet training pipeline."""
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
