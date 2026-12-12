"""
Gap decomposition for phase 2 of the paper: where the gap to the central controller comes from.

Four variants run on every environment, each tuned and then seed-evaluated on the same seeds:

    shared_own     one policy shared by all warehouses, each warehouse rewarded on its own cost
    separate_own   one policy per warehouse, each warehouse rewarded on its own cost
    shared_team    one policy shared by all warehouses, every warehouse rewarded on the network cost
    central        one central controller (CPPO) for the whole network

Three effects are paired differences of network returns (higher return is better, so a positive
effect means the first variant beats the second):

    sharing    = R(separate_own) - R(shared_own)    cost of sharing one policy
    own_cost   = R(shared_team)  - R(shared_own)    cost of each warehouse caring only about its own bill
    local_view = R(central)      - R(shared_team)   cost of each warehouse seeing only its own stock

Each cell contributes its locked config: the config with the best mean in the cell's
``seed_evaluation_summary.yaml``. The summary stores summed episode returns, and a sum over the
warehouses counts the team part of the reward once per warehouse. Each value is therefore
divided by ``1 + team_weight * (W - 1)`` (W for the team reward, 1 for the agent reward), read from
the run's saved ``env_config.yaml``, before the cells are compared. The p-values of all effects
in the table are corrected together with Holm-Bonferroni.

The base configs of the variants differ in settings the tune does not touch (network sizes and
clipping), so the sharing control re-runs each environment's locked separate-policy config with
only parameter sharing switched on (``P2C_SharingControl_<Env>``, a single-mode seed evaluation
on the same seeds). Its two effects split the sharing effect into

    sharing_alone = R(separate_own)    - R(sharing_control)   cost of sharing at identical settings
    settings      = R(sharing_control) - R(shared_own)        effect of the separate-policy settings
                                                               on a shared policy

The check at 3x5 in phase 3 (step 9) compares the per-SKU shared network
(``P3_SkuSharedInit_<Env>``: the actor's last layer initialised 100x smaller, three tune trials
seed-evaluated on seeds 100-500) with the flat network of the phase 2 cell ``P2_MAPPO_PS_<Env>``,
paired on the seeds both have. The first attempt without the small last layer
(``P3_SkuShared_<Env>``) is not read:

    shared_network = R(sku_shared) - R(flat)   positive when the shared network is better
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

import yaml

from src.analysis.utils.holm_bonferroni import holm_bonferroni
from src.analysis.utils.paired_difference import paired_difference
from src.experiments.utils.experiment_utils import SEED_EVAL_SUBDIR, SEED_EVAL_SUMMARY_FILENAME

__all__ = [
    "VARIANTS",
    "EFFECTS",
    "PAPER_ENVS",
    "PAPER_EXPERIMENT_PREFIXES",
    "SHARING_CONTROL_EFFECTS",
    "SHARING_CONTROL_PREFIXES",
    "SKU_SHARED_ENVS",
    "SKU_SHARED_EFFECTS",
    "SKU_SHARED_PREFIXES",
    "network_return_factor",
    "load_locked_cell",
    "paper_cells",
    "gap_decomposition",
]

VARIANTS = ("shared_own", "separate_own", "shared_team", "central")

# Effect name -> (variant A, variant B); the effect is R(A) - R(B)
EFFECTS = {
    "sharing": ("separate_own", "shared_own"),
    "own_cost": ("shared_team", "shared_own"),
    "local_view": ("central", "shared_team"),
}

PAPER_ENVS = ("Symmetric", "DemandHetero", "CostHetero", "SKUHetero", "CombinedHetero")

# Experiment name of a cell: f"{prefix}_{env}"
PAPER_EXPERIMENT_PREFIXES = {
    "shared_own": "P2_MAPPO_PS",
    "separate_own": "P2_MAPPO_noPS",
    "shared_team": "P2_MAPPO_PS_Team",
    "central": "P2_CPPO",
}

# Sharing control: the locked separate-policy config with only parameter sharing switched on
# (configs in config_files/algorithms/paper/sharing_control/), compared with both phase 2 cells
SHARING_CONTROL_EFFECTS = {
    "sharing_alone": ("separate_own", "sharing_control"),
    "settings": ("sharing_control", "shared_own"),
}
SHARING_CONTROL_PREFIXES = {
    "separate_own": "P2_MAPPO_noPS",
    "sharing_control": "P2C_SharingControl",
    "shared_own": "P2_MAPPO_PS",
}

# Phase 3 check at 3x5 (step 9): the per-SKU shared network against the flat network of the
# phase 2 shared-policy cell, on the two environments it ran on
SKU_SHARED_ENVS = ("SKUHetero", "CombinedHetero")
SKU_SHARED_EFFECTS = {
    "shared_network": ("sku_shared", "flat"),
}
SKU_SHARED_PREFIXES = {
    "sku_shared": "P3_SkuSharedInit",
    "flat": "P2_MAPPO_PS",
}

PathLike = Union[str, Path]


def network_return_factor(env_config_path: PathLike) -> float:
    """
    Returns how many times a summed episode return counts the network return under the reward
    of a saved environment config: ``1 + team_weight * (W - 1)``, i.e. 1 for the agent reward,
    W for the team reward and in between for the mixed reward.

    Args:
        env_config_path (PathLike): Saved ``env_config.yaml`` of a run.

    Returns:
        factor (float): Summed return divided by this factor is the network return.
    """

    # Read the reward scope and the number of warehouses
    data = yaml.safe_load(Path(env_config_path).read_text(encoding="utf-8"))
    env = data.get("environment", data)
    params = env["components"]["reward_calculator"]["params"]
    team_weight = {"agent": 0.0, "team": 1.0}.get(params["scope"], params.get("team_weight"))

    return 1.0 + float(team_weight) * (int(env["n_warehouses"]) - 1)

def load_locked_cell(tune_dir: PathLike, config: Optional[str] = None) -> Dict[str, Any]:
    """
    Reads the locked config of one cell, i.e. the config with the best mean in the cell's
    ``seed_evaluation_summary.yaml``, and converts its per-seed returns to network returns.
    With ``config``, it reads that config instead, e.g. ``"BSPerSKU"`` of a baseline experiment
    (``Baselines_Fixed_<Env>``), whose seed runs use the same layout as a tune experiment.

    Args:
        tune_dir (PathLike): Experiment directory of the cell (contains ``seed_evaluation/``): a
            tune experiment, whose seed runs sit in one folder per config
            (``seed_evaluation/<config>/<config>_Seed<N>``), or a single-mode seed evaluation, whose
            seed runs sit directly in ``seed_evaluation/<name>_Seed<N>``.
        config (Optional[str]): Name of the config to read; None reads the best one.

    Returns:
        cell (Dict[str, Any]): ``locked_config`` (name), ``factor`` (see
            :func:`network_return_factor`), ``mean`` and ``per_seed`` (``{seed: network return}``).
    """

    # Select the config with the best mean across seeds, or the named one
    seed_dir = Path(tune_dir) / SEED_EVAL_SUBDIR
    summary = yaml.safe_load((seed_dir / SEED_EVAL_SUMMARY_FILENAME).read_text(encoding="utf-8"))
    if config is None:
        locked = max(summary["configs"], key=lambda entry: entry["mean"])
    else:
        named = [entry for entry in summary["configs"] if entry["name"] == config]
        if not named:
            raise KeyError(f"No config '{config}' in {seed_dir / SEED_EVAL_SUMMARY_FILENAME}")
        locked = named[0]

    # Read the reward of the locked config from one of its seed runs (tune or single-mode layout)
    env_configs = (sorted(seed_dir.glob(f"{locked['name']}/*/env_config.yaml"))
                   or sorted(seed_dir.glob(f"{locked['name']}_Seed*/env_config.yaml")))
    if not env_configs:
        raise FileNotFoundError(f"No env_config.yaml in the seed runs of {seed_dir / locked['name']}")
    factor = network_return_factor(env_configs[0])

    # Convert the summed returns to network returns
    per_seed = {int(entry["seed"]): float(entry["value"]) / factor for entry in locked["per_seed"]}
    cell = {
        "locked_config": locked["name"],
        "factor": factor,
        "mean": sum(per_seed.values()) / len(per_seed),
        "per_seed": per_seed,
    }

    return cell

def paper_cells(
    root: PathLike = "experiment_outputs/Paper",
    envs: Iterable[str] = PAPER_ENVS,
    prefixes: Mapping[str, str] = PAPER_EXPERIMENT_PREFIXES,
) -> Dict[str, Dict[str, Path]]:
    """
    Finds the cells under ``root`` that already have a seed evaluation summary, named
    ``<prefix>_<Env>``. With the default prefixes these are the phase 2 cells
    ``P2_MAPPO_PS_<Env>``, ``P2_MAPPO_noPS_<Env>``, ``P2_MAPPO_PS_Team_<Env>`` and ``P2_CPPO_<Env>``;
    :data:`SHARING_CONTROL_PREFIXES` finds the cells of the sharing control.

    Args:
        root (PathLike): Directory that holds the experiments.
        envs (Iterable[str]): Environment names used in the experiment names.
        prefixes (Mapping[str, str]): ``{variant: experiment name prefix}``.

    Returns:
        cells (Dict[str, Dict[str, Path]]): ``{env: {variant: experiment_dir}}`` for the finished
            cells.
    """

    # Keep the cells whose seed evaluation has been aggregated
    cells: Dict[str, Dict[str, Path]] = {}
    for env in envs:
        for variant, prefix in prefixes.items():
            tune_dir = Path(root) / f"{prefix}_{env}"
            if (tune_dir / SEED_EVAL_SUBDIR / SEED_EVAL_SUMMARY_FILENAME).exists():
                cells.setdefault(env, {})[variant] = tune_dir

    return cells

def gap_decomposition(
    cells: Mapping[str, Mapping[str, PathLike]],
    alpha: float = 0.05,
    effects: Mapping[str, Tuple[str, str]] = EFFECTS,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes the effects per environment (by default the three phase 2 effects) as paired
    differences of network returns over the shared seeds, with ``1 - alpha`` intervals and
    Holm-Bonferroni corrected p-values over all effects in the table. An effect is skipped while
    one of its two cells is missing.

    Args:
        cells (Mapping[str, Mapping[str, PathLike]]): ``{env: {variant: experiment_dir}}``, e.g.
            from :func:`paper_cells`.
        alpha (float): Significance level of the intervals and the Holm correction.
        effects (Mapping[str, Tuple[str, str]]): ``{effect: (variant A, variant B)}``, each effect
            being ``R(A) - R(B)``; :data:`SHARING_CONTROL_EFFECTS` gives the sharing control.

    Returns:
        results (Dict[str, Dict[str, Any]]): Per environment, ``returns`` (``{variant: mean
            network return}``), ``locked_configs`` (``{variant: name}``) and ``effects``
            (``{effect: {delta, relative, ci_low, ci_high, p_value, p_holm, reject, n, mean_a,
            mean_b}}``), where ``relative`` is ``delta / |mean_b|``.
    """

    # Load the locked config of every cell
    results: Dict[str, Dict[str, Any]] = {}
    p_values: Dict[str, float] = {}
    for env, variants in cells.items():
        loaded = {variant: load_locked_cell(tune_dir) for variant, tune_dir in variants.items()}
        env_result = {
            "returns": {variant: cell["mean"] for variant, cell in loaded.items()},
            "locked_configs": {variant: cell["locked_config"] for variant, cell in loaded.items()},
            "effects": {},
        }

        # Compute each effect whose two cells are available
        for effect, (variant_a, variant_b) in effects.items():
            if variant_a not in loaded or variant_b not in loaded:
                continue
            diff = paired_difference(
                loaded[variant_a]["per_seed"], loaded[variant_b]["per_seed"],
                alpha=alpha, label=f"{env}/{effect}",
            )
            env_result["effects"][effect] = {
                "delta": diff.delta,
                "relative": diff.delta / abs(diff.mean_b),
                "ci_low": diff.ci_low,
                "ci_high": diff.ci_high,
                "p_value": diff.p_value,
                "n": diff.n,
                "mean_a": diff.mean_a,
                "mean_b": diff.mean_b,
            }
            p_values[f"{env}/{effect}"] = diff.p_value
        results[env] = env_result

    # Correct the p-values of all effects in the table together
    if p_values:
        for label, holm in holm_bonferroni(p_values, alpha=alpha).items():
            env, effect = label.split("/", 1)
            results[env]["effects"][effect]["p_holm"] = holm.p_adjusted
            results[env]["effects"][effect]["reject"] = holm.reject

    return results
