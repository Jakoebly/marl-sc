"""
Transfer of the per-SKU shared policy to bigger catalogues (step 12 of the paper): the policies the
pilot trained at 20 SKUs, evaluated without retraining at 50 and 100 SKUs.

Sources are the seed runs (seeds 100-500) of the pilot cells ``P4_SkuShared_SKUHetero_20SKU`` and
``P4_SkuSharedCredit_SKUHetero_20SKU``. Each is evaluated with ``--mode transfer-eval`` (100
episodes, root seed 123, so the episodes are those of the seed evaluations' final evaluations at the
target size) on ``config_files/environments/sku_shared/env_sku_hetero_3WH<K>SKU_sku_shared.yaml``.
A transfer cell is ``P4_Transfer_<Variant>_SKUHetero_<source>to<target>SKU`` under
``experiment_outputs/Paper``, with one folder per source seed run, named like it
(``<config>_Seed<N>``), that holds ``eval_results_transfer.yaml`` and the env and algorithm configs
of the evaluation.

For each variant and target size, :func:`transfer_table` gives:

- the network return of every seed (the summed return divided by
  :func:`~src.analysis.utils.gap_decomposition.network_return_factor`) and their mean;
- the gap to BS-PerSKU at the target size (``P4_Baselines_SKUHetero_<K>SKU``) as in the pilot,
  ``(R_ref - R) / |R_ref|``, with a t-interval over the seeds, once that baseline is synced;
- the comparison with the policy trained at the target size (the pilot cell of the same variant):
  the paired difference of the per-seed gaps ``gap(trained) - gap(transferred)`` over the seeds both
  have, so a positive value means the transferred policy has the smaller gap, as in
  :func:`~src.analysis.utils.scaling_curves.pilot_effects`; Holm over all comparisons in the table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Union

import numpy as np
import yaml
from scipy import stats

from src.analysis.utils.gap_decomposition import load_locked_cell, network_return_factor
from src.analysis.utils.holm_bonferroni import holm_bonferroni
from src.analysis.utils.paired_difference import paired_difference
from src.analysis.utils.scaling_curves import PILOT_ENV, PILOT_PREFIXES, pilot_name, reference_returns
from src.experiments.utils.experiment_utils import SEED_EVAL_SUBDIR, SEED_EVAL_SUMMARY_FILENAME
from src.experiments.utils.seed_evaluation import match_per_seed_run_dirname

__all__ = [
    "TRANSFER_VARIANTS",
    "TRANSFER_PREFIXES",
    "TRANSFER_SOURCE_SIZE",
    "TRANSFER_TARGET_SIZES",
    "TRANSFER_RESULTS_FILENAME",
    "transfer_name",
    "transfer_returns",
    "transfer_table",
]

TRANSFER_VARIANTS = ("sku_shared", "sku_shared_credit")
TRANSFER_SOURCE_SIZE = 20
TRANSFER_TARGET_SIZES = (50, 100)
TRANSFER_RESULTS_FILENAME = "eval_results_transfer.yaml"

# Experiment name of a transfer cell: f"{prefix}_{env}_{source}to{target}SKU"
TRANSFER_PREFIXES = {
    "sku_shared": "P4_Transfer_SkuShared",
    "sku_shared_credit": "P4_Transfer_SkuSharedCredit",
}

PathLike = Union[str, Path]


def transfer_name(prefix: str, source_skus: int, target_skus: int, env: str = PILOT_ENV) -> str:
    """
    Returns the experiment name of a transfer cell, e.g.
    ``transfer_name("P4_Transfer_SkuShared", 20, 50) == "P4_Transfer_SkuShared_SKUHetero_20to50SKU"``.

    Args:
        prefix (str): Variant prefix (:data:`TRANSFER_PREFIXES`).
        source_skus (int): Number of SKUs the policy was trained on.
        target_skus (int): Number of SKUs it is evaluated on.
        env (str): Environment name.

    Returns:
        name (str): The experiment name.
    """

    return f"{prefix}_{env}_{source_skus}to{target_skus}SKU"

def transfer_returns(cell_dir: PathLike) -> Dict[int, float]:
    """
    Reads the network return of every transferred seed run of a cell.

    Args:
        cell_dir (PathLike): Experiment directory of the transfer cell, with one
            ``<config>_Seed<N>`` folder per source seed run.

    Returns:
        returns (Dict[int, float]): ``{seed: network return}`` of the folders that hold
            ``eval_results_transfer.yaml``.
    """

    returns: Dict[int, float] = {}
    for path in sorted(Path(cell_dir).glob(f"*/{TRANSFER_RESULTS_FILENAME}")):
        matched = match_per_seed_run_dirname(path.parent.name)
        if matched is None:
            continue
        seed = matched[1]
        if seed in returns:
            raise ValueError(f"Two transferred runs of seed {seed} in {cell_dir}")
        results = yaml.safe_load(path.read_text(encoding="utf-8"))
        factor = network_return_factor(path.parent / "env_config.yaml")
        returns[seed] = float(results["episode_return_mean"]) / factor

    return returns

def transfer_table(
    root: PathLike = "experiment_outputs/Paper",
    variants: Iterable[str] = TRANSFER_VARIANTS,
    source_skus: int = TRANSFER_SOURCE_SIZE,
    target_sizes: Iterable[int] = TRANSFER_TARGET_SIZES,
    env: str = PILOT_ENV,
    alpha: float = 0.05,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Summarizes the transfer cells under ``root``: per variant and target size the transferred
    policies' returns, their gap to BS-PerSKU of the target size, and the paired comparison with
    the policy trained at that size. Cells without results are skipped; the gap and the
    comparison are left out while the target size's baseline is missing, the comparison also
    while its pilot cell is.

    Args:
        root (PathLike): Directory that holds the experiments.
        variants (Iterable[str]): Variants (keys of :data:`TRANSFER_PREFIXES` and
            :data:`~src.analysis.utils.scaling_curves.PILOT_PREFIXES`).
        source_skus (int): Number of SKUs the policies were trained on.
        target_sizes (Iterable[int]): Numbers of SKUs they were evaluated on.
        env (str): Environment name used in the experiment names.
        alpha (float): Significance level of the intervals and the Holm correction.

    Returns:
        table (Dict[str, Dict[int, Dict[str, Any]]]): ``{variant: {target: row}}``. Every row has
            ``n``, ``mean_return`` and ``per_seed`` (``{seed: network return}``) and
            ``reference`` (BS-PerSKU's return, or None). With a reference also ``gap``,
            ``ci_low``, ``ci_high`` (fractions) and ``per_seed_gap``; with the trained cell
            also ``trained``: its ``locked_config``, ``mean_return`` and ``gap``, the paired
            ``delta`` = gap(trained) - gap(transferred) with ``ci_low``, ``ci_high``,
            ``p_value``, ``p_holm``, ``reject`` and ``n``, and ``delta_return`` = the same
            difference in network return (transferred minus trained) with its interval.
    """

    target_sizes = tuple(target_sizes)
    references = reference_returns(root, sizes=target_sizes, env=env)
    table: Dict[str, Dict[int, Dict[str, Any]]] = {}
    p_values: Dict[str, float] = {}
    for variant in variants:
        for target in target_sizes:
            cell_dir = Path(root) / transfer_name(TRANSFER_PREFIXES[variant], source_skus, target, env)
            returns = transfer_returns(cell_dir)
            if not returns:
                continue
            row: Dict[str, Any] = {
                "n": len(returns),
                "mean_return": float(np.mean(list(returns.values()))),
                "per_seed": returns,
                "reference": references.get(target),
            }
            table.setdefault(variant, {})[target] = row
            if row["reference"] is None:
                continue

            # Gap of every transferred seed to BS-PerSKU, with a t-interval over the seeds
            reference = row["reference"]
            gaps = {seed: (reference - value) / abs(reference) for seed, value in returns.items()}
            values = np.array(list(gaps.values()), dtype=float)
            if len(values) >= 2:
                interval = stats.ttest_1samp(values, 0.0).confidence_interval(1.0 - alpha)
                ci_low, ci_high = float(interval.low), float(interval.high)
            else:
                ci_low = ci_high = float("nan")
            row.update(gap=float(values.mean()), ci_low=ci_low, ci_high=ci_high, per_seed_gap=gaps)

            # Paired comparison with the policy trained at the target size
            trained_dir = Path(root) / pilot_name(PILOT_PREFIXES[variant], target, env)
            if not (trained_dir / SEED_EVAL_SUBDIR / SEED_EVAL_SUMMARY_FILENAME).exists():
                continue
            trained = load_locked_cell(trained_dir)
            trained_gaps = {seed: (reference - value) / abs(reference)
                            for seed, value in trained["per_seed"].items()}
            diff = paired_difference(trained_gaps, gaps, alpha=alpha, label=f"{variant}/{target}")
            row["trained"] = {
                "locked_config": trained["locked_config"],
                "mean_return": trained["mean"],
                "gap": diff.mean_a,
                "delta": diff.delta,
                "ci_low": diff.ci_low,
                "ci_high": diff.ci_high,
                "p_value": diff.p_value,
                "n": diff.n,
                "delta_return": diff.delta * abs(reference),
                "delta_return_ci": (diff.ci_low * abs(reference), diff.ci_high * abs(reference)),
            }
            p_values[f"{variant}/{target}"] = diff.p_value

    # Correct the p-values of all comparisons in the table together
    if p_values:
        for label, holm in holm_bonferroni(p_values, alpha=alpha).items():
            variant, target = label.split("/", 1)
            table[variant][int(target)]["trained"]["p_holm"] = holm.p_adjusted
            table[variant][int(target)]["trained"]["reject"] = holm.reject

    return table
