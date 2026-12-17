"""
Scaling curves for the pilot of the paper (step 11): how far each variant is from the reference
baseline as the number of SKUs grows, how many of its seed runs collapsed, and paired comparisons
of the variants at each size.

The pilot runs four variants on SKUHetero with 3 warehouses at 5, 20 and 50 SKUs, each cell named
``<prefix>_SKUHetero_<K>SKU`` under ``experiment_outputs/Paper``:

    flat               P4_Flat              config_files/algorithms/paper/flat/mappo_sku_hetero.yaml
    flat_credit        P4_FlatCredit        config_files/algorithms/paper/flat/mappo_sku_hetero_credit.yaml
    sku_shared         P4_SkuShared         config_files/algorithms/paper/sku_shared/mappo_sku_hetero.yaml
    sku_shared_credit  P4_SkuSharedCredit   config_files/algorithms/paper/sku_shared/mappo_sku_hetero_credit.yaml

Each cell is a 10-sample learning-rate tune whose best trial is seed-evaluated on seeds 100-500.
The reference at each size is BS-PerSKU in ``P4_Baselines_SKUHetero_<K>SKU``.

Gap of one seed run: ``(R_ref - R) / |R_ref|``, where ``R`` is the run's network return in its
100-episode final evaluation and ``R_ref`` the reference's mean network return over its seeds;
0 matches the reference, 0.05 is 5% more cost (multiply by 100 for percent). The curve point of a
cell is the mean gap over its seeds with a t-interval over those seeds. The reference's own seed
noise is left out of the interval; BS-PerSKU varies far less across seeds than the RL runs.

Collapse (the definition of step 9, scaled to each reference): a seed run collapsed if its
per-iteration ``eval_return`` first came within 20% of the reference (``R >= 1.2 R_ref``) and
later fell below three times the reference (``R < 3 R_ref``). At 3x5 on SKUHetero (BS-PerSKU
-495.5) that is about -595 and -1,487. All seed runs of a cell are counted, whatever their config.

Paired comparisons (``pilot_effects``): per size, the difference of two variants' gaps over the
seeds both have, ``gap(B) - gap(A)``, so a positive value means A has the smaller gap; Holm over
all comparisons in the table.

Value-cap control (after the pilot): at 50 SKUs the variants without CREDIT failed because RLlib
caps each sample's squared value error at ``vf_clip_param`` (106), which left their critic without
a gradient, while the CREDIT learner has no cap. The two cells without CREDIT are re-run at 50 SKUs
with the cap off (``config_files/algorithms/paper/value_cap_control/``; single-mode seed
evaluations ``P4C_NoValueCap_<Variant>_SKUHetero_50SKU`` on the same seeds).
:data:`VALUE_CAP_EFFECTS` separates what the cap costs (``cap_*``: uncapped minus capped) from what
the per-SKU credit adds once neither has a cap (``credit_*_no_cap``: CREDIT minus uncapped); pass
``{**PILOT_PREFIXES, **VALUE_CAP_CONTROL_PREFIXES}`` to :func:`pilot_cells`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml
from scipy import stats

from src.analysis.utils.gap_decomposition import load_locked_cell
from src.analysis.utils.holm_bonferroni import holm_bonferroni
from src.analysis.utils.paired_difference import paired_difference
from src.experiments.utils.experiment_utils import SEED_EVAL_SUBDIR, SEED_EVAL_SUMMARY_FILENAME
from src.experiments.utils.seed_evaluation import match_per_seed_run_dirname

__all__ = [
    "PILOT_ENV",
    "PILOT_SIZES",
    "PILOT_VARIANTS",
    "PILOT_PREFIXES",
    "PILOT_BASELINE_PREFIX",
    "PILOT_EFFECTS",
    "VALUE_CAP_CONTROL_PREFIXES",
    "VALUE_CAP_EFFECTS",
    "REFERENCE_CONFIG",
    "COLLAPSE_REACH",
    "COLLAPSE_FALL",
    "pilot_name",
    "pilot_cells",
    "reference_returns",
    "gap_point",
    "find_collapse",
    "collapse_count",
    "scaling_curves",
    "pilot_effects",
]

PILOT_ENV = "SKUHetero"
PILOT_SIZES = (5, 20, 50)
PILOT_VARIANTS = ("flat", "flat_credit", "sku_shared", "sku_shared_credit")

# Experiment name of a cell: f"{prefix}_{env}_{K}SKU"
PILOT_PREFIXES = {
    "flat": "P4_Flat",
    "flat_credit": "P4_FlatCredit",
    "sku_shared": "P4_SkuShared",
    "sku_shared_credit": "P4_SkuSharedCredit",
}

# Baseline experiment of each size, f"{PILOT_BASELINE_PREFIX}_{env}_{K}SKU", and its reference
PILOT_BASELINE_PREFIX = "P4_Baselines"
REFERENCE_CONFIG = "BSPerSKU"

# Comparison name -> (variant A, variant B); positive when A has the smaller gap
PILOT_EFFECTS = {
    "shared_network": ("sku_shared", "flat"),
    "shared_network_credit": ("sku_shared_credit", "flat_credit"),
    "credit_flat": ("flat_credit", "flat"),
    "credit_shared": ("sku_shared_credit", "sku_shared"),
}

# Value-cap control at 50 SKUs: the cells without CREDIT with the value loss uncapped
VALUE_CAP_CONTROL_PREFIXES = {
    "flat_no_cap": "P4C_NoValueCap_Flat",
    "sku_shared_no_cap": "P4C_NoValueCap_SkuShared",
}
VALUE_CAP_EFFECTS = {
    "cap_flat": ("flat_no_cap", "flat"),
    "cap_shared": ("sku_shared_no_cap", "sku_shared"),
    "credit_flat_no_cap": ("flat_credit", "flat_no_cap"),
    "credit_shared_no_cap": ("sku_shared_credit", "sku_shared_no_cap"),
}

# Collapse: first within 20% of the reference, later below three times the reference
COLLAPSE_REACH = 1.2
COLLAPSE_FALL = 3.0

PathLike = Union[str, Path]


def pilot_name(prefix: str, n_skus: int, env: str = PILOT_ENV) -> str:
    """
    Returns the experiment name of a pilot cell or baseline run, e.g.
    ``pilot_name("P4_Flat", 20) == "P4_Flat_SKUHetero_20SKU"``.

    Args:
        prefix (str): Variant prefix (:data:`PILOT_PREFIXES`) or :data:`PILOT_BASELINE_PREFIX`.
        n_skus (int): Number of SKUs.
        env (str): Environment name.

    Returns:
        name (str): The experiment name.
    """

    return f"{prefix}_{env}_{n_skus}SKU"

def pilot_cells(
    root: PathLike = "experiment_outputs/Paper",
    sizes: Iterable[int] = PILOT_SIZES,
    prefixes: Mapping[str, str] = PILOT_PREFIXES,
    env: str = PILOT_ENV,
) -> Dict[int, Dict[str, Path]]:
    """
    Finds the pilot cells under ``root`` that already have a seed evaluation summary.

    Args:
        root (PathLike): Directory that holds the experiments.
        sizes (Iterable[int]): Numbers of SKUs.
        prefixes (Mapping[str, str]): ``{variant: experiment name prefix}``.
        env (str): Environment name used in the experiment names.

    Returns:
        cells (Dict[int, Dict[str, Path]]): ``{n_skus: {variant: experiment_dir}}`` for the
            finished cells.
    """

    # Keep the cells whose seed evaluation has been aggregated
    cells: Dict[int, Dict[str, Path]] = {}
    for n_skus in sizes:
        for variant, prefix in prefixes.items():
            cell_dir = Path(root) / pilot_name(prefix, n_skus, env)
            if (cell_dir / SEED_EVAL_SUBDIR / SEED_EVAL_SUMMARY_FILENAME).exists():
                cells.setdefault(n_skus, {})[variant] = cell_dir

    return cells

def reference_returns(
    root: PathLike = "experiment_outputs/Paper",
    sizes: Iterable[int] = PILOT_SIZES,
    env: str = PILOT_ENV,
    baseline_prefix: str = PILOT_BASELINE_PREFIX,
    config: str = REFERENCE_CONFIG,
) -> Dict[int, float]:
    """
    Reads the reference return of each size whose baseline run has been aggregated: the mean
    network return of ``config`` (BS-PerSKU) over its seeds.

    Args:
        root (PathLike): Directory that holds the experiments.
        sizes (Iterable[int]): Numbers of SKUs.
        env (str): Environment name used in the experiment names.
        baseline_prefix (str): Prefix of the baseline experiments.
        config (str): Baseline whose mean is the reference.

    Returns:
        references (Dict[int, float]): ``{n_skus: reference return}``.
    """

    references: Dict[int, float] = {}
    for n_skus in sizes:
        baseline_dir = Path(root) / pilot_name(baseline_prefix, n_skus, env)
        if (baseline_dir / SEED_EVAL_SUBDIR / SEED_EVAL_SUMMARY_FILENAME).exists():
            references[n_skus] = load_locked_cell(baseline_dir, config=config)["mean"]

    return references

def _per_seed_gaps(cell_dir: PathLike, reference: float) -> Tuple[str, Dict[int, float], float]:
    """Locked config, ``{seed: gap}`` and mean network return of one cell."""

    cell = load_locked_cell(cell_dir)
    gaps = {seed: (reference - value) / abs(reference) for seed, value in cell["per_seed"].items()}
    return cell["locked_config"], gaps, cell["mean"]

def gap_point(cell_dir: PathLike, reference: float, alpha: float = 0.05) -> Dict[str, Any]:
    """
    Computes one point of a scaling curve: the mean gap of a cell's locked config over its seeds,
    with a ``1 - alpha`` t-interval over the seeds.

    Args:
        cell_dir (PathLike): Experiment directory of the cell (contains ``seed_evaluation/``).
        reference (float): Reference network return (negative, from :func:`reference_returns`).
        alpha (float): Significance level of the interval.

    Returns:
        point (Dict[str, Any]): ``locked_config``, ``n`` (seeds), ``mean_return``, ``gap``,
            ``ci_low``, ``ci_high`` and ``per_seed`` (``{seed: gap}``).
    """

    # Gap of every seed run of the locked config
    locked_config, gaps, mean_return = _per_seed_gaps(cell_dir, reference)
    values = np.array(list(gaps.values()), dtype=float)
    n = len(values)

    # t-interval over the seeds (undefined for a single seed)
    mean = float(values.mean())
    if n >= 2:
        half = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1) * values.std(ddof=1) / math.sqrt(n))
    else:
        half = float("nan")

    return {
        "locked_config": locked_config,
        "n": n,
        "mean_return": mean_return,
        "gap": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "per_seed": gaps,
    }

def find_collapse(
    eval_returns: Sequence[Tuple[int, Optional[float]]],
    reference: float,
    reach: float = COLLAPSE_REACH,
    fall: float = COLLAPSE_FALL,
) -> Optional[Tuple[int, int]]:
    """
    Finds a collapse in one run's evaluation returns: the first iteration at which the return came
    within ``reach`` times the (negative) reference, and the first later iteration at which it fell
    below ``fall`` times the reference.

    Args:
        eval_returns (Sequence[Tuple[int, Optional[float]]]): ``(iteration, eval_return)`` in
            training order; ``None`` (no evaluation yet) is skipped.
        reference (float): Reference network return (negative).
        reach (float): The run has learned once ``eval_return >= reach * reference``.
        fall (float): The run has collapsed once, after that, ``eval_return < fall * reference``.

    Returns:
        collapse (Optional[Tuple[int, int]]): ``(reached_iteration, collapsed_iteration)``, or
            ``None`` if the run did not collapse.
    """

    reached: Optional[int] = None
    for iteration, value in eval_returns:
        if value is None:
            continue
        if reached is None:
            if value >= reach * reference:
                reached = iteration
        elif value < fall * reference:
            return reached, iteration

    return None

def _seed_runs(cell_dir: PathLike) -> List[Path]:
    """Every seed run of a cell's seed evaluation (tune or single-mode layout)."""

    seed_dir = Path(cell_dir) / SEED_EVAL_SUBDIR
    return sorted(
        path.parent for path in seed_dir.rglob("training_metrics.yaml")
        if match_per_seed_run_dirname(path.parent.name) is not None
    )

def collapse_count(
    cell_dir: PathLike,
    reference: float,
    reach: float = COLLAPSE_REACH,
    fall: float = COLLAPSE_FALL,
) -> Dict[str, Any]:
    """
    Counts the seed runs of a cell that collapsed (see :func:`find_collapse`), from the
    ``eval_return`` of every iteration in their ``training_metrics.yaml``.

    Args:
        cell_dir (PathLike): Experiment directory of the cell (contains ``seed_evaluation/``).
        reference (float): Reference network return (negative).
        reach (float): See :func:`find_collapse`.
        fall (float): See :func:`find_collapse`.

    Returns:
        count (Dict[str, Any]): ``n_runs``, ``n_collapsed`` and ``collapsed``: per collapsed run
            its ``run`` (folder name), ``reached`` and ``collapsed`` iterations and
            ``last_eval_return`` (the last per-iteration evaluation, not the 100-episode final
            evaluation).
    """

    collapsed: List[Dict[str, Any]] = []
    runs = _seed_runs(cell_dir)
    for run in runs:
        entries = yaml.safe_load((run / "training_metrics.yaml").read_text(encoding="utf-8")) or []
        series = [(entry["iteration"], entry.get("eval_return")) for entry in entries]
        found = find_collapse(series, reference, reach=reach, fall=fall)
        if found is not None:
            logged = [value for _, value in series if value is not None]
            collapsed.append({
                "run": run.name,
                "reached": found[0],
                "collapsed": found[1],
                "last_eval_return": logged[-1],
            })

    return {"n_runs": len(runs), "n_collapsed": len(collapsed), "collapsed": collapsed}

def scaling_curves(
    cells: Mapping[int, Mapping[str, PathLike]],
    references: Mapping[int, float],
    alpha: float = 0.05,
    reach: float = COLLAPSE_REACH,
    fall: float = COLLAPSE_FALL,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Builds the scaling curve of every variant: per size with a reference, the gap point
    (:func:`gap_point`) and the collapse count (:func:`collapse_count`).

    Args:
        cells (Mapping[int, Mapping[str, PathLike]]): ``{n_skus: {variant: experiment_dir}}``, e.g.
            from :func:`pilot_cells`.
        references (Mapping[int, float]): ``{n_skus: reference return}``, e.g. from
            :func:`reference_returns`. Sizes without a reference are skipped.
        alpha (float): Significance level of the intervals.
        reach (float): See :func:`find_collapse`.
        fall (float): See :func:`find_collapse`.

    Returns:
        curves (Dict[str, Dict[int, Dict[str, Any]]]): ``{variant: {n_skus: point}}``, each point
            the fields of :func:`gap_point` plus ``reference`` and the fields of
            :func:`collapse_count`.
    """

    curves: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for n_skus in sorted(cells):
        if n_skus not in references:
            continue
        reference = references[n_skus]
        for variant, cell_dir in cells[n_skus].items():
            point = gap_point(cell_dir, reference, alpha=alpha)
            point["reference"] = reference
            point.update(collapse_count(cell_dir, reference, reach=reach, fall=fall))
            curves.setdefault(variant, {})[n_skus] = point

    return curves

def pilot_effects(
    cells: Mapping[int, Mapping[str, PathLike]],
    references: Mapping[int, float],
    effects: Mapping[str, Tuple[str, str]] = PILOT_EFFECTS,
    alpha: float = 0.05,
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """
    Compares variants at each size as paired differences of their per-seed gaps,
    ``gap(B) - gap(A)`` over the seeds both cells have (positive: A has the smaller gap), with
    ``1 - alpha`` intervals and Holm-Bonferroni corrected p-values over all comparisons in the
    table. A comparison is skipped while one of its cells or the size's reference is missing.

    Args:
        cells (Mapping[int, Mapping[str, PathLike]]): ``{n_skus: {variant: experiment_dir}}``.
        references (Mapping[int, float]): ``{n_skus: reference return}``.
        effects (Mapping[str, Tuple[str, str]]): ``{comparison: (variant A, variant B)}``.
        alpha (float): Significance level of the intervals and the Holm correction.

    Returns:
        results (Dict[int, Dict[str, Dict[str, Any]]]): ``{n_skus: {comparison: {delta, ci_low,
            ci_high, p_value, p_holm, reject, n, gap_a, gap_b}}}``, all gaps as fractions.
    """

    # Paired difference of the per-seed gaps of every available comparison
    results: Dict[int, Dict[str, Dict[str, Any]]] = {}
    p_values: Dict[str, float] = {}
    for n_skus in sorted(cells):
        if n_skus not in references:
            continue
        gaps = {variant: _per_seed_gaps(cell_dir, references[n_skus])[1]
                for variant, cell_dir in cells[n_skus].items()}
        for effect, (variant_a, variant_b) in effects.items():
            if variant_a not in gaps or variant_b not in gaps:
                continue
            diff = paired_difference(gaps[variant_b], gaps[variant_a], alpha=alpha,
                                     label=f"{n_skus}/{effect}")
            results.setdefault(n_skus, {})[effect] = {
                "delta": diff.delta,
                "ci_low": diff.ci_low,
                "ci_high": diff.ci_high,
                "p_value": diff.p_value,
                "n": diff.n,
                "gap_a": diff.mean_b,
                "gap_b": diff.mean_a,
            }
            p_values[f"{n_skus}/{effect}"] = diff.p_value

    # Correct the p-values of all comparisons in the table together
    if p_values:
        for label, holm in holm_bonferroni(p_values, alpha=alpha).items():
            n_skus, effect = label.split("/", 1)
            results[int(n_skus)][effect]["p_holm"] = holm.p_adjusted
            results[int(n_skus)][effect]["reject"] = holm.reject

    return results
