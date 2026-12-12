"""
Tests for the pilot analysis (``src/analysis/utils/scaling_curves.py``, step 11): the gap of each
cell to the reference with its interval, finding a collapse in a run's evaluation returns, counting
collapses over a cell's seed runs, and paired comparisons of two variants at one size.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats

from src.analysis.utils.scaling_curves import (
    collapse_count,
    find_collapse,
    gap_point,
    pilot_cells,
    pilot_effects,
    pilot_name,
    reference_returns,
    scaling_curves,
)
from src.experiments.utils.experiment_utils import SEED_EVAL_SUBDIR, SEED_EVAL_SUMMARY_FILENAME

SEEDS = (100, 200, 300, 400, 500)
REFERENCE = -500.0


def make_cell(root: Path, name: str, config: str, returns, curves=None) -> Path:
    """
    Seed evaluation of one tune cell with one config: its final returns per seed and, per seed,
    the per-iteration ``eval_return`` of ``training_metrics.yaml`` (a flat curve by default).
    """

    seed_dir = root / name / SEED_EVAL_SUBDIR
    for i, seed in enumerate(SEEDS):
        run_dir = seed_dir / config / f"{config}_Seed{seed}"
        run_dir.mkdir(parents=True)
        reward = {"scope": "agent", "team_weight": None}
        env = {"environment": {"n_warehouses": 3, "components": {"reward_calculator": {"params": reward}}}}
        (run_dir / "env_config.yaml").write_text(yaml.safe_dump(env))
        curve = curves[i] if curves is not None else [returns[i]] * 3
        entries = [{"iteration": it + 1, "train_return": value, "eval_return": value}
                   for it, value in enumerate(curve)]
        (run_dir / "training_metrics.yaml").write_text(yaml.safe_dump(entries))
    summary = {"configs": [{
        "name": config,
        "mean": sum(returns) / len(returns),
        "per_seed": [{"seed": seed, "value": value} for seed, value in zip(SEEDS, returns)],
    }]}
    (seed_dir / SEED_EVAL_SUMMARY_FILENAME).write_text(yaml.safe_dump(summary))
    return root / name

def make_baseline(root: Path, name: str, returns) -> Path:
    """Baseline seed evaluation with BS-PerSKU and a worse baseline."""

    seed_dir = root / name / SEED_EVAL_SUBDIR
    summary = {"configs": []}
    for config, values in (("BSPerSKU", returns), ("Random", [3 * value for value in returns])):
        run_dir = seed_dir / config / f"{config}_Seed{SEEDS[0]}"
        run_dir.mkdir(parents=True)
        reward = {"scope": "agent", "team_weight": None}
        env = {"environment": {"n_warehouses": 3, "components": {"reward_calculator": {"params": reward}}}}
        (run_dir / "env_config.yaml").write_text(yaml.safe_dump(env))
        summary["configs"].append({
            "name": config,
            "mean": sum(values) / len(values),
            "per_seed": [{"seed": seed, "value": value} for seed, value in zip(SEEDS, values)],
        })
    (seed_dir / SEED_EVAL_SUMMARY_FILENAME).write_text(yaml.safe_dump(summary))
    return root / name


def test_gap_point_is_the_mean_gap_with_a_t_interval(tmp_path):
    returns = (-520.0, -530.0, -525.0, -540.0, -535.0)
    cell = make_cell(tmp_path, "P4_Flat_SKUHetero_5SKU", "01_trainable_a", returns)

    point = gap_point(cell, REFERENCE)

    gaps = np.array([(REFERENCE - value) / abs(REFERENCE) for value in returns])
    half = stats.t.ppf(0.975, 4) * gaps.std(ddof=1) / np.sqrt(5)
    assert point["locked_config"] == "01_trainable_a"
    assert point["n"] == 5
    assert point["gap"] == pytest.approx(0.06)
    assert (point["ci_low"], point["ci_high"]) == pytest.approx((0.06 - half, 0.06 + half))
    assert point["per_seed"][400] == pytest.approx(0.08)

def test_a_collapse_needs_a_learned_run_that_falls_far():
    # Reaches -590 (within 20% of -500) at iteration 3, falls below -1,500 at iteration 5
    series = [(1, None), (2, -2000.0), (3, -590.0), (4, -700.0), (5, -1600.0), (6, -550.0)]
    assert find_collapse(series, REFERENCE) == (3, 5)

    # A bad start is not a collapse, nor a dip that stays above three times the reference
    assert find_collapse([(1, -9000.0), (2, -580.0), (3, -560.0)], REFERENCE) is None
    assert find_collapse([(1, -580.0), (2, -1400.0), (3, -560.0)], REFERENCE) is None

def test_collapses_are_counted_over_the_seed_runs(tmp_path):
    curves = [
        [-900.0, -560.0, -550.0],
        [-900.0, -560.0, -5000.0],   # collapses at iteration 3 and stays down
        [-560.0, -1800.0, -540.0],   # collapses at iteration 2 and recovers
        [-9000.0, -9000.0, -560.0],  # starts badly, never collapses
        [-560.0, -555.0, -550.0],
    ]
    returns = [curve[-1] for curve in curves]
    cell = make_cell(tmp_path, "P4_SkuShared_SKUHetero_5SKU", "01_trainable_b", returns, curves)

    count = collapse_count(cell, REFERENCE)

    assert (count["n_runs"], count["n_collapsed"]) == (5, 2)
    assert [(c["run"], c["reached"], c["collapsed"], c["last_eval_return"]) for c in count["collapsed"]] == [
        ("01_trainable_b_Seed200", 2, 3, -5000.0),
        ("01_trainable_b_Seed300", 1, 2, -540.0),
    ]

def test_cells_and_references_are_found_by_size(tmp_path):
    make_cell(tmp_path, pilot_name("P4_Flat", 5), "01_trainable_a", [-520.0] * 5)
    make_cell(tmp_path, pilot_name("P4_SkuShared", 20), "01_trainable_b", [-1100.0] * 5)
    make_baseline(tmp_path, pilot_name("P4_Baselines", 5), [-500.0, -501.0, -499.0, -500.0, -500.0])
    (tmp_path / pilot_name("P4_Flat", 50) / SEED_EVAL_SUBDIR).mkdir(parents=True)  # not aggregated

    cells = pilot_cells(tmp_path)
    references = reference_returns(tmp_path)

    assert pilot_name("P4_FlatCredit", 20) == "P4_FlatCredit_SKUHetero_20SKU"
    assert {size: sorted(variants) for size, variants in cells.items()} == {5: ["flat"], 20: ["sku_shared"]}
    assert references == {5: pytest.approx(-500.0)}

    # Sizes without a reference are left out of the curves
    curves = scaling_curves(cells, references)
    assert list(curves) == ["flat"]
    assert curves["flat"][5]["gap"] == pytest.approx(0.04)
    assert curves["flat"][5]["n_collapsed"] == 0

def test_effects_are_paired_differences_of_gaps(tmp_path):
    flat = (-560.0, -570.0, -565.0, -575.0, -580.0)
    shared = (-530.0, -545.0, -535.0, -540.0, -560.0)
    cells = {20: {
        "flat": make_cell(tmp_path, pilot_name("P4_Flat", 20), "01_trainable_a", flat),
        "sku_shared": make_cell(tmp_path, pilot_name("P4_SkuShared", 20), "01_trainable_b", shared),
    }}

    effects = pilot_effects(cells, {20: REFERENCE})

    # Only the comparison whose two cells exist; positive because the shared network is better
    assert list(effects[20]) == ["shared_network"]
    effect = effects[20]["shared_network"]
    assert effect["delta"] == pytest.approx((sum(shared) - sum(flat)) / 5 / abs(REFERENCE))
    assert effect["gap_a"] == pytest.approx((REFERENCE - sum(shared) / 5) / abs(REFERENCE))
    assert effect["gap_b"] == pytest.approx((REFERENCE - sum(flat) / 5) / abs(REFERENCE))
    assert effect["ci_low"] > 0 and effect["reject"]
    assert effect["p_holm"] == pytest.approx(effect["p_value"])
