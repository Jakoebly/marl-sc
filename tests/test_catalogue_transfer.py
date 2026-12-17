"""
Tests for the transfer analysis of step 12 (``src/analysis/utils/catalogue_transfer.py``): the
network returns of transferred policies, their gap to BS-PerSKU of the target size, and the paired
comparison with the policy trained at that size.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats

from src.analysis.utils.catalogue_transfer import transfer_name, transfer_returns, transfer_table
from src.experiments.utils.experiment_utils import SEED_EVAL_SUBDIR, SEED_EVAL_SUMMARY_FILENAME

SEEDS = (100, 200, 300, 400, 500)
BS_PER_SKU_50 = -800.0
TRAINED_50 = [-900.0, -1700.0, -1000.0, -1500.0, -950.0]
TRANSFERRED_50 = [-860.0, -870.0, -880.0, -850.0, -840.0]
TRANSFERRED_100 = [-1600.0, -1620.0, -1650.0, -1580.0, -1610.0]


def write_env_config(run_dir: Path, scope: str = "agent") -> None:
    """The part of a saved env_config.yaml that the network return factor reads."""

    reward = {"scope": scope, "team_weight": None}
    env = {"environment": {"n_warehouses": 3, "components": {"reward_calculator": {"params": reward}}}}
    (run_dir / "env_config.yaml").write_text(yaml.safe_dump(env))

def make_seed_evaluation(cell_dir: Path, configs) -> None:
    """A seed evaluation with ``{config: per-seed returns}`` in its summary."""

    seed_dir = cell_dir / SEED_EVAL_SUBDIR
    summary = {"configs": []}
    for config, returns in configs.items():
        for seed in SEEDS:
            run_dir = seed_dir / config / f"{config}_Seed{seed}"
            run_dir.mkdir(parents=True)
            write_env_config(run_dir)
        summary["configs"].append({
            "name": config,
            "mean": float(np.mean(returns)),
            "per_seed": [{"seed": seed, "value": value} for seed, value in zip(SEEDS, returns)],
        })
    (seed_dir / SEED_EVAL_SUMMARY_FILENAME).write_text(yaml.safe_dump(summary))

def make_transfer_cell(cell_dir: Path, returns, scope: str = "agent") -> None:
    """One folder per source seed run with its transfer result and env config."""

    for seed, value in zip(SEEDS, returns):
        run_dir = cell_dir / f"01_trainable_abc_1_Seed{seed}"
        run_dir.mkdir(parents=True)
        write_env_config(run_dir, scope)
        (run_dir / "eval_results_transfer.yaml").write_text(
            yaml.safe_dump({"episode_return_mean": value, "num_episodes": 100}))

@pytest.fixture
def paper_root(tmp_path):
    """Baseline and trained cell at 50 SKUs, transfers of the shared network to 50 and 100 SKUs."""

    make_seed_evaluation(tmp_path / "P4_Baselines_SKUHetero_50SKU",
                         {"BSPerSKU": [BS_PER_SKU_50] * 5, "Random": [3 * BS_PER_SKU_50] * 5})
    make_seed_evaluation(tmp_path / "P4_SkuShared_SKUHetero_50SKU", {"01_trainable_xyz_2": TRAINED_50})
    make_transfer_cell(tmp_path / transfer_name("P4_Transfer_SkuShared", 20, 50), TRANSFERRED_50)
    make_transfer_cell(tmp_path / transfer_name("P4_Transfer_SkuShared", 20, 100), TRANSFERRED_100)
    return tmp_path


def test_transfer_returns_are_network_returns(tmp_path):
    """Returns are read per seed and divided by the reward's network factor (3 for the team reward);
    folders that are not seed runs are ignored."""

    cell = tmp_path / "cell"
    make_transfer_cell(cell, TRANSFERRED_50, scope="team")
    (cell / "notes").mkdir()
    (cell / "notes" / "eval_results_transfer.yaml").write_text(yaml.safe_dump({"episode_return_mean": 0.0}))
    assert transfer_returns(cell) == {seed: value / 3 for seed, value in zip(SEEDS, TRANSFERRED_50)}
    assert transfer_name("P4_Transfer_SkuSharedCredit", 20, 100) == "P4_Transfer_SkuSharedCredit_SKUHetero_20to100SKU"


def test_transfer_table(paper_root):
    """Gap with its t-interval at 50 SKUs, the paired comparison with the policy trained there, and
    returns only at 100 SKUs, whose baseline is missing."""

    table = transfer_table(paper_root)
    assert set(table) == {"sku_shared"} and set(table["sku_shared"]) == {50, 100}

    row = table["sku_shared"][50]
    gaps = (BS_PER_SKU_50 - np.array(TRANSFERRED_50)) / abs(BS_PER_SKU_50)
    half = stats.t.ppf(0.975, 4) * gaps.std(ddof=1) / np.sqrt(5)
    assert row["n"] == 5 and row["reference"] == BS_PER_SKU_50
    assert row["mean_return"] == pytest.approx(np.mean(TRANSFERRED_50))
    assert row["gap"] == pytest.approx(gaps.mean())
    assert (row["ci_low"], row["ci_high"]) == pytest.approx((gaps.mean() - half, gaps.mean() + half))

    trained = row["trained"]
    trained_gaps = (BS_PER_SKU_50 - np.array(TRAINED_50)) / abs(BS_PER_SKU_50)
    assert trained["locked_config"] == "01_trainable_xyz_2" and trained["n"] == 5
    assert trained["gap"] == pytest.approx(trained_gaps.mean())
    assert trained["delta"] == pytest.approx(trained_gaps.mean() - gaps.mean())
    assert trained["delta"] > 0  # the transferred policies cost less here
    assert trained["delta_return"] == pytest.approx(np.mean(TRANSFERRED_50) - np.mean(TRAINED_50))
    assert trained["ci_low"] < trained["delta"] < trained["ci_high"]
    assert trained["p_holm"] == pytest.approx(trained["p_value"])  # a single comparison

    row = table["sku_shared"][100]
    assert row["reference"] is None and "gap" not in row and "trained" not in row
    assert row["mean_return"] == pytest.approx(np.mean(TRANSFERRED_100))


def test_two_runs_of_one_seed_are_refused(tmp_path):
    cell = tmp_path / "cell"
    make_transfer_cell(cell, TRANSFERRED_50)
    other = cell / "02_trainable_def_2_Seed100"
    other.mkdir()
    write_env_config(other)
    (other / "eval_results_transfer.yaml").write_text(yaml.safe_dump({"episode_return_mean": -1.0}))
    with pytest.raises(ValueError, match="seed 100"):
        transfer_returns(cell)
