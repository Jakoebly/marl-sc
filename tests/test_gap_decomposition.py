"""
Tests for the phase 2 gap decomposition (``src/analysis/utils/gap_decomposition.py``): locked
config per cell, conversion of summed returns to network returns, the three paired effects, the
sharing control (a single-mode seed evaluation compared with two phase 2 cells), reading a named
config such as a baseline, and the phase 3 check of the per-SKU shared network (step 9).
"""

from pathlib import Path

import pytest
import yaml

from src.analysis.utils.gap_decomposition import (
    SHARING_CONTROL_EFFECTS,
    SHARING_CONTROL_PREFIXES,
    SKU_SHARED_EFFECTS,
    SKU_SHARED_ENVS,
    SKU_SHARED_PREFIXES,
    gap_decomposition,
    load_locked_cell,
    network_return_factor,
    paper_cells,
)
from src.experiments.utils.experiment_utils import SEED_EVAL_SUBDIR, SEED_EVAL_SUMMARY_FILENAME

SEEDS = (100, 200, 300, 400, 500)

# Network returns per seed of the locked config of each variant
SHARED_OWN = (-420.0, -418.0, -422.0, -421.0, -419.0)    # mean -420
SEPARATE_OWN = (-425.0, -424.0, -426.0, -427.0, -423.0)  # mean -425
SHARED_TEAM = (-410.0, -409.0, -411.0, -412.0, -408.0)   # mean -410
CENTRAL = (-405.0, -403.0, -406.0, -408.0, -403.0)       # mean -405
CONTROL = (-430.0, -429.0, -431.0, -432.0, -428.0)       # mean -430, separate settings, shared


def write_env_config(path: Path, scope: str, team_weight=None, n_warehouses: int = 3) -> Path:
    """Saved env config with only the fields the decomposition reads."""

    params = {"scope": scope, "team_weight": team_weight}
    config = {"environment": {"n_warehouses": n_warehouses, "components": {"reward_calculator": {"params": params}}}}
    path.write_text(yaml.safe_dump(config))
    return path

def make_cell(root: Path, name: str, configs, scope: str = "agent", seeds=SEEDS) -> Path:
    """
    Seed evaluation of one cell: ``configs`` is a list of (config name, summed returns per seed
    in ``seeds``). Every config gets one seed run with a saved env config.
    """

    seed_dir = root / name / SEED_EVAL_SUBDIR
    summary = {"configs": []}
    for config_name, returns in configs:
        summary["configs"].append({
            "name": config_name,
            "mean": sum(returns) / len(returns),
            "per_seed": [{"seed": seed, "value": value} for seed, value in zip(seeds, returns)],
        })
        run_dir = seed_dir / config_name / f"{config_name}_Seed{seeds[0]}"
        run_dir.mkdir(parents=True)
        write_env_config(run_dir / "env_config.yaml", scope)
    (seed_dir / SEED_EVAL_SUMMARY_FILENAME).write_text(yaml.safe_dump(summary))
    return root / name

def make_symmetric_cells(root: Path, variants=("shared_own", "separate_own", "shared_team", "central")):
    """The four Symmetric cells; the team cell stores summed returns, i.e. 3 x the network return."""

    if "shared_own" in variants:
        worse = tuple(value - 30.0 for value in SHARED_OWN)
        make_cell(root, "P2_MAPPO_PS_Symmetric", [("01_trainable_a", SHARED_OWN), ("02_trainable_b", worse)])
    if "separate_own" in variants:
        make_cell(root, "P2_MAPPO_noPS_Symmetric", [("01_trainable_c", SEPARATE_OWN)])
    if "shared_team" in variants:
        summed = tuple(3.0 * value for value in SHARED_TEAM)
        make_cell(root, "P2_MAPPO_PS_Team_Symmetric", [("01_trainable_d", summed)], scope="team")
    if "central" in variants:
        make_cell(root, "P2_CPPO_Symmetric", [("01_trainable_e", CENTRAL)])

def make_single_mode_cell(root: Path, name: str, returns, scope: str = "agent") -> Path:
    """
    Single-mode seed evaluation: one config named like the experiment, its seed runs directly in
    ``seed_evaluation/<name>_Seed<N>``.
    """

    seed_dir = root / name / SEED_EVAL_SUBDIR
    for seed in SEEDS:
        run_dir = seed_dir / f"{name}_Seed{seed}"
        run_dir.mkdir(parents=True)
        write_env_config(run_dir / "env_config.yaml", scope)
    summary = {"configs": [{
        "name": name,
        "mean": sum(returns) / len(returns),
        "per_seed": [{"seed": seed, "value": value} for seed, value in zip(SEEDS, returns)],
    }]}
    (seed_dir / SEED_EVAL_SUMMARY_FILENAME).write_text(yaml.safe_dump(summary))
    return root / name


def test_network_return_factor(tmp_path):
    """A summed return counts the network return once (agent), W times (team) or in between (mixed)."""

    assert network_return_factor(write_env_config(tmp_path / "a.yaml", "agent")) == 1.0
    assert network_return_factor(write_env_config(tmp_path / "t.yaml", "team")) == 3.0
    assert network_return_factor(write_env_config(tmp_path / "m.yaml", "mixed", team_weight=0.5)) == 2.0

def test_locked_cell_is_the_best_config_in_network_returns(tmp_path):
    """The locked config is the best mean; team returns are divided by the number of warehouses."""

    make_symmetric_cells(tmp_path)
    shared = load_locked_cell(tmp_path / "P2_MAPPO_PS_Symmetric")
    team = load_locked_cell(tmp_path / "P2_MAPPO_PS_Team_Symmetric")

    assert shared["locked_config"] == "01_trainable_a" and shared["mean"] == pytest.approx(-420.0)
    assert team["factor"] == 3.0 and team["mean"] == pytest.approx(-410.0)
    assert team["per_seed"] == pytest.approx(dict(zip(SEEDS, SHARED_TEAM)))

def test_three_effects_are_paired_differences_of_network_returns(tmp_path):
    """sharing = separate - shared, own_cost = team - shared, local_view = central - team."""

    make_symmetric_cells(tmp_path)
    cells = paper_cells(tmp_path)
    assert set(cells) == {"Symmetric"} and len(cells["Symmetric"]) == 4

    result = gap_decomposition(cells)["Symmetric"]
    effects = result["effects"]
    assert effects["sharing"]["delta"] == pytest.approx(-5.0)
    assert effects["own_cost"]["delta"] == pytest.approx(10.0)
    assert effects["local_view"]["delta"] == pytest.approx(5.0)
    assert effects["own_cost"]["relative"] == pytest.approx(10.0 / 420.0)
    for effect in effects.values():
        assert effect["ci_low"] < effect["delta"] < effect["ci_high"]
        assert effect["p_holm"] >= effect["p_value"] and effect["n"] == len(SEEDS)
    assert result["returns"]["central"] == pytest.approx(-405.0)

def test_effects_with_a_missing_cell_are_skipped(tmp_path):
    """While only the shared cells are done, only the own-cost effect is computed."""

    make_symmetric_cells(tmp_path, variants=("shared_own", "shared_team"))
    result = gap_decomposition(paper_cells(tmp_path))["Symmetric"]

    assert set(result["effects"]) == {"own_cost"}
    assert result["effects"]["own_cost"]["delta"] == pytest.approx(10.0)

def test_locked_cell_reads_a_single_mode_seed_evaluation(tmp_path):
    """A single-mode seed evaluation keeps its seed runs directly in seed_evaluation/."""

    cell = load_locked_cell(make_single_mode_cell(tmp_path, "P2C_SharingControl_Symmetric", CONTROL))

    assert cell["locked_config"] == "P2C_SharingControl_Symmetric" and cell["factor"] == 1.0
    assert cell["mean"] == pytest.approx(-430.0)
    assert cell["per_seed"] == pytest.approx(dict(zip(SEEDS, CONTROL)))

def test_sharing_control_splits_the_sharing_effect(tmp_path):
    """sharing_alone = separate - control and settings = control - shared add up to sharing."""

    make_symmetric_cells(tmp_path)
    make_single_mode_cell(tmp_path, "P2C_SharingControl_Symmetric", CONTROL)
    assert "sharing_control" not in paper_cells(tmp_path)["Symmetric"]

    cells = paper_cells(tmp_path, prefixes=SHARING_CONTROL_PREFIXES)
    assert set(cells["Symmetric"]) == {"separate_own", "sharing_control", "shared_own"}

    effects = gap_decomposition(cells, effects=SHARING_CONTROL_EFFECTS)["Symmetric"]["effects"]
    sharing = gap_decomposition(paper_cells(tmp_path))["Symmetric"]["effects"]["sharing"]
    assert set(effects) == {"sharing_alone", "settings"}
    assert effects["sharing_alone"]["delta"] == pytest.approx(5.0)
    assert effects["settings"]["delta"] == pytest.approx(-10.0)
    assert effects["sharing_alone"]["delta"] + effects["settings"]["delta"] == pytest.approx(sharing["delta"])
    for effect in effects.values():
        assert effect["p_holm"] >= effect["p_value"] and effect["n"] == len(SEEDS)

def test_locked_cell_reads_a_named_config(tmp_path):
    """
    A baseline experiment lists every baseline as a config; naming one reads it even when another
    has the better mean, and an unknown name is an error.
    """

    baselines = make_cell(tmp_path, "Baselines_Fixed_SKUHetero", [
        ("BSOptimized", (-503.0, -504.0, -502.0, -503.0, -503.0)),
        ("BSPerSKU", (-497.0, -495.0, -496.0, -494.0, -493.0)),
        ("Oracle", (-480.0, -480.0, -480.0, -480.0, -480.0)),
    ])

    assert load_locked_cell(baselines)["locked_config"] == "Oracle"
    bs_per_sku = load_locked_cell(baselines, config="BSPerSKU")
    assert bs_per_sku["locked_config"] == "BSPerSKU" and bs_per_sku["mean"] == pytest.approx(-495.0)
    with pytest.raises(KeyError, match="BSNone"):
        load_locked_cell(baselines, config="BSNone")

def test_shared_network_is_compared_on_the_common_seeds(tmp_path):
    """
    Step 9: the shared network's locked config (best of its configs on five seeds) against the
    flat network's phase 2 cell (ten seeds), paired on the five seeds both have.
    """

    ten_seeds = tuple(range(100, 1001, 100))
    flat = (-540.0, -532.0, -542.0, -557.0, -538.0, -500.0, -500.0, -500.0, -500.0, -500.0)
    shared = (-650.0, -627.0, -544.0, -673.0, -510.0)
    make_cell(tmp_path, f"{SKU_SHARED_PREFIXES['flat']}_SKUHetero", [("05_trainable_a", flat)], seeds=ten_seeds)
    make_cell(tmp_path, f"{SKU_SHARED_PREFIXES['sku_shared']}_SKUHetero", [
        ("01_trainable_b", tuple(value - 50.0 for value in shared)), ("02_trainable_c", shared),
    ])

    cells = paper_cells(tmp_path, envs=SKU_SHARED_ENVS, prefixes=SKU_SHARED_PREFIXES)
    assert set(cells) == {"SKUHetero"} and set(cells["SKUHetero"]) == {"sku_shared", "flat"}

    result = gap_decomposition(cells, effects=SKU_SHARED_EFFECTS)["SKUHetero"]
    effect = result["effects"]["shared_network"]
    assert result["locked_configs"] == {"sku_shared": "02_trainable_c", "flat": "05_trainable_a"}
    assert effect["n"] == 5
    assert effect["mean_a"] == pytest.approx(sum(shared) / 5)
    assert effect["mean_b"] == pytest.approx(sum(flat[:5]) / 5)
    assert effect["delta"] == pytest.approx(sum(shared) / 5 - sum(flat[:5]) / 5)
    assert result["returns"]["flat"] == pytest.approx(sum(flat) / 10)
