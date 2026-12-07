"""
Checks that the four places describing a warehouse's local observation agree for every feature
set: ``_compute_local_obs_dim``, ``_compute_obs_layout`` and ``_build_local_obs`` in
``multi_env.py``, and ``_compute_grouped_stats`` in ``obs_stats.py``. A feature added to one of
them but not the others shifts every later column, which the per-SKU networks and the
normalization statistics would then misread without an error.
"""

import numpy as np
import pytest

from src.config.loader import load_environment_config, load_feature_config
from src.config.schema import FeatureConfig
from src.environment.envs.multi_env import InventoryEnvironment
from src.utils.obs_stats import _compute_grouped_stats, compute_obs_statistics
from src.utils.seed_manager import EXPERIMENT_SEEDS, SeedManager

SKU_HETERO_ENV = "config_files/environments/env_sku_hetero_3WH5SKU.yaml"
LOCKED_FEATURES = "config_files/features/features_E0/feature_config_mappo_ps_E0.yaml"
SKU_SHARED_FEATURES = "config_files/features/paper/feature_config_sku_shared.yaml"
MANDATORY = ("inventory", "inventory_aggregate", "pipeline", "rolling_demand_mean")
ALL_FLAGS = tuple(FeatureConfig.model_fields)
FEATURE_SETS = ("locked", "sku_shared", "mandatory_only", "descriptors_without_weight", "all_on")


def feature_set(name: str) -> FeatureConfig:
    """
    Builds a feature set under test: the locked thesis MAPPO-PS features, the paper set of the
    shared network, only the mandatory features, the mandatory features plus the two new
    descriptors, or every feature and aggregate.
    """

    if name == "locked":
        return load_feature_config(LOCKED_FEATURES)
    if name == "sku_shared":
        return load_feature_config(SKU_SHARED_FEATURES)
    enabled = {
        "mandatory_only": MANDATORY,
        "descriptors_without_weight": MANDATORY + ("sku_penalty_ratio", "sku_demand_level"),
        "all_on": ALL_FLAGS,
    }[name]
    return FeatureConfig(**{flag: flag in enabled for flag in ALL_FLAGS})


def make_env(
    features: FeatureConfig,
    include_warehouse_id: bool = False,
    obs_normalization: str = "off",
    seed: int = 0,
) -> InventoryEnvironment:
    """SKUHetero environment with the given feature set and observation options."""

    env_config = load_environment_config(SKU_HETERO_ENV).model_copy(update={"features": features})
    return InventoryEnvironment(env_config, seed=seed, env_meta={
        "obs_normalization": obs_normalization,
        "include_warehouse_id": include_warehouse_id,
    })


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("include_warehouse_id", [False, True])
@pytest.mark.parametrize("obs_normalization", ["off", "demand_scaled"])
def test_layout_matches_observation(name, include_warehouse_id, obs_normalization):
    """
    The layout's block size, the computed dimension and the built observation have the same
    length; every SKU owns the same number of columns; and per-SKU and context columns together
    cover every column exactly once.
    """

    env = make_env(feature_set(name), include_warehouse_id, obs_normalization)
    env.reset()
    layout = env._compute_obs_layout()

    for warehouse_idx in range(env.n_warehouses):
        assert layout["block_size"] == env._compute_local_obs_dim() == len(env._build_local_obs(warehouse_idx))

    per_sku = layout["per_sku_indices"]
    assert len(per_sku) == env.n_skus
    assert len({len(columns) for columns in per_sku}) == 1

    columns = sorted([c for sku_columns in per_sku for c in sku_columns] + layout["context_indices"])
    assert columns == list(range(layout["block_size"]))


def test_observation_sizes_at_3x5():
    """
    The locked thesis MAPPO-PS features give 36 local inputs at 3 warehouses x 5 SKUs; the shared
    network's set adds days of supply and three descriptors (5 columns each). Parameter sharing
    prepends a 3-number warehouse ID.
    """

    assert make_env(feature_set("locked"))._compute_local_obs_dim() == 36
    assert make_env(feature_set("locked"), include_warehouse_id=True)._compute_local_obs_dim() == 39
    assert make_env(feature_set("sku_shared"))._compute_local_obs_dim() == 56
    assert make_env(feature_set("sku_shared"), include_warehouse_id=True)._compute_local_obs_dim() == 59


@pytest.mark.parametrize("name", FEATURE_SETS)
def test_grouped_stats_cover_every_column(name):
    """
    ``_compute_grouped_stats`` walks the feature groups in observation order and asserts that they
    cover every column; a feature missing there fails here.
    """

    env = make_env(feature_set(name))
    local_obs_dim = env._compute_local_obs_dim()
    rng = np.random.default_rng(0)

    obs, _ = env.reset()
    samples = [obs[agent][:local_obs_dim] for agent in env.agents]
    for _ in range(10):
        actions = {agent: rng.uniform(-1, 1, env.n_skus).astype(np.float32) for agent in env.agents}
        obs, _, _, _, _ = env.step(actions)
        samples += [obs[agent][:local_obs_dim] for agent in env.agents]

    obs_mean, obs_std = _compute_grouped_stats(
        np.array(samples), env.n_skus, env.max_expected_lead_time, env.rolling_window, env.feature_config,
    )
    assert obs_mean.shape == obs_std.shape == (local_obs_dim,)


def test_meanstd_custom_keeps_static_descriptors():
    """
    Each static descriptor is constant per column, so ``meanstd_custom`` gives each descriptor block
    one (mean, std) shared by its SKUs. After normalization the SKUs must still differ in all three
    descriptors; per-column statistics would map every value to 0.
    """

    env_config = load_environment_config(SKU_HETERO_ENV).model_copy(
        update={"features": feature_set("sku_shared")}
    )
    seed_manager = SeedManager(root_seed=0, seed_registry=EXPERIMENT_SEEDS)
    obs_mean, obs_std = compute_obs_statistics(env_config, seed_manager, mode="meanstd_custom", n_episodes=1)

    env = InventoryEnvironment(env_config, seed=0)
    env.reset()
    local = (env._build_local_obs(0) - obs_mean) / obs_std
    descriptors = local[-3 * env.n_skus:].reshape(3, env.n_skus)
    for name, values in zip(("sku_weight", "sku_penalty_ratio", "sku_demand_level"), descriptors):
        assert np.ptp(values) > 0.1, f"{name} is the same for every SKU after normalization: {values}"
