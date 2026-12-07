"""
Checks the demand-scaled observations (``obs_normalization: "demand_scaled"``) and the static SKU
descriptors ``sku_penalty_ratio`` and ``sku_demand_level``. Demand scaling divides every feature
measured in units by one step of expected home demand, so a lot of stock looks the same for a fast
and a slow seller, and it uses no statistics from rollouts.
"""

import numpy as np
import pytest

from src.config.loader import load_environment_config, load_feature_config
from src.config.schema import DemandSamplerEmpirical, FeatureConfig
from src.environment.components.demand_sampler import expected_region_demand
from src.environment.envs.multi_env import InventoryEnvironment
from src.experiments.run_baselines import expected_home_demand, make_bs_optimized_action_fn

SKU_HETERO_ENV = "config_files/environments/env_sku_hetero_3WH5SKU.yaml"
COMBINED_HETERO_ENV = "config_files/environments/env_combined_hetero_3WH5SKU.yaml"
SKU_SHARED_FEATURES = "config_files/features/paper/feature_config_sku_shared.yaml"
ALL_FEATURES = FeatureConfig(**{name: True for name in FeatureConfig.model_fields})


def test_expected_home_demand():
    """
    SKUHetero: 4 orders per step, each containing a SKU with probability 0.667 and quantity rates
    16.67, 5, 1.67, 0.5 and 0.167, the same in every region. The environment and the baselines use
    the same values.
    """

    env_config = load_environment_config(SKU_HETERO_ENV)
    env = InventoryEnvironment(env_config)
    expected = 4 * 0.667 * np.array([16.67, 5.0, 1.67, 0.5, 0.167])

    np.testing.assert_allclose(env._expected_home_demand(), np.tile(expected, (3, 1)))
    np.testing.assert_allclose(env._expected_home_demand(), expected_home_demand(env_config))


@pytest.mark.parametrize("env_path", [SKU_HETERO_ENV, COMBINED_HETERO_ENV])
def test_units_are_divided_by_expected_home_demand(env_path):
    """
    Runs a raw and a demand-scaled environment side by side on the same demand and actions with
    every feature on, and compares each warehouse's local observation column by column: per-SKU
    values measured in units are divided by the SKU's expected home demand, totals by its sum over
    SKUs, and days of supply, the shipped-away share and the static descriptors stay as they are.
    On CombinedHetero every warehouse has its own expected demand.
    """

    env_config = load_environment_config(env_path).model_copy(update={"features": ALL_FEATURES})
    raw_env = InventoryEnvironment(env_config, seed=11)
    scaled_env = InventoryEnvironment(env_config, seed=11, env_meta={"obs_normalization": "demand_scaled"})
    mu_home = scaled_env._expected_home_demand()
    n_skus, n_slots, window = scaled_env.n_skus, scaled_env.max_expected_lead_time, scaled_env.rolling_window
    ones = np.ones(n_skus)
    rng = np.random.default_rng(0)

    raw_env.reset()
    scaled_env.reset()
    for _ in range(12):
        actions = {agent: rng.uniform(-1, 1, n_skus).astype(np.float32) for agent in raw_env.agents}
        raw_env.step(actions)
        scaled_env.step(actions)

        for i in range(raw_env.n_warehouses):
            mu, total = mu_home[i], mu_home[i].sum()
            divisor = np.concatenate([
                mu, [total],                    # inventory and its total
                np.tile(mu, n_slots), [total],  # pipeline slots and their total
                mu, [total],                    # incoming home demand and its total
                mu,                             # units shipped home
                mu, [1.0],                      # units shipped away and their share of all units shipped
                mu,                             # stockout
                mu, [total],                    # rolling demand mean and its total
                mu, [total],                    # demand forecast and its total
                ones,                           # days of supply
                mu,                             # net inventory position
                mu,                             # demand variability
                np.tile(mu, window),            # demand history
                ones, ones, ones,               # weight, penalty ratio and demand level
            ])
            np.testing.assert_allclose(
                scaled_env._build_local_obs(i),
                raw_env._build_local_obs(i) / divisor,
                rtol=1e-6, atol=1e-6,
            )


@pytest.mark.parametrize("env_path", [SKU_HETERO_ENV, COMBINED_HETERO_ENV])
def test_static_descriptors(env_path):
    """
    Both environments charge 1.0 per unit of weight for holding and a lost-sales cost of 20, 10, 5,
    4 and 3 times the weight (step 3), so the penalty ratio is exactly those multiples. The demand
    level is the log of the expected home demand of each warehouse. The descriptors are the last
    columns of the paper feature set, also with the warehouse ID in front.
    """

    env_config = load_environment_config(env_path).model_copy(
        update={"features": load_feature_config(SKU_SHARED_FEATURES)}
    )
    env = InventoryEnvironment(env_config, seed=0, env_meta={
        "obs_normalization": "demand_scaled", "include_warehouse_id": True,
    })
    env.reset()

    for i in range(env.n_warehouses):
        local = env._build_local_obs(i)
        weight, penalty_ratio, demand_level = local[-3 * env.n_skus:].reshape(3, env.n_skus)
        np.testing.assert_allclose(weight, [0.3, 1.0, 3.0, 10.0, 30.0], rtol=1e-6)
        np.testing.assert_allclose(penalty_ratio, [20.0, 10.0, 5.0, 4.0, 3.0], rtol=1e-6)
        np.testing.assert_allclose(demand_level, np.log(env._expected_home_demand()[i]), rtol=1e-6)


def test_penalty_ratio_with_a_lost_sales_cost_per_unit_of_weight():
    """
    A single lost-sales cost is charged per unit of weight, like the holding cost, so the weight
    cancels and every SKU gets the same ratio.
    """

    env_config = load_environment_config(SKU_HETERO_ENV)
    env_config.cost_structure.penalty_cost = 5.0
    env = InventoryEnvironment(env_config)

    np.testing.assert_allclose(env._sku_penalty_ratio, np.full(env.n_skus, 5.0))


def test_scaled_inventory_of_fast_and_slow_sku_is_comparable():
    """
    Under a base-stock policy that keeps 1.5 times the expected demand over the lead time plus one
    step, the fastest SKU of SKUHetero holds about 60 times as many units as the slowest. In steps
    of each SKU's own demand they hold about the same: the scaled means are within a factor of 3.
    """

    env_config = load_environment_config(SKU_HETERO_ENV)
    env = InventoryEnvironment(env_config, seed=3, env_meta={"obs_normalization": "demand_scaled"})
    mu_home = env._expected_home_demand()
    lead_times = np.array(env_config.components.lead_time_sampler.params.expected_lead_times, dtype=float)
    action_fn = make_bs_optimized_action_fn(np.round(1.5 * mu_home * (lead_times + 1.0)))
    fast, slow = np.argmax(mu_home[0]), np.argmin(mu_home[0])

    scaled, raw = [], []
    for _ in range(20):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, _, truncations, _ = env.step(action_fn(env, obs))
            scaled += [obs[agent][:env.n_skus] for agent in env.agents]  # inventory block comes first
            raw.append(env.inventory.copy())
            done = all(truncations.values())
    scaled_mean = np.mean(scaled, axis=0)
    raw_mean = np.concatenate(raw).mean(axis=0)

    assert raw_mean[fast] / raw_mean[slow] > 30, f"raw inventory means {raw_mean}"
    pair = scaled_mean[[fast, slow]]
    assert pair.max() / pair.min() < 3, f"scaled inventory means {scaled_mean}"


def test_demand_scaling_needs_known_demand_rates():
    """
    Only the Poisson sampler has known demand rates. Without them, demand scaling and the demand
    level fail with an error that says why.
    """

    env = InventoryEnvironment(
        load_environment_config(SKU_HETERO_ENV), env_meta={"obs_normalization": "demand_scaled"}
    )
    env._mu_home = None  # as for a demand sampler without known rates
    with pytest.raises(ValueError, match="Poisson"):
        env.reset()

    env_config = load_environment_config(SKU_HETERO_ENV)
    env_config.components.demand_sampler = DemandSamplerEmpirical(type="empirical")
    with pytest.raises(ValueError, match="Poisson"):
        expected_region_demand(env_config)
