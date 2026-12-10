"""
Checks the per-SKU shared network (``sku_shared``): its parameters do not depend on the number of
SKUs, it treats every SKU by the same rule whatever their order, and weights trained on one
catalogue size load into a network for another size. Catalogues of 20, 50 and 100 SKUs are
SKUHetero with its five SKUs repeated.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from src.algorithms.models.architectures.sku_shared import SkuSharedArchitecture, SkuSharedNetwork
from src.algorithms.models.rlmodules.base import ActorCriticRLModule
from src.config.loader import load_algorithm_config, load_feature_config, load_yaml, validate_config
from src.config.schema import ActorCriticConfig, EnvironmentConfig
from src.environment.envs.multi_env import InventoryEnvironment
from src.utils.weight_transfer import load_module_weights

SKU_HETERO_ENV = "config_files/environments/env_sku_hetero_3WH5SKU.yaml"
SKU_SHARED_FEATURES = "config_files/features/paper/feature_config_sku_shared.yaml"
SKU_SHARED_ALGORITHM = "config_files/algorithms/paper/mappo_ps_sku_shared.yaml"
TOKEN_MLP = {"hidden_sizes": [32, 32], "activation": "relu", "output_activation": None}


def catalogue_env(n_skus: int) -> InventoryEnvironment:
    """
    SKUHetero with its five SKUs repeated to ``n_skus`` SKUs and the paper feature set, seen as
    under MAPPO with parameter sharing (warehouse ID in front, demand-scaled observations).
    """

    raw = load_yaml(SKU_HETERO_ENV)["environment"]
    raw.pop("feature_config_path")
    repeat = n_skus // 5

    def tile(values):
        return list(values) * repeat

    raw["n_skus"] = n_skus
    raw["action_space"]["params"]["max_quantity_adjustment"] = tile(raw["action_space"]["params"]["max_quantity_adjustment"])
    raw["initial_inventory"]["params"]["values"] = [tile(row) for row in raw["initial_inventory"]["params"]["values"]]
    cost = raw["cost_structure"]
    cost["penalty_cost"] = tile(cost["penalty_cost"])
    cost["sku_weights"] = tile(cost["sku_weights"])
    for key in ("inbound_fixed", "inbound_variable"):
        cost["shipment_cost"][key] = [tile(row) for row in cost["shipment_cost"][key]]
    demand = raw["components"]["demand_sampler"]["params"]
    demand["lambda_quantity"] = [tile(row) for row in demand["lambda_quantity"]]
    lead_times = raw["components"]["lead_time_sampler"]["params"]
    lead_times["expected_lead_times"] = [tile(row) for row in lead_times["expected_lead_times"]]
    raw["features"] = load_feature_config(SKU_SHARED_FEATURES).model_dump()

    return InventoryEnvironment(validate_config(raw, EnvironmentConfig), env_meta={
        "include_warehouse_id": True, "obs_normalization": "demand_scaled",
    })


def build_module(env: InventoryEnvironment, reward_decomposition: bool = False) -> ActorCriticRLModule:
    """The RLModule that the MAPPO wrapper builds from the paper sku_shared config for ``env``."""

    params = load_algorithm_config(SKU_SHARED_ALGORITHM).algorithm_specific
    obs_space = env.observation_space(env.agents[0])
    action_space = env.action_space(env.agents[0])
    local_obs_dim = obs_space.shape[0] // (1 + env.n_warehouses)
    model_config = {
        "networks": params.networks.model_dump(),
        "observation_space": obs_space,
        "action_space": action_space,
        "actor_obs_type": params.actor_obs_type,
        "critic_obs_type": params.critic_obs_type,
        "local_obs_dim": local_obs_dim,
        "global_obs_dim": obs_space.shape[0] - local_obs_dim,
        "obs_layout": env._compute_obs_layout(),
        "logstd_init": params.logstd_init,
        "logstd_floor": params.logstd_floor,
        "value_head_dim": env.n_skus if reward_decomposition else 1,
    }
    return ActorCriticRLModule(observation_space=obs_space, action_space=action_space, model_config=model_config)


def permute_skus(x: torch.Tensor, layout: dict, perm: torch.Tensor, n_blocks: int) -> torch.Tensor:
    """Returns ``x`` with the columns of SKU ``perm[k]`` in the place of SKU ``k``, in every block."""

    out = x.clone()
    columns = torch.tensor(layout["per_sku_indices"])  # Shape: (n_skus, per_sku_feat)
    for block in range(n_blocks):
        offset = block * layout["block_size"]
        out[..., offset + columns] = x[..., offset + columns[perm]]
    return out


def test_parameter_count_does_not_depend_on_the_number_of_skus():
    """
    The full RLModule (actor, critic and exploration noise) has the same number of parameters
    for 5 and 100 SKUs, with and without one value per SKU (CREDIT): the network reads one number
    per SKU token, and the exploration noise is one value for all SKUs.
    """

    counts = set()
    for n_skus in (5, 100):
        env = catalogue_env(n_skus)
        for reward_decomposition in (False, True):
            module = build_module(env, reward_decomposition)
            assert module.log_std.shape == (1,)
            counts.add(sum(p.numel() for p in module.parameters()))
    assert len(counts) == 1, f"parameter counts differ: {counts}"


def test_actor_outputs_follow_the_order_of_skus():
    """
    Permuting the SKUs of the input permutes the actor's per-SKU outputs the same way, and changing
    one SKU's columns changes only that SKU's output.
    """

    env = catalogue_env(20)
    layout = env._compute_obs_layout()
    torch.manual_seed(0)
    actor = SkuSharedNetwork(layout["block_size"], env.n_skus, TOKEN_MLP, layout)
    x = torch.randn(8, layout["block_size"])
    perm = torch.randperm(env.n_skus)

    torch.testing.assert_close(actor(permute_skus(x, layout, perm, n_blocks=1)), actor(x)[:, perm])

    x_changed = x.clone()
    x_changed[:, layout["per_sku_indices"][3]] += 1.0
    changed = (actor(x_changed) - actor(x)).abs().amax(dim=0) > 1e-6
    assert changed.tolist() == [sku == 3 for sku in range(env.n_skus)]


def test_critic_ignores_the_order_of_skus():
    """
    The MAPPO critic sees 1 + W blocks. Permuting the SKUs in every block leaves its scalar value
    unchanged and permutes its per-SKU values (CREDIT) the same way. With the same weights, the
    scalar value is the sum of the per-SKU values.
    """

    env = catalogue_env(20)
    layout = env._compute_obs_layout()
    n_blocks = 1 + env.n_warehouses
    torch.manual_seed(0)
    critic = SkuSharedNetwork(n_blocks * layout["block_size"], 1, TOKEN_MLP, layout)
    credit_critic = SkuSharedNetwork(n_blocks * layout["block_size"], env.n_skus, TOKEN_MLP, layout)
    credit_critic.load_state_dict(critic.state_dict())
    x = torch.randn(8, n_blocks * layout["block_size"])
    perm = torch.randperm(env.n_skus)
    x_perm = permute_skus(x, layout, perm, n_blocks)

    torch.testing.assert_close(critic(x_perm), critic(x))
    torch.testing.assert_close(credit_critic(x_perm), credit_critic(x)[:, perm])
    torch.testing.assert_close(credit_critic(x).sum(dim=-1, keepdim=True), critic(x))


def test_leading_dimensions_are_preserved():
    """Inputs with several leading dimensions give the same numbers as the flattened batch."""

    env = catalogue_env(5)
    layout = env._compute_obs_layout()
    torch.manual_seed(0)
    actor = SkuSharedNetwork(layout["block_size"], env.n_skus, TOKEN_MLP, layout)
    x = torch.randn(2, 3, layout["block_size"])

    out = actor(x)
    assert out.shape == (2, 3, env.n_skus)
    torch.testing.assert_close(out.reshape(6, env.n_skus), actor(x.reshape(6, -1)))
    assert actor(x[0, 0]).shape == (env.n_skus,)


def test_small_last_layer_starts_every_sku_near_zero():
    """
    The token inputs are not standardised, so with PyTorch's initialisation the untrained actor's
    outputs on real observations are large for some seeds. last_layer_init_scale 0.01 multiplies
    the last layer, so the outputs are exactly 0.01 times as large and stay near 0 (order the last
    demand); 1.0 leaves the initialisation as it is. The paper configs use 0.01 for the actor.
    """

    env = catalogue_env(5)
    layout = env._compute_obs_layout()
    obs, _ = env.reset()
    for _ in range(20):
        obs, _, _, _, _ = env.step({agent: np.ones(env.n_skus, dtype=np.float32) for agent in env.agents})
    x = torch.tensor(np.stack([obs[agent][:layout["block_size"]] for agent in env.agents]))

    largest = 0.0
    for seed in range(10):
        nets = {}
        for scale in (None, 1.0, 0.01):
            torch.manual_seed(seed)
            config = TOKEN_MLP if scale is None else {**TOKEN_MLP, "last_layer_init_scale": scale}
            nets[scale] = SkuSharedNetwork(layout["block_size"], env.n_skus, config, layout)
        default, small = nets[None](x), nets[0.01](x)
        torch.testing.assert_close(nets[1.0](x), default, rtol=0.0, atol=0.0)
        torch.testing.assert_close(small, 0.01 * default)
        assert small.abs().max() < 0.1
        largest = max(largest, default.abs().max().item())
    assert largest > 1.0

    params = load_algorithm_config(SKU_SHARED_ALGORITHM).algorithm_specific.networks
    assert params.actor.config.last_layer_init_scale == 0.01
    assert params.critic.config.last_layer_init_scale == 1.0


def test_weights_move_between_catalogue_sizes(tmp_path):
    """
    A module trained at 20 SKUs loads into a module for 50 SKUs without missing, unexpected or
    mismatched keys, both as a state dict and through ``load_module_weights``, which the warm start
    (and the transfer test of step 12) uses.
    """

    small = build_module(catalogue_env(20))
    large = build_module(catalogue_env(50))

    result = large.load_state_dict(small.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys

    weights_path = tmp_path / "module_weights.pt"
    torch.save(small.state_dict(), weights_path)  # what export_module_weights writes
    trainer = SimpleNamespace(get_module=lambda module_id: large)
    loaded = load_module_weights(trainer, "shared_policy", str(weights_path))
    assert loaded["skipped"] == []
    assert len(loaded["loaded"]) == len(small.state_dict())


def test_invalid_uses_are_rejected():
    """
    The network reads one number per SKU, so it returns K numbers or their sum and nothing else;
    it needs the observation layout; and like the attention network it cannot be combined with
    shared layers, a mu/sigma head or a GRU.
    """

    env = catalogue_env(5)
    layout = env._compute_obs_layout()
    with pytest.raises(ValueError, match="output_dim"):
        SkuSharedNetwork(layout["block_size"], env.n_skus + 1, TOKEN_MLP, layout)
    with pytest.raises(ValueError, match="block_size"):
        SkuSharedNetwork(layout["block_size"] + 1, env.n_skus, TOKEN_MLP, layout)
    with pytest.raises(ValueError, match="obs_layout"):
        SkuSharedArchitecture().build(layout["block_size"], env.n_skus, TOKEN_MLP)

    shared = {"type": "sku_shared", "config": {"hidden_sizes": [16], "activation": "relu"}}
    mlp = {"type": "mlp", "config": {"hidden_sizes": [16], "activation": "relu", "output_dim": 16}}
    gru = {"type": "gru", "config": {"num_layers": 1, "hidden_size": 8, "max_seq_len": 4}}
    ActorCriticConfig.model_validate({"actor": shared, "critic": shared})
    ActorCriticConfig.model_validate({"actor": mlp, "critic": shared})
    for invalid in (
        {"actor": shared, "critic": shared, "use_mu_sigma_head": True},
        {"actor": shared, "critic": gru},
        {"actor": shared, "critic": shared, "shared_layers": mlp},
        {"actor": {"type": "sku_shared", "config": {**shared["config"], "d_model": 8}}, "critic": shared},
        {"actor": {"type": "sku_shared", "config": {**shared["config"], "last_layer_init_scale": 0.0}}, "critic": shared},
    ):
        with pytest.raises(ValidationError):
            ActorCriticConfig.model_validate(invalid)
