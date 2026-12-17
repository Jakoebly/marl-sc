"""
Checks the transfer evaluation of step 12 (``--mode transfer-eval``): a trained policy is evaluated
on another environment without training. The warm start must put the source weights into the
learner and into every env runner (before step 12 it loaded them into the local env runner's copy,
which the wrapper then overwrote with the learner's untrained weights, so evaluation ran an
untrained policy while the log reported a full load). Every parameter that decides the actions
must hold the source value; only the critic may differ.

The tests marked slow build RLlib algorithms (about a minute in all).
"""

import sys

import numpy as np
import pytest
import torch
import yaml

from src.experiments.run_experiment import run_transfer_evaluation
from src.experiments.utils.args import parse_args
from src.utils.weight_transfer import actor_transfer_problems

ENV_5 = "config_files/environments/sku_shared/env_sku_hetero_sku_shared.yaml"
ENV_20 = "config_files/environments/sku_shared/env_sku_hetero_3WH20SKU_sku_shared.yaml"
SHARED_ALGORITHM = "config_files/algorithms/paper/sku_shared/mappo_sku_hetero.yaml"
FLAT_ALGORITHM = "config_files/algorithms/paper/flat/mappo_sku_hetero.yaml"
FIRST_ACTOR_LAYER = "actor.token_mlp.0.weight"
FIRST_CRITIC_LAYER = "critic.token_mlp.0.weight"


def test_actor_check_flags_every_parameter_that_decides_actions():
    """Only the critic may differ; the actor, the log-std and any other parameter may not."""

    source = {"log_std": torch.zeros(1), "actor.0.weight": torch.ones(2, 3), "critic.0.weight": torch.ones(4, 3)}
    target = {key: value.numpy().copy() for key, value in source.items()}
    target["critic.0.weight"] = np.zeros((4, 9), dtype=np.float32)
    assert actor_transfer_problems(source, target) == []

    target["log_std"] = np.ones(1, dtype=np.float32)
    target["actor.0.weight"] = np.ones((2, 4), dtype=np.float32)
    target["shared_layers.0.bias"] = np.zeros(2, dtype=np.float32)
    problems = actor_transfer_problems(source, target)
    assert [line.split(":")[0] for line in problems] == ["actor.0.weight", "log_std", "shared_layers.0.bias"]
    assert "shape [2, 3] in the source, [2, 4] in the target" in problems[0]
    assert "another value" in problems[1]
    assert "not in the source" in problems[2]
    assert actor_transfer_problems(source, {}) == [
        "actor.0.weight: not in the target module", "log_std: not in the target module",
    ]


def test_transfer_eval_arguments(monkeypatch):
    """The mode needs the weights, the target environment and an output name, and takes the
    evaluation seed as --root-seed, like --mode evaluate."""

    def parse(*argv):
        monkeypatch.setattr(sys, "argv", ["run_experiment.py", *argv])
        return parse_args()

    required = ("--weights-path", "w.pt", "--env-config", "e.yaml", "--experiment-name", "n")
    args = parse("--mode", "transfer-eval", *required)
    assert (args.weights_path, args.root_seed, args.eval_seed, args.eval_episodes) == ("w.pt", None, None, None)

    for missing in ("--weights-path", "--env-config", "--experiment-name"):
        i = required.index(missing)
        with pytest.raises(ValueError, match=missing):
            parse("--mode", "transfer-eval", *required[:i], *required[i + 2:])
    with pytest.raises(ValueError, match="--eval-seed"):
        parse("--mode", "transfer-eval", *required, "--eval-seed", "5")
    with pytest.raises(ValueError, match="only valid for --mode transfer-eval"):
        parse("--mode", "evaluate", "--experiment-name", "n", "--weights-path", "w.pt")


def test_transfer_needs_observations_without_rollout_statistics(tmp_path):
    """Statistics from rollouts (the meanstd modes) are not in module_weights.pt, so such a policy
    is refused before anything is built or written."""

    with pytest.raises(ValueError, match="statistics from rollouts"):
        run_transfer_evaluation(ENV_5, str(tmp_path / "module_weights.pt"), str(tmp_path), "out",
                                algorithm_config_path=FLAT_ALGORITHM)
    assert not (tmp_path / "out").exists()


# ----- With RLlib -----

def small_config(path):
    """The pilot's shared-network config with one local env runner, written to ``path``."""

    raw = yaml.safe_load(open(SHARED_ALGORITHM, encoding="utf-8"))
    raw["algorithm"]["shared"].update(num_env_runners=0, num_envs_per_env_runner=1, num_eval_episodes=2,
                                      evaluation_parallel_to_training=False)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def build(env_config_path, algorithm_config_path, warmstart_weights_path=None):
    """The algorithm wrapper for an environment, built like the transfer evaluation builds it."""

    from src.algorithms.registry import get_algorithm
    from src.config.loader import load_algorithm_config, load_environment_config
    from src.environment.envs.multi_env import InventoryEnvironment
    from src.utils.seed_manager import EXPERIMENT_SEEDS, SeedManager

    seed_manager = SeedManager(root_seed=123, seed_registry=EXPERIMENT_SEEDS)
    algorithm_config = load_algorithm_config(str(algorithm_config_path))
    algorithm_config.algorithm_specific.warmstart_weights_path = warmstart_weights_path
    env = InventoryEnvironment(load_environment_config(env_config_path, seed_manager=seed_manager))
    return get_algorithm(algorithm_config.name, env, algorithm_config, train_seed=None,
                         eval_seed=seed_manager.get_seed_int("eval"))


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    """
    An untrained shared-network policy for 5 SKUs, saved like a seed run: ``module_weights.pt``
    next to its ``algorithm_config.yaml``. Shuts Ray down after the module's tests.
    """

    import ray

    from src.utils.weight_transfer import export_module_weights

    run_dir = tmp_path_factory.mktemp("source_run")
    algorithm = build(ENV_5, small_config(run_dir / "algorithm_config.yaml"))
    export_module_weights(algorithm.trainer, "shared_policy", str(run_dir / "module_weights.pt"))
    algorithm.trainer.stop()
    yield run_dir
    ray.shutdown()


@pytest.mark.slow
def test_warm_start_reaches_the_learner_and_every_env_runner(source_run):
    """The weights built for 5 SKUs are what the 20-SKU learner, its env runner and its evaluation
    env runner hold, before and after an evaluation (which copies the learner's weights)."""

    weights = source_run / "module_weights.pt"
    source = torch.load(weights, map_location="cpu", weights_only=True)
    algorithm = build(ENV_20, source_run / "algorithm_config.yaml", str(weights))
    trainer = algorithm.trainer

    def holders():
        return {
            "learner": trainer.learner_group.get_weights()["shared_policy"],
            "env runner": trainer.env_runner.module["shared_policy"].state_dict(),
            "eval env runner": trainer.eval_env_runner.module["shared_policy"].state_dict(),
        }

    for _ in range(2):
        for name, state in holders().items():
            assert set(state) == set(source), name
            for key, value in source.items():
                assert np.array_equal(np.asarray(state[key]), value.numpy()), (name, key)
        algorithm.evaluate(eval_episodes=1)
    trainer.stop()


@pytest.mark.slow
def test_transfer_evaluation_writes_its_results(source_run, tmp_path):
    """The results file holds the evaluation and its inputs; the saved algorithm config names the
    weights. A critic that does not fit is reported, not refused."""

    results = run_transfer_evaluation(ENV_20, str(source_run / "module_weights.pt"), str(tmp_path), "transfer",
                                      eval_episodes=2)
    out = tmp_path / "transfer"
    assert yaml.safe_load((out / "eval_results_transfer.yaml").read_text(encoding="utf-8")) == results
    assert results["num_episodes"] == 2 and results["root_seed"] == 123
    assert results["critic_not_transferred"] == []
    assert np.isfinite(results["episode_return_mean"]) and results["episode_return_mean"] < 0
    algorithm = yaml.safe_load((out / "algorithm_config.yaml").read_text(encoding="utf-8"))["algorithm"]
    assert algorithm["algorithm_specific"]["warmstart_weights_path"] == str(source_run / "module_weights.pt")
    assert yaml.safe_load((out / "env_config.yaml").read_text(encoding="utf-8"))["environment"]["n_skus"] == 20

    # A critic layer of another shape stays at its initialisation and is listed
    source = torch.load(source_run / "module_weights.pt", map_location="cpu", weights_only=True)
    source[FIRST_CRITIC_LAYER] = torch.zeros(3, 3)
    weights = tmp_path / "critic_mismatch" / "module_weights.pt"
    weights.parent.mkdir()
    torch.save(source, weights)
    results = run_transfer_evaluation(ENV_20, str(weights), str(tmp_path), "critic", eval_episodes=1,
                                      algorithm_config_path=str(source_run / "algorithm_config.yaml"))
    assert results["critic_not_transferred"] == [FIRST_CRITIC_LAYER]


@pytest.mark.slow
def test_transfer_fails_when_an_actor_parameter_does_not_fit(source_run, tmp_path):
    """An actor layer of another shape cannot be copied, so the evaluation is refused."""

    source = torch.load(source_run / "module_weights.pt", map_location="cpu", weights_only=True)
    source[FIRST_ACTOR_LAYER] = torch.zeros(3, 3)
    weights = tmp_path / "module_weights.pt"
    torch.save(source, weights)
    with pytest.raises(ValueError, match=f"{FIRST_ACTOR_LAYER}: shape"):
        run_transfer_evaluation(ENV_20, str(weights), str(tmp_path), "transfer", eval_episodes=1,
                                algorithm_config_path=str(source_run / "algorithm_config.yaml"))
    assert not (tmp_path / "transfer").exists()
