"""
Checks the per-iteration update statistics in ``training_metrics.yaml`` (step 11): the largest
global gradient norm of an iteration's minibatch updates is reported for that iteration alone
(not as the largest since the start of training, and not as the first minibatch's norm), the
other statistics keep RLlib's last-minibatch values, and the entries survive a save and a resume.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger

from src.algorithms.learners.base_learner import (
    BasePPOTorchLearner,
    global_norm_key,
    global_norm_max_key,
)
from src.experiments.runner import LEARNER_METRIC_KEYS, ExperimentRunner
from src.experiments.utils.experiment_utils import (
    load_and_truncate_training_metrics,
    save_training_metrics,
)

MODULE = "shared_policy"
OPTIMIZER = "default_optimizer"


def fake_learner() -> BasePPOTorchLearner:
    """
    A ``BasePPOTorchLearner`` without a module: only what RLlib's gradient postprocessing
    reads (its metrics logger and the optimizer of the one module).
    """

    learner = object.__new__(BasePPOTorchLearner)
    learner.metrics = MetricsLogger()
    learner.get_optimizers_for_module = lambda module_id: [(OPTIMIZER, None)]
    learner.filter_param_dict_for_optimizer = lambda param_dict, optimizer: param_dict
    return learner

def gradients_with_norm(norm: float) -> dict:
    """Two gradient tensors whose global L2 norm is ``norm``."""

    return {"w": torch.tensor([0.6 * norm, 0.0]), "b": torch.tensor([0.8 * norm])}

def run_iteration(learner, algorithm_logger, norms, config) -> dict:
    """
    One training iteration the way RLlib runs it: one gradient postprocessing per minibatch in
    tensor mode, the learner's reduce at the end of the update, then the algorithm's aggregate
    and reduce. Returns the module's reduced statistics.
    """

    learner.metrics.activate_tensor_mode()
    for norm in norms:
        learner.postprocess_gradients_for_module(
            module_id=MODULE, config=config, module_gradients_dict=gradients_with_norm(norm),
        )
    learner.metrics.deactivate_tensor_mode()
    algorithm_logger.aggregate([learner.metrics.reduce()], key="learners")
    return algorithm_logger.reduce()["learners"][MODULE]


def test_largest_gradient_norm_is_reported_per_iteration():
    learner = fake_learner()
    algorithm_logger = MetricsLogger(root=True)
    config = SimpleNamespace(grad_clip=100000.0, grad_clip_by="global_norm", log_gradients=False)

    # The second iteration's largest norm is below the first's, so a running maximum since the
    # start of training would show; the first value of each iteration is never its largest
    for norms in ([3.0, 9.0, 2.0], [1.0, 4.0, 2.5], [2.0, 2.0, 8.0]):
        stats = run_iteration(learner, algorithm_logger, norms, config)
        assert stats[global_norm_max_key(OPTIMIZER)] == pytest.approx(max(norms))
        assert stats[global_norm_key(OPTIMIZER)] == pytest.approx(norms[-1])

def test_no_norm_is_logged_when_rllib_logs_none():
    learner = fake_learner()
    algorithm_logger = MetricsLogger(root=True)
    config = SimpleNamespace(grad_clip=None, grad_clip_by="global_norm", log_gradients=False)

    learner.metrics.activate_tensor_mode()
    learner.postprocess_gradients_for_module(
        module_id=MODULE, config=config, module_gradients_dict=gradients_with_norm(5.0),
    )
    learner.metrics.deactivate_tensor_mode()
    algorithm_logger.aggregate([learner.metrics.reduce()], key="learners")

    assert MODULE not in algorithm_logger.reduce().get("learners", {})

def test_metric_entry_keeps_returns_and_survives_a_resume(tmp_path):
    # RLlib reports numpy scalars and an "__all_modules__" entry next to the module
    module_stats = {key: np.float32(i + 0.5) for i, key in enumerate(LEARNER_METRIC_KEYS)}
    module_stats.pop("curr_kl_coeff")
    result = {
        "env_runners": {"episode_return_mean": -612.5},
        "evaluation": {"env_runners": {"episode_return_mean": -580.25}},
        "learners": {MODULE: module_stats, "__all_modules__": {"num_trainable_parameters": 7}},
    }

    entries = [ExperimentRunner._build_metric_entry(i, result) for i in (1, 2, 3)]

    entry = entries[0]
    assert (entry["iteration"], entry["train_return"], entry["eval_return"]) == (1, -612.5, -580.25)
    assert list(entry["learners"]) == [MODULE]
    assert list(entry["learners"][MODULE]) == list(LEARNER_METRIC_KEYS)
    assert entry["learners"][MODULE]["curr_kl_coeff"] is None
    assert all(type(value) is float for key, value in entry["learners"][MODULE].items()
               if key != "curr_kl_coeff")

    # A resume reads the file back with yaml.safe_load and keeps the entries up to its checkpoint
    save_training_metrics(tmp_path, entries)
    kept, best_value, best_iteration = load_and_truncate_training_metrics(tmp_path, 2)
    assert kept == entries[:2]
    assert (best_value, best_iteration) == (-612.5, 1)


@pytest.mark.slow
@pytest.mark.parametrize("algorithm_config", [
    "config_files/algorithms/paper/mappo_ps.yaml",
    "config_files/algorithms/paper/mappo_ps_credit.yaml",
])
def test_training_writes_update_statistics(tmp_path, algorithm_config):
    import ray

    from src.config.loader import load_algorithm_config, load_environment_config
    from src.utils.seed_manager import EXPERIMENT_SEEDS, SeedManager

    # Two short iterations of the flat network on SKUHetero (with and without CREDIT)
    raw = yaml.safe_load(open(algorithm_config, encoding="utf-8"))
    raw["algorithm"]["shared"].update(
        num_iterations=2, checkpoint_freq=2, batch_size=1000, num_epochs=2, num_minibatches=4,
        num_env_runners=0, num_envs_per_env_runner=1, eval_interval=1, num_eval_episodes=2,
    )
    (tmp_path / "algorithm.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    seed_manager = SeedManager(root_seed=100, seed_registry=EXPERIMENT_SEEDS)
    runner = ExperimentRunner(
        load_environment_config("config_files/environments/env_sku_hetero_3WH5SKU.yaml",
                                seed_manager=seed_manager),
        load_algorithm_config(str(tmp_path / "algorithm.yaml")),
        seed_manager=seed_manager,
        checkpoint_dir=str(tmp_path / "run"),
        eval_seed_override=123,
    )
    (tmp_path / "run").mkdir(exist_ok=True)
    try:
        runner.run()
    finally:
        ray.shutdown()

    entries = yaml.safe_load((tmp_path / "run" / "training_metrics.yaml").read_text(encoding="utf-8"))
    assert [entry["iteration"] for entry in entries] == [1, 2]
    for entry in entries:
        stats = entry["learners"][MODULE]
        assert all(isinstance(stats[key], float) and np.isfinite(stats[key])
                   for key in LEARNER_METRIC_KEYS)
        assert stats[global_norm_max_key(OPTIMIZER)] >= stats[global_norm_key(OPTIMIZER)]
