"""PPO learner used by every algorithm wrapper.

RLlib's ``PPOTorchLearner`` logs each module's global gradient norm with ``window=1``, so an
iteration's result holds only the norm of its last minibatch update. ``BasePPOTorchLearner``
also logs the largest norm of all minibatch updates in the iteration, so a single large update
earlier in the iteration stays visible (``training_metrics.yaml`` saves both).

How RLlib 2.52 reduces the new value (``ray/rllib/utils/metrics/stats.py``): it is logged with
``reduce="max"`` and ``clear_on_reduce=True``. Without clearing, the algorithm's logger would keep
the values of earlier iterations and report the largest norm since the start of training. The
value is logged as a Python float: the learner logs in tensor mode, and for 0-d torch tensors
``Stats`` returns the first logged value instead of reducing.
"""

from typing import Any, Dict, Optional

from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.utils.annotations import override
from ray.rllib.utils.typing import ModuleID, ParamDict


def global_norm_key(optimizer_name: str) -> str:
    """
    Returns the key under which RLlib logs a module's global gradient norm of one optimizer.

    Args:
        optimizer_name (str): Optimizer name (RLlib's default is ``"default_optimizer"``).

    Returns:
        key (str): For example ``"gradients_default_optimizer_global_norm"``.
    """

    return f"gradients_{optimizer_name}_global_norm"

def global_norm_max_key(optimizer_name: str) -> str:
    """
    Returns the key of the largest global gradient norm of an iteration's minibatch updates.

    Args:
        optimizer_name (str): Optimizer name (RLlib's default is ``"default_optimizer"``).

    Returns:
        key (str): For example ``"gradients_default_optimizer_global_norm_max"``.
    """

    return f"{global_norm_key(optimizer_name)}_max"


class BasePPOTorchLearner(PPOTorchLearner):
    """PPO learner that also logs the largest global gradient norm of each iteration.

    Training is unchanged: the gradients pass through RLlib's postprocessing (clipping by
    ``grad_clip`` and ``grad_clip_by``) as before, and the norm is read from the value RLlib
    logs there. A norm is only logged when RLlib logs one, i.e. when ``grad_clip`` is set and
    ``grad_clip_by`` is ``"global_norm"`` (the default), or when ``log_gradients`` is on.
    The hysteretic and reward-decomposition learners extend this class.
    """

    @override(PPOTorchLearner)
    def postprocess_gradients_for_module(
        self,
        *,
        module_id: ModuleID,
        config: Optional[Any] = None,
        module_gradients_dict: ParamDict,
    ) -> ParamDict:
        """
        Postprocesses one module's gradients like RLlib, then logs the running maximum of the
        global gradient norm that RLlib logged for this minibatch.

        Args:
            module_id (ModuleID): Module whose gradients are postprocessed.
            config (Optional[Any]): The module's algorithm config.
            module_gradients_dict (ParamDict): The module's gradients.

        Returns:
            postprocessed_grads (ParamDict): The gradients as RLlib postprocessed them.
        """

        # Clip (and log the norm of) the gradients as RLlib does
        postprocessed_grads: Dict[Any, Any] = super().postprocess_gradients_for_module(
            module_id=module_id,
            config=config,
            module_gradients_dict=module_gradients_dict,
        )

        # Log this minibatch's norm into the iteration's maximum (a float, see the module docstring)
        for optimizer_name, _ in self.get_optimizers_for_module(module_id):
            norm_key = (module_id, global_norm_key(optimizer_name))
            if norm_key not in self.metrics:
                continue
            self.metrics.log_value(
                (module_id, global_norm_max_key(optimizer_name)),
                float(self.metrics.peek(norm_key)),
                reduce="max",
                clear_on_reduce=True,
            )

        return postprocessed_grads
