"""Utilities for exporting and loading RLModule weights across training runs.

Used to warm-start a new training run from the weights of a previously trained
policy (``algorithm_specific.warmstart_weights_path``), and by the transfer
evaluation (``--mode transfer-eval``), which runs a trained policy on another
environment without training.  Shape mismatches are handled automatically:
parameters whose shapes match are transferred while incompatible parameters are
kept at their (random) initialisation.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

# State-dict prefix of the value network. Every other parameter of an ``ActorCriticRLModule``
# (actor, log-std, mu/sigma head, shared layers) decides the actions.
CRITIC_PREFIX = "critic."


def export_module_weights(trainer: Any, policy_id: str, output_path: str) -> None:
    """
    Saves an RLModule's ``state_dict`` to a ``.pt`` file.

    Args:
        trainer (Any): Built RLlib Algorithm instance (``PPO``, etc.).
        policy_id (str): Module / policy identifier (e.g. ``"shared_policy"``).
        output_path (str): Destination file path (should end in ``.pt``).
    """

    # Get the module from the trainer
    module = trainer.get_module(module_id=policy_id)

    # Create the parent directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save the state dict to the output path and print confirmation
    torch.save(module.state_dict(), output_path)
    print(f"[WARMSTART] Exported weights for '{policy_id}' → {output_path}")


def load_module_weights(
    trainer: Any,
    policy_id: str,
    weights_path: str,
) -> Dict[str, List[str]]:
    """
    Loads weights into an RLModule from a ``.pt`` file.

    Automatically compares parameter shapes between the source file and the
    target module.  Matching parameters are copied; mismatched or missing
    parameters are left at their current (random) values and logged.

    The weights go into the learner's module, the one that trains and the one
    ``Algorithm.evaluate()`` copies to the evaluation env runners when there are
    no remote env runners. They are then copied to every env runner, for
    training and for evaluation. (RLlib's ``Algorithm.get_module`` returns the
    local env runner's copy, which the next sync from the learner overwrites.)

    Args:
        trainer: Built RLlib Algorithm instance.
        policy_id: Module / policy identifier.
        weights_path: Path to a ``.pt`` file produced by
            :func:`export_module_weights`.

    Returns:
        loaded_dict (Dict[str, List[str]]): Dictionary with ``"loaded"`` and ``"skipped"`` keys.  ``"loaded"``
        lists the parameter names that were successfully transferred.
        ``"skipped"`` lists ``(name, reason)`` tuples for parameters that
        could not be transferred.
    """

    # Get the learner's weights of the module (i.e., the weights with dimensions from the current
    # training run, as numpy arrays)
    learner_group = trainer.learner_group
    target_state = learner_group.get_weights(module_ids=[policy_id])[policy_id]

    # Get the source state from the file (i.e., the weights with dimensions from the previous training run)
    source_state: Dict[str, torch.Tensor] = torch.load(
        weights_path, map_location="cpu", weights_only=True,
    )

    # Initialize lists to store loaded and skipped parameters
    loaded: List[str] = []
    skipped: List[Tuple[str, str]] = []

    # Iterate over the source state and compare the shapes of the parameters
    for key, param in source_state.items():

        # If the parameter is not in the target state, add it to the skipped list
        if key not in target_state:
            skipped.append((key, "missing in target"))
        # If the parameter is in the target state but has a different shape, add it to the skipped list
        elif tuple(param.shape) != np.shape(target_state[key]):
            skipped.append(
                (key, f"shape mismatch: {list(param.shape)} vs {list(np.shape(target_state[key]))}")
            )
        # If the parameter is in the target state and has the same shape, copy the parameter to the target state
        else:
            target_state[key] = param.numpy()
            loaded.append(key)

    # Load the target state into the learner's module, then copy it to every env runner
    learner_group.set_weights({policy_id: target_state})
    for env_runner_group in (trainer.env_runner_group, trainer.eval_env_runner_group):
        if env_runner_group is not None:
            env_runner_group.sync_weights(
                from_worker_or_learner_group=learner_group, inference_only=True,
            )

    # Print results
    if skipped:
        print(
            f"[WARMSTART] Partial load for '{policy_id}': "
            f"{len(loaded)} params loaded, {len(skipped)} skipped"
        )
        for key, reason in skipped:
            print(f"  - {key}: {reason}")
    else:
        print(
            f"[WARMSTART] Full load for '{policy_id}': "
            f"all {len(loaded)} params loaded from {weights_path}"
        )

    # Return the loaded and skipped parameters
    loaded_dict = {"loaded": loaded, "skipped": skipped}

    return loaded_dict


def actor_transfer_problems(
    source_state: Mapping[str, Any],
    target_state: Mapping[str, Any],
) -> List[str]:
    """
    Lists the parameters that decide the actions (every parameter outside
    ``critic.*``) and do not hold the source value in the target module. An
    empty list means the target acts exactly like the source; the critic may
    differ, it is not used to act.

    Args:
        source_state (Mapping[str, Any]): Source state dict (tensors or arrays),
            e.g. a ``module_weights.pt``.
        target_state (Mapping[str, Any]): State dict of the target module after
            loading, e.g. ``learner_group.get_weights()[policy_id]``.

    Returns:
        problems (List[str]): One ``"<name>: <reason>"`` line per parameter that
            is missing on one side, has another shape or holds another value.
    """

    problems: List[str] = []
    for key in sorted(set(source_state) | set(target_state)):
        if key.startswith(CRITIC_PREFIX):
            continue
        if key not in source_state:
            problems.append(f"{key}: not in the source weights")
            continue
        if key not in target_state:
            problems.append(f"{key}: not in the target module")
            continue
        source = np.asarray(source_state[key])
        target = np.asarray(target_state[key])
        if source.shape != target.shape:
            problems.append(f"{key}: shape {list(source.shape)} in the source, {list(target.shape)} in the target")
        elif not np.array_equal(source, target):
            problems.append(f"{key}: holds another value than the source")

    return problems
