import argparse
from argparse import Namespace

# Single source of truth for CLI / runtime defaults
DEFAULT_EVAL_SEED: int = 123
DEFAULT_ROOT_SEED: int = 42
DEFAULT_EVAL_EPISODES: int = 100


def parse_args():
    """
    Parses command line arguments.
    
    Returns:
        args (Namespace): Parsed command line arguments
    """
    
    # Create parser
    parser = argparse.ArgumentParser(description="Run MARL-SC experiments")

    # ----- Experiment type arg -----
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "tune", "evaluate", "seed-eval", "transfer-eval"],
        required=True,
        help="Experiment mode: 'single' for training, 'tune' for hyperparameter search, "
             "'evaluate' for evaluation, 'seed-eval' for multi-seed evaluation, "
             "'transfer-eval' for evaluating trained weights on another environment "
             "(e.g. a larger catalogue) without training"
    )

    # ----- Config paths args -----
    parser.add_argument(
        "--env-config",
        type=str,
        help="Path to environment config YAML. Required for new single/tune runs; "
             "optional when resuming (loaded from saved experiment state)"
    )
    parser.add_argument(
        "--algorithm-config",
        type=str,
        help="Path to algorithm config YAML. Required for new single/tune runs; "
             "optional when resuming (loaded from saved experiment state)"
    )
    
    # ----- Output-related args -----
    parser.add_argument(
        "--storage-dir",
        type=str,
        default="./experiment_outputs",
        help="Root directory for experiment outputs (experiment folders are created inside)"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        help="Experiment name (used in folder structure). If not provided, auto-generated."
    )
    
    # ----- WandB args -----
    parser.add_argument(
        "--wandb-project",
        type=str,
        help="WandB project name"
    )
    parser.add_argument(
        "--wandb-name",
        type=str,
        help="WandB run name (for single mode)"
    )
    
    # ----- Resource-related args -----
    parser.add_argument(
        "--num-cpus",
        type=int,
        help="Number of CPUs per trial (tune mode)"
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=0,
        help="Number of GPUs per trial (tune mode)"
    )
    parser.add_argument(
        "--num-cpus-per-env-runner",
        type=int,
        help="Number of CPUs per environment runner (tune mode)"
    )
    
    # ----- Other experiment-related args -----
    parser.add_argument(
        "--root-seed",
        type=int,
        help="Root seed for reproducibility. Split into independent train_seed and eval_seed internally."
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        help="Resume from a previous run. "
             "In single mode: path to a checkpoint directory. "
             "In tune mode: experiment name"
    )

    # ----- Tune-specific args -----
    parser.add_argument(
        "--tune-config",
        type=str,
        help="Path to tune config YAML (required for new tune experiments)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of trials for tune mode (required for new tune experiments)"
    )

    # ----- Evaluation-specific args -----
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        help="Path to checkpoint directory for evaluation. Mutually exclusive with --experiment-name."
    )
    parser.add_argument(
        "--checkpoint-number",
        type=str,
        help="Checkpoint identifier to evaluate (e.g. '50' for checkpoint_50, "
             "'000000' for checkpoint_000000). "
             "Only used with --experiment-name. If omitted, defaults to checkpoint_final "
             "(falls back to checkpoint_best if checkpoint_final does not exist)."
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        help="Evaluate mode: number of rollout episodes. Seed-eval mode: if "
             "--intra-eval-episodes / --final-eval-episodes are omitted, sets "
             "both intra-training and final benchmark episode counts; otherwise "
             "ignored for those dimensions."
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Generate visualization plots from manual rollout (evaluate mode only)"
    )

    # ----- Transfer evaluation args -----
    parser.add_argument(
        "--weights-path",
        type=str,
        help="Transfer-eval mode: module_weights.pt of the source run. Its algorithm config is "
             "the algorithm_config.yaml next to it unless --algorithm-config is given; "
             "--env-config is the target environment. --root-seed sets the evaluation "
             f"episodes (default {DEFAULT_EVAL_SEED}, the seed evaluations' eval seed) and "
             f"--eval-episodes their number (default {DEFAULT_EVAL_EPISODES}); results go to "
             "<storage-dir>/<experiment-name>/eval_results_transfer.yaml."
    )

    # ----- Seed evaluation args -----
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Number of seeds for seed evaluation (default: 5)"
    )
    parser.add_argument(
        "--tune-name",
        type=str,
        help="Name of a completed tune experiment for seed evaluation from tune results"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top trials to save (tune mode) or evaluate (seed-eval mode). Default: 10"
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=None,
        help="Fixed root seed for final (benchmark) evaluation that follows "
             "training and for intra-training evaluation to achieve paired comparison. "
             "Only valid for 'tune', 'seed-eval', and 'single' modes. Not allowed "
             "for 'evaluate' mode (use --root-seed instead). "
             f"Defaults to {DEFAULT_EVAL_SEED} in 'tune' and 'seed-eval' modes; "
             "defaults to None in 'single' mode (per-run derived eval). "
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="Override number of training iterations (seed-eval mode)"
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=None,
        help="Override the algorithm config's intra-training eval interval "
             "(seed-eval mode). Pair with --intra-eval-episodes (or --eval-episodes) "
             "to override num_eval_episodes for intra-training eval."
    )
    parser.add_argument(
        "--intra-eval-episodes",
        type=int,
        default=None,
        help="Seed-eval mode: intra-training evaluation episodes "
             f"(algorithm.shared.num_eval_episodes). Default: --eval-episodes if set, "
             f"else {DEFAULT_EVAL_EPISODES}."
    )
    parser.add_argument(
        "--final-eval-episodes",
        type=int,
        default=None,
        help="Seed-eval mode: post-training benchmark episodes. Default: "
             f"--eval-episodes if set, else {DEFAULT_EVAL_EPISODES}."
    )

    # Parse arguments
    args = parser.parse_args()

    return validate_args(args)

def validate_args(args: Namespace):
    """
    Validates parsed command line arguments.
    
    Args:
        args (Namespace): Parsed command line arguments
    
    Returns:
        args (Namespace): Validated command line arguments
    """

    # Determine whether this is a resume run
    is_resume = args.resume_from is not None
    is_tune_resume = args.mode == "tune" and is_resume

    # Validate that 'eval-seed' is not used with modes 'evaluate' and 'transfer-eval' where the
    # eval seed is set directly via 'root-seed'. It is allowed in mode 'single'
    # since the parallel seed-eval SLURM path invokes per-seed workers with mode 'single'.
    if args.eval_seed is not None and args.mode in ("evaluate", "transfer-eval"):
        raise ValueError(
            f"--eval-seed is not valid for --mode {args.mode}. "
            f"Use --root-seed to control the eval episode set."
        )

    # Validate that 'weights-path' is only used with mode 'transfer-eval'
    if args.weights_path is not None and args.mode != "transfer-eval":
        raise ValueError("--weights-path is only valid for --mode transfer-eval")

    # Set default eval_seed in tune / seed-eval modes. Tune resume keeps None so
    # resume_tune_experiment can recover the value stored in params.json.
    if args.eval_seed is None and args.mode in ("tune", "seed-eval") and not is_tune_resume:
        args.eval_seed = DEFAULT_EVAL_SEED

    # ----- Validate required args per mode -----
    # Mode 'single' requires environment and algorithm config
    if args.mode == "single":
        if not is_resume:
            if not args.env_config:
                raise ValueError("--env-config is required for new single runs")
            if not args.algorithm_config:
                raise ValueError("--algorithm-config is required for new single runs")
    # Mode 'tune' requires environment, algorithm, and tune config, and number of samples
    elif args.mode == "tune":
        if not is_resume:
            if not args.env_config:
                raise ValueError("--env-config is required for new tune experiments")
            if not args.algorithm_config:
                raise ValueError("--algorithm-config is required for new tune experiments")
            if not args.tune_config:
                raise ValueError("--tune-config is required for new tune experiments")
            if args.num_samples is None:
                raise ValueError("--num-samples is required for new tune experiments")
    # Mode 'evaluate' requires checkpoint directory or experiment name
    elif args.mode == "evaluate":
        if args.checkpoint_dir and args.experiment_name:
            raise ValueError(
                "Cannot specify both --checkpoint-dir and --experiment-name. "
                "Use one or the other."
            )
        if not args.checkpoint_dir and not args.experiment_name:
            raise ValueError(
                "For evaluate mode, either --checkpoint-dir or --experiment-name "
                "(with optional --checkpoint-number) must be specified."
            )
        if args.checkpoint_number is not None and not args.experiment_name:
            raise ValueError(
                "--checkpoint-number can only be used with --experiment-name, "
                "not with --checkpoint-dir (which already points to a specific checkpoint)."
            )

     # Mode 'seed-eval' requires either tune-name or 
     # (experiment-name (+ optional env-config & algorithm-config))
    elif args.mode == "seed-eval":
        has_tune = args.tune_name is not None
        has_name = args.experiment_name is not None
        has_env = args.env_config is not None
        has_algo = args.algorithm_config is not None
        if has_tune and (has_name or has_env or has_algo):
            raise ValueError(
                "Cannot combine --tune-name with --experiment-name / "
                "--env-config / --algorithm-config. Use one or the other."
            )
        if not has_tune and not has_name:
            raise ValueError(
                "For seed-eval mode, provide either --tune-name (tune sub-case) "
                "or --experiment-name (single sub-case, with optional "
                "--env-config + --algorithm-config to seed-eval a fresh config)."
            )
        if has_env != has_algo:
            raise ValueError(
                "--env-config and --algorithm-config must be provided together "
                "(or both omitted to resolve them from the saved experiment dir)."
            )

    # Mode 'transfer-eval' requires the source weights, the target environment and an output name
    elif args.mode == "transfer-eval":
        if not args.weights_path:
            raise ValueError("--weights-path is required for transfer-eval")
        if not args.env_config:
            raise ValueError("--env-config (the target environment) is required for transfer-eval")
        if not args.experiment_name:
            raise ValueError("--experiment-name is required for transfer-eval")

    return args