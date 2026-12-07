"""
Frees disk space in an experiment folder by deleting checkpoints that no run reads again.
Run it from the repository root (on LRZ: ``cd ~/projects/marl-sc``):

    python scripts/prune_outputs.py                     dry run: shows what would go and its size
    python scripts/prune_outputs.py --delete            deletes it
    python scripts/prune_outputs.py --delete --repair   also readies killed seed runs (see below)
    python scripts/prune_outputs.py --root <folder>     another folder (default experiment_outputs/Paper)

``--delete`` removes
  - every ``checkpoint_*`` folder of a tune trial once its tune has finished (the tune folder has
    ``best_trial_results.yaml``): seed evaluations retrain from the trial's saved configs;
  - ``checkpoint_<N>`` and ``checkpoint_best`` of every finished seed run (its
    ``eval_results_final.yaml`` holds a numeric ``episode_return_mean``): the final evaluation
    reads only ``checkpoint_final``.
It keeps ``checkpoint_final``, ``module_weights.pt`` and every result file, and it never touches an
unfinished seed run or the trials of a running tune, so it is safe while other jobs run.

``--delete --repair`` also readies unfinished seed runs for a relaunch, but only while no seed
evaluation job is queued or running: a run resumes from its newest intact ``checkpoint_<N>`` that
``training_metrics.yaml`` covers (newer, damaged checkpoints are deleted); a run without one is
deleted so that it starts over. Use it after a crash, e.g. when the disk quota ran full.

Seed runs are found in both layouts of ``scripts/run_seed_evaluation.sh``: tune mode
(``<experiment>/seed_evaluation/<config>/<config>_Seed<N>``) and single mode
(``<experiment>/seed_evaluation/<name>_Seed<N>``).
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

SEED_RUN = re.compile(r".+_Seed\d+")
PERIODIC = re.compile(r"checkpoint_\d+")
SEED_EVAL_JOB = "marl-seed-eval"


def files(path: Path) -> List[Path]:
    """Every file below ``path``."""
    return [f for f in path.rglob("*") if f.is_file()]

def size(paths: List[Path]) -> int:
    """Total size in bytes of the files below ``paths``."""
    return sum(f.stat().st_size for path in paths for f in files(path))

def iteration(checkpoint: Path) -> int:
    """Training iteration of a periodic ``checkpoint_<N>`` folder."""
    return int(checkpoint.name.split("_", 1)[1])

def is_finished(run: Path) -> bool:
    """A seed run is finished once its final evaluation holds a numeric return."""
    try:
        data = yaml.safe_load((run / "eval_results_final.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and isinstance(data.get("episode_return_mean"), (int, float))

def is_intact(checkpoint: Path, n_files: int) -> bool:
    """All files are there, every pickle ends with its stop byte and every JSON file parses."""
    try:
        for f in files(checkpoint):
            if f.suffix == ".pkl":
                with open(f, "rb") as handle:
                    handle.seek(-1, 2)
                    if handle.read(1) != b".":
                        return False
            elif f.suffix == ".json":
                json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return len(files(checkpoint)) == n_files

def logged_iterations(run: Path) -> int:
    """The largest k such that iterations 1..k are all in ``training_metrics.yaml``."""
    try:
        entries = yaml.safe_load((run / "training_metrics.yaml").read_text(encoding="utf-8")) or []
        done = {entry.get("iteration") for entry in entries if isinstance(entry, dict)}
    except (OSError, yaml.YAMLError, TypeError, AttributeError):
        return 0
    k = 0
    while k + 1 in done:
        k += 1
    return k

def seed_runs(experiment: Path) -> List[Path]:
    """Seed runs of an experiment, in the tune and in the single-mode layout."""
    candidates = [*experiment.glob("seed_evaluation/*"), *experiment.glob("seed_evaluation/*/*")]
    return sorted(run for run in candidates if run.is_dir() and SEED_RUN.fullmatch(run.name))

def plan(root: Path) -> Tuple[List[Path], List[Path], int, List[str], List[str]]:
    """
    Decides what to delete under ``root``.

    Returns:
        unused (List[Path]): Checkpoint folders no run reads again (``--delete``).
        repairs (List[Path]): Folders ``--repair`` deletes so that killed runs resume or restart.
        unused_bytes (int): Size of ``unused``.
        lines (List[str]): One line per experiment with something to delete or unfinished work.
        notes (List[str]): One line per unfinished seed run.
    """

    unused, repairs, lines, notes = [], [], [], []
    unused_bytes = 0
    for experiment in sorted(p for p in root.iterdir() if p.is_dir()):
        # Tune trials: all their checkpoints, once the tune has finished
        trials = [t for t in experiment.glob("trainable_*") if t.is_dir()]
        tune_done = (experiment / "best_trial_results.yaml").exists()
        unused_here = [c for t in trials for c in t.glob("checkpoint_*") if c.is_dir()] if tune_done else []

        # Seed runs: the periodic and the best checkpoint of every finished run
        runs = seed_runs(experiment)
        reference = [len(files(r / "checkpoint_final")) for r in runs if (r / "checkpoint_final").is_dir()]
        n_done, n_notes = 0, len(notes)
        for run in runs:
            periodic = sorted((c for c in run.glob("checkpoint_*") if c.is_dir() and PERIODIC.fullmatch(c.name)),
                              key=iteration)
            if is_finished(run):
                n_done += 1
                unused_here += periodic + [c for c in [run / "checkpoint_best"] if c.is_dir()]
                continue

            # Unfinished run: newest intact periodic checkpoint that the metrics file covers
            n_files = max(reference + [len(files(c)) for c in periodic], default=0)
            covered = logged_iterations(run)
            resume = next((c for c in reversed(periodic) if iteration(c) <= covered and is_intact(c, n_files)), None)
            if resume is not None:
                newer = [c for c in periodic if iteration(c) > iteration(resume)]
                repairs += newer
                notes.append(f"  resume   {run.relative_to(root)} from {resume.name}"
                             + (f" (--repair deletes {', '.join(c.name for c in newer)})" if newer else ""))
            else:
                repairs.append(run)
                notes.append(f"  restart  {run.relative_to(root)} (no usable checkpoint; --repair deletes the run)")

        # Summarise the experiment if there is something to delete or unfinished work
        bytes_here = size(unused_here)
        unused += unused_here
        unused_bytes += bytes_here
        if unused_here or len(notes) > n_notes or (trials and not tune_done):
            tune = ("" if not trials else
                    f"tune finished, {len(trials)} trials; " if tune_done else
                    f"tune NOT finished ({len(trials)} trials, kept); ")
            lines.append(f"{experiment.name:34s} {tune}seed runs finished {n_done}/{len(runs)}; "
                         f"unused checkpoints {bytes_here / 1e9:.2f} GB")

    return unused, repairs, unused_bytes, lines, notes

def queue_is_empty() -> bool:
    """True if no seed evaluation job is queued or running on any cluster."""
    try:
        out = subprocess.run(
            ["squeue", "-M", "all", "-u", getpass.getuser(), "-h", "-n", SEED_EVAL_JOB, "-o", "%i"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Could not check the queue with squeue ({exc}); --repair needs it.")
    return not [line for line in out.splitlines() if line.strip() and not line.startswith("CLUSTER")]

def main(argv: Optional[List[str]] = None) -> None:
    """Prints what can go and deletes it with ``--delete`` (see the module docstring)."""

    parser = argparse.ArgumentParser(description="Delete checkpoints that no run reads again.")
    parser.add_argument("--root", default="experiment_outputs/Paper", help="folder that holds the experiments")
    parser.add_argument("--delete", action="store_true", help="delete instead of only listing")
    parser.add_argument("--repair", action="store_true", help="with --delete: ready killed seed runs")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        sys.exit(f"No folder {root}: run from the repository root or pass --root.")
    repair = args.delete and args.repair
    if repair and not queue_is_empty():
        sys.exit("Seed evaluation jobs are still queued or running; run --repair once they are gone.")

    unused, repairs, unused_bytes, lines, notes = plan(root)
    print("\n".join(lines) if lines else f"Nothing to delete under {root}.")
    if args.delete:
        for path in unused:
            shutil.rmtree(path)
    print(f"\n{'Deleted' if args.delete else 'Would delete'} {len(unused)} unused checkpoint folders: "
          f"{unused_bytes / 1e9:.1f} GB")
    print(f"Unfinished seed runs: {len(notes)}")
    if notes:
        print("\n".join(notes))
        if repair:
            for path in repairs:
                shutil.rmtree(path)
            print(f"Readied them for a relaunch ({len(repairs)} folders deleted).")
        else:
            print("Nothing was changed for them; --delete --repair readies them once nothing is queued.")


if __name__ == "__main__":
    main()
