"""
Tests for ``scripts/prune_outputs.py``: what it deletes and keeps for finished and running tunes,
finished and killed seed runs in the tune and the single-mode layout, and the queue guard of
``--repair``.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prune_outputs.py"
SPEC = importlib.util.spec_from_file_location("prune_outputs", SCRIPT)
prune = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prune)

SEED_EVAL = "P2_Done/seed_evaluation/01_trainable_aa_1"


def make_checkpoint(path: Path, broken: bool = False) -> Path:
    """A checkpoint with two pickles (complete ones end with the pickle stop byte) and a JSON file."""

    path.mkdir(parents=True)
    (path / "state.pkl").write_bytes(b"\x80\x04K" if broken else b"\x80\x04K\x01.")
    (path / "module.pkl").write_bytes(b"\x80\x04K\x02.")
    (path / "meta.json").write_text("{}")
    return path

def make_run(run: Path, checkpoints=(), finished=False, logged=0, broken=()) -> Path:
    """A seed run with periodic checkpoints, iterations 1..logged in its metrics, maybe finished."""

    run.mkdir(parents=True)
    for it in checkpoints:
        make_checkpoint(run / f"checkpoint_{it}", broken=it in broken)
    if finished:
        make_checkpoint(run / "checkpoint_best")
        make_checkpoint(run / "checkpoint_final")
        (run / "module_weights.pt").write_bytes(b"w")
        (run / "eval_results_final.yaml").write_text("episode_return_mean: -410.5\n")
    entries = [{"iteration": i, "train_return": -1.0} for i in range(1, logged + 1)]
    (run / "training_metrics.yaml").write_text(yaml.safe_dump(entries))
    return run

@pytest.fixture
def paper(tmp_path):
    """A finished tune with seed runs, a running tune, a single-mode and a baseline evaluation."""

    root = tmp_path / "Paper"
    trial = root / "P2_Done" / "trainable_aa_1_x=1"
    make_checkpoint(trial / "checkpoint_best")
    make_checkpoint(trial / "checkpoint_final")
    (trial / "params.json").write_text("{}")
    (root / "P2_Done" / "best_trial_results.yaml").write_text("top_k_trials: []\n")
    make_run(root / SEED_EVAL / "01_trainable_aa_1_Seed100", checkpoints=(100, 200), finished=True, logged=300)
    make_run(root / SEED_EVAL / "01_trainable_aa_1_Seed200", checkpoints=(100, 200), logged=250, broken=(200,))
    make_run(root / SEED_EVAL / "01_trainable_aa_1_Seed300", logged=40)
    make_checkpoint(root / "P2_Running" / "trainable_bb_2_x=2" / "checkpoint_best")
    make_run(root / "P2C_Single" / "seed_evaluation" / "P2C_Single_Seed100", checkpoints=(50,), finished=True,
             logged=300)
    baseline = root / "Baselines_B" / "seed_evaluation" / "BSPerSKU" / "BSPerSKU_Seed100"
    baseline.mkdir(parents=True)
    (baseline / "eval_results_final.yaml").write_text("episode_return_mean: -400.0\n")
    return root

def checkpoints(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("checkpoint_*") if p.is_dir())

def fake_squeue(stdout: str):
    def run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")
    return run


def test_dry_run_changes_nothing(paper, capsys):
    """Without --delete only the plan is printed."""

    before = checkpoints(paper)
    prune.main(["--root", str(paper)])
    out = capsys.readouterr().out

    assert checkpoints(paper) == before
    assert "Would delete 7 unused checkpoint folders" in out
    assert "resume   " in out and "from checkpoint_100 (--repair deletes checkpoint_200)" in out
    assert "restart  " in out and "Baselines_B" not in out

def test_delete_keeps_final_checkpoints_and_unfinished_work(paper):
    """--delete removes finished tunes' trial checkpoints and finished runs' periodic and best ones."""

    prune.main(["--root", str(paper), "--delete"])

    assert checkpoints(paper) == sorted([
        f"{SEED_EVAL}/01_trainable_aa_1_Seed100/checkpoint_final",
        f"{SEED_EVAL}/01_trainable_aa_1_Seed200/checkpoint_100",
        f"{SEED_EVAL}/01_trainable_aa_1_Seed200/checkpoint_200",
        "P2C_Single/seed_evaluation/P2C_Single_Seed100/checkpoint_final",
        "P2_Running/trainable_bb_2_x=2/checkpoint_best",
    ])
    assert (paper / SEED_EVAL / "01_trainable_aa_1_Seed100" / "module_weights.pt").exists()
    assert (paper / SEED_EVAL / "01_trainable_aa_1_Seed300").is_dir()
    assert (paper / "P2_Done" / "trainable_aa_1_x=1" / "params.json").exists()

def test_repair_readies_killed_runs_when_the_queue_is_empty(paper, monkeypatch):
    """A killed run keeps its newest intact checkpoint; a run without one is deleted."""

    monkeypatch.setattr(prune.subprocess, "run", fake_squeue("CLUSTER: serial\n"))
    prune.main(["--root", str(paper), "--delete", "--repair"])

    remaining = checkpoints(paper)
    assert f"{SEED_EVAL}/01_trainable_aa_1_Seed200/checkpoint_100" in remaining
    assert f"{SEED_EVAL}/01_trainable_aa_1_Seed200/checkpoint_200" not in remaining
    assert not (paper / SEED_EVAL / "01_trainable_aa_1_Seed300").exists()

@pytest.mark.parametrize("queue", [fake_squeue("CLUSTER: serial\n5763741\n"), None])
def test_repair_refuses_while_jobs_are_queued_or_squeue_fails(paper, monkeypatch, queue):
    """--repair changes nothing while a seed evaluation job is queued or the queue cannot be read."""

    def no_squeue(*args, **kwargs):
        raise FileNotFoundError("squeue")

    monkeypatch.setattr(prune.subprocess, "run", queue or no_squeue)
    before = checkpoints(paper)
    with pytest.raises(SystemExit):
        prune.main(["--root", str(paper), "--delete", "--repair"])
    assert checkpoints(paper) == before
