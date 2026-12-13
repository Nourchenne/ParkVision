import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pipeline_script", ROOT / "scripts" / "pipeline.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def titles(steps):
    return [command[1:4] for _, command in steps]


def test_full_plan_pulls_fetches_reproduces_and_shows_metrics():
    steps = pipeline.plan(pull=True, champion_present=False)
    assert titles(steps) == [
        ["-m", "dvc", "pull"],
        ["src/models/fetch_champion.py"],
        ["-m", "dvc", "repro"],
        ["-m", "dvc", "metrics"],
    ]
    assert steps[0][1][-1] == "data/raw.dvc"


def test_present_champion_and_no_pull_skip_their_steps():
    steps = pipeline.plan(pull=False, champion_present=True)
    assert titles(steps) == [["-m", "dvc", "repro"], ["-m", "dvc", "metrics"]]


def test_run_stops_at_the_first_failure():
    calls = []

    def runner(command, cwd):
        calls.append(command)
        return SimpleNamespace(returncode=1 if len(calls) == 2 else 0)

    steps = pipeline.plan(pull=True, champion_present=False)
    assert pipeline.run(steps, runner=runner) == 1
    assert len(calls) == 2


def test_run_returns_zero_when_every_step_passes():
    steps = pipeline.plan(pull=False, champion_present=True)
    assert pipeline.run(steps, runner=lambda command, cwd: SimpleNamespace(returncode=0)) == 0
