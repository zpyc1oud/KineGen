import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from kinegen.tasks.registry import create_default_registry
from kinegen.training import build_run_config
from kinegen.training.runner import _prepare_training_task, _run_environment
from scripts.testing.test_runner_support import TestRun
from tests.e2e.support.shared_host import map_overrides
from tests.e2e.support.worker_runner import ue_cmd, uproject

pytestmark = pytest.mark.heavy_memory


@pytest.mark.parametrize(("task_id", "width"), [("KineGen-Go2-Flat", 48), ("KineGen-Go2-Rough", 235)])
def test_go2_chaos(tmp_path: Path, task_id: str, width: int) -> None:
    registry = create_default_registry()
    with map_overrides(None, registry.resolve(task_id).session_config.map_path) as launch:
        config = build_run_config(
            task_id,
            overrides={
                **launch,
                "worker.slot_count": "20",
                "logging.run_directory": str(tmp_path),
                "session.connect_timeout_s": "360",
                "session.request_timeout_s": "360",
                "task.max_episode_duration_s": "0.16",
            },
        )
        task, events = _prepare_training_task(registry, config, None)
        with _run_environment(
            config, registry, task, operation="train", terrain_level=None, event_manager_factory=events
        ) as env:
            obs, _ = env.reset()
            assert obs["policy"].shape == (20, width)
            pose = env.direct_env._current_state.values["robot.body.base.body_pose"]
            torch.testing.assert_close(pose[:, 2], torch.full((20,), 0.4), atol=0.001, rtol=0.0)
            for i in range(9):
                obs, rew, done, extra = env.step(torch.zeros(20, 12))
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
                assert bool(done.any()) == (i == 7)
                assert bool(extra["time_outs"].all()) == (i == 7)


def test_bundled_go2_stops_upright_after_turning_on_stairs(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    project = Path(uproject())
    content = project.parent / "Content"
    atlas = (content / "Go2Rough/L_Go2Rough.atlas").read_text(encoding="utf-8").splitlines()
    ground = next(line.split(",", 2)[2] for line in atlas if line.startswith("4,1,"))
    terrain = "/Game/Go2Rough/L_Go2Rough"
    validation = TestRun(tmp_path, ["Import bundled Go2", "Turn and stop on stairs"], 300)
    report = validation.directory / "stairs.json"
    host = [ue_cmd(), str(project), "-unattended", "-nop4", "-nullrhi", "-nosound", "-nosplash"]
    with TemporaryDirectory(dir=content, prefix="Go2Stairs_") as folder:
        asset = f"-asset=/Game/{Path(folder).name}/DA_Go2"
        imported = validation.run(
            0,
            [
                *host,
                "-run=UERLPolicyImport",
                asset,
                f"-artifact={repo / 'models/Go2-Rough.onnx'}",
                "-robotmesh=/Game/Robots/Go2/SK_Go2.SK_Go2",
                f"-abslog={validation.directory / 'import.log'}",
            ],
        )
        assert imported == 0, validation.directory / "import.log"
        verified = validation.run(
            1,
            [
                *host,
                "-run=UERLPolicyVerify",
                asset,
                "-strict",
                f"-map={terrain}",
                f"-ground={ground}",
                f"-json={report}",
                f"-abslog={validation.directory / 'verify.log'}",
            ],
        )
    assert report.is_file(), validation.directory / "verify.log"
    result = json.loads(report.read_text(encoding="utf-8-sig"))
    assert result["map"] == terrain and result["physics_tier"] == "Ready"
    phases = result["phases"]
    assert [phase["phase_name"] for phase in phases] == ["Stand", "Forward", "Turn", "Stop"]
    assert all(phase["control_steps"] > 0 for phase in phases)
    assert phases[2]["yaw_delta_deg"] >= 8.0, phases[2]["summary"]
    assert phases[3]["max_tilt_deg"] < 60.0, phases[3]["summary"]
    assert verified == 0 and result["passed"], [phase["summary"] for phase in phases]
