from pathlib import Path

import torch

from kinegen.core.config.atlas import AtlasRoutes
from kinegen.core.mdp.lib.curriculum import MapTerrainLevels
from kinegen.core.mdp.managers.curriculum import CurriculumStep
from kinegen.tasks.phantomx import PHANTOMX_ROUGH_TASK_ID
from kinegen.tasks.phantomx.commands import PhantomXVelocityCommandSource
from kinegen.tasks.phantomx.config import PHANTOMX_FEET
from kinegen.tasks.phantomx.env_cfg import (
    PHANTOMX_POSE_FIELD,
    build_phantomx_walk_cfg,
    create_phantomx_rough_task_config,
)
from kinegen.tasks.phantomx.mdp_terms import FootParticipation, foot_slip
from kinegen.tasks.registry import create_default_registry
from tests.python.builders import build_phantomx_robot_spec, build_step_context


def test_rough_samples_slow_straight_commands_and_turns() -> None:
    source = PhantomXVelocityCommandSource(
        config=create_phantomx_rough_task_config(), batch_size=1024, device="cpu", run_seed=42, sample_straight=True
    ).with_batch_size(128)
    pose = torch.zeros(128, 7)
    pose[:, 6] = 1
    state = {PHANTOMX_POSE_FIELD: pose}
    source.reset(post_reset_state=state)
    source.update(state)
    velocity = source.current()["velocity"]
    straight = (velocity[:, 1:] == 0).all(dim=1)
    assert (velocity[straight, 0] <= 0.2).any()
    assert (velocity[straight, 0] >= 0.4).any()
    assert (velocity[:, 2] < 0).any() and (velocity[:, 2] > 0).any()


def test_rough_uses_full_atlas() -> None:
    reg = create_default_registry().resolve(PHANTOMX_ROUGH_TASK_ID)
    worker = reg.worker_config_factory()
    routes = AtlasRoutes.from_worker(worker)
    assert routes and routes.rows == 10 and set(routes.columns) == set(range(20))
    assert worker.slot_count == 1024 and worker.decimation == (4, 4)
    assert reg.session_config.map_path == "/Game/Go2Rough/L_Go2Rough"


def _levels(seed: int) -> MapTerrainLevels:
    return MapTerrainLevels(
        num_envs=6,
        seed=seed,
        num_levels=10,
        terrain_size_x=8.0,
        max_episode_length_s=20.0,
        pose_field="robot.body.base_link.body_pose",
        max_init_terrain_level=5,
    )


def test_rough_progression_and_resume() -> None:
    term = _levels(42)
    state = dict(term.state_dict())
    state["levels"] = [3] * 6
    term.load_state_dict(state)
    step = CurriculumStep(
        transition_state={
            "robot.body.base_link.body_pose": torch.tensor(
                [[3.0, 3.0], [1.0, 0.0], [3.98, 0.0], [4.1, 0.0], [0.0, 0.0], [3.0, 0.0]]
            )
        },
        metrics={},
        state_valid=torch.tensor([True] * 4 + [False, True]),
        terminated=torch.tensor([False, False, False, True, True, False]),
        truncated=torch.tensor([True, True, True, False, False, True]),
        episode_lengths=torch.ones(6, dtype=torch.long),
        transition_dt=0.02,
        command_velocity=torch.tensor([[0.25, 0.0]] * 6),
    )
    term.update(step)
    assert term.levels().tolist() == [4, 2, 3, 4, 3, 3]
    resumed = _levels(7)
    resumed.load_state_dict(term.state_dict())
    assert torch.equal(resumed.levels(), term.levels())


def test_height_map_grid_order_and_units() -> None:
    from kinegen.core.inputs import HeightMap

    grid = HeightMap()
    xy = grid.offsets()
    assert len(xy) == 187
    assert xy[0] == (-0.8, -0.5) and xy[16] == (0.8, -0.5)
    assert xy[93] == (0.0, 0.0) and xy[-1] == (0.8, 0.5)
    scan = grid.resolve("scan")
    assert scan.fields[0].shape == (187,)
    assert scan.spec.parameters["alignment"] == "yaw"
    assert scan.spec.parameters["output"] == "clearance"
    assert HeightMap(size=(0.4, 0.2), resolution=0.2).resolve("small").fields[0].shape == (6,)


def test_static_height_map_matches_yaw_and_preserves_misses() -> None:
    import numpy as np

    from kinegen.core.inputs import HeightMap

    raster = np.zeros((2, 5, 5), dtype=np.float32)
    raster[1, :, 2] = np.arange(5) * 0.1
    poses = np.array(
        [[0.0, 0.0, 0.5, 0.0, 0.0, 0.70710678, 0.70710678], [0.2, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32
    )
    grid = HeightMap(size=(0.2, 0.0))
    scan, valid = grid.sample_local(raster, np.array([1, 0], dtype=np.int64), poses, cell_size_m=0.1, offset_m=0.1)
    np.testing.assert_allclose(scan[0], [0.3, 0.2, 0.1], atol=1e-6)
    assert valid.tolist() == [[True, True, True], [True, True, False]]
    assert np.isnan(scan[1, 2])


def test_rough_rewards() -> None:
    spec = build_phantomx_robot_spec(Path(__file__).resolve().parents[3] / "src/kinegen/configs/phantomx/flat.yaml")
    cfg = build_phantomx_walk_cfg(create_phantomx_rough_task_config(), spec, height_field="height_map")
    assert set(cfg.rewards.terms) == {
        "track_lin_vel_xy",
        "track_ang_vel_z",
        "lin_vel_z_l2",
        "ang_vel_xy_l2",
        "flat_orientation_l2",
        "action_rate_l2",
        "foot_slip",
        "foot_participation",
    }
    assert all(term.weight for term in cfg.rewards.terms.values())


def test_foot_participation_allows_swing_and_resets_each_robot_independently() -> None:
    term = FootParticipation()
    state = {f"robot.body.{foot}.contact": torch.ones(2) for foot in PHANTOMX_FEET}
    state[f"robot.body.{PHANTOMX_FEET[0]}.contact"].zero_()
    ctx = build_step_context(rows=2, raw_state=state, transition_state=state, transition_dt=0.02)
    for _ in range(10):
        torch.testing.assert_close(term(ctx), torch.zeros(2))
    for _ in range(100):
        term(ctx)
    term.reset(torch.tensor([True, False]))
    torch.testing.assert_close(term(ctx), torch.tensor([0.0, 1.0]), atol=0.01, rtol=0)


def test_rough_foot_slip_only_counts_continuous_support() -> None:
    before = {}
    for foot in PHANTOMX_FEET:
        before[f"robot.body.{foot}.body_pose"] = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(5, 1)
        before[f"robot.body.{foot}.contact"] = torch.zeros(5, 1)
    before["robot.body.tibia_rf.contact"][:, 0] = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    after = {k: v.clone() for k, v in before.items()}
    after["robot.body.tibia_rf.contact"][:, 0] = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0])
    after["robot.body.tibia_rf.body_pose"][:4, 0] = 0.01
    after["robot.body.tibia_rf.body_pose"][4, 5:] = torch.tensor([1.0, 0.0])
    ctx = build_step_context(rows=5, raw_state=before, transition_state=after, transition_dt=0.02)
    torch.testing.assert_close(foot_slip(ctx), torch.tensor([0.5, 0.0, 0.0, 0.0, 0.8]))
