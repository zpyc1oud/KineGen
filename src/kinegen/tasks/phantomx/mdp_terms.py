from __future__ import annotations

from collections.abc import Mapping

import torch

from kinegen.core.config.entity import RobotEntityCfg
from kinegen.core.config.robot import RobotSpec
from kinegen.core.direct.robot_action import ROBOT_ACTUATOR_TARGET_FIELD
from kinegen.core.direct.types import StepContext, TerminationResult
from kinegen.core.mdp.lib import metrics as mdp_metrics
from kinegen.core.mdp.lib._cache import body_pose as _cached_body_pose
from kinegen.core.mdp.lib._cache import cached_state_fields as _cached_state_fields
from kinegen.errors import ConfigError
from kinegen.tasks.phantomx.commands import velocity_command_from_latches
from kinegen.tasks.phantomx.config import PHANTOMX_COMMAND_FIELDS, PHANTOMX_FEET, PhantomXTaskConfig


def _foot_xy(state: Mapping[str, torch.Tensor]) -> torch.Tensor:
    poses = torch.stack([state[f"robot.body.{foot}.body_pose"] for foot in PHANTOMX_FEET], dim=1)
    # The contact point lies 2.3 cm along local Y and 15.67 cm along local Z from the tibia origin.
    x, y, z, w = poses[..., 3:].unbind(-1)
    dx = 0.046 * (x * y - w * z) + 0.3134 * (x * z + w * y)
    dy = 0.023 - 0.046 * (x.square() + z.square()) + 0.3134 * (y * z - w * x)
    return poses[..., :2] + torch.stack((dx, dy), dim=-1)


class FootParticipation:
    """Sum per-foot support deficits below 25% duty, allowing short swing phases."""

    def __init__(self) -> None:
        self.duty: torch.Tensor | None = None

    def reset(self, mask: torch.Tensor) -> None:
        if self.duty is None or self.duty.size(0) != mask.numel():
            self.duty = torch.full((mask.numel(), len(PHANTOMX_FEET)), 0.5, device=mask.device)
        else:
            self.duty[mask] = 0.5

    def __call__(self, ctx: StepContext) -> torch.Tensor:
        assert ctx.transition_dt is not None
        support = torch.column_stack(
            [ctx.transition_state[f"robot.body.{foot}.contact"] for foot in PHANTOMX_FEET]
        ).float()
        if self.duty is None:
            self.duty = torch.full_like(support, 0.5)
        alpha = ctx.transition_dt / (0.35 + ctx.transition_dt)
        if ctx.slot_ids is None or ctx._all_slots_contiguous:
            duty = self.duty.lerp_(support, alpha)
        else:
            duty = self.duty[ctx.slot_ids].lerp(support, alpha)
            self.duty[ctx.slot_ids] = duty
        return (1.0 - 4.0 * duty).clamp_min(0).sum(dim=1)


def foot_slip(ctx: StepContext) -> torch.Tensor:
    """Mean horizontal tip speed in m/s over feet in contact at both ends of the step."""
    assert ctx.transition_dt is not None
    contacts = [f"robot.body.{foot}.contact" for foot in PHANTOMX_FEET]
    before = torch.column_stack([ctx.raw_state[key] for key in contacts])
    after = torch.column_stack([ctx.transition_state[key] for key in contacts])
    planted = (before > 0.5) & (after > 0.5)
    delta = _foot_xy(ctx.transition_state) - _foot_xy(ctx.raw_state)
    speed = torch.linalg.vector_norm(delta, dim=-1) / ctx.transition_dt
    return torch.div((speed.clamp_max(0.8) * planted).sum(1), planted.sum(1).clamp_min(1))


PHANTOMX_METRIC_OWNERSHIP: Mapping[str, str] = {
    "phantomx/forward_velocity": "lib",
    "phantomx/lateral_velocity": "lib",
    "phantomx/yaw_rate": "lib",
    "phantomx/body_height": "lib",
    "phantomx/body_clearance": "lib",
    "phantomx/terrain_height_max": "lib",
    "phantomx/terrain_height_min": "lib",
    "phantomx/foot_contact_fraction": "lib",
    "phantomx/base_contact_force": "lib",
    "phantomx/base_contact": "lib",
    "phantomx/upright": "lib",
    "phantomx/displacement": "lib",
    "phantomx/action_clip_fraction": "lib",
    "phantomx/action_rate": "task",
    "phantomx/command_vx": "task",
    "phantomx/command_speed": "task",
    "phantomx/linear_velocity_error": "task",
    "phantomx/yaw_rate_error": "task",
    "phantomx/reset_age_steps": "task",
    "phantomx/reset_event": "task",
    "phantomx/reset_joint_error_max": "task",
    "phantomx/torque_clip_fraction": "task",
    "phantomx/torque_over_limit": "task",
}


def collect_phantomx_metrics(
    ctx: StepContext,
    terminations: TerminationResult,
    *,
    config: PhantomXTaskConfig,
    robot_spec: RobotSpec,
) -> Mapping[str, torch.Tensor | float]:
    del terminations
    spec_assets = _resolve_phantomx_spec_assets(robot_spec)
    entity = spec_assets.base_entity
    feet = spec_assets.feet_entity
    joints = spec_assets.joints_entity

    pose = _cached_body_pose(ctx, entity)
    velocity = mdp_metrics.body_lin_vel_b(ctx, entity=entity)
    angular_velocity = mdp_metrics.body_ang_vel_b(ctx, entity=entity)
    command = _velocity_from_state(ctx.transition_state, pose, config)
    body_height = pose[:, 2]
    clearance = _cached_state_fields(ctx, "transition", entity.body_field_names, "ground_clearance")[:, 0]
    terrain_height = _cached_state_fields(ctx, "transition", entity.body_field_names, "terrain_height")
    terrain_max = terrain_height.amax(dim=1)
    terrain_min = terrain_height.amin(dim=1)
    base_contact_force = _cached_state_fields(ctx, "transition", entity.body_field_names, "contact_force")[:, 0]
    base_contact = base_contact_force > config.base_contact_force_threshold
    foot_contact_fraction = _cached_state_fields(ctx, "transition", feet.body_field_names, "contact").mean(dim=1)
    upright = mdp_metrics.upright_from_pose(pose)
    command_speed = torch.linalg.vector_norm(command[:, :2], dim=1)
    displacement = mdp_metrics.planar_displacement(pose)
    defaults = spec_assets.defaults_tensor(ctx.policy_actions)
    joint_position = _cached_state_fields(ctx, "raw", joints.joint_field_names, "joint_position")
    joint_velocity = _cached_state_fields(ctx, "raw", joints.joint_field_names, "joint_velocity")
    target = ctx.physical_command[ROBOT_ACTUATOR_TARGET_FIELD]
    stiffness, damping, effort_limit = spec_assets.actuator_tensors(joint_position)
    requested_effort = stiffness * (target - joint_position) - damping * joint_velocity
    torque_clip = requested_effort.abs() > effort_limit
    first_step = ctx.episode_steps.eq(1)
    metrics = {
        "phantomx/forward_velocity": velocity[:, 0],
        "phantomx/lateral_velocity": velocity[:, 1],
        "phantomx/command_vx": command[:, 0],
        "phantomx/command_speed": command_speed,
        "phantomx/linear_velocity_error": torch.linalg.vector_norm(velocity[:, :2] - command[:, :2], dim=1),
        "phantomx/yaw_rate": angular_velocity[:, 2],
        "phantomx/yaw_rate_error": (angular_velocity[:, 2] - command[:, 2]).abs(),
        "phantomx/body_height": body_height,
        "phantomx/body_clearance": clearance,
        "phantomx/terrain_height_max": terrain_max,
        "phantomx/terrain_height_min": terrain_min,
        "phantomx/foot_contact_fraction": foot_contact_fraction,
        "phantomx/base_contact_force": base_contact_force,
        "phantomx/base_contact": base_contact.float(),
        "phantomx/upright": upright,
        "phantomx/displacement": displacement,
        "phantomx/reset_age_steps": ctx.episode_steps.to(dtype=torch.float32),
        "phantomx/reset_event": first_step.float(),
        "phantomx/reset_joint_error_max": torch.where(
            first_step,
            (joint_position - defaults).abs().amax(dim=1),
            torch.zeros_like(displacement),
        ),
        "phantomx/action_clip_fraction": mdp_metrics.action_clip_fraction(ctx.policy_actions, clip=config.action_clip),
        "phantomx/torque_clip_fraction": torque_clip.float().mean(dim=1),
        "phantomx/torque_over_limit": torch.relu(requested_effort.abs() - effort_limit).mean(dim=1),
        "phantomx/action_rate": mdp_metrics.action_rate(ctx),
    }
    if metrics.keys() != PHANTOMX_METRIC_OWNERSHIP.keys():
        raise ConfigError(
            "phantomx metric keys drifted from PHANTOMX_METRIC_OWNERSHIP",
            code="CONFIG_OUT_OF_RANGE",
            path="PHANTOMX_METRIC_OWNERSHIP",
        )
    return metrics


def _velocity_from_state(
    state: Mapping[str, torch.Tensor],
    pose: torch.Tensor,
    config: PhantomXTaskConfig,
) -> torch.Tensor:
    if "velocity" in state:
        return state["velocity"].reshape(pose.shape[0], 3)
    missing = [name for name in PHANTOMX_COMMAND_FIELDS if name not in state]
    if missing:
        raise ConfigError(
            f"missing PhantomX command fields {missing!r}",
            code="CONFIG_MISSING_FIELD",
            path="transition_state",
        )
    return velocity_command_from_latches(
        pose=pose,
        initial_linear=state[PHANTOMX_COMMAND_FIELDS[0]].reshape(pose.shape[0], 2),
        heading=state[PHANTOMX_COMMAND_FIELDS[1]].reshape(pose.shape[0], 1),
        post_turn_linear=state[PHANTOMX_COMMAND_FIELDS[2]].reshape(pose.shape[0], 2),
        config=config,
    )


class _PhantomXSpecAssets:
    __slots__ = (
        "robot_spec",
        "base_entity",
        "feet_entity",
        "joints_entity",
        "_default_values",
        "_stiffness_values",
        "_damping_values",
        "_effort_values",
        "_defaults_cache",
        "_actuator_cache",
    )

    def __init__(self, robot_spec: RobotSpec) -> None:
        self.robot_spec = robot_spec
        entity = RobotEntityCfg(body_names="base_link")
        entity.resolve(robot_spec)
        feet = RobotEntityCfg(body_names=tuple(PHANTOMX_FEET))
        feet.resolve(robot_spec)
        joints = RobotEntityCfg(
            joint_names=tuple(actuator.joint for actuator in robot_spec.actuators),
            preserve_order=True,
        )
        joints.resolve(robot_spec)
        self.base_entity = entity
        self.feet_entity = feet
        self.joints_entity = joints
        self._default_values = [actuator.default_pos for actuator in robot_spec.actuators]
        self._stiffness_values = [actuator.stiffness for actuator in robot_spec.actuators]
        self._damping_values = [actuator.damping for actuator in robot_spec.actuators]
        self._effort_values = [actuator.effort_limit for actuator in robot_spec.actuators]
        self._defaults_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._actuator_cache: dict[
            tuple[torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def defaults_tensor(self, reference: torch.Tensor) -> torch.Tensor:
        key = (reference.device, reference.dtype)
        cached = self._defaults_cache.get(key)
        if cached is not None:
            return cached
        if len(self._defaults_cache) >= 8:
            self._defaults_cache.clear()
        tensor = reference.new_tensor(self._default_values)
        self._defaults_cache[key] = tensor
        return tensor

    def actuator_tensors(self, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (reference.device, reference.dtype)
        cached = self._actuator_cache.get(key)
        if cached is not None:
            return cached
        if len(self._actuator_cache) >= 8:
            self._actuator_cache.clear()
        triplet = (
            reference.new_tensor(self._stiffness_values),
            reference.new_tensor(self._damping_values),
            reference.new_tensor(self._effort_values),
        )
        self._actuator_cache[key] = triplet
        return triplet


_SPEC_ASSETS_CACHE: list[_PhantomXSpecAssets] = []


def _resolve_phantomx_spec_assets(robot_spec: RobotSpec) -> _PhantomXSpecAssets:
    for entry in _SPEC_ASSETS_CACHE:
        if entry.robot_spec is robot_spec:
            return entry
    entry = _PhantomXSpecAssets(robot_spec)
    if len(_SPEC_ASSETS_CACHE) >= 8:
        _SPEC_ASSETS_CACHE.pop(0)
    _SPEC_ASSETS_CACHE.append(entry)
    return entry


__all__ = [
    "PHANTOMX_METRIC_OWNERSHIP",
    "collect_phantomx_metrics",
    "foot_slip",
]
