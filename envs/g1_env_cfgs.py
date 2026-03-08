"""Robot-specific runnable G1 environment configs for HumanoidMimic.

这一层把前面已经完成的 algorithm-level cfg 真正落到可运行的
Unitree G1 + flat ground 场景上。

当前目标：
- 不追求一次复刻 mjlab tracking task 的全部 domain randomization
- 先为 DeepMimic / BeyondMimic 提供最小 runnable env cfg
- 统一使用 G1 articulation + joint-position action + flat terrain
"""

from __future__ import annotations

from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from envs.base_env_cfg import HumanoidMimicEnvCfg
from envs.amp_env_cfg import make_amp_env_cfg
from envs.ase_env_cfg import make_ase_env_cfg
from envs.beyondmimic_env_cfg import make_beyondmimic_env_cfg
from envs.deepmimic_env_cfg import make_deepmimic_env_cfg
from motions.motion_lib import MotionLib


_DEFAULT_TRACKED_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def _apply_g1_runtime_defaults(cfg: HumanoidMimicEnvCfg) -> HumanoidMimicEnvCfg:
    """Attach the minimal scene/action/viewer defaults needed to run on G1."""
    cfg.scene = SceneCfg(
        num_envs=cfg.scene.num_envs,
        env_spacing=cfg.scene.env_spacing,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_g1_robot_cfg()},
        sensors=(
            ContactSensorCfg(
                name="self_collision",
                primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                fields=("found", "force"),
                reduce="none",
                num_slots=1,
                history_length=4,
            ),
        ),
    )

    cfg.actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=G1_ACTION_SCALE,
            use_default_offset=True,
        )
    }

    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_BODY,
        entity_name="robot",
        body_name="torso_link",
        distance=2.0,
        elevation=-10.0,
        azimuth=120.0,
    )
    return cfg


def make_g1_deepmimic_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
) -> HumanoidMimicEnvCfg:
    """Create a minimal runnable DeepMimic-on-G1 environment config."""
    cfg = make_deepmimic_env_cfg(
        motion_lib=motion_lib,
        episode_length_s=episode_length_s,
    )
    return _apply_g1_runtime_defaults(cfg)


def make_g1_beyondmimic_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
    anchor_body_name: str = "torso_link",
) -> HumanoidMimicEnvCfg:
    """Create a minimal runnable BeyondMimic-on-G1 environment config."""
    tracked_body_indices = tuple(range(len(_DEFAULT_TRACKED_BODY_NAMES)))
    cfg = make_beyondmimic_env_cfg(
        motion_lib=motion_lib,
        anchor_body_name=anchor_body_name,
        episode_length_s=episode_length_s,
        tracked_body_indices=tracked_body_indices,
    )
    return _apply_g1_runtime_defaults(cfg)


def make_g1_amp_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
    disc_num_steps: int = 2,
) -> HumanoidMimicEnvCfg:
    """Create a minimal runnable AMP-on-G1 environment config."""
    cfg = make_amp_env_cfg(
        motion_lib=motion_lib,
        episode_length_s=episode_length_s,
        disc_num_steps=disc_num_steps,
    )
    return _apply_g1_runtime_defaults(cfg)


def make_g1_ase_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
    disc_num_steps: int = 2,
    latent_dim: int = 64,
) -> HumanoidMimicEnvCfg:
    """Create a minimal runnable ASE-on-G1 environment config."""
    cfg = make_ase_env_cfg(
        motion_lib=motion_lib,
        episode_length_s=episode_length_s,
        disc_num_steps=disc_num_steps,
        latent_dim=latent_dim,
    )
    return _apply_g1_runtime_defaults(cfg)


__all__ = [
    "make_g1_amp_env_cfg",
    "make_g1_ase_env_cfg",
    "make_g1_deepmimic_env_cfg",
    "make_g1_beyondmimic_env_cfg",
]
