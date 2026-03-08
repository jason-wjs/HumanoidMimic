"""DeepMimic task configuration for HumanoidMimic.

这一版先完成“算法装配”本身：
- command 选用 `DeepMimicRefCommand`
- observation 选用 DeepMimic 风格 `phase + proprio + target`
- reward 选用 DeepMimic 风格 tracking reward 组合
- termination 选用基础安全项 + clip end
- reset event 选用 `reset_to_deepmimic_ref`

先不把 robot asset / terrain / action 细节完全写死，
而是留给后续 robot-specific config 或上层 factory 注入。
"""

from __future__ import annotations

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from envs.base_env_cfg import HumanoidMimicEnvCfg, make_base_env_cfg
from envs import mdp
from motions.motion_lib import MotionLib



def make_deepmimic_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
) -> HumanoidMimicEnvCfg:
    """创建 DeepMimic 任务配置。

    Parameters
    ----------
    motion_lib:
        已加载好的参考动作库。
    episode_length_s:
        单个 episode 的时长。

    Notes
    -----
    当前阶段先只装配 imitation task MDP，本函数返回的 cfg 仍需要上层补充：
    - `scene`
    - `actions`
    - 可选 domain randomization
    - viewer / robot-specific body names 等
    """
    cfg = make_base_env_cfg()
    cfg.episode_length_s = episode_length_s

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    cfg.commands = {
        "motion_ref": mdp.DeepMimicRefCommandCfg(
            motion_lib=motion_lib,
            resample_on_clip_end=False,
            random_start_phase=True,
        )
    }

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    actor_terms = {
        "phase": ObservationTermCfg(
            func=mdp.phase_obs,
            params={"cfg": mdp.PhaseObsCfg(num_harmonics=2)},
        ),
        "proprio": ObservationTermCfg(
            func=mdp.robot_proprio_obs,
            params={"cfg": mdp.RobotProprioObsCfg(include_root_height=True)},
        ),
        "target": ObservationTermCfg(
            func=mdp.deepmimic_target_obs,
            params={"cfg": mdp.DeepMimicTargetObsCfg(include_root_delta_xy=False)},
        ),
    }

    critic_terms = {
        **actor_terms,
    }

    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    cfg.events = {
        "reset_motion_ref": EventTermCfg(
            func=mdp.reset_to_deepmimic_ref,
            mode="reset",
            params={"cfg": mdp.ResetToDeepMimicRefCfg()},
        ),
    }

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------
    cfg.rewards = {
        "pose": RewardTermCfg(
            func=mdp.track_pose,
            weight=0.5,
            params={"cfg": mdp.TrackPoseCfg(exp_scale=2.0)},
        ),
        "velocity": RewardTermCfg(
            func=mdp.track_vel,
            weight=0.05,
            params={"cfg": mdp.TrackVelCfg(exp_scale=0.1)},
        ),
        "root_pose": RewardTermCfg(
            func=mdp.track_root_pose,
            weight=0.2,
            params={
                "cfg": mdp.TrackRootPoseCfg(
                    exp_scale=10.0,
                    track_root_xy=False,
                    track_root_z=True,
                    rot_weight=0.1,
                )
            },
        ),
        "root_velocity": RewardTermCfg(
            func=mdp.track_root_vel,
            weight=0.1,
            params={"cfg": mdp.TrackRootVelCfg(exp_scale=2.0, ang_vel_weight=0.1)},
        ),
        "key_body_pos": RewardTermCfg(
            func=mdp.track_key_body_pos,
            weight=0.15,
            params={"cfg": mdp.TrackKeyBodyPosCfg(exp_scale=10.0, body_indices=None)},
        ),
        "alive": RewardTermCfg(
            func=mdp.alive,
            weight=0.05,
            params={"cfg": mdp.AliveCfg(value=1.0)},
        ),
    }

    # ------------------------------------------------------------------
    # Terminations
    # ------------------------------------------------------------------
    cfg.terminations = {
        "root_height": TerminationTermCfg(
            func=mdp.root_too_low,
            params={"cfg": mdp.RootHeightTerminationCfg(min_height=0.45)},
        ),
        "root_tilt": TerminationTermCfg(
            func=mdp.root_tilted,
            params={"cfg": mdp.RootTiltTerminationCfg(max_tilt_rad=1.05)},
        ),
        "clip_end": TerminationTermCfg(
            func=mdp.motion_clip_ended,
            params={"cfg": mdp.MotionClipEndCfg(include_wrap_motions=False)},
        ),
    }

    # metrics / actions / scene 先留给上层具体机器人配置
    cfg.metrics = {}
    return cfg


__all__ = [
    "make_deepmimic_env_cfg",
]
