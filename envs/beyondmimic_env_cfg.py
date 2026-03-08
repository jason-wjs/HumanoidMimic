"""BeyondMimic task configuration for HumanoidMimic.

这一版突出 BeyondMimic 和 DeepMimic 的核心差异：
- command 不再只是“给参考帧”，而是使用 `MotionRefCommand` 维护 ref/robot cache
- observation 改为 rigid-body / anchor-centric 风格
- reward 改为 anchor/body tracking
- reset 改为 `reset_to_motion_ref`
- termination 改为 tracking failure

learning 层仍然复用 `PPOAgent + ActorCritic`；
算法差异主要体现在 env/MDP 配置层。
"""

from __future__ import annotations

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from envs.base_env_cfg import HumanoidMimicEnvCfg, make_base_env_cfg
from envs import mdp
from motions.motion_lib import MotionLib



def make_beyondmimic_env_cfg(
    motion_lib: MotionLib,
    *,
    anchor_body_name: str = "pelvis",
    episode_length_s: float = 10.0,
    tracked_body_indices: tuple[int, ...] | None = None,
) -> HumanoidMimicEnvCfg:
    """创建 BeyondMimic 任务配置。"""
    cfg = make_base_env_cfg()
    cfg.episode_length_s = episode_length_s

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    cfg.commands = {
        "motion_ref": mdp.MotionRefCommandCfg(
            motion_lib=motion_lib,
            anchor_body_name=anchor_body_name,
            resample_on_clip_end=False,
        )
    }

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    actor_terms = {
        "anchor": ObservationTermCfg(
            func=mdp.robot_anchor_obs,
            params={"cfg": mdp.RobotAnchorObsCfg(include_position=False)},
        ),
        "body": ObservationTermCfg(
            func=mdp.robot_body_obs,
            params={"cfg": mdp.RobotBodyObsCfg(body_indices=tracked_body_indices)},
        ),
        "target": ObservationTermCfg(
            func=mdp.motion_target_obs,
            params={
                "cfg": mdp.MotionTargetObsCfg(
                    body_indices=tracked_body_indices,
                    include_anchor_target=True,
                )
            },
        ),
    }

    critic_terms = {
        **actor_terms,
        "tracking_error": ObservationTermCfg(
            func=mdp.tracking_error_obs,
            params={"cfg": mdp.TrackingErrorObsCfg(body_indices=tracked_body_indices)},
        ),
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
            func=mdp.reset_to_motion_ref,
            mode="reset",
            params={"cfg": mdp.ResetToMotionRefCfg()},
        ),
        # 这里先只把 bookkeeping event 暴露出来；
        # 真正接 episode-end callback 时，可在上层 reset glue 或 env hook 里调用。
        "record_episode_end": EventTermCfg(
            func=mdp.record_motion_episode_end,
            mode="reset",
            params={"cfg": mdp.RecordMotionEpisodeEndCfg()},
        ),
    }

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------
    cfg.rewards = {
        "anchor_pos": RewardTermCfg(
            func=mdp.track_anchor_pos,
            weight=0.2,
            params={"cfg": mdp.TrackAnchorPosCfg(exp_scale=10.0)},
        ),
        "anchor_rot": RewardTermCfg(
            func=mdp.track_anchor_rot,
            weight=0.2,
            params={"cfg": mdp.TrackAnchorRotCfg(exp_scale=10.0)},
        ),
        "body_pos": RewardTermCfg(
            func=mdp.track_body_pos,
            weight=0.25,
            params={"cfg": mdp.TrackBodyPosCfg(exp_scale=40.0, body_indices=tracked_body_indices)},
        ),
        "body_rot": RewardTermCfg(
            func=mdp.track_body_rot,
            weight=0.2,
            params={"cfg": mdp.TrackBodyRotCfg(exp_scale=10.0, body_indices=tracked_body_indices)},
        ),
        "body_lin_vel": RewardTermCfg(
            func=mdp.track_body_lin_vel,
            weight=0.1,
            params={"cfg": mdp.TrackBodyLinVelCfg(exp_scale=2.0, body_indices=tracked_body_indices)},
        ),
        "body_ang_vel": RewardTermCfg(
            func=mdp.track_body_ang_vel,
            weight=0.05,
            params={"cfg": mdp.TrackBodyAngVelCfg(exp_scale=0.5, body_indices=tracked_body_indices)},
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
        "tracking_fail": TerminationTermCfg(
            func=mdp.tracking_failed,
            params={
                "cfg": mdp.TrackingFailureTerminationCfg(
                    anchor_pos_max_error=0.5,
                    anchor_rot_max_error_rad=1.2,
                    body_pos_max_error=0.6,
                    body_rot_max_error_rad=1.4,
                    body_indices=tracked_body_indices,
                )
            },
        ),
    }

    cfg.metrics = {}
    return cfg


__all__ = [
    "make_beyondmimic_env_cfg",
]
