"""Manager-based G1 walking environment.

Manager-based version of the former direct-workflow ``G1EnvCFG``: the G1 walks toward a far-away target on flat
ground. Rewards mirror the direct config's scales (heading, upright, alive, action and energy costs, joint limits,
death cost). Observations are split into the four groups the PPO runner expects:

* ``policy``             - gravity, angular velocity and last action (actor + critic)
* ``proprio``            - joint states, IMU and foot wrenches (actor + critic)
* ``privileged_proprio`` - ground-truth base state, only available in simulation (critic only)
* ``perception``         - direction to the walk target (actor + critic)
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ImuCfg, JointWrenchSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_assets.robots.unitree import G1_CFG

# Walking terms (progress, heading, upright, ...) plus all of isaaclab.envs.mdp
from isaaclab_tasks.core.locomotion import mdp
from isaaclab_tasks.core.locomotion.humanoid.humanoid_common import TERRAIN_CFG
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

##
# Constants (formerly fields of the direct G1EnvCFG)
##

WALK_TARGET_POS: tuple[float, float, float] = (1000.0, 0.0, 0.0)
"""Walk target [m] relative to the environment origin, far enough away that it is never reached."""

BODY_JOINTS: list[str] = [
    ".*_hip_.*",
    ".*_knee_joint",
    ".*_ankle_.*",
    "torso_joint",
    ".*_shoulder_.*",
    ".*_elbow_.*",
]
"""Actuated joints: legs, torso and arms (23). The hand joints stay at their default position targets."""

FEET_BODY_NAMES: list[str] = ["left_ankle_roll_link", "right_ankle_roll_link"]
"""Bodies whose incoming wrench is observed."""

TERMINATION_HEIGHT = 0.4
"""Pelvis height [m] below which the robot counts as fallen. The G1 pelvis starts at 0.74 m, so the 0.8 m of the
MJCF humanoid would end every episode on the first step."""

_BODY = SceneEntityCfg("robot", joint_names=BODY_JOINTS, preserve_order=True)


##
# Scene
##


@configclass
class G1SceneCfg(InteractiveSceneCfg):
    """G1 on a flat ground plane, with a pelvis IMU and joint-wrench sensing for the feet."""

    terrain = TERRAIN_CFG
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/pelvis")
    joint_wrench = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Robot")

    # lights
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


##
# MDP
##


@configclass
class ActionsCfg:
    """Joint position targets around the default pose (the G1 actuators are implicit PD drives)."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=BODY_JOINTS, scale=0.5, use_default_offset=True, preserve_order=True
    )


@configclass
class ObservationsCfg:
    """Observation groups, named as in the runner's ``obs_groups``."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Base orientation, angular velocity and the previous action."""

        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5

    @configclass
    class ProprioObsCfg(ObsGroup):
        """Joint states, IMU readings and foot wrenches."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _BODY}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": _BODY}, scale=0.1, noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        imu_ang_vel = ObsTerm(func=mdp.imu_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
        imu_lin_acc = ObsTerm(func=mdp.imu_lin_acc, scale=0.1, noise=Unoise(n_min=-0.5, n_max=0.5))
        feet_wrench = ObsTerm(
            func=mdp.body_incoming_wrench,
            scale=0.01,
            params={"sensor_cfg": SceneEntityCfg("joint_wrench", body_names=FEET_BODY_NAMES)},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5

    @configclass
    class PrivProprioObsCfg(ObsGroup):
        """Ground-truth base state for the critic."""

        base_height = ObsTerm(func=mdp.base_pos_z)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        base_yaw_roll = ObsTerm(func=mdp.base_yaw_roll)
        base_up_proj = ObsTerm(func=mdp.base_up_proj)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 5

    @configclass
    class PerceptionObsCfg(ObsGroup):
        """Where the walk target is, relative to the robot's heading."""

        angle_to_target = ObsTerm(func=mdp.base_angle_to_target, params={"target_pos": WALK_TARGET_POS})
        heading_proj = ObsTerm(func=mdp.base_heading_proj, params={"target_pos": WALK_TARGET_POS})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioObsCfg = ProprioObsCfg()
    privileged_proprio: PrivProprioObsCfg = PrivProprioObsCfg()
    perception: PerceptionObsCfg = PerceptionObsCfg()


@configclass
class EventCfg:
    """Reset events (formerly ``initial_joint_pos_range`` / ``initial_joint_vel_range``)."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}},
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.2, 0.2), "velocity_range": (-0.1, 0.1)},
    )


@configclass
class RewardsCfg:
    """Reward terms, with the weights of the direct config."""

    # (1) progress toward the target
    progress = RewTerm(func=mdp.progress_reward, weight=1.0, params={"target_pos": WALK_TARGET_POS})
    # (2) alive bonus (alive_reward_scale)
    alive = RewTerm(func=mdp.is_alive, weight=2.0)
    # (3) upright posture (up_weight)
    upright = RewTerm(func=mdp.upright_posture_bonus, weight=0.1, params={"threshold": 0.93})
    # (4) facing the target (heading_weight)
    move_to_target = RewTerm(
        func=mdp.move_to_target_bonus, weight=0.5, params={"threshold": 0.8, "target_pos": WALK_TARGET_POS}
    )
    # (5) large actions (actions_cost_scale)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.01)
    # (6) energy (energy_cost_scale). The direct env's action * velocity "power" only means something for effort
    # actions; with PD position targets the joint torques are the effort, so penalize those instead.
    energy = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-6, params={"asset_cfg": _BODY})
    # (7) joint limits (joint_pos_limits_cost_scale / joint_pos_limits_threshold)
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits_penalty_ratio,
        weight=-0.25,
        params={"threshold": 0.98, "gear_ratio": {".*": 1.0}},
    )
    # (8) falling (death_cost), applied once on the terminating step
    terminating = RewTerm(func=mdp.terminated_penalty, weight=-1.0)
    # (9) survival rate, logged only
    success_rate = RewTerm(func=mdp.survival_success_rate, weight=0.0)


@configclass
class TerminationsCfg:
    """Termination terms."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": TERMINATION_HEIGHT})


##
# Environment
##


@configclass
class G1AttentionEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based G1 walking environment."""

    # simulation: the backend presets of the locomotion velocity tasks (dt 5 ms, decimation 4 -> 50 Hz policy)
    sim: SimulationCfg = SimulationCfg(physics=RoughPhysicsCfg())

    scene: G1SceneCfg = G1SceneCfg(num_envs=4096, env_spacing=5.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 16.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material


@configclass
class G1AttentionEnvCfg_PLAY(G1AttentionEnvCfg):
    """Smaller, noise-free version for ``play``."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.proprio.enable_corruption = False
        self.observations.perception.enable_corruption = False
