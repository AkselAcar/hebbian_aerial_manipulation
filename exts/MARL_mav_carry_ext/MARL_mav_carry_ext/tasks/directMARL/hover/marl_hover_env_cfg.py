# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import math

from MARL_mav_carry_ext.assets import FLYCRANE_CFG

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils.configclass import configclass  # explicit: isaaclab.utils lazy-exports this name and it can be shadowed by the submodule


@configclass
class EventCfg:
    """Events for the hovering task.

    Resetting states on resets, disturbances, etc.
    """

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.5, 1.5),
                "roll": (-0, 0),
                "pitch": (-0, 0),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        },
    )

    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["load_link"]),
            "mass_distribution_params": (1.4, 1.4),  # range of mass to randomize,
            "operation": "abs",
        },
    )

    # reset_base = EventTerm(
    #     func=mdp.reset_root_state_uniform,
    #     mode="reset",
    #     params={
    #         "pose_range": {
    #             "x": (0.0, 0.0),
    #             "y": (0.0, 0.0),
    #             "z": (1.5, 1.5),
    #             "roll": (-0, 0),
    #             "pitch": (-0, 0),
    #             "yaw": (0.0, 0.0),
    #         },
    #         "velocity_range": {
    #             "x": (-0.0, 0.0),
    #             "y": (-0.0, 0.0),
    #             "z": (-0.0, 0.0),
    #             "roll": (-0.0, 0.0),
    #             "pitch": (-0.0, 0.0),
    #             "yaw": (-0.0, 0.0),
    #         },
    #     },
    # )

    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )


@configclass
class MARLHoverEnvCfg(DirectMARLEnvCfg):
    # control mode
    control_mode = "ACCBR"  # ACCBR or geometric
    # env
    decimation = 3
    episode_length_s = 20

    # history of observations
    partial_obs = True  # if only local observations are used
    include_drone_id = True  # False: the one-hot drone ID (3 values) is removed from each drone's observation (45 -> 42)
    # drone failure (Jack's test, Dec 11): from fail_at seconds into the episode, drone `fail_drone` (0-based) gives
    # zero thrust and zero rotor torque; -1 = no failure. terminations_off: never end an episode early (the failed
    # drone ends up hanging under the load, which would trip the crash checks); used for the failure test.
    fail_drone = -1
    fail_at = 5.0
    terminations_off = False
    history_len = 3

    possible_agents = ["falcon1", "falcon2", "falcon3"]
    num_drones = len(possible_agents)
    if control_mode == "geometric":
        action_dim_geo = 12
        action_spaces = {"falcon1": action_dim_geo, "falcon2": action_dim_geo, "falcon3": action_dim_geo}
        obs_dim_geo = 87
        observation_spaces = {"falcon1": obs_dim_geo, "falcon2": obs_dim_geo, "falcon3": obs_dim_geo}
        state_space = 84
        # total number of actions and observations for all agents
        # total_action_space = action_dim_geo * num_drones
        # total_observation_space = obs_dim_geo * num_drones
    elif control_mode == "ACCBR":
        action_dim_accbr = 5
        action_spaces = {"falcon1": action_dim_accbr, "falcon2": action_dim_accbr, "falcon3": action_dim_accbr}
        if partial_obs:
            obs_dim_accbr = 45 * history_len
        else:
            obs_dim_accbr = 87
        observation_spaces = {"falcon1": obs_dim_accbr, "falcon2": obs_dim_accbr, "falcon3": obs_dim_accbr}
        state_space = 84

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.0033333333333333335,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.8066),
    )
    # robot
    robot_cfg: ArticulationCfg = FLYCRANE_CFG.replace(prim_path="/World/envs/env_.*/flycrane")
    robot_cfg.spawn.activate_contact_sensors = True

    # contact sensors
    contact_forces = ContactSensorCfg(
        prim_path="/World/envs/env_.*/flycrane/.*", update_period=0.0, history_length=3, debug_vis=False
    )
    sensor_cfg = SceneEntityCfg("contact_forces", body_names=".*")
    contact_sensor_threshold = 0.1

    # falcon CoM names
    falcon_names = "Falcon.*_base_link_inertia"
    # rotor names
    falcon_rotor_names = "Falcon.*_rotor_.*"
    # payload name
    payload_name = "load_odometry_sensor_link"
    # rope name and termination terms
    rope_name = "rope_[0-9]+_link"  # the cables only (not the rope_<i>_slide_*_link of a sliding-attachment USD)
    cable_angle_limits_drone = 0.0  # cos(angle) limits
    cable_angle_limits_payload = -math.sqrt(2) / 2  # cos(angle) limits
    cable_collision_threshold = 0.2
    cable_collision_num_points = 10
    drone_collision_threshold = 0.6
    bounding_box_threshold = 5.0
    goal_achieved_range = 0.3
    goal_achieved_ori_range = 0.4

    # low level control
    low_level_decimation: int = 1
    max_thrust_pp = 6.25  # N (set by use_drone)

    # drone model: a preset of controllers/drone_params.py, set with use_drone() before creating the env
    drone: str = "falcon"
    hover_payload_share_kg = 1.4 / 3  # payload share per drone for the start rotor speeds (non-Falcon drones)

    # randomised cable attachment points (needs the flycrane_<drone>_slide USD, see use_attachment_slide)
    attach_slide = 0.0            # m, max distance each attachment moves from its nominal place (0 = fixed);
                                  # along the rim in "rim" mode (>= 1 m: anywhere on the rim)
    attach_mode = "rim"           # "rim": attachments slide along the basket's rim (edges of the top face),
                                  # cyclic order of the cables kept (no crossing); "face": anywhere on the top face
    attach_rim_half_xy = (0.27, 0.22)  # the rim the attachments move on (the nominal points lie on it)
    attach_com_margin = 0.03      # m, the payload CoM must stay this far inside the attachment triangle
    attach_min_spacing = 0.15     # m, minimum distance between two attachment points
    attach_nominal_xy = ((0.27, 0.22), (0.27, -0.22), (-0.27, 0.0))  # payload frame (Jack's URDF)
    payload_half_xy = (0.265, 0.215)  # attachments stay on the payload top face (0.275 x 0.225, minus 1 cm)
    payload_com_xy = (0.0, 0.0)       # horizontal position of the payload CoM in the payload frame

    def use_attachment_slide(self, max_offset: float, com_margin: float = 0.03, stiffness: float = 1e4,
                             damping: float = 1e2):
        """Random cable attachment points: switch to the flycrane_<drone>_slide USD (two prismatic joints per
        attachment, scripts/assets/build_flycrane_asset.py --slide), hold the joints with a stiff position drive,
        and let the env draw new offsets at every reset (each attachment within max_offset of its nominal point,
        the payload CoM at least com_margin inside the triangle of the three attachment points).
        Call after use_drone."""
        from pathlib import Path

        from isaaclab.actuators import ImplicitActuatorCfg

        name = f"flycrane_{self.drone}_slide"
        usd = Path(__file__).resolve().parents[3] / "assets/data/AMR" / name / name / f"{name}.usda"
        if not usd.is_file():
            raise FileNotFoundError(f"{usd} not found: sbatch jobs/build_flycrane_asset.sh {self.drone} --slide")
        actuators = dict(self.robot_cfg.actuators)
        actuators["rope_slides"] = ImplicitActuatorCfg(joint_names_expr=["rope_[0-9]+_slide_[xy]"],
                                                       stiffness=stiffness, damping=damping)
        self.robot_cfg = self.robot_cfg.replace(spawn=self.robot_cfg.spawn.replace(usd_path=str(usd)),
                                                actuators=actuators)
        self.attach_slide = float(max_offset)
        self.attach_com_margin = float(com_margin)

    def use_drone(self, name: str, usd: str | None = None):
        """Select the drone model: controllers + motor model (drone_params preset) AND the matching flycrane USD.
        falcon: Jack's USD (unchanged) unless `usd` is given (e.g. the re-converted one, to validate the pipeline);
        other drones: assets/data/AMR/flycrane_<name>/flycrane_<name>/flycrane_<name>.usda by default, built with
        scripts/assets/build_flycrane_asset.py."""
        from pathlib import Path

        from MARL_mav_carry_ext.controllers.drone_params import get_drone_params

        params = get_drone_params(name)
        self.drone = name
        self.max_thrust_pp = params.thrust_max
        if usd is None and name != "falcon":
            amr = Path(__file__).resolve().parents[3] / "assets/data/AMR"
            usd = str(amr / f"flycrane_{name}/flycrane_{name}/flycrane_{name}.usda")
        if usd is not None:
            if not Path(usd).is_file():
                raise FileNotFoundError(f"flycrane USD for drone '{name}' not found: {usd} (build it first)")
            self.robot_cfg = self.robot_cfg.replace(spawn=self.robot_cfg.spawn.replace(usd_path=str(usd)))

    # rewards
    pos_track_weight = 1.5
    ori_track_weight = 1.5
    action_smoothness_weight = 0.5
    body_rate_penalty_weight = 0.5
    force_penalty_weight = 0.5
    downwash_rew_weight = 0.5

    # goal terms
    goal_range = {
        "pos_x": (-1.0, 1.0),
        "pos_y": (-1.0, 1.0),
        "pos_z": (0.5, 1.5),
        "roll": (-math.pi / 4, math.pi / 4),
        "pitch": (-math.pi / 4, math.pi / 4),
        "yaw": (-math.pi, math.pi),
    }
    range_curriculum_steps = 7500

    make_quat_unique_command = False
    # goal_object_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
    #     prim_path="/Visuals/goal_marker",
    #     markers={
    #         "goal": sim_utils.SphereCfg(
    #             radius=0.0335,
    #             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 1.0)),
    #         ),
    #     },
    # )

    # debug visualization
    debug_vis: bool = True
    if debug_vis:
        marker_cfg_goal = FRAME_MARKER_CFG.copy()
        marker_cfg_goal.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg_goal.prim_path = "/Visuals/Command/goal_pose"

        marker_cfg_body = FRAME_MARKER_CFG.copy()
        marker_cfg_body.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg_body.prim_path = "/Visuals/Command/body_pose"

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=8.0, replicate_physics=True)

    events = EventCfg()