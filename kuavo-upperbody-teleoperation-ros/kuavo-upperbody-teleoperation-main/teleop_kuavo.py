#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kuavo upperbody teleoperation (real robot ROS control).

This script is based on teleop_kuavo_7dof.py, but sends arm joint commands
to a ROS topic using sensor_msgs/JointState (same essence as real_control.py).

Run (ROS env):
    python teleop_kuavo.py

Notes:
- Joint positions are published in degrees by default (to match real_control.py).
- Topic default: /kuavo_arm_traj
- Joint name default: arm_joint_1 ... arm_joint_14
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from loop_rate_limiters import RateLimiter

from avp_stream import VisionProStreamer
from gesture import SnapMonitor
from hand_teleop import HandController, HandRetarget

# Reuse IK + visualization helpers from teleop_kuavo_7dof.py
from teleop_kuavo_7dof import (  # noqa: E402
    KuavoUpperbody7DoFIK,
    VISION_PRO_IP,
    _lpf_step,
    apply_arm_cfg_to_urdf,
    build_urdf_viz,
)


try:
    import rospy
    from sensor_msgs.msg import JointState

    _ROS_AVAILABLE = True
except Exception:  # pragma: no cover
    _ROS_AVAILABLE = False


@dataclass
class RosConfig:
    topic: str = "/kuavo_arm_traj"
    node_name: str = "kuavo_upperbody_teleop"
    joint_names: list[str] = None  # type: ignore[assignment]
    wait_for_subscriber: bool = True
    position_unit: str = "deg"  # "deg" or "rad"

    def __post_init__(self) -> None:
        if self.joint_names is None:
            self.joint_names = [f"arm_joint_{i}" for i in range(1, 15)]


class RosArmController:
    def __init__(self, cfg: RosConfig) -> None:
        if not _ROS_AVAILABLE:
            raise ImportError(
                "rospy/sensor_msgs is not available. Run this script in a ROS Python environment."
            )

        if not rospy.core.is_initialized():
            rospy.init_node(cfg.node_name, anonymous=True)

        self._pub = rospy.Publisher(cfg.topic, JointState, queue_size=10)
        self._msg = JointState()
        self._msg.name = list(cfg.joint_names)
        self._wait_for_subscriber = bool(cfg.wait_for_subscriber)
        self._position_unit = str(cfg.position_unit).lower().strip()

        if self._position_unit not in {"deg", "rad"}:
            raise ValueError("RosConfig.position_unit must be 'deg' or 'rad'")

        if self._wait_for_subscriber:
            while (not rospy.is_shutdown()) and self._pub.get_num_connections() == 0:
                rospy.sleep(0.1)

    def send_cmd(self, q_arms_rad: np.ndarray) -> None:
        q_arms_rad = np.asarray(q_arms_rad, dtype=float).reshape(-1)
        if q_arms_rad.shape != (14,):
            raise ValueError(f"Expected q_arms 14D, got {q_arms_rad.shape}")

        if self._position_unit == "deg":
            positions = np.rad2deg(q_arms_rad)
        else:
            positions = q_arms_rad

        self._msg.header.stamp = rospy.Time.now()
        self._msg.position = positions.tolist()
        self._pub.publish(self._msg)


def main() -> None:
    # viser viz
    server, viser_urdf, joint_name_to_index = build_urdf_viz()
    cfg_viz = np.zeros(len(joint_name_to_index), dtype=float)

    left_target_axes = server.scene.add_frame("/left_target", show_axes=True, axes_length=0.08)
    right_target_axes = server.scene.add_frame("/right_target", show_axes=True, axes_length=0.08)
    left_j7_axes = server.scene.add_frame("/left_j7", show_axes=True, axes_length=0.08)
    right_j7_axes = server.scene.add_frame("/right_j7", show_axes=True, axes_length=0.08)

    def se3_to_pose(se3):
        import pinocchio as pin

        quat_xyzw = pin.Quaternion(se3.rotation)
        return se3.translation, np.array([quat_xyzw.w, quat_xyzw.x, quat_xyzw.y, quat_xyzw.z])

    arm_solver = KuavoUpperbody7DoFIK(config_file="config_kuavo.yaml")

    # VisionPro
    vision_pro_ip = str(arm_solver.config.get("vision_pro_ip", VISION_PRO_IP))
    s = VisionProStreamer(ip=vision_pro_ip)
    snap_monitor = SnapMonitor()

    hand_solver = HandRetarget()
    hand_control = HandController()

    # Teleop params
    q_ready_deg = arm_solver.config.get("q_ready_deg")
    q_lazy_deg = arm_solver.config.get("q_lazy_deg")
    snap_max_speed_deg_s = float(arm_solver.config.get("snap_max_joint_speed_deg_s", 30.0))
    snap_tol_deg = float(arm_solver.config.get("snap_transition_tol_deg", 0.5))

    engage_target_pos_tol_m = float(arm_solver.config.get("engage_target_pos_tol_m", 0.08))

    engage_max_speed_deg_s = float(
        arm_solver.config.get("engage_max_joint_speed_deg_s", snap_max_speed_deg_s)
    )
    engage_speed_limit_duration_s = float(
        arm_solver.config.get("engage_speed_limit_duration_s", 2.0)
    )

    startup_enable_transition_to_q_ready = bool(
        arm_solver.config.get("startup_enable_transition_to_q_ready", True)
    )
    startup_max_speed_deg_s = float(
        arm_solver.config.get("startup_max_joint_speed_deg_s", snap_max_speed_deg_s)
    )
    startup_tol_deg = float(arm_solver.config.get("startup_transition_tol_deg", snap_tol_deg))

    viz_joint_lpf_tau_s = float(arm_solver.config.get("viz_joint_lpf_tau_s", 0.0))

    ros_topic = str(arm_solver.config.get("ros_arm_traj_topic", "/kuavo_arm_traj"))
    ros_wait = bool(arm_solver.config.get("ros_wait_for_subscriber", True))
    ros_unit = str(arm_solver.config.get("ros_joint_unit", "deg"))
    arm_control = RosArmController(
        RosConfig(
            topic=ros_topic,
            wait_for_subscriber=ros_wait,
            position_unit=ros_unit,
        )
    )

    def _as_q14_rad(value) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.shape != (14,):
            raise ValueError(f"Expected 14D q in config (degrees), got shape {arr.shape}")
        return arr * np.pi / 180.0

    q_ready_cfg = _as_q14_rad(q_ready_deg)
    q_lazy_cfg = _as_q14_rad(q_lazy_deg)

    def _step_towards(q_cur: np.ndarray, q_tgt: np.ndarray, max_speed_deg_s: float, dt: float) -> np.ndarray:
        max_step = float(max_speed_deg_s) * np.pi / 180.0 * float(dt)
        dq = q_tgt - q_cur
        dq = np.clip(dq, -max_step, max_step)
        return q_cur + dq

    def _resolve_frame_id_any(names: list[str]) -> Optional[int]:
        for n in names:
            try:
                fid = arm_solver.model.getFrameId(n)
                if fid is not None and int(fid) >= 0:
                    return int(fid)
            except Exception:
                continue
        return None

    import pinocchio as pin

    left_j7_frame_id = _resolve_frame_id_any(["zarm_l7_link", "zarm_l7_joint", "zarm_l7"])
    right_j7_frame_id = _resolve_frame_id_any(["zarm_r7_link", "zarm_r7_joint", "zarm_r7"])

    left_ee_frame_id = int(arm_solver.model.getFrameId(arm_solver.left_ee_frame))
    right_ee_frame_id = int(arm_solver.model.getFrameId(arm_solver.right_ee_frame))

    q_arms = arm_solver.get_initial_q_arms()
    q_arms_viz = q_arms.copy()

    q_ready = (q_ready_cfg.copy() if q_ready_cfg is not None else q_arms.copy())
    q_lazy = (q_lazy_cfg.copy() if q_lazy_cfg is not None else q_arms.copy())

    transition_target: Optional[np.ndarray] = None
    transition_next_mode: Optional[str] = None
    transition_max_speed_deg_s: float = snap_max_speed_deg_s
    transition_tol_deg: float = snap_tol_deg

    Mode = "Detach"
    engage_enter_t: Optional[float] = None
    last_dist_print_t = 0.0

    if startup_enable_transition_to_q_ready:
        init_err_deg = float(np.max(np.abs((q_ready - q_arms) * 180.0 / np.pi)))
        if init_err_deg > startup_tol_deg:
            Mode = "Transition"
            transition_target = q_ready.copy()
            transition_next_mode = "Detach"
            transition_max_speed_deg_s = startup_max_speed_deg_s
            transition_tol_deg = startup_tol_deg
            print("STARTUP: Transition -> DETACH (move to q_ready with speed limit)")

    apply_arm_cfg_to_urdf(q_arms_viz, cfg_viz, joint_name_to_index)
    viser_urdf.update_cfg(cfg_viz)

    freq = 90.0
    rate = RateLimiter(frequency=freq)

    print("-------------Teleop (Kuavo + Pink 7DoF IK + ROS Real Control) Starts--------------")
    print(f"VisionPro ip={vision_pro_ip} | ROS topic={ros_topic}")
    print(f"Mode={Mode}")

    while True:
        if _ROS_AVAILABLE and rospy.is_shutdown():
            break

        r = s.get_latest()

        snap_monitor.update(r)
        if snap_monitor.left.snap_detected:
            if Mode == "Engage":
                engage_enter_t = None
                Mode = "Transition"
                transition_target = q_lazy.copy()
                transition_next_mode = "Detach"
                transition_max_speed_deg_s = snap_max_speed_deg_s
                transition_tol_deg = snap_tol_deg
                print("SNAP: Transition -> DETACH (safe speed)")
            elif Mode == "Detach":
                Mode = "Transition"
                transition_target = q_ready.copy()
                transition_next_mode = "ArmedEngage"
                transition_max_speed_deg_s = snap_max_speed_deg_s
                transition_tol_deg = snap_tol_deg
                print("SNAP: Transition -> ARMED_ENGAGE (safe speed)")

        if Mode == "Transition":
            assert transition_target is not None and transition_next_mode is not None

            q_arms = _step_towards(q_arms, transition_target, transition_max_speed_deg_s, rate.period)
            q_arms_viz = _lpf_step(q_arms_viz, q_arms, rate.period, viz_joint_lpf_tau_s)

            arm_control.send_cmd(q_arms)

            apply_arm_cfg_to_urdf(q_arms_viz, cfg_viz, joint_name_to_index)
            viser_urdf.update_cfg(cfg_viz)

            left_target, right_target = arm_solver.compute_targets_from_vr(r)
            p, q = se3_to_pose(left_target)
            left_target_axes.position = p
            left_target_axes.wxyz = q
            p, q = se3_to_pose(right_target)
            right_target_axes.position = p
            right_target_axes.wxyz = q

            if left_j7_frame_id is not None and right_j7_frame_id is not None:
                q_full = arm_solver._embed_q14_into_full_q(q_arms_viz)  # noqa: SLF001
                pin.forwardKinematics(arm_solver.model, arm_solver.data, q_full)
                pin.updateFramePlacements(arm_solver.model, arm_solver.data)
                p, q = se3_to_pose(arm_solver.data.oMf[left_j7_frame_id])
                left_j7_axes.position = p
                left_j7_axes.wxyz = q
                p, q = se3_to_pose(arm_solver.data.oMf[right_j7_frame_id])
                right_j7_axes.position = p
                right_j7_axes.wxyz = q

            max_err_deg = float(np.max(np.abs((transition_target - q_arms) * 180.0 / np.pi)))
            if max_err_deg < transition_tol_deg:
                Mode = transition_next_mode
                transition_target = None
                transition_next_mode = None
                print(f"Transition finished -> {Mode}")

            rate.sleep()
            continue

        if Mode != "Engage":
            left_target, right_target = arm_solver.compute_targets_from_vr(r)

            if Mode == "ArmedEngage":
                q_full = arm_solver._embed_q14_into_full_q(q_arms)  # noqa: SLF001
                pin.forwardKinematics(arm_solver.model, arm_solver.data, q_full)
                pin.updateFramePlacements(arm_solver.model, arm_solver.data)
                left_ee_pos = arm_solver.data.oMf[left_ee_frame_id].translation
                right_ee_pos = arm_solver.data.oMf[right_ee_frame_id].translation
                left_dist = float(np.linalg.norm(left_target.translation - left_ee_pos))
                right_dist = float(np.linalg.norm(right_target.translation - right_ee_pos))

                now_t = time.time()
                if now_t - last_dist_print_t >= 0.1:
                    last_dist_print_t = now_t
                    print(
                        f"\r[ArmedEngage] dist: left={left_dist:.3f}m right={right_dist:.3f}m  tol={engage_target_pos_tol_m:.3f}m   ",
                        end="",
                        flush=True,
                    )

                if (left_dist < engage_target_pos_tol_m) and (right_dist < engage_target_pos_tol_m):
                    Mode = "Engage"
                    engage_enter_t = time.time()
                    print("")
                    print(
                        "ARMED_ENGAGE -> ENGAGE (targets aligned): "
                        f"left={left_dist:.3f}m right={right_dist:.3f}m tol={engage_target_pos_tol_m:.3f}m"
                    )

            p, q = se3_to_pose(left_target)
            left_target_axes.position = p
            left_target_axes.wxyz = q
            p, q = se3_to_pose(right_target)
            right_target_axes.position = p
            right_target_axes.wxyz = q

            time.sleep(0.01)
            rate.sleep()
            continue

        left_target, right_target = arm_solver.compute_targets_from_vr(r)
        p, q = se3_to_pose(left_target)
        left_target_axes.position = p
        left_target_axes.wxyz = q
        p, q = se3_to_pose(right_target)
        right_target_axes.position = p
        right_target_axes.wxyz = q

        q_prev = q_arms.copy()
        q_sol = arm_solver.solve_from_world_targets(
            q_prev,
            left_target=left_target,
            right_target=right_target,
            dt=rate.period,
        )

        if engage_enter_t is None:
            engage_enter_t = time.time()
        if (time.time() - engage_enter_t) < engage_speed_limit_duration_s:
            q_arms = _step_towards(q_prev, q_sol, engage_max_speed_deg_s, rate.period)
        else:
            q_arms = q_sol

        q_arms_viz = _lpf_step(q_arms_viz, q_arms, rate.period, viz_joint_lpf_tau_s)

        left_hand_angles, right_hand_angles = hand_solver.solve_fingers_angles(r)

        arm_control.send_cmd(q_arms)
        hand_control.send_cmd(left_hand_angles, right_hand_angles)

        apply_arm_cfg_to_urdf(q_arms_viz, cfg_viz, joint_name_to_index)
        viser_urdf.update_cfg(cfg_viz)

        rate.sleep()


if __name__ == "__main__":
    main()
