#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kuavo upperbody teleoperation using Pink full 7DoF-per-arm IK.

与 teleop_kuavo.py 的区别：
- IK 直接优化左右臂各 7 个关节（共 14 维），不使用几何手腕
- 其它框架保持一致：VisionPro 数据流、Snap 手势 Engage/Detach、手部 retarget、viser 可视化

运行：
    # 需要先 source ROS 环境和工作空间，再在 conda 环境中运行
    python teleop_kuavo_7dof_ros.py

ROS 输出：
    - Topic: /kuavo_arm_traj
    - Msg: sensor_msgs/JointState
    - name: arm_joint_1 ... arm_joint_14
    - position: 默认按 degrees 发布，以兼容 real_control.py 示例；可通过 ROS 参数 ~publish_unit:=rad 改为弧度
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pinocchio as pin
import qpsolvers
import yaml
from loop_rate_limiters import RateLimiter

import rospy
from sensor_msgs.msg import JointState

from avp_stream import VisionProStreamer
from gesture import SnapMonitor
from hand_teleop import HandController, HandRetarget

# Repo vendors Pink under ./pink/pink. Ensure we import the vendored version.
sys.path.insert(0, str(Path(__file__).resolve().parent / "pink"))

import pink  # noqa: E402
from pink import FrameTask, PostureTask  # noqa: E402


class ROSArmController:
    """Publish 14 arm joint targets to a ROS JointState topic.

    q_arms inside teleop is always in radians. The outgoing unit is controlled by
    publish_unit. Your original real_control.py publishes values like [-30, 60, ...],
    so the default here is degrees for compatibility with /kuavo_arm_traj.
    """

    def __init__(
        self,
        topic: str = "/kuavo_arm_traj",
        joint_names: Optional[list[str]] = None,
        publish_unit: str = "deg",
        queue_size: int = 10,
        wait_for_subscriber: bool = True,
        wait_timeout_s: float = 5.0,
        print_period_s: float = 0.5,
    ) -> None:
        self.topic = topic
        self.joint_names = joint_names or [f"arm_joint_{i}" for i in range(1, 15)]
        if len(self.joint_names) != 14:
            raise ValueError(f"Expected 14 joint names, got {len(self.joint_names)}")

        self.publish_unit = publish_unit.lower().strip()
        if self.publish_unit not in {"deg", "degree", "degrees", "rad", "radian", "radians"}:
            raise ValueError(f"Unsupported publish_unit={publish_unit!r}, use 'deg' or 'rad'")

        self.pub = rospy.Publisher(self.topic, JointState, queue_size=queue_size)
        self.print_period_s = float(print_period_s)
        self._last_print_t = 0.0

        if wait_for_subscriber:
            start_t = time.time()
            while not rospy.is_shutdown() and self.pub.get_num_connections() == 0:
                if wait_timeout_s > 0 and (time.time() - start_t) > wait_timeout_s:
                    print(
                        f"[ROSArmController] WARNING: no subscriber on {self.topic} after "
                        f"{wait_timeout_s:.1f}s, continuing anyway"
                    )
                    break
                rospy.sleep(0.1)

        print(
            f"[ROSArmController] publishing 14 arm joints to {self.topic}, "
            f"unit={self.publish_unit}, names={self.joint_names}"
        )

    def send_cmd(self, q_arms_rad: np.ndarray) -> None:
        q = np.asarray(q_arms_rad, dtype=float).reshape(-1)
        if q.shape != (14,):
            raise ValueError(f"Expected q_arms shape (14,), got {q.shape}")

        if self.publish_unit in {"deg", "degree", "degrees"}:
            q_out = np.rad2deg(q)
        else:
            q_out = q

        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = list(self.joint_names)
        msg.position = [float(x) for x in q_out.tolist()]
        self.pub.publish(msg)

        now_t = time.time()
        if self.print_period_s > 0 and (now_t - self._last_print_t) >= self.print_period_s:
            self._last_print_t = now_t
            vals = ", ".join([f"{v:.2f}" for v in q_out.tolist()])
            print(f"[ROSArmController] publish {self.publish_unit}: [{vals}]")


@dataclass(frozen=True)
class ArmJointNames7:
    joints7: list[str]


@dataclass(frozen=True)
class ArmJointIndices7:
    q: np.ndarray
    v: np.ndarray


class KuavoUpperbody7DoFIK:
    def __init__(
        self,
        config_file: str = "config_kuavo.yaml",
        urdf_path: str = "assets/kuavo_upperbody/urdf/kuavo_upperbody.urdf",
        left_ee_frame: str = "zarm_l7_link",
        right_ee_frame: str = "zarm_r7_link",
        qp_solver: Optional[str] = None,
    ) -> None:
        self.config = self._load_config(config_file)

        self.scale_factor = float(self.config.get("scale_factor", 1.0))
        self.left_base = np.array(self.config["left_base"], dtype=float)
        self.right_base = np.array(self.config["right_base"], dtype=float)
        self.left_wrist_align = np.array(self.config["left_wrist"], dtype=float)
        self.right_wrist_align = np.array(self.config["right_wrist"], dtype=float)

        lower_bounds_deg = self.config.get("lower_bounds")
        upper_bounds_deg = self.config.get("upper_bounds")
        init_q_deg_raw = self.config.get("init_q")

        if lower_bounds_deg is not None and upper_bounds_deg is not None:
            lower_bounds_deg = np.asarray(lower_bounds_deg, dtype=float).reshape(-1)
            upper_bounds_deg = np.asarray(upper_bounds_deg, dtype=float).reshape(-1)
            if lower_bounds_deg.shape != (10,) or upper_bounds_deg.shape != (10,):
                raise ValueError(
                    "Expected lower_bounds/upper_bounds to be 10D (left5+right5) in config_kuavo.yaml"
                )
            self.upper5_lower = lower_bounds_deg * np.pi / 180.0
            self.upper5_upper = upper_bounds_deg * np.pi / 180.0
        else:
            self.upper5_lower = None
            self.upper5_upper = None

        self.init_q14: np.ndarray | None = None
        if init_q_deg_raw is not None:
            init_q_deg = np.asarray(init_q_deg_raw, dtype=float).reshape(-1)
            if init_q_deg.shape == (14,):
                self.init_q14 = init_q_deg * np.pi / 180.0
                self.upper5_init = np.concatenate([init_q_deg[0:5], init_q_deg[7:12]]) * np.pi / 180.0
            elif init_q_deg.shape == (10,):
                # Backward compatibility: legacy init_q is 10D (left5+right5). Embed into 14D with wrists=0.
                self.upper5_init = init_q_deg * np.pi / 180.0
                q14_deg = np.zeros((14,), dtype=float)
                q14_deg[0:5] = init_q_deg[0:5]
                q14_deg[7:12] = init_q_deg[5:10]
                self.init_q14 = q14_deg * np.pi / 180.0
            else:
                raise ValueError(
                    f"Expected init_q to be 14D ([l1..l7,r1..r7]) or legacy 10D (left5+right5), got shape {init_q_deg.shape}"
                )
        else:
            self.upper5_init = np.zeros((10,), dtype=float)

        urdf_path_abs = Path(urdf_path).resolve()
        if not urdf_path_abs.exists():
            raise FileNotFoundError(f"URDF not found: {urdf_path_abs}")

        self.model: pin.Model = pin.buildModelFromUrdf(str(urdf_path_abs))
        self.data: pin.Data = self.model.createData()

        if not self.model.existFrame(left_ee_frame):
            raise ValueError(f"Left EE frame not found in model: {left_ee_frame}")
        if not self.model.existFrame(right_ee_frame):
            raise ValueError(f"Right EE frame not found in model: {right_ee_frame}")
        self.left_ee_frame = left_ee_frame
        self.right_ee_frame = right_ee_frame

        self.left_names = ArmJointNames7(
            joints7=[
                "zarm_l1_joint",
                "zarm_l2_joint",
                "zarm_l3_joint",
                "zarm_l4_joint",
                "zarm_l5_joint",
                "zarm_l6_joint",
                "zarm_l7_joint",
            ]
        )
        self.right_names = ArmJointNames7(
            joints7=[
                "zarm_r1_joint",
                "zarm_r2_joint",
                "zarm_r3_joint",
                "zarm_r4_joint",
                "zarm_r5_joint",
                "zarm_r6_joint",
                "zarm_r7_joint",
            ]
        )

        self.left_idx = self._resolve_arm_indices(self.left_names)
        self.right_idx = self._resolve_arm_indices(self.right_names)

        self.opt_v_indices = np.concatenate([self.left_idx.v, self.right_idx.v]).astype(int)
        self.opt_q_indices = np.concatenate([self.left_idx.q, self.right_idx.q]).astype(int)

        self.left_task = FrameTask(
            self.left_ee_frame,
            position_cost=5.0,
            orientation_cost=2.0,
            lm_damping=0.1,
        )
        self.right_task = FrameTask(
            self.right_ee_frame,
            position_cost=5.0,
            orientation_cost=2.0,
            lm_damping=0.1,
        )
        self.posture_task = PostureTask(cost=1e-3)
        self.tasks = [self.left_task, self.right_task, self.posture_task]

        self.qp_solver = qp_solver or self._select_qp_solver()

        self.last_valid_r = None
        self.last_left_target: Optional[pin.SE3] = None
        self.last_right_target: Optional[pin.SE3] = None

        print("✅ KuavoUpperbody7DoFIK initialized")
        print(f"   URDF: {urdf_path_abs}")
        print(f"   nq/nv: {self.model.nq}/{self.model.nv}")
        print(f"   EE frames: left={self.left_ee_frame}, right={self.right_ee_frame}")
        print(f"   QP solver: {self.qp_solver} (available: {qpsolvers.available_solvers})")
        if self.upper5_lower is not None:
            print("   Using upper5 bounds from config_kuavo.yaml (10D) to tighten limits")

    def _load_config(self, config_file: str) -> dict:
        with open(config_file, "r") as f:
            return yaml.safe_load(f)

    def _select_qp_solver(self) -> str:
        if "daqp" in qpsolvers.available_solvers:
            return "daqp"
        if "osqp" in qpsolvers.available_solvers:
            return "osqp"
        return qpsolvers.available_solvers[0]

    def _resolve_arm_indices(self, names: ArmJointNames7) -> ArmJointIndices7:
        q_idx: list[int] = []
        v_idx: list[int] = []
        for jn in names.joints7:
            if not self.model.existJointName(jn):
                raise ValueError(f"Joint not found in model: {jn}")
            jid = self.model.getJointId(jn)
            q_idx.append(int(self.model.joints[jid].idx_q))
            v_idx.append(int(self.model.joints[jid].idx_v))
        return ArmJointIndices7(q=np.array(q_idx, dtype=int), v=np.array(v_idx, dtype=int))

    def get_initial_q_arms(self) -> np.ndarray:
        if self.init_q14 is not None:
            return self.init_q14.copy()

        q = np.zeros((14,), dtype=float)
        q[0:5] = self.upper5_init[0:5]
        q[5:7] = 0.0
        q[7:12] = self.upper5_init[5:10]
        q[12:14] = 0.0
        return q

    def _embed_q14_into_full_q(self, q0_14d: np.ndarray) -> np.ndarray:
        if q0_14d.shape != (14,):
            raise ValueError(f"Expected q0_14d shape (14,), got {q0_14d.shape}")

        q_full = pin.neutral(self.model)

        left7 = q0_14d[0:7]
        for i, jn in enumerate(self.left_names.joints7):
            jid = self.model.getJointId(jn)
            q_full[int(self.model.joints[jid].idx_q)] = float(left7[i])

        right7 = q0_14d[7:14]
        for i, jn in enumerate(self.right_names.joints7):
            jid = self.model.getJointId(jn)
            q_full[int(self.model.joints[jid].idx_q)] = float(right7[i])

        return q_full

    def compute_targets_from_vr(self, r: dict) -> tuple[pin.SE3, pin.SE3]:
        left_target, right_target = self._compute_targets_from_vr(r)
        self.last_left_target = left_target
        self.last_right_target = right_target
        return left_target, right_target

    def _compute_targets_from_vr(self, r: dict) -> tuple[pin.SE3, pin.SE3]:
        # avp_stream returns TrackingData objects. Convert everything we use into
        # plain numpy arrays and never keep references to internal grpc buffers.
        r_safe = {
            "left_fingers": np.array(r["left_fingers"], dtype=float, copy=True),
            "right_fingers": np.array(r["right_fingers"], dtype=float, copy=True),
            "left_wrist": np.array(r["left_wrist"], dtype=float, copy=True),
            "right_wrist": np.array(r["right_wrist"], dtype=float, copy=True),
        }

        if self.last_valid_r is None:
            self.last_valid_r = {k: v.copy() for k, v in r_safe.items()}

        is_left_missing = np.all(r_safe["left_fingers"][1][0, :3] == 0)
        is_right_missing = np.all(r_safe["right_fingers"][1][0, :3] == 0)
        if is_left_missing or is_right_missing:
            r_safe = self.last_valid_r
        else:
            self.last_valid_r = {k: v.copy() for k, v in r_safe.items()}

        left_wrist = r_safe["left_wrist"][0]
        right_wrist = r_safe["right_wrist"][0]

        left_target_T = self.left_base @ left_wrist @ self.left_wrist_align
        right_target_T = self.right_base @ right_wrist @ self.right_wrist_align

        left_R = left_target_T[:3, :3]
        right_R = right_target_T[:3, :3]
        left_t = left_target_T[:3, 3] * self.scale_factor
        right_t = right_target_T[:3, 3] * self.scale_factor

        return pin.SE3(left_R, left_t), pin.SE3(right_R, right_t)

    def _build_reduced_qp(
        self,
        configuration: pink.Configuration,
        dt: float,
        damping: float,
    ) -> qpsolvers.Problem:
        H_full = damping * configuration.tangent.eye
        c_full = configuration.tangent.zeros.copy()
        for task in self.tasks:
            H_task, c_task = task.compute_qp_objective(configuration)
            H_full += H_task
            c_full += c_task

        idx = self.opt_v_indices
        H = H_full[np.ix_(idx, idx)]
        c = c_full[idx]

        q = configuration.q
        q_min_model = self.model.lowerPositionLimit
        q_max_model = self.model.upperPositionLimit
        v_max = getattr(self.model, "velocityLimit", None)

        Delta_min = np.full((idx.shape[0],), -np.inf, dtype=float)
        Delta_max = np.full((idx.shape[0],), np.inf, dtype=float)

        for k, v_idx in enumerate(idx):
            q_idx = int(self.opt_q_indices[k])

            lower = float(q_min_model[q_idx] - q[q_idx])
            upper = float(q_max_model[q_idx] - q[q_idx])

            if self.upper5_lower is not None and self.upper5_upper is not None:
                if 0 <= k <= 4:
                    lower = max(lower, float(self.upper5_lower[k] - q[q_idx]))
                    upper = min(upper, float(self.upper5_upper[k] - q[q_idx]))
                elif 7 <= k <= 11:
                    kk = k - 2
                    lower = max(lower, float(self.upper5_lower[kk] - q[q_idx]))
                    upper = min(upper, float(self.upper5_upper[kk] - q[q_idx]))

            if v_max is not None and len(v_max) == self.model.nv:
                vmax = float(v_max[int(v_idx)])
                lower = max(lower, -vmax * dt)
                upper = min(upper, vmax * dt)

            Delta_min[k] = lower
            Delta_max[k] = upper

        I = np.eye(idx.shape[0])
        G = np.vstack([I, -I])
        h = np.hstack([Delta_max, -Delta_min])

        return qpsolvers.Problem(H, c, G, h, None, None)

    def _solve_full7_qp(
        self,
        configuration: pink.Configuration,
        dt: float,
        n_iters: int = 5,
        damping: float = 1e-8,
        tol: float = 1e-4,
    ) -> None:
        for _ in range(n_iters):
            self.posture_task.set_target_from_configuration(configuration)

            err = np.hstack(
                [
                    self.left_task.compute_error(configuration),
                    self.right_task.compute_error(configuration),
                ]
            )
            if float(np.linalg.norm(err)) < tol:
                break

            problem = self._build_reduced_qp(configuration, dt=dt, damping=damping)
            result = qpsolvers.solve_problem(problem, solver=self.qp_solver)
            if not result.found or result.x is None:
                raise RuntimeError(f"QP solver failed: {result}")

            Delta_sub = result.x
            v_sub = Delta_sub / dt

            v_full = np.zeros((self.model.nv,), dtype=float)
            v_full[self.opt_v_indices] = v_sub
            configuration.integrate_inplace(v_full, dt)

    def solve_from_world_targets(
        self,
        q0_14d: np.ndarray,
        left_target: pin.SE3,
        right_target: pin.SE3,
        dt: float = 1 / 90.0,
    ) -> np.ndarray:
        q0_14d = np.asarray(q0_14d, dtype=float).reshape(-1)

        q_full = self._embed_q14_into_full_q(q0_14d)
        configuration = pink.Configuration(self.model, self.data, q_full)

        self.left_task.set_target(left_target)
        self.right_task.set_target(right_target)

        self._solve_full7_qp(configuration, dt=dt)

        q_out = np.zeros((14,), dtype=float)
        for i, jn in enumerate(self.left_names.joints7):
            jid = self.model.getJointId(jn)
            q_out[i] = float(configuration.q[int(self.model.joints[jid].idx_q)])
        for i, jn in enumerate(self.right_names.joints7):
            jid = self.model.getJointId(jn)
            q_out[7 + i] = float(configuration.q[int(self.model.joints[jid].idx_q)])

        return q_out


VISION_PRO_IP = "192.168.31.9"  # fallback if not set in config_kuavo.yaml

URDF_PATH = Path(__file__).parent / "assets" / "kuavo_upperbody" / "urdf" / "kuavo_upperbody.urdf"
VIZ_PORT = 8092

# Real-control defaults. Override them by ROS params, e.g.
#   _arm_topic:=/kuavo_arm_traj _publish_unit:=rad _enable_viser:=true
ROS_ARM_TOPIC = "/kuavo_arm_traj"
ROS_PUBLISH_UNIT = "deg"  # "deg" matches your real_control.py example; use "rad" if your subscriber expects SI units.
ROS_WAIT_FOR_SUBSCRIBER = True
ROS_WAIT_TIMEOUT_S = 5.0
ENABLE_VISER_DEFAULT = False
LOAD_URDF_MESHES_DEFAULT = False


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def copy_tracking_data(r) -> dict:
    """Convert avp_stream TrackingData into a plain dict of numpy arrays."""
    return {
        "left_wrist": np.array(r["left_wrist"], dtype=float, copy=True),
        "right_wrist": np.array(r["right_wrist"], dtype=float, copy=True),
        "left_fingers": np.array(r["left_fingers"], dtype=float, copy=True),
        "right_fingers": np.array(r["right_fingers"], dtype=float, copy=True),
    }


class DummyFrame:
    def __init__(self):
        self.position = np.zeros(3, dtype=float)
        self.wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


class DummyScene:
    def __init__(self):
        self.world_axes = type("WorldAxes", (), {"visible": False})()

    def add_grid(self, *args, **kwargs):
        return None

    def add_frame(self, *args, **kwargs):
        return DummyFrame()


class DummyServer:
    def __init__(self):
        self.scene = DummyScene()


class DummyUrdfViz:
    def update_cfg(self, cfg):
        return None


def build_urdf_viz(enable_viser: bool, load_meshes: bool):
    if not enable_viser:
        joint_names = []
        for prefix in ("zarm_l", "zarm_r"):
            for i in range(1, 8):
                joint_names.append(f"{prefix}{i}_joint")
        joint_name_to_index = {name: i for i, name in enumerate(joint_names)}
        print("[teleop_kuavo_7dof_ros] Viser disabled. ROS arm publishing is still enabled.")
        return DummyServer(), DummyUrdfViz(), joint_name_to_index

    import viser
    from viser.extras import ViserUrdf
    import yourdfpy

    server = viser.ViserServer(port=VIZ_PORT)
    server.scene.world_axes.visible = True
    server.scene.add_grid("/grid", width=2, height=2)

    if not URDF_PATH.exists():
        raise FileNotFoundError(f"Kuavo URDF 不存在: {URDF_PATH}")

    urdf_model = yourdfpy.URDF.load(
        str(URDF_PATH),
        load_meshes=load_meshes,
        load_collision_meshes=False,
    )
    viser_urdf = ViserUrdf(
        server,
        urdf_or_path=urdf_model,
        load_meshes=load_meshes,
        load_collision_meshes=False,
    )

    joints = list(urdf_model.actuated_joints)
    joint_name_to_index = {j.name: i for i, j in enumerate(joints)}

    print(f"[teleop_kuavo_7dof_ros] URDF 加载完成，可动关节数: {len(joints)}")
    print(f"[teleop_kuavo_7dof_ros] Web 可视化地址: http://localhost:{VIZ_PORT}")

    return server, viser_urdf, joint_name_to_index


def apply_arm_cfg_to_urdf(q_arms: np.ndarray, cfg: np.ndarray, name_to_idx: dict):
    if q_arms.shape[0] != 14:
        raise ValueError(f"q_arms 期望为 14 维，当前为 {q_arms.shape[0]} 维")

    for i in range(7):
        joint_name = f"zarm_l{i+1}_joint"
        idx = name_to_idx.get(joint_name)
        if idx is not None and 0 <= idx < cfg.shape[0]:
            cfg[idx] = float(q_arms[i])

    for i in range(7):
        joint_name = f"zarm_r{i+1}_joint"
        idx = name_to_idx.get(joint_name)
        if idx is not None and 0 <= idx < cfg.shape[0]:
            cfg[idx] = float(q_arms[7 + i])


def _lpf_step(prev: np.ndarray, x: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """First-order low-pass (exponential smoothing).

    If tau<=0 or dt<=0, returns x.
    """
    if tau <= 0.0 or dt <= 0.0:
        return np.asarray(x, dtype=float)
    alpha = float(np.exp(-float(dt) / float(tau)))
    return alpha * np.asarray(prev, dtype=float) + (1.0 - alpha) * np.asarray(x, dtype=float)


def main():
    if not rospy.core.is_initialized():
        rospy.init_node("kuavo_teleop_7dof_ros", anonymous=True)

    enable_viser = _as_bool(rospy.get_param("~enable_viser", os.environ.get("KUAVO_ENABLE_VISER", ENABLE_VISER_DEFAULT)))
    load_urdf_meshes = _as_bool(rospy.get_param("~load_urdf_meshes", os.environ.get("KUAVO_LOAD_URDF_MESHES", LOAD_URDF_MESHES_DEFAULT)))

    server, viser_urdf, joint_name_to_index = build_urdf_viz(enable_viser, load_urdf_meshes)
    cfg = np.zeros(len(joint_name_to_index), dtype=float)

    # 可视化：显示 VR->robot 变换后的左右 target
    left_target_axes = server.scene.add_frame("/left_target", show_axes=True, axes_length=0.08)
    right_target_axes = server.scene.add_frame("/right_target", show_axes=True, axes_length=0.08)

    # 可视化：显示机器人左右第 7 关节（或其对应 link frame）的坐标轴
    left_j7_axes = server.scene.add_frame("/left_j7", show_axes=True, axes_length=0.08)
    right_j7_axes = server.scene.add_frame("/right_j7", show_axes=True, axes_length=0.08)

    def se3_to_pose(se3: pin.SE3):
        if not enable_viser:
            return np.zeros(3, dtype=float), np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        quat_xyzw = pin.Quaternion(se3.rotation)
        return se3.translation, np.array([quat_xyzw.w, quat_xyzw.x, quat_xyzw.y, quat_xyzw.z])

    arm_solver = KuavoUpperbody7DoFIK(config_file="config_kuavo.yaml")

    ros_arm_topic = str(rospy.get_param("~arm_topic", arm_solver.config.get("ros_arm_topic", ROS_ARM_TOPIC)))
    ros_publish_unit = str(rospy.get_param("~publish_unit", arm_solver.config.get("ros_publish_unit", ROS_PUBLISH_UNIT)))
    ros_wait_for_subscriber = _as_bool(
        rospy.get_param("~wait_for_subscriber", arm_solver.config.get("ros_wait_for_subscriber", ROS_WAIT_FOR_SUBSCRIBER))
    )
    ros_wait_timeout_s = float(
        rospy.get_param("~wait_timeout_s", arm_solver.config.get("ros_wait_timeout_s", ROS_WAIT_TIMEOUT_S))
    )
    ros_joint_names = arm_solver.config.get("ros_joint_names")

    vision_pro_ip = str(arm_solver.config.get("vision_pro_ip", VISION_PRO_IP))
    s = VisionProStreamer(ip=vision_pro_ip)
    snap_monitor = SnapMonitor()

    hand_solver = HandRetarget()

    # Snap transition parameters (from YAML)
    q_ready_deg = arm_solver.config.get("q_ready_deg")
    q_lazy_deg = arm_solver.config.get("q_lazy_deg")
    snap_max_speed_deg_s = float(arm_solver.config.get("snap_max_joint_speed_deg_s", 30.0))
    snap_tol_deg = float(arm_solver.config.get("snap_transition_tol_deg", 0.5))

    # Engage gate: only enter Engage when VR targets are close enough to current EE positions.
    engage_target_pos_tol_m = float(arm_solver.config.get("engage_target_pos_tol_m", 0.08))

    # Engage speed limit: even after Engage, step toward IK solution with bounded joint speed.
    engage_max_speed_deg_s = float(
        arm_solver.config.get("engage_max_joint_speed_deg_s", snap_max_speed_deg_s)
    )
    engage_speed_limit_duration_s = float(
        arm_solver.config.get("engage_speed_limit_duration_s", 2.0)
    )

    # Startup transition: move from init_q to q_ready with speed limit before allowing teleop.
    startup_enable_transition_to_q_ready = bool(
        arm_solver.config.get("startup_enable_transition_to_q_ready", True)
    )
    startup_max_speed_deg_s = float(
        arm_solver.config.get("startup_max_joint_speed_deg_s", snap_max_speed_deg_s)
    )
    startup_tol_deg = float(arm_solver.config.get("startup_transition_tol_deg", snap_tol_deg))

    # Visualization low-pass filter (seconds). 0 disables.
    viz_joint_lpf_tau_s = float(arm_solver.config.get("viz_joint_lpf_tau_s", 0.0))

    # Terminal print (degrees): rate-limited.
    print_q_arms_deg_period_s = float(arm_solver.config.get("print_q_arms_deg_period_s", 0.5))
    last_q_print_t = 0.0

    def _maybe_print_q_arms_deg(q_arms_rad: np.ndarray) -> None:
        nonlocal last_q_print_t
        if print_q_arms_deg_period_s <= 0:
            return
        now_t = time.time()
        if (now_t - last_q_print_t) < print_q_arms_deg_period_s:
            return
        last_q_print_t = now_t
        q_deg = np.rad2deg(np.asarray(q_arms_rad, dtype=float).reshape(-1))
        if q_deg.shape != (14,):
            return
        vals = ", ".join([f"{v:.2f}" for v in q_deg.tolist()])
        print(f"[q_arms_deg] [{vals}]")

    def _as_q14_rad(value) -> np.ndarray | None:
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

    def _resolve_frame_id_any(names: list[str]) -> int | None:
        for n in names:
            try:
                fid = arm_solver.model.getFrameId(n)
                if fid is not None and int(fid) >= 0:
                    return int(fid)
            except Exception:
                continue
        return None

    left_j7_frame_id = None if not enable_viser else _resolve_frame_id_any(["zarm_l7_link", "zarm_l7_joint", "zarm_l7"])
    right_j7_frame_id = None if not enable_viser else _resolve_frame_id_any(["zarm_r7_link", "zarm_r7_joint", "zarm_r7"])

    left_ee_frame_id = int(arm_solver.model.getFrameId(arm_solver.left_ee_frame))
    right_ee_frame_id = int(arm_solver.model.getFrameId(arm_solver.right_ee_frame))

    if left_j7_frame_id is None or right_j7_frame_id is None:
        print(
            "[teleop_kuavo_7dof] WARNING: 未能在 Pinocchio model 中找到第7关节对应的 frame（尝试 zarm_[l|r]7_link/joint）。"
        )

    arm_control = ROSArmController(
        topic=ros_arm_topic,
        joint_names=ros_joint_names,
        publish_unit=ros_publish_unit,
        wait_for_subscriber=ros_wait_for_subscriber,
        wait_timeout_s=ros_wait_timeout_s,
        print_period_s=print_q_arms_deg_period_s,
    )
    hand_control = HandController()

    freq = 90.0
    rate = RateLimiter(frequency=freq)

    q_arms = arm_solver.get_initial_q_arms()
    q_arms_viz = q_arms.copy()
    q_ready = (q_ready_cfg.copy() if q_ready_cfg is not None else q_arms.copy())
    q_lazy = (q_lazy_cfg.copy() if q_lazy_cfg is not None else q_arms.copy())

    # Transition state: when snap toggles, smoothly move toward q_ready/q_lazy.
    transition_target: np.ndarray | None = None
    transition_next_mode: str | None = None
    transition_max_speed_deg_s: float = snap_max_speed_deg_s
    transition_tol_deg: float = snap_tol_deg

    last_dist_print_t = 0.0
    engage_enter_t: float | None = None

    Mode = "Detach"

    # Optional startup move to q_ready (speed-limited)
    if startup_enable_transition_to_q_ready:
        init_err_deg = float(np.max(np.abs((q_ready - q_arms) * 180.0 / np.pi)))
        if init_err_deg > startup_tol_deg:
            Mode = "Transition"
            transition_target = q_ready.copy()
            transition_next_mode = "Detach"
            transition_max_speed_deg_s = startup_max_speed_deg_s
            transition_tol_deg = startup_tol_deg
            print("STARTUP: Transition -> DETACH (move to q_ready with speed limit)")

    print("-------------Teleop (Kuavo + Pink 7DoF IK + Viser Viz) Starts--------------")
    print(f"-------------{Mode} Mode-----------------------------------------------")

    apply_arm_cfg_to_urdf(q_arms, cfg, joint_name_to_index)
    viser_urdf.update_cfg(cfg)
    arm_control.send_cmd(q_arms)

    while not rospy.is_shutdown():
        r_raw = s.get_latest()
        r = copy_tracking_data(r_raw)
        del r_raw

        snap_monitor.update(r)
        if snap_monitor.left.snap_detected:
            if Mode == "Engage":
                # Smoothly transition to q_lazy, then enter Detach.
                engage_enter_t = None
                Mode = "Transition"
                transition_target = q_lazy.copy()
                transition_next_mode = "Detach"
                transition_max_speed_deg_s = snap_max_speed_deg_s
                transition_tol_deg = snap_tol_deg
                print("SNAP: Transition -> DETACH (safe speed)")
            elif Mode == "Detach":
                # Smoothly transition to q_ready, then wait for target alignment before Engage.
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
            _maybe_print_q_arms_deg(q_arms)

            # Update visualization during transition
            apply_arm_cfg_to_urdf(q_arms_viz, cfg, joint_name_to_index)
            viser_urdf.update_cfg(cfg)

            # Show VR targets while transitioning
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

                # Real-time terminal display (rate-limited)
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

            rate.sleep()
            continue

        left_target, right_target = arm_solver.compute_targets_from_vr(r)
        p, q = se3_to_pose(left_target)
        left_target_axes.position = p
        left_target_axes.wxyz = q
        p, q = se3_to_pose(right_target)
        right_target_axes.position = p
        right_target_axes.wxyz = q

        t1 = time.time()
        q_prev = q_arms.copy()
        q_sol = arm_solver.solve_from_world_targets(
            q_prev,
            left_target=left_target,
            right_target=right_target,
            dt=rate.period,
        )
        # Apply speed limit only for the first few seconds after entering Engage,
        # then release (directly follow IK solution).
        if engage_enter_t is None:
            engage_enter_t = time.time()
        if (time.time() - engage_enter_t) < engage_speed_limit_duration_s:
            q_arms = _step_towards(q_prev, q_sol, engage_max_speed_deg_s, rate.period)
        else:
            q_arms = q_sol
        q_arms_viz = _lpf_step(q_arms_viz, q_arms, rate.period, viz_joint_lpf_tau_s)
        t2 = time.time()
        print("solve frequency (IK only): ", 1.0 / max(1e-6, (t2 - t1)))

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

        left_hand_angles, right_hand_angles = hand_solver.solve_fingers_angles(r)

        arm_control.send_cmd(q_arms)
        hand_control.send_cmd(left_hand_angles, right_hand_angles)
        _maybe_print_q_arms_deg(q_arms)

        apply_arm_cfg_to_urdf(q_arms_viz, cfg, joint_name_to_index)
        viser_urdf.update_cfg(cfg)

        rate.sleep()


if __name__ == "__main__":
    main()
