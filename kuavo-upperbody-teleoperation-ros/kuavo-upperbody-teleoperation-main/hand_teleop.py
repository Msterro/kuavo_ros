import json
import socket

import numpy as np


def calculate_angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    cos_theta = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.arccos(cos_theta))


class HandRetarget:
    def __init__(self):
        # gripper parameters
        self.pinching_threshold = 0.02
        self.gripper_limits = (0.0, 90.0)

        # fingers parameters
        self.four_fingers_limits = (40.0, 170.0)
        self.thumb_bending_limits = (15.0, 30.0)
        self.thumb_rotation_limits = (80.0, 150.0)

        # cache
        self.last_valid_left: np.ndarray | None = None
        self.last_valid_right: np.ndarray | None = None
        self.last_valid_left_pinch: float | None = None
        self.last_valid_right_pinch: float | None = None

    def _get_point_angle(self, finger_frames: np.ndarray, origin: int, point1: int, point2: int) -> float:
        vector1 = finger_frames[point1, :3, 3] - finger_frames[origin, :3, 3]
        vector2 = finger_frames[point2, :3, 3] - finger_frames[origin, :3, 3]
        angle = calculate_angle_between_vectors(vector1, vector2) / np.pi * 180.0
        return float(angle)

    def _solve_four_fingers(self, finger_frames: np.ndarray) -> np.ndarray:
        # 顺序是 (little, ring, middle, index)
        four_angles = np.zeros(4)
        for i in range(4):
            angle = self._get_point_angle(finger_frames, 6 + 5 * i, 5 + 5 * i, 9 + 5 * i)
            four_angles[3 - i] = angle

        four_angles = np.clip(four_angles, *self.four_fingers_limits)
        four_angles = (four_angles - self.four_fingers_limits[0]) / (
            self.four_fingers_limits[1] - self.four_fingers_limits[0]
        ) * 1000.0
        return four_angles

    def _solve_thumb(self, finger_frames: np.ndarray, pinch_distance: float) -> tuple[float, float]:
        bending_angle = self._get_point_angle(finger_frames, 1, 4, 6)
        rotation_angle = self._get_point_angle(finger_frames, 6, 3, 21)

        # bending
        bending_angle = float(np.clip(bending_angle, *self.thumb_bending_limits))
        bending_angle = (bending_angle - self.thumb_bending_limits[0]) / (
            self.thumb_bending_limits[1] - self.thumb_bending_limits[0]
        ) * 1000.0

        # rotation
        rotation_angle = float(np.clip(rotation_angle, *self.thumb_rotation_limits))
        rotation_angle = (rotation_angle - self.thumb_rotation_limits[0]) / (
            self.thumb_rotation_limits[1] - self.thumb_rotation_limits[0]
        ) * 1000.0

        # pinch mode exception
        is_pinch_mode = pinch_distance < 0.04
        if is_pinch_mode:
            rotation_angle = 150.0
            pinch_distance = float(np.clip(pinch_distance, 0.01, 0.04))
            bending_angle = 800.0 * (pinch_distance - 0.01) / (0.04 - 0.01) + 400.0

        return float(bending_angle), float(rotation_angle)

    def solve_fingers_angles(self, r: dict) -> tuple[np.ndarray, np.ndarray]:
        # 初始判断需不需要保存cache
        if self.last_valid_left is None:
            self.last_valid_left = r["left_fingers"]
            self.last_valid_left_pinch = float(r["left_pinch_distance"])
        if self.last_valid_right is None:
            self.last_valid_right = r["right_fingers"]
            self.last_valid_right_pinch = float(r["right_pinch_distance"])

        # 左手
        finger_frames = r["left_fingers"]
        pinch_distance = float(r["left_pinch_distance"])

        if finger_frames[1][0, 0] == 0 and finger_frames[1][0, 1] == 0 and finger_frames[1][0, 2] == 0:
            finger_frames = self.last_valid_left
            pinch_distance = float(self.last_valid_left_pinch)
        else:
            self.last_valid_left = finger_frames
            self.last_valid_left_pinch = pinch_distance

        left_four_fingers_angles = self._solve_four_fingers(finger_frames)
        left_thumb_angles = self._solve_thumb(finger_frames, pinch_distance)
        left_angles = np.concatenate((left_four_fingers_angles, left_thumb_angles))

        # 右手
        finger_frames = r["right_fingers"]
        pinch_distance = float(r["right_pinch_distance"])

        if finger_frames[1][0, 0] == 0 and finger_frames[1][0, 1] == 0 and finger_frames[1][0, 2] == 0:
            finger_frames = self.last_valid_right
            pinch_distance = float(self.last_valid_right_pinch)
        else:
            self.last_valid_right = finger_frames
            self.last_valid_right_pinch = pinch_distance

        right_four_fingers_angles = self._solve_four_fingers(finger_frames)
        right_thumb_angles = self._solve_thumb(finger_frames, pinch_distance)
        right_angles = np.concatenate((right_four_fingers_angles, right_thumb_angles))

        return left_angles, right_angles


class UDPServer:
    def __init__(self, server_ip: str, server_port: int):
        self.server = (server_ip, server_port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.settimeout(0.1)

    def send(self, control_cmd: dict) -> None:
        self.socket.sendto(bytes(json.dumps(control_cmd), "utf-8"), self.server)

    def send_raw(self, control_cmd: bytes) -> None:
        self.socket.sendto(control_cmd, self.server)


class HandController:
    def __init__(self, verbose: bool = False):
        self.verbose = bool(verbose)

    def send_cmd(self, left_hand_angles: np.ndarray, right_hand_angles: np.ndarray) -> None:
        # 默认静默；如果要调试手部映射，可用 verbose=True 开启打印。
        if self.verbose:
            print(f"发送左手控制命令: {left_hand_angles}")
            print(f"发送右手控制命令: {right_hand_angles}")
