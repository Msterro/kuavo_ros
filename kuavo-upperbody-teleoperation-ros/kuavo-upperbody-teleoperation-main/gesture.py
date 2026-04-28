from typing import Optional
import time

import numpy as np


class SnapMonitorOneSide:
    def __init__(self, chirality: Optional[str] = None):
        self.hand_side = chirality

        self.snap_detected = False
        self.last_snap_time = 0.0
        self.prev_distance13: float | None = None
        self.prev_distance03: float | None = None
        self.prev_movement1: float | None = None
        self.last_update_time = 0.0

        # set threshold
        self.cooldown = 1.1
        self.threshold_speed13 = 0.20
        self.threshold_speed03 = 0.20
        self.threshold_speed1 = 0.30

    def update(self, fingers: np.ndarray) -> None:
        current_time = time.time()
        time_interval = current_time - self.last_update_time
        if time_interval < 0.1:
            self.snap_detected = False
            return

        self.last_update_time = current_time

        thumb_tip_pos = fingers[4, :3, 3]
        index_tip_pos = fingers[9, :3, 3]
        middle_tip_pos = fingers[14, :3, 3]
        distance13 = float(np.linalg.norm(thumb_tip_pos - middle_tip_pos))
        distance03 = float(np.linalg.norm(middle_tip_pos))

        if self.hand_side == "left":
            movement1 = float(thumb_tip_pos[0] - thumb_tip_pos[1] - thumb_tip_pos[2])
        else:
            movement1 = float(-thumb_tip_pos[0] + thumb_tip_pos[1] + thumb_tip_pos[2])

        # initialize previous values
        if self.prev_distance13 is None:
            self.prev_distance13 = distance13
            self.prev_distance03 = distance03
            self.prev_movement1 = movement1
            return

        # calculate the speed
        speed13 = (distance13 - self.prev_distance13) / time_interval
        speed03 = (self.prev_distance03 - distance03) / time_interval
        speed1 = (movement1 - self.prev_movement1) / time_interval
        _distance23 = float(np.linalg.norm(index_tip_pos - middle_tip_pos))

        # main function
        if speed13 > self.threshold_speed13 and speed03 > self.threshold_speed03 and speed1 > self.threshold_speed1:
            if current_time - self.last_snap_time > self.cooldown:
                self.snap_detected = True
                self.last_snap_time = current_time
        else:
            self.snap_detected = False

        # update previous value
        self.prev_distance13 = distance13
        self.prev_distance03 = distance03
        self.prev_movement1 = movement1


class SnapMonitor:
    def __init__(self):
        self.left = SnapMonitorOneSide(chirality="left")
        self.right = SnapMonitorOneSide(chirality="right")

    def update(self, r: dict) -> None:
        self.left.update(r["left_fingers"])
        self.right.update(r["right_fingers"])

