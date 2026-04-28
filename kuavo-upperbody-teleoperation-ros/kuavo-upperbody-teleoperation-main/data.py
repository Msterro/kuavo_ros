#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualize VisionPro hand joint transforms (Nx4x4) in viser.

Assumptions (based on teleop_kuavo_7dof.py usage + VisionPro docs):
- VisionPro streamer returns either:
  - a dict with keys like "right_fingers"/"left_fingers" (preferred), or
  - an object with attributes .right/.left
- Each side is a (N, 4, 4) array of homogeneous transforms in WORLD frame.
	Docs say N=27, but some runtime variants may yield N=25.

Run:
	conda run -n kuavo python data.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

import viser

from avp_stream import VisionProStreamer


Side = Literal["left", "right"]

EXPECTED_JOINTS = 27


def _load_config(config_file: str = "config_kuavo.yaml") -> dict:
	cfg_path = Path(config_file)
	if not cfg_path.exists():
		return {}
	with open(cfg_path, "r") as f:
		return yaml.safe_load(f) or {}


def _ensure_proper_rotation(R: np.ndarray) -> np.ndarray:
	"""Project a near-rotation onto SO(3) (det=+1) for visualization robustness."""
	R = np.asarray(R, dtype=float).reshape(3, 3)
	U, _, Vt = np.linalg.svd(R)
	R_hat = U @ Vt
	if np.linalg.det(R_hat) < 0:
		U[:, -1] *= -1.0
		R_hat = U @ Vt
	return R_hat


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
	"""Convert rotation matrix to quaternion (w, x, y, z)."""
	R = _ensure_proper_rotation(R)
	tr = float(np.trace(R))
	if tr > 0.0:
		S = np.sqrt(tr + 1.0) * 2.0
		w = 0.25 * S
		x = (R[2, 1] - R[1, 2]) / S
		y = (R[0, 2] - R[2, 0]) / S
		z = (R[1, 0] - R[0, 1]) / S
	else:
		# Find the major diagonal element
		if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
			S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
			w = (R[2, 1] - R[1, 2]) / S
			x = 0.25 * S
			y = (R[0, 1] + R[1, 0]) / S
			z = (R[0, 2] + R[2, 0]) / S
		elif R[1, 1] > R[2, 2]:
			S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
			w = (R[0, 2] - R[2, 0]) / S
			x = (R[0, 1] + R[1, 0]) / S
			y = 0.25 * S
			z = (R[1, 2] + R[2, 1]) / S
		else:
			S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
			w = (R[1, 0] - R[0, 1]) / S
			x = (R[0, 2] + R[2, 0]) / S
			y = (R[1, 2] + R[2, 1]) / S
			z = 0.25 * S

	q = np.array([w, x, y, z], dtype=float)
	n = float(np.linalg.norm(q))
	if n <= 0:
		return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
	return q / n


def _extract_side_transforms(data: Any, side: Side) -> np.ndarray:
	"""Return (N,4,4) world transforms for one side."""
	candidate: Any = None

	# Object-style API: data.right / data.left
	if hasattr(data, side):
		candidate = getattr(data, side)

	# Dict-style API
	if candidate is None and isinstance(data, dict):
		for key in (side, f"{side}_fingers", f"{side}_hand", f"{side}_joints"):
			if key in data:
				candidate = data[key]
				break

	if candidate is None:
		raise KeyError(f"Cannot find side '{side}' in incoming data")

	# Some APIs wrap data as a tuple/list, e.g. (meta, transforms)
	if isinstance(candidate, (list, tuple)) and len(candidate) >= 2:
		arr1 = np.asarray(candidate[1])
		if arr1.shape == (27, 4, 4):
			return arr1

	arr = np.asarray(candidate)
	# Accept any (N,4,4)
	if arr.ndim == 3 and arr.shape[1:] == (4, 4):
		return arr
	raise ValueError(
		f"Expected {side} transforms shape (N,4,4), got {arr.shape}"
	)


@dataclass
class HandFrames:
	frames: list[viser.SceneNode]


def _create_hand_frames(
	server: viser.ViserServer,
	side: Side,
	axes_length: float = 0.02,
) -> HandFrames:
	frames: list[viser.SceneNode] = []
	base = f"/{side}_hand"
	for i in range(EXPECTED_JOINTS):
		frames.append(server.scene.add_frame(f"{base}/j{i:02d}", show_axes=True, axes_length=axes_length))
	return HandFrames(frames=frames)


def _update_hand_frames(frames: HandFrames, T_world: np.ndarray) -> None:
	# T_world: (N,4,4)
	T_world = np.asarray(T_world, dtype=float)
	n = int(T_world.shape[0])
	m = len(frames.frames)
	use_n = min(n, m)

	for i in range(use_n):
		Ti = np.asarray(T_world[i], dtype=float)
		p = Ti[:3, 3]
		q = _rot_to_quat_wxyz(Ti[:3, :3])
		frames.frames[i].position = p
		frames.frames[i].wxyz = q

	# If fewer joints than expected, reset the remaining frames to identity to avoid stale poses.
	if use_n < m:
		for i in range(use_n, m):
			frames.frames[i].position = np.zeros((3,), dtype=float)
			frames.frames[i].wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def main() -> None:
	cfg = _load_config("config_kuavo.yaml")
	ip = str(cfg.get("vision_pro_ip", "192.168.31.9"))

	server = viser.ViserServer(port=8093)
	server.scene.world_axes.visible = True
	server.scene.add_grid("/grid", width=1.0, height=1.0)
	print("[data.py] Web 可视化地址: http://localhost:8093")

	show_left = bool(cfg.get("viz_show_left_hand", True))
	show_right = bool(cfg.get("viz_show_right_hand", True))
	axes_length = float(cfg.get("viz_hand_axes_length", 0.02))
	hz = float(cfg.get("viz_hand_rate_hz", 60.0))

	left_frames = _create_hand_frames(server, "left", axes_length=axes_length) if show_left else None
	right_frames = _create_hand_frames(server, "right", axes_length=axes_length) if show_right else None

	streamer = VisionProStreamer(ip=ip)
	print(f"[data.py] VisionProStreamer ip={ip}")

	last_warn_t: dict[str, float] = {"left": 0.0, "right": 0.0}

	period = 1.0 / max(1.0, hz)
	while True:
		data = streamer.get_latest()

		if left_frames is not None:
			try:
				T = _extract_side_transforms(data, "left")
				if T.shape[0] != EXPECTED_JOINTS:
					now_t = time.time()
					if now_t - last_warn_t["left"] > 1.0:
						last_warn_t["left"] = now_t
						print(f"\n[data.py] left joint count={T.shape[0]} (expected {EXPECTED_JOINTS})")
				_update_hand_frames(left_frames, T)
			except Exception as e:
				print(f"\n[data.py] left update failed: {e}")

		if right_frames is not None:
			try:
				T = _extract_side_transforms(data, "right")
				if T.shape[0] != EXPECTED_JOINTS:
					now_t = time.time()
					if now_t - last_warn_t["right"] > 1.0:
						last_warn_t["right"] = now_t
						print(f"\n[data.py] right joint count={T.shape[0]} (expected {EXPECTED_JOINTS})")
				_update_hand_frames(right_frames, T)
			except Exception as e:
				print(f"\n[data.py] right update failed: {e}")

		time.sleep(period)


if __name__ == "__main__":
	main()

