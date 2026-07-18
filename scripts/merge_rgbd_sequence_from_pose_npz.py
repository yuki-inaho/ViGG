#!/usr/bin/env python3
"""Merge an RGB-FoV depth sequence using camera-to-global poses from NPZ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--pose-npz", type=Path, required=True)
    parser.add_argument("--pose-key", default="refined_camera_to_global")
    parser.add_argument("--output-ply", type=Path, required=True)
    parser.add_argument("--depth-dir-name", default="mapped_depth")
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--voxel-size-m", type=float, default=0.0025)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_intrinsics(session_dir: Path) -> np.ndarray:
    path = session_dir / "camera_parameters" / "rgb_camera_param.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    matrix = np.asarray(payload["K"], dtype=np.float64).reshape(3, 3)
    if not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError(f"invalid RGB intrinsics in {path}")
    return matrix


def frame_cloud(
    session_dir: Path,
    stem: str,
    depth_dir_name: str,
    intrinsics: np.ndarray,
    depth_scale: float,
) -> o3d.geometry.PointCloud:
    bgr = cv2.imread(str(session_dir / "rgb" / f"{stem}_rgb.png"), cv2.IMREAD_COLOR)
    depth = cv2.imread(
        str(session_dir / depth_dir_name / f"{stem}_depth.png"), cv2.IMREAD_UNCHANGED
    )
    if bgr is None or depth is None:
        raise FileNotFoundError(f"missing RGB or {depth_dir_name} depth for {stem}")
    if bgr.shape[:2] != depth.shape:
        raise ValueError(f"RGB/depth shape mismatch for {stem}")
    valid = (depth > 0) & (depth < np.iinfo(np.uint16).max)
    y, x = np.nonzero(valid)
    z = depth[y, x].astype(np.float64) * depth_scale
    points = np.column_stack(
        (
            (x - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (y - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
        )
    )
    colors = bgr[y, x][:, ::-1].astype(np.float64) / 255.0
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def main() -> int:
    args = parse_args()
    output_ply = args.output_ply.resolve()
    summary_path = output_ply.with_suffix(".json")
    if (output_ply.exists() or summary_path.exists()) and not args.overwrite:
        raise FileExistsError(f"output exists: {output_ply} or {summary_path}")
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.pose_npz, allow_pickle=False) as archive:
        frames = [str(value) for value in archive["frame_stems"]]
        poses = np.asarray(archive[args.pose_key], dtype=np.float64)
    if poses.shape != (len(frames), 4, 4) or not np.isfinite(poses).all():
        raise ValueError("invalid pose array")
    intrinsics = load_intrinsics(args.session_dir)
    merged = o3d.geometry.PointCloud()
    input_points = 0
    per_frame_points = []
    for index, (stem, pose) in enumerate(zip(frames, poses, strict=True)):
        cloud = frame_cloud(
            args.session_dir, stem, args.depth_dir_name, intrinsics, args.depth_scale
        )
        count = len(cloud.points)
        input_points += count
        per_frame_points.append(count)
        cloud.transform(pose)
        merged += cloud
        merged = merged.voxel_down_sample(args.voxel_size_m)
        print(f"merge {index + 1}/{len(frames)} points={len(merged.points)}", flush=True)
    if not o3d.io.write_point_cloud(str(output_ply), merged, write_ascii=False):
        raise RuntimeError(f"failed to write {output_ply}")
    points = np.asarray(merged.points)
    colors = np.asarray(merged.colors)
    summary = {
        "schema_version": 1,
        "frame_count": len(frames),
        "pose_source": str(args.pose_npz.resolve()),
        "pose_key": args.pose_key,
        "depth_source": args.depth_dir_name,
        "coordinate_frame": f"{frames[0]} RGB camera",
        "depth_scale": args.depth_scale,
        "voxel_size_m": args.voxel_size_m,
        "input_points": input_points,
        "merged_points": len(points),
        "per_frame_input_points": per_frame_points,
        "finite": bool(np.isfinite(points).all()),
        "has_colors": bool(len(colors) == len(points)),
        "bounds_min_m": points.min(axis=0).tolist(),
        "bounds_max_m": points.max(axis=0).tolist(),
        "output_ply": str(output_ply),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
