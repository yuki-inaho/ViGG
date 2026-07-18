#!/usr/bin/env python3
"""Register an RGB-D sequence with LightGlue matches and a VGGT pose prior.

The VGGT camera poses are used only as a relative-rotation / epipolar prior.
Their translation magnitude is intentionally discarded for the epipolar gate;
the metric translation is estimated from the aligned RGB-D correspondences.
Each transform maps the previous RGB camera frame to the current RGB camera
frame.  The optional merged PLY is consequently expressed in frame 0's RGB
camera coordinate system.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.LightGlue import LightGlueMatcher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument(
        "--vggt-pose-npz",
        type=Path,
        required=True,
        help="NPZ containing frame_stems and camera_to_global from VGGT.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-count", type=int, default=30)
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument(
        "--epipolar-threshold-px",
        type=float,
        default=2.0,
        help="Maximum square-root Sampson distance for the scale-free prior.",
    )
    parser.add_argument(
        "--seed-residual-m",
        type=float,
        default=0.05,
        help="3-D residual for selecting the rotation-prior seed correspondences.",
    )
    parser.add_argument(
        "--ransac-threshold-m",
        type=float,
        default=0.03,
        help="Metric 3-D correspondence inlier threshold for Open3D RANSAC.",
    )
    parser.add_argument("--min-matches", type=int, default=12)
    parser.add_argument("--ransac-iterations", type=int, default=50000)
    parser.add_argument("--merge-voxel-size", type=float, default=0.0025)
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_intrinsics(session_dir: Path) -> np.ndarray:
    path = session_dir / "camera_parameters" / "rgb_camera_param.yaml"
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    intrinsics = np.asarray(values["K"], dtype=np.float64).reshape(3, 3)
    if not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError(f"Invalid RGB intrinsics in {path}")
    return intrinsics


def load_vggt_poses(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as archive:
        required = {"frame_stems", "camera_to_global"}
        missing = required.difference(archive.files)
        if missing:
            raise KeyError(f"{path} is missing keys: {sorted(missing)}")
        stems = [str(value) for value in archive["frame_stems"]]
        poses = np.asarray(archive["camera_to_global"], dtype=np.float64)
    if poses.shape != (len(stems), 4, 4):
        raise ValueError(f"Unexpected camera_to_global shape {poses.shape} in {path}")
    if len(stems) != len(set(stems)) or not np.isfinite(poses).all():
        raise ValueError(f"Non-unique frame stems or non-finite pose in {path}")
    if not np.allclose(poses[:, 3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-5):
        raise ValueError(f"camera_to_global poses in {path} are not homogeneous transforms")
    return dict(zip(stems, poses))


def sorted_frames(session_dir: Path, frame_count: int) -> list[str]:
    rgb_dir = session_dir / "rgb"
    frames = sorted(path.name.removesuffix("_rgb.png") for path in rgb_dir.glob("*_rgb.png"))
    if frame_count < 2:
        raise ValueError("--frame-count must be at least 2")
    if len(frames) < frame_count:
        raise ValueError(f"Requested {frame_count} frames but found only {len(frames)} in {rgb_dir}")
    return frames[:frame_count]


def read_frame(session_dir: Path, stem: str) -> Tuple[np.ndarray, np.ndarray]:
    rgb_path = session_dir / "rgb" / f"{stem}_rgb.png"
    depth_path = session_dir / "mapped_depth_dense" / f"{stem}_depth.png"
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise FileNotFoundError(f"Missing RGB or dense depth for {stem}")
    if depth.ndim != 2 or bgr.shape[:2] != depth.shape:
        raise ValueError(f"RGB/depth shape mismatch for {stem}: {bgr.shape} vs {depth.shape}")
    return bgr, depth


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=np.float64)


def sampson_distance_px(points0: np.ndarray, points1: np.ndarray, transform_1_from_0: np.ndarray,
                        intrinsics: np.ndarray) -> np.ndarray:
    """Return scale-invariant Sampson distances for pixels in the two frames."""
    rotation = transform_1_from_0[:3, :3]
    translation = transform_1_from_0[:3, 3]
    translation_norm = np.linalg.norm(translation)
    if translation_norm < 1e-8:
        raise ValueError("VGGT relative translation is too small for an epipolar prior")
    essential = skew(translation / translation_norm) @ rotation
    inv_k = np.linalg.inv(intrinsics)
    fundamental = inv_k.T @ essential @ inv_k
    homogeneous0 = np.column_stack((points0, np.ones(len(points0))))
    homogeneous1 = np.column_stack((points1, np.ones(len(points1))))
    f_x0 = homogeneous0 @ fundamental.T
    ft_x1 = homogeneous1 @ fundamental
    numerator = np.sum(homogeneous1 * f_x0, axis=1) ** 2
    denominator = np.sum(f_x0[:, :2] ** 2, axis=1) + np.sum(ft_x1[:, :2] ** 2, axis=1)
    result = np.full(len(points0), np.inf, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 1e-12)
    return result


def lift_pixels(points: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray,
                depth_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Backproject matched pixels using nearest dense-depth pixels."""
    rounded = np.rint(points).astype(np.int64)
    u, v = rounded[:, 0], rounded[:, 1]
    valid = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    z = np.zeros(len(points), dtype=np.float64)
    z[valid] = depth[v[valid], u[valid]].astype(np.float64) * depth_scale
    valid &= np.isfinite(z) & (z > 0)
    xyz = np.column_stack((
        (points[:, 0] - intrinsics[0, 2]) * z / intrinsics[0, 0],
        (points[:, 1] - intrinsics[1, 2]) * z / intrinsics[1, 1],
        z,
    ))
    return xyz, valid


def fit_rigid(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    if len(source) < 3:
        raise ValueError("At least three correspondences are needed for a rigid transform")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    u_matrix, _, vt_matrix = np.linalg.svd(covariance)
    rotation = vt_matrix.T @ u_matrix.T
    if np.linalg.det(rotation) < 0:
        vt_matrix[-1] *= -1
        rotation = vt_matrix.T @ u_matrix.T
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_center - rotation @ source_center
    return transform


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def ransac_refine(source: np.ndarray, target: np.ndarray, threshold_m: float,
                  iterations: int) -> Tuple[np.ndarray, np.ndarray]:
    source_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source))
    target_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    correspondences = o3d.utility.Vector2iVector(
        np.column_stack((np.arange(len(source)), np.arange(len(source)))).astype(np.int32)
    )
    o3d.utility.random.seed(42)
    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        source_cloud,
        target_cloud,
        correspondences,
        threshold_m,
        ransac_n=3,
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(iterations, 0.999),
    )
    transform = np.asarray(result.transformation, dtype=np.float64)
    residuals = np.linalg.norm(apply_transform(source, transform) - target, axis=1)
    inliers = residuals <= threshold_m
    if int(inliers.sum()) >= 3:
        transform = fit_rigid(source[inliers], target[inliers])
        residuals = np.linalg.norm(apply_transform(source, transform) - target, axis=1)
        inliers = residuals <= threshold_m
    return transform, inliers


def rotation_angle_degrees(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    delta = rotation_a @ rotation_b.T
    cosine = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def translation_angle_degrees(vector_a: np.ndarray, vector_b: np.ndarray) -> float | None:
    norm_a, norm_b = np.linalg.norm(vector_a), np.linalg.norm(vector_b)
    if norm_a < 1e-9 or norm_b < 1e-9:
        return None
    cosine = float(np.clip(np.dot(vector_a, vector_b) / (norm_a * norm_b), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def estimate_pair(matcher: LightGlueMatcher, image0: np.ndarray, depth0: np.ndarray,
                  image1: np.ndarray, depth1: np.ndarray, intrinsics: np.ndarray,
                  prior_1_from_0: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, Dict[str, Any]]:
    with torch.inference_mode():
        keypoints0, keypoints1, scores = matcher.extract_and_match(image0, image1)
    pixels0 = keypoints0.detach().cpu().numpy().astype(np.float64)
    pixels1 = keypoints1.detach().cpu().numpy().astype(np.float64)
    match_scores = scores.detach().cpu().numpy().astype(np.float64)
    points0, valid0 = lift_pixels(pixels0, depth0, intrinsics, args.depth_scale)
    points1, valid1 = lift_pixels(pixels1, depth1, intrinsics, args.depth_scale)
    depth_valid = valid0 & valid1
    sampson = sampson_distance_px(pixels0, pixels1, prior_1_from_0, intrinsics)
    epipolar = depth_valid & (np.sqrt(sampson) <= args.epipolar_threshold_px)
    if int(epipolar.sum()) < args.min_matches:
        candidate = depth_valid
        candidate_mode = "depth_only_fallback"
    else:
        candidate = epipolar
        candidate_mode = "VGGT_epipolar"
    if int(candidate.sum()) < 3:
        raise RuntimeError(
            f"Only {int(candidate.sum())} usable RGB-D matches remain; cannot estimate a rigid transform"
        )

    source = points0[candidate]
    target = points1[candidate]
    rotation_prior = prior_1_from_0[:3, :3]
    metric_translation_seed = np.median(target - source @ rotation_prior.T, axis=0)
    seed_transform = np.eye(4, dtype=np.float64)
    seed_transform[:3, :3] = rotation_prior
    seed_transform[:3, 3] = metric_translation_seed
    seed_residual = np.linalg.norm(apply_transform(source, seed_transform) - target, axis=1)
    seed_mask = seed_residual <= args.seed_residual_m
    if int(seed_mask.sum()) >= args.min_matches:
        ransac_source, ransac_target = source[seed_mask], target[seed_mask]
        ransac_mode = "VGGT_rotation_and_RGBD_translation_seed"
    else:
        ransac_source, ransac_target = source, target
        ransac_mode = candidate_mode

    transform, ransac_inliers = ransac_refine(
        ransac_source, ransac_target, args.ransac_threshold_m, args.ransac_iterations
    )
    if int(ransac_inliers.sum()) < 3 and int(seed_mask.sum()) >= 3:
        transform = fit_rigid(source[seed_mask], target[seed_mask])
        ransac_mode += "_seed_refit_fallback"
        ransac_inliers = np.linalg.norm(
            apply_transform(ransac_source, transform) - ransac_target, axis=1
        ) <= args.ransac_threshold_m

    residuals = np.linalg.norm(apply_transform(ransac_source, transform) - ransac_target, axis=1)
    record: Dict[str, Any] = {
        "lightglue_matches": int(len(pixels0)),
        "depth_valid_matches": int(depth_valid.sum()),
        "epipolar_matches": int(epipolar.sum()),
        "candidate_matches": int(candidate.sum()),
        "seed_matches": int(seed_mask.sum()),
        "ransac_input_matches": int(len(ransac_source)),
        "ransac_inliers": int(ransac_inliers.sum()),
        "candidate_mode": candidate_mode,
        "ransac_mode": ransac_mode,
        "median_sampson_px": float(np.median(np.sqrt(sampson[depth_valid]))),
        "median_ransac_residual_m": float(np.median(residuals)),
        "rotation_delta_from_vggt_deg": rotation_angle_degrees(transform[:3, :3], rotation_prior),
        "translation_direction_delta_from_vggt_deg": translation_angle_degrees(
            transform[:3, 3], prior_1_from_0[:3, 3]
        ),
        "translation_m": transform[:3, 3].tolist(),
    }
    return transform, record


def image_to_point_cloud(bgr: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray,
                         depth_scale: float) -> o3d.geometry.PointCloud:
    height, width = bgr.shape[:2]
    camera = o3d.camera.PinholeCameraIntrinsic(
        width, height, intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    )
    color = o3d.geometry.Image(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    depth_image = o3d.geometry.Image(np.ascontiguousarray(depth))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color, depth_image, depth_scale=1.0 / depth_scale, depth_trunc=65.535,
        convert_rgb_to_intensity=False,
    )
    return o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, camera)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def check_output_directory(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is non-empty: {output_dir} (pass --overwrite to reuse it)")
    output_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    check_output_directory(args.output_dir, args.overwrite)
    intrinsics = load_intrinsics(args.session_dir)
    frames = sorted_frames(args.session_dir, args.frame_count)
    vggt_poses = load_vggt_poses(args.vggt_pose_npz)
    missing_prior = [stem for stem in frames if stem not in vggt_poses]
    if missing_prior:
        raise KeyError(f"VGGT pose file does not contain requested frames: {missing_prior[:3]}")
    print(f"frames={len(frames)} device={args.device} merge_voxel_m={args.merge_voxel_size}")
    matcher = LightGlueMatcher(device=args.device)
    frame_to_first = [np.eye(4, dtype=np.float64)]
    pair_transforms: list[np.ndarray] = []
    pair_records: list[Dict[str, Any]] = []

    first_image, first_depth = read_frame(args.session_dir, frames[0])
    merged: o3d.geometry.PointCloud | None = None
    if not args.skip_merge:
        merged = image_to_point_cloud(first_image, first_depth, intrinsics, args.depth_scale)
        merged = merged.voxel_down_sample(args.merge_voxel_size)

    previous_image, previous_depth = first_image, first_depth
    for index, stem in enumerate(frames[1:], start=1):
        current_image, current_depth = read_frame(args.session_dir, stem)
        prior_current_from_previous = np.linalg.inv(vggt_poses[stem]) @ vggt_poses[frames[index - 1]]
        transform, record = estimate_pair(
            matcher, previous_image, previous_depth, current_image, current_depth,
            intrinsics, prior_current_from_previous, args
        )
        record["source_stem"] = frames[index - 1]
        record["target_stem"] = stem
        record["transform_current_from_previous"] = transform.tolist()
        pair_transforms.append(transform)
        pair_records.append(record)
        frame_to_first.append(frame_to_first[-1] @ np.linalg.inv(transform))
        print(
            f"{index:02d}/{len(frames) - 1}: {record['source_stem']} -> {stem} "
            f"LG={record['lightglue_matches']} epi={record['epipolar_matches']} "
            f"seed={record['seed_matches']} RANSAC={record['ransac_inliers']}/"
            f"{record['ransac_input_matches']} rot_delta={record['rotation_delta_from_vggt_deg']:.2f}deg"
        )
        if merged is not None:
            cloud = image_to_point_cloud(current_image, current_depth, intrinsics, args.depth_scale)
            cloud.transform(frame_to_first[-1])
            merged += cloud
            merged = merged.voxel_down_sample(args.merge_voxel_size)
        previous_image, previous_depth = current_image, current_depth

    output_npz = args.output_dir / "sequential_vggt_prior_registration.npz"
    np.savez_compressed(
        output_npz,
        frame_stems=np.asarray(frames),
        frame_to_first=np.asarray(frame_to_first),
        pair_transforms_current_from_previous=np.asarray(pair_transforms),
        vggt_camera_to_global=np.asarray([vggt_poses[stem] for stem in frames]),
    )
    summary: Dict[str, Any] = {
        "coordinate_frame": f"{frames[0]} RGB camera",
        "depth_source": "mapped_depth_dense",
        "vggt_pose_convention": "camera_to_global",
        "prior_usage": (
            "Relative VGGT rotation/translation direction creates a scale-free Sampson gate; "
            "the VGGT rotation plus median RGB-D translation initializes RANSAC selection."
        ),
        "intrinsics": intrinsics,
        "settings": vars(args),
        "frames": frames,
        "pairs": pair_records,
        "outputs": {"poses": str(output_npz)},
    }
    if merged is not None:
        merged_path = args.output_dir / f"registered_sequential_{len(frames)}_frames_voxel_{args.merge_voxel_size:g}m.ply"
        o3d.io.write_point_cloud(str(merged_path), merged, write_ascii=False, compressed=True)
        summary["outputs"]["merged_point_cloud"] = str(merged_path)
        summary["merged_point_count"] = len(merged.points)
    summary_path = args.output_dir / "registration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
    print(f"wrote {output_npz}")
    print(f"wrote {summary_path}")
    if merged is not None:
        print(f"merged_points={len(merged.points)}")


if __name__ == "__main__":
    main()
