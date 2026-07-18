#!/usr/bin/env python3
"""Register an RGB-D sequence with LightGlue matches and a VGGT pose prior.

The VGGT camera poses are used only as a relative-rotation / epipolar prior.
Their translation magnitude is intentionally discarded for the epipolar gate;
the metric translation is estimated from the aligned RGB-D correspondences.
Adjacent transforms initialize a local pose graph, and quality-approved wider
edges constrain its optimization.  The optional merged PLY is expressed in
frame 0's RGB camera coordinate system.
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
    parser.add_argument(
        "--rough-trajectory-npz",
        type=Path,
        default=None,
        help=(
            "Optional prior registration NPZ. Its optimized_frame_to_first poses "
            "become the stricter feature-selection prior."
        ),
    )
    parser.add_argument(
        "--initialize-pose-graph-from-rough",
        action="store_true",
        help=(
            "Initialize pose-graph nodes from --rough-trajectory-npz instead of "
            "the sequential RANSAC chain. RANSAC edges are still re-estimated."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-count", type=int, default=30)
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument(
        "--matching-depth-dir",
        default="mapped_depth_dense",
        help="Depth subdirectory used to lift LightGlue matches to 3-D.",
    )
    parser.add_argument(
        "--merge-depth-dir",
        default="mapped_depth",
        help="Depth subdirectory used for the final point-cloud merge.",
    )
    parser.add_argument(
        "--epipolar-threshold-px",
        type=float,
        default=2.0,
        help="Maximum square-root Sampson distance for the scale-free prior.",
    )
    parser.add_argument(
        "--min-lightglue-score",
        type=float,
        default=0.0,
        help="Discard LightGlue matches below this confidence score before geometry.",
    )
    parser.add_argument(
        "--trajectory-3d-gate-m",
        type=float,
        default=None,
        help=(
            "Optional strict 3-D residual gate against the selection-prior transform."
        ),
    )
    parser.add_argument(
        "--strict-prior-gates",
        action="store_true",
        help=(
            "Reject a pair when epipolar or rough-trajectory gating leaves too "
            "few matches instead of falling back to a looser candidate set."
        ),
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
    parser.add_argument("--min-ransac-inliers", type=int, default=20)
    parser.add_argument("--max-median-residual-m", type=float, default=0.03)
    parser.add_argument("--max-rotation-delta-deg", type=float, default=5.0)
    parser.add_argument(
        "--pose-graph-window",
        type=int,
        default=2,
        help="Register frame pairs up to this index gap; gap>1 edges are optional constraints.",
    )
    parser.add_argument("--pose-graph-edge-prune-threshold", type=float, default=0.25)
    parser.add_argument(
        "--rough-pose-graph-weight",
        type=float,
        default=0.0,
        help=(
            "Information weight for adjacent rough-trajectory pose-graph constraints. "
            "Zero disables them."
        ),
    )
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


def load_rough_trajectory_poses(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as archive:
        pose_keys = (
            "optimized_frame_to_first",
            "fitted_frame_to_first",
            "gentle_cubic_frame_to_first",
        )
        pose_key = next((key for key in pose_keys if key in archive.files), None)
        if pose_key is None:
            raise KeyError(
                f"{path} must contain frame_stems and one of {pose_keys}"
            )
        if "frame_stems" not in archive.files:
            raise KeyError(f"{path} is missing frame_stems")
        stems = [str(value) for value in archive["frame_stems"]]
        poses = np.asarray(archive[pose_key], dtype=np.float64)
    if poses.shape != (len(stems), 4, 4):
        raise ValueError(f"Unexpected {pose_key} shape {poses.shape} in {path}")
    if len(stems) != len(set(stems)) or not np.isfinite(poses).all():
        raise ValueError(f"Non-unique frame stems or non-finite trajectory in {path}")
    if not np.allclose(poses[:, 3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-5):
        raise ValueError(f"{pose_key} poses in {path} are not homogeneous")
    return dict(zip(stems, poses))


def sorted_frames(session_dir: Path, frame_count: int) -> list[str]:
    rgb_dir = session_dir / "rgb"
    frames = sorted(path.name.removesuffix("_rgb.png") for path in rgb_dir.glob("*_rgb.png"))
    if frame_count < 2:
        raise ValueError("--frame-count must be at least 2")
    if len(frames) < frame_count:
        raise ValueError(f"Requested {frame_count} frames but found only {len(frames)} in {rgb_dir}")
    return frames[:frame_count]


def read_frame(session_dir: Path, stem: str, depth_dir_name: str) -> Tuple[np.ndarray, np.ndarray]:
    rgb_path = session_dir / "rgb" / f"{stem}_rgb.png"
    depth_path = session_dir / depth_dir_name / f"{stem}_depth.png"
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise FileNotFoundError(f"Missing RGB or {depth_dir_name} depth for {stem}")
    if depth.ndim != 2 or bgr.shape[:2] != depth.shape:
        raise ValueError(f"RGB/depth shape mismatch for {stem}: {bgr.shape} vs {depth.shape}")
    return bgr, depth


def read_depth(session_dir: Path, stem: str, depth_dir_name: str,
               expected_shape: Tuple[int, int]) -> np.ndarray:
    depth_path = session_dir / depth_dir_name / f"{stem}_depth.png"
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Missing {depth_dir_name} depth for {stem}")
    if depth.ndim != 2 or depth.shape != expected_shape:
        raise ValueError(
            f"Unexpected {depth_dir_name} depth shape for {stem}: "
            f"{depth.shape} vs {expected_shape}"
        )
    return depth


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
                  selection_prior_1_from_0: np.ndarray,
                  vggt_prior_1_from_0: np.ndarray,
                  args: argparse.Namespace) -> Tuple[np.ndarray, Dict[str, Any]]:
    with torch.inference_mode():
        keypoints0, keypoints1, scores = matcher.extract_and_match(image0, image1)
    pixels0 = keypoints0.detach().cpu().numpy().astype(np.float64)
    pixels1 = keypoints1.detach().cpu().numpy().astype(np.float64)
    match_scores = scores.detach().cpu().numpy().astype(np.float64)
    points0, valid0 = lift_pixels(pixels0, depth0, intrinsics, args.depth_scale)
    points1, valid1 = lift_pixels(pixels1, depth1, intrinsics, args.depth_scale)
    depth_valid = valid0 & valid1
    score_valid = match_scores >= args.min_lightglue_score
    usable = depth_valid & score_valid
    sampson = sampson_distance_px(
        pixels0, pixels1, selection_prior_1_from_0, intrinsics
    )
    epipolar = usable & (np.sqrt(sampson) <= args.epipolar_threshold_px)
    if int(epipolar.sum()) < args.min_matches:
        if args.strict_prior_gates:
            raise RuntimeError(
                f"Only {int(epipolar.sum())} matches pass the epipolar prior; "
                f"strict mode requires {args.min_matches}"
            )
        candidate = usable
        candidate_mode = "score_and_depth_fallback"
    else:
        candidate = epipolar
        candidate_mode = "selection_prior_epipolar"
    trajectory_residual = np.full(len(points0), np.nan, dtype=np.float64)
    trajectory_consistent = candidate
    if args.trajectory_3d_gate_m is not None:
        trajectory_residual = np.linalg.norm(
            apply_transform(points0, selection_prior_1_from_0) - points1, axis=1
        )
        gated = candidate & (trajectory_residual <= args.trajectory_3d_gate_m)
        if int(gated.sum()) >= args.min_matches:
            trajectory_consistent = gated
            candidate = gated
            candidate_mode += "_and_rough_3d"
        else:
            if args.strict_prior_gates:
                raise RuntimeError(
                    f"Only {int(gated.sum())} matches pass the rough 3-D prior; "
                    f"strict mode requires {args.min_matches}"
                )
            candidate_mode += "_rough_3d_fallback"
    if int(candidate.sum()) < 3:
        raise RuntimeError(
            f"Only {int(candidate.sum())} usable RGB-D matches remain; cannot estimate a rigid transform"
        )

    source = points0[candidate]
    target = points1[candidate]
    rotation_prior = selection_prior_1_from_0[:3, :3]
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
        "score_valid_matches": int(usable.sum()),
        "epipolar_matches": int(epipolar.sum()),
        "trajectory_consistent_matches": int(trajectory_consistent.sum()),
        "candidate_matches": int(candidate.sum()),
        "seed_matches": int(seed_mask.sum()),
        "ransac_input_matches": int(len(ransac_source)),
        "ransac_inliers": int(ransac_inliers.sum()),
        "candidate_mode": candidate_mode,
        "ransac_mode": ransac_mode,
        "median_lightglue_score": float(np.median(match_scores)),
        "median_sampson_px": float(np.median(np.sqrt(sampson[usable]))),
        "median_trajectory_residual_m": (
            None if args.trajectory_3d_gate_m is None or not np.any(epipolar) else
            float(np.median(trajectory_residual[epipolar]))
        ),
        "median_ransac_residual_m": float(np.median(residuals)),
        "rotation_delta_from_selection_prior_deg": rotation_angle_degrees(
            transform[:3, :3], rotation_prior
        ),
        "translation_direction_delta_from_selection_prior_deg": translation_angle_degrees(
            transform[:3, 3], selection_prior_1_from_0[:3, 3]
        ),
        "rotation_delta_from_vggt_deg": rotation_angle_degrees(
            transform[:3, :3], vggt_prior_1_from_0[:3, :3]
        ),
        "translation_direction_delta_from_vggt_deg": translation_angle_degrees(
            transform[:3, 3], vggt_prior_1_from_0[:3, 3]
        ),
        "translation_m": transform[:3, 3].tolist(),
    }
    return transform, record


def assess_pair_quality(record: Dict[str, Any], args: argparse.Namespace) -> None:
    reasons = []
    if record["ransac_inliers"] < args.min_ransac_inliers:
        reasons.append(
            f"ransac_inliers<{args.min_ransac_inliers}"
        )
    if record["median_ransac_residual_m"] > args.max_median_residual_m:
        reasons.append(
            f"median_residual>{args.max_median_residual_m:g}m"
        )
    if record["rotation_delta_from_selection_prior_deg"] > args.max_rotation_delta_deg:
        reasons.append(
            f"rotation_delta>{args.max_rotation_delta_deg:g}deg"
        )
    record["quality_pass"] = not reasons
    record["quality_reasons"] = reasons


def edge_information_weight(record: Dict[str, Any], gap: int,
                            args: argparse.Namespace) -> float:
    inlier_factor = max(record["ransac_inliers"], 3) / max(args.min_ransac_inliers, 1)
    residual_factor = args.ransac_threshold_m / max(
        record["median_ransac_residual_m"], 0.001
    )
    weight = inlier_factor * float(np.clip(residual_factor, 0.25, 4.0))
    if not record["quality_pass"]:
        weight *= 0.1
    if gap > 1:
        weight *= 0.75
    return float(np.clip(weight, 0.05, 100.0))


def edge_pose_residual(frame_to_first: list[np.ndarray], edge: Dict[str, Any]) -> Tuple[float, float]:
    source_index = edge["source_index"]
    target_index = edge["target_index"]
    predicted_target_from_source = (
        np.linalg.inv(frame_to_first[target_index]) @ frame_to_first[source_index]
    )
    measured_target_from_source = edge["transform_target_from_source"]
    rotation_error = rotation_angle_degrees(
        predicted_target_from_source[:3, :3], measured_target_from_source[:3, :3]
    )
    translation_error = float(np.linalg.norm(
        predicted_target_from_source[:3, 3] - measured_target_from_source[:3, 3]
    ))
    return rotation_error, translation_error


def optimize_pose_graph(initial_frame_to_first: list[np.ndarray], edges: list[Dict[str, Any]],
                        rough_prior_edges: list[Tuple[int, int, np.ndarray]],
                        args: argparse.Namespace) -> Tuple[list[np.ndarray], Dict[str, Any]]:
    pose_graph = o3d.pipelines.registration.PoseGraph()
    for pose in initial_frame_to_first:
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(pose))

    included_edges = 0
    optional_edges = 0
    for edge in edges:
        gap = edge["gap"]
        include = gap == 1 or edge["quality_pass"]
        edge["pose_graph_included"] = include
        if not include:
            continue
        weight = edge_information_weight(edge, gap, args)
        edge["pose_graph_information_weight"] = weight
        pose_graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
            edge["source_index"],
            edge["target_index"],
            edge["transform_target_from_source"],
            np.eye(6, dtype=np.float64) * weight,
            uncertain=gap > 1,
        ))
        included_edges += 1
        optional_edges += int(gap > 1)

    for source_index, target_index, transform in rough_prior_edges:
        pose_graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
            source_index,
            target_index,
            transform,
            np.eye(6, dtype=np.float64) * args.rough_pose_graph_weight,
            uncertain=False,
        ))

    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=args.ransac_threshold_m,
        edge_prune_threshold=args.pose_graph_edge_prune_threshold,
        preference_loop_closure=1.0,
        reference_node=0,
    )
    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option,
    )
    optimized = [np.asarray(node.pose, dtype=np.float64) for node in pose_graph.nodes]
    if not np.isfinite(np.asarray(optimized)).all():
        raise RuntimeError("Pose graph optimization produced non-finite poses")

    for edge in edges:
        before_r, before_t = edge_pose_residual(initial_frame_to_first, edge)
        after_r, after_t = edge_pose_residual(optimized, edge)
        edge["initial_pose_graph_rotation_residual_deg"] = before_r
        edge["initial_pose_graph_translation_residual_m"] = before_t
        edge["optimized_pose_graph_rotation_residual_deg"] = after_r
        edge["optimized_pose_graph_translation_residual_m"] = after_t
    return optimized, {
        "included_edges": included_edges,
        "included_optional_edges": optional_edges,
        "rough_prior_edges": len(rough_prior_edges),
        "rough_prior_edge_weight": args.rough_pose_graph_weight,
        "total_candidate_edges": len(edges),
    }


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
    if args.pose_graph_window < 1:
        raise ValueError("--pose-graph-window must be at least 1")
    if not 0.0 <= args.min_lightglue_score <= 1.0:
        raise ValueError("--min-lightglue-score must be in [0, 1]")
    if args.trajectory_3d_gate_m is not None and args.trajectory_3d_gate_m <= 0:
        raise ValueError("--trajectory-3d-gate-m must be positive")
    if args.rough_pose_graph_weight < 0:
        raise ValueError("--rough-pose-graph-weight must be non-negative")
    if args.initialize_pose_graph_from_rough and args.rough_trajectory_npz is None:
        raise ValueError("--initialize-pose-graph-from-rough requires --rough-trajectory-npz")
    check_output_directory(args.output_dir, args.overwrite)
    intrinsics = load_intrinsics(args.session_dir)
    frames = sorted_frames(args.session_dir, args.frame_count)
    vggt_poses = load_vggt_poses(args.vggt_pose_npz)
    missing_prior = [stem for stem in frames if stem not in vggt_poses]
    if missing_prior:
        raise KeyError(f"VGGT pose file does not contain requested frames: {missing_prior[:3]}")
    if args.rough_trajectory_npz is None:
        selection_poses = vggt_poses
        selection_prior_source = "VGGT_camera_to_global"
    else:
        selection_poses = load_rough_trajectory_poses(args.rough_trajectory_npz)
        missing_rough = [stem for stem in frames if stem not in selection_poses]
        if missing_rough:
            raise KeyError(
                "Rough trajectory does not contain requested frames: "
                f"{missing_rough[:3]}"
            )
        selection_prior_source = "rough_frame_to_first"
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    cv2.setRNGSeed(42)
    print(
        f"frames={len(frames)} device={args.device} "
        f"matching_depth={args.matching_depth_dir} merge_depth={args.merge_depth_dir} "
        f"selection_prior={selection_prior_source} "
        f"pose_graph_window={args.pose_graph_window} merge_voxel_m={args.merge_voxel_size}"
    )
    matching_frames = [
        read_frame(args.session_dir, stem, args.matching_depth_dir) for stem in frames
    ]
    matcher = LightGlueMatcher(device=args.device)
    initial_frame_to_first = [np.eye(4, dtype=np.float64)]
    adjacent_transforms: list[np.ndarray] = []
    edge_records: list[Dict[str, Any]] = []
    failed_optional_edges: list[Dict[str, Any]] = []

    max_gap = min(args.pose_graph_window, len(frames) - 1)
    for gap in range(1, max_gap + 1):
        for source_index in range(0, len(frames) - gap):
            target_index = source_index + gap
            source_stem, target_stem = frames[source_index], frames[target_index]
            source_image, source_depth = matching_frames[source_index]
            target_image, target_depth = matching_frames[target_index]
            selection_prior_target_from_source = (
                np.linalg.inv(selection_poses[target_stem]) @ selection_poses[source_stem]
            )
            vggt_prior_target_from_source = (
                np.linalg.inv(vggt_poses[target_stem]) @ vggt_poses[source_stem]
            )
            try:
                transform, record = estimate_pair(
                    matcher,
                    source_image,
                    source_depth,
                    target_image,
                    target_depth,
                    intrinsics,
                    selection_prior_target_from_source,
                    vggt_prior_target_from_source,
                    args,
                )
            except RuntimeError as error:
                if gap == 1:
                    raise RuntimeError(
                        f"Required adjacent edge {source_stem} -> {target_stem} failed"
                    ) from error
                failed_optional_edges.append({
                    "source_index": source_index,
                    "target_index": target_index,
                    "source_stem": source_stem,
                    "target_stem": target_stem,
                    "gap": gap,
                    "error": str(error),
                })
                print(f"skip optional edge {source_index}->{target_index}: {error}")
                continue
            assess_pair_quality(record, args)
            record.update({
                "source_index": source_index,
                "target_index": target_index,
                "source_stem": source_stem,
                "target_stem": target_stem,
                "gap": gap,
                "edge_type": "adjacent" if gap == 1 else "local_loop",
                "transform_target_from_source": transform,
            })
            edge_records.append(record)
            if gap == 1:
                adjacent_transforms.append(transform)
                initial_frame_to_first.append(
                    initial_frame_to_first[-1] @ np.linalg.inv(transform)
                )
            quality = "PASS" if record["quality_pass"] else "WEAK"
            print(
                f"edge {source_index:02d}->{target_index:02d} gap={gap} {quality} "
                f"LG={record['lightglue_matches']} epi={record['epipolar_matches']} "
                f"RANSAC={record['ransac_inliers']}/{record['ransac_input_matches']} "
                f"res={record['median_ransac_residual_m'] * 1000:.1f}mm "
                f"selection_rot_delta="
                f"{record['rotation_delta_from_selection_prior_deg']:.2f}deg"
            )

    pose_graph_initial = initial_frame_to_first
    pose_graph_initial_source = "sequential_RANSAC_chain"
    if args.initialize_pose_graph_from_rough:
        pose_graph_initial = [selection_poses[stem].copy() for stem in frames]
        pose_graph_initial_source = "rough_trajectory"

    rough_prior_edges: list[Tuple[int, int, np.ndarray]] = []
    if args.rough_trajectory_npz is not None and args.rough_pose_graph_weight > 0:
        rough_prior_edges = [
            (
                source_index,
                source_index + 1,
                np.linalg.inv(selection_poses[frames[source_index + 1]])
                @ selection_poses[frames[source_index]],
            )
            for source_index in range(len(frames) - 1)
        ]
    optimized_frame_to_first, pose_graph_stats = optimize_pose_graph(
        pose_graph_initial, edge_records, rough_prior_edges, args
    )
    merged: o3d.geometry.PointCloud | None = None
    merge_input_points = 0
    if not args.skip_merge:
        for index, stem in enumerate(frames):
            image = matching_frames[index][0]
            merge_depth = read_depth(
                args.session_dir, stem, args.merge_depth_dir, image.shape[:2]
            )
            cloud = image_to_point_cloud(image, merge_depth, intrinsics, args.depth_scale)
            merge_input_points += len(cloud.points)
            cloud.transform(optimized_frame_to_first[index])
            if merged is None:
                merged = cloud
            else:
                merged += cloud
            merged = merged.voxel_down_sample(args.merge_voxel_size)
            print(f"merge {index + 1:02d}/{len(frames)} points={len(merged.points)}")

    output_npz = args.output_dir / "pose_graph_vggt_prior_registration.npz"
    np.savez_compressed(
        output_npz,
        frame_stems=np.asarray(frames),
        initial_frame_to_first=np.asarray(pose_graph_initial),
        optimized_frame_to_first=np.asarray(optimized_frame_to_first),
        pair_transforms_current_from_previous=np.asarray(adjacent_transforms),
        edge_indices=np.asarray([
            [edge["source_index"], edge["target_index"]] for edge in edge_records
        ], dtype=np.int32),
        edge_transforms_target_from_source=np.asarray([
            edge["transform_target_from_source"] for edge in edge_records
        ]),
        vggt_camera_to_global=np.asarray([vggt_poses[stem] for stem in frames]),
        selection_prior_frame_to_first=np.asarray([selection_poses[stem] for stem in frames]),
    )
    summary: Dict[str, Any] = {
        "coordinate_frame": f"{frames[0]} RGB camera",
        "matching_depth_source": args.matching_depth_dir,
        "merge_depth_source": args.merge_depth_dir,
        "vggt_pose_convention": "camera_to_global",
        "selection_prior_source": selection_prior_source,
        "pose_graph_initial_source": pose_graph_initial_source,
        "prior_usage": (
            "The selection prior creates a scale-free Sampson gate and optional rough-pose "
            "3-D gate; its rotation plus median RGB-D translation initializes RANSAC selection."
        ),
        "intrinsics": intrinsics,
        "settings": vars(args),
        "frames": frames,
        "pose_graph": pose_graph_stats,
        "edges": edge_records,
        "failed_optional_edges": failed_optional_edges,
        "outputs": {"poses": str(output_npz)},
    }
    if merged is not None:
        merged_path = args.output_dir / (
            f"registered_pose_graph_{len(frames)}_frames_{args.merge_depth_dir}_"
            f"voxel_{args.merge_voxel_size:g}m.ply"
        )
        if not o3d.io.write_point_cloud(
            str(merged_path), merged, write_ascii=False, compressed=True
        ):
            raise RuntimeError(f"Failed to write {merged_path}")
        summary["outputs"]["merged_point_cloud"] = str(merged_path)
        summary["merged_point_count"] = len(merged.points)
        summary["merge_input_points"] = merge_input_points
    summary_path = args.output_dir / "registration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
    print(f"wrote {output_npz}")
    print(f"wrote {summary_path}")
    if merged is not None:
        print(
            f"merge_input_points={merge_input_points} "
            f"merged_points={len(merged.points)}"
        )


if __name__ == "__main__":
    main()
