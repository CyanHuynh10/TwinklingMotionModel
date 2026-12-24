"""Pipeline trích xuất đặc trưng cố định (frozen) cho luồng Vocabulary (Phase 04).

Nguyên tắc thiết kế & chống rò rỉ dữ liệu:
1. Tái sử dụng pipeline giải mã video tuần tự Phase 03 (`src.preprocessing.video_pipeline`) bảo toàn
   thứ tự khung hình, timestamp đơn điệu, orientation gốc, không lật ngang tùy ý, RGB uint8 và
   aspect ratio (`resize_mode="letterbox_max_side"`, `max_side=640`).
2. Khóa toàn bộ tham số trích đặc trưng và checksum asset MediaPipe (`configs/vocabulary_feature_config.json`)
   TRƯỚC KHI xử lý Val và Test; tuyệt đối không dùng Val/Test để chọn cấu hình, ngưỡng hay loại clip.
3. Xuất hai biểu diễn đồng bộ (không fit scaler/PCA/tham số học):
   - Chuỗi chuẩn hóa chính tắc `trajectory (N, 32, 50, 2)` + `valid_mask (N, 32, 50)` khớp 1:1
     schema `POINT_ORDER_50` và chuẩn hóa theo vai của TwinklingMotion `RecognitionInput`.
   - Vector đặc trưng động học tất định `feature_vectors (N, 291)` (từ 48 mốc thân trên+hai tay,
     loại hông có độ thiếu >80%) sẵn sàng cho các thuật toán classical ML ở Phase 05.
4. Lưu toàn bộ đặc trưng/QA cục bộ trong `data/processed/vocabulary/features/` và
   `artifacts/features/vocabulary/` (đã gitignore); không tạo bản sao video hàng loạt.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root
from src.features.effective_split import (
    DEFAULT_EFFECTIVE_SPLIT_DIR,
    DEFAULT_FEATURE_ARTIFACT_DIR,
)
from src.features.runtime_contract import (
    EXPECTED_MEDIAPIPE_ASSETS,
    FEATURE_CONTRACT_VERSION,
    IDX_LEFT_HAND_START,
    IDX_POSE_LEFT_SHOULDER,
    IDX_POSE_RIGHT_SHOULDER,
    IDX_RIGHT_HAND_END,
    IDX_RIGHT_HAND_START,
    POINT_ORDER_50,
    POSE_INDICES,
    TWINKLING_MOTION_PIPELINE_VERSION,
    inspect_twinkling_motion_contract_readonly,
    verify_mediapipe_assets,
)
from src.features.vector_projection import (
    NUM_TEMPORAL_BINS,
    get_feature_vector_names,
    project_sequence_to_vector,
)
from src.preprocessing.video_pipeline import VideoPreprocessConfig, decode_video_clip
from src.preprocessing.vocabulary_split import (
    DEFAULT_CONFIG_PATH,
    LOCKED_VOCABULARY_15_CLASSES,
)

DEFAULT_FEATURE_CONFIG_PATH = Path("configs/vocabulary_feature_config.json")
DEFAULT_RUNTIME_CONTRACT_PATH = Path("configs/vocabulary_runtime_contract_draft.json")
DEFAULT_PROCESSED_FEATURE_DIR = Path("data/processed/vocabulary/features")

ResamplingPolicy = Literal["linear_both_strict", "linear_both_or_nearest_half_step"]


@dataclass(frozen=True)
class VocabularyFeatureConfig:
    """Cấu hình cố định (frozen) trích đặc trưng Vocabulary, xác lập thuần trên effective Train."""

    schema_version: str = FEATURE_CONTRACT_VERSION
    aligned_twinkling_motion_pipeline_version: str = TWINKLING_MOTION_PIPELINE_VERSION
    # Tiền xử lý video (Phase 03)
    color_space: Literal["RGB"] = "RGB"
    respect_orientation_meta: bool = True
    horizontal_flip_applied: bool = False
    resize_mode: Literal["letterbox_max_side"] = "letterbox_max_side"
    max_side: int = 640
    # MediaPipe Tasks (khớp TwinklingMotion VisionConfig)
    mediapipe_running_mode: Literal["VIDEO"] = "VIDEO"
    num_hands: int = 2
    num_poses: int = 1
    detector_confidence: float = 0.5
    min_pose_visibility: float = 0.5
    min_handedness_score: float = 0.5
    require_in_frame_bounds: bool = True
    handedness_convention: str = "direct_anatomical_mediapipe_label_no_swap"
    duplicate_handedness_policy: str = "keep_highest_category_score_per_side"
    # Chuẩn hóa không gian & thời gian
    coordinate_dims: int = 2
    point_count: int = 50
    pose_landmark_indices: tuple[int, ...] = POSE_INDICES
    include_face_landmarks: bool = False
    spatial_origin: str = "shoulder_midpoint_px"
    spatial_scale: str = "euclidean_shoulder_width_px"
    min_shoulder_scale_px: float = 2.0
    missing_shoulder_frame_policy: str = "mark_frame_invalid_no_fabrication"
    target_frames: int = 32
    resampling_policy: ResamplingPolicy = "linear_both_or_nearest_half_step"
    short_clip_policy: str = "resample_over_decoded_timestamp_span_no_fake_motion"
    min_valid_hand_frames: int = 2
    # Chiếu sang vector classical ML (0 tham số học)
    vector_projection_name: str = "kinematic_upper48_4bin_v1"
    vector_temporal_bins: int = NUM_TEMPORAL_BINS
    vector_excludes_hips: bool = True
    vector_dim: int = 291
    fitted_parameters_used: bool = False


def compute_config_sha256(cfg: VocabularyFeatureConfig) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_raw_landmarks_from_frames(
    frames_rgb: np.ndarray,
    timestamps_ms: np.ndarray,
    hand_task_path: Path,
    pose_task_path: Path,
    cfg: VocabularyFeatureConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Chạy MediaPipe PoseLandmarker + HandLandmarker trên chuỗi frame RGB, trả về tọa độ ảnh [0,1]."""
    n_frames, height, width, _ = frames_rgb.shape
    raw_xy = np.full((n_frames, len(POINT_ORDER_50), 2), np.nan, dtype=np.float32)
    raw_mask = np.zeros((n_frames, len(POINT_ORDER_50)), dtype=bool)

    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=cfg.num_hands,
        min_hand_detection_confidence=cfg.detector_confidence,
        min_hand_presence_confidence=cfg.detector_confidence,
        min_tracking_confidence=cfg.detector_confidence,
    )
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_task_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=cfg.num_poses,
        min_pose_detection_confidence=cfg.detector_confidence,
        min_pose_presence_confidence=cfg.detector_confidence,
        min_tracking_confidence=cfg.detector_confidence,
    )

    oob_pose_rejected = 0
    oob_hand_rejected = 0
    duplicate_handedness_frames = 0
    handedness_checked = 0
    handedness_match_anat = 0

    with (
        vision.HandLandmarker.create_from_options(hand_opts) as hand_landmarker,
        vision.PoseLandmarker.create_from_options(pose_opts) as pose_landmarker,
    ):
        prev_detector_ms = -1
        for f_idx in range(n_frames):
            ts_int = max(int(round(float(timestamps_ms[f_idx]))), prev_detector_ms + 1)
            prev_detector_ms = ts_int
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames_rgb[f_idx])

            pose_res = pose_landmarker.detect_for_video(mp_img, ts_int)
            hand_res = hand_landmarker.detect_for_video(mp_img, ts_int)

            # 1. Pose 8 điểm thân trên (indices 0..7 trong POINT_ORDER_50)
            if pose_res.pose_landmarks:
                plm = pose_res.pose_landmarks[0]
                for p_slot, mp_idx in enumerate(cfg.pose_landmark_indices):
                    pt = plm[mp_idx]
                    if not all(
                        val is not None and math.isfinite(val) for val in (pt.x, pt.y, pt.z)
                    ):
                        continue
                    vis = pt.visibility
                    pres = pt.presence
                    if (
                        vis is None
                        or not math.isfinite(vis)
                        or vis < cfg.min_pose_visibility
                        or (pres is not None and (not math.isfinite(pres) or pres < cfg.min_pose_visibility))
                    ):
                        continue
                    if cfg.require_in_frame_bounds and not (0.0 <= pt.x <= 1.0 and 0.0 <= pt.y <= 1.0):
                        oob_pose_rejected += 1
                        continue
                    raw_xy[f_idx, p_slot, 0] = float(pt.x)
                    raw_xy[f_idx, p_slot, 1] = float(pt.y)
                    raw_mask[f_idx, p_slot] = True

            # 2. Hai bàn tay (indices 8..28 left_hand, 29..49 right_hand)
            if hand_res.hand_landmarks:
                best_scores: dict[str, float] = {}
                seen_sides: list[str] = []
                for cats, lms in zip(hand_res.handedness, hand_res.hand_landmarks):
                    if not cats:
                        continue
                    cat = cats[0]
                    side = (cat.category_name or "").lower()
                    score = cat.score
                    if (
                        side not in {"left", "right"}
                        or score is None
                        or not math.isfinite(score)
                        or score < cfg.min_handedness_score
                    ):
                        continue
                    seen_sides.append(side)
                    if side in best_scores and score <= best_scores[side]:
                        continue
                    best_scores[side] = float(score)

                    offset = IDX_LEFT_HAND_START if side == "left" else IDX_RIGHT_HAND_START
                    # Xóa slot cũ nếu điểm mới có confidence cao hơn
                    raw_xy[f_idx, offset : offset + 21, :] = np.nan
                    raw_mask[f_idx, offset : offset + 21] = False
                    for j_idx, pt in enumerate(lms):
                        if not all(
                            val is not None and math.isfinite(val) for val in (pt.x, pt.y, pt.z)
                        ):
                            continue
                        if cfg.require_in_frame_bounds and not (0.0 <= pt.x <= 1.0 and 0.0 <= pt.y <= 1.0):
                            oob_hand_rejected += 1
                            continue
                        raw_xy[f_idx, offset + j_idx, 0] = float(pt.x)
                        raw_xy[f_idx, offset + j_idx, 1] = float(pt.y)
                        raw_mask[f_idx, offset + j_idx] = True

                if len(seen_sides) == 2 and seen_sides[0] == seen_sides[1]:
                    duplicate_handedness_frames += 1

                # Kiểm tra chéo handedness với cổ tay pose (4=left_wrist, 5=right_wrist)
                if raw_mask[f_idx, 4] and raw_mask[f_idx, 5]:
                    plw = raw_xy[f_idx, 4] * np.array([width, height], dtype=np.float32)
                    prw = raw_xy[f_idx, 5] * np.array([width, height], dtype=np.float32)
                    for side_offset, is_left in ((IDX_LEFT_HAND_START, True), (IDX_RIGHT_HAND_START, False)):
                        if not raw_mask[f_idx, side_offset]:
                            continue
                        hw = raw_xy[f_idx, side_offset] * np.array([width, height], dtype=np.float32)
                        dl = float(np.linalg.norm(hw - plw))
                        dr = float(np.linalg.norm(hw - prw))
                        if abs(dl - dr) > 10.0:
                            handedness_checked += 1
                            if (is_left and dl < dr) or ((not is_left) and dr < dl):
                                handedness_match_anat += 1

    raw_stats = {
        "oob_pose_rejected": int(oob_pose_rejected),
        "oob_hand_rejected": int(oob_hand_rejected),
        "duplicate_handedness_frames": int(duplicate_handedness_frames),
        "handedness_checked": int(handedness_checked),
        "handedness_match_anatomical": int(handedness_match_anat),
    }
    return raw_xy, raw_mask, raw_stats


def normalize_and_resample_sequence(
    raw_xy: np.ndarray,
    raw_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    width: int,
    height: int,
    cfg: VocabularyFeatureConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Chuẩn hóa tọa độ theo trung điểm & độ rộng vai (pixel-space đẳng hướng) và lấy mẫu về T khung."""
    n_frames, n_points, _ = raw_xy.shape
    spatial_xy = np.zeros((n_frames, n_points, 2), dtype=np.float32)
    spatial_mask = np.zeros((n_frames, n_points), dtype=bool)

    shoulder_valid_frames = 0
    shoulder_scales_px: list[float] = []
    hand_frames_lost_missing_shoulder = 0

    for f_idx in range(n_frames):
        raw_has_hand = bool(np.any(raw_mask[f_idx, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_END]))
        ls_ok = bool(raw_mask[f_idx, IDX_POSE_LEFT_SHOULDER])
        rs_ok = bool(raw_mask[f_idx, IDX_POSE_RIGHT_SHOULDER])
        if not (ls_ok and rs_ok):
            if raw_has_hand:
                hand_frames_lost_missing_shoulder += 1
            continue

        lx = float(raw_xy[f_idx, IDX_POSE_LEFT_SHOULDER, 0]) * width
        ly = float(raw_xy[f_idx, IDX_POSE_LEFT_SHOULDER, 1]) * height
        rx = float(raw_xy[f_idx, IDX_POSE_RIGHT_SHOULDER, 0]) * width
        ry = float(raw_xy[f_idx, IDX_POSE_RIGHT_SHOULDER, 1]) * height
        scale_px = math.hypot(lx - rx, ly - ry)
        if not math.isfinite(scale_px) or scale_px < cfg.min_shoulder_scale_px:
            if raw_has_hand:
                hand_frames_lost_missing_shoulder += 1
            continue

        anchor_x = (lx + rx) / 2.0
        anchor_y = (ly + ry) / 2.0
        shoulder_valid_frames += 1
        shoulder_scales_px.append(scale_px)

        valid_p = raw_mask[f_idx]
        spatial_xy[f_idx, valid_p, 0] = (raw_xy[f_idx, valid_p, 0] * width - anchor_x) / scale_px
        spatial_xy[f_idx, valid_p, 1] = (raw_xy[f_idx, valid_p, 1] * height - anchor_y) / scale_px
        spatial_mask[f_idx] = valid_p

    # Lấy mẫu thời gian cố định T = cfg.target_frames trên trục timestamp_ms giải mã
    t_len = cfg.target_frames
    out_xy = np.zeros((t_len, n_points, 2), dtype=np.float32)
    out_mask = np.zeros((t_len, n_points), dtype=bool)

    if n_frames == 0:
        out_ts = np.zeros((t_len,), dtype=np.float64)
    elif n_frames == 1:
        out_ts = np.full((t_len,), float(timestamps_ms[0]), dtype=np.float64)
        out_xy[0] = spatial_xy[0]
        out_mask[0] = spatial_mask[0]
    else:
        timeline = timestamps_ms.astype(np.float64)
        start_ts, end_ts = float(timeline[0]), float(timeline[-1])
        if not (math.isfinite(start_ts) and math.isfinite(end_ts) and end_ts > start_ts):
            timeline = np.arange(n_frames, dtype=np.float64)
            start_ts, end_ts = 0.0, float(n_frames - 1)

        out_ts = np.linspace(start_ts, end_ts, t_len, dtype=np.float64)
        out_ts[-1] = end_ts

        cursor = 0
        for t_idx, ts in enumerate(out_ts):
            while cursor + 1 < n_frames and timeline[cursor + 1] <= ts:
                cursor += 1
            if abs(timeline[cursor] - ts) <= 1e-6 or cursor + 1 >= n_frames:
                m = spatial_mask[cursor]
                out_mask[t_idx] = m
                out_xy[t_idx, m] = spatial_xy[cursor, m]
                continue
            if abs(timeline[cursor + 1] - ts) <= 1e-6:
                m = spatial_mask[cursor + 1]
                out_mask[t_idx] = m
                out_xy[t_idx, m] = spatial_xy[cursor + 1, m]
                continue

            denom = timeline[cursor + 1] - timeline[cursor]
            frac = float((ts - timeline[cursor]) / denom) if denom > 1e-9 else 0.0
            m_before = spatial_mask[cursor]
            m_after = spatial_mask[cursor + 1]
            both = m_before & m_after
            out_mask[t_idx, both] = True
            out_xy[t_idx, both] = (
                spatial_xy[cursor, both] + frac * (spatial_xy[cursor + 1, both] - spatial_xy[cursor, both])
            )

            # Nội suy giới hạn nửa bước: tránh làm rơi khung tay hợp lệ đơn lẻ khi lưới lấy mẫu nằm trong <= 0.5 bước khung
            # Tuyệt đối KHÔNG nội suy xuyên qua khoảng mất (nếu cả before và after đều False thì giữ False).
            if cfg.resampling_policy == "linear_both_or_nearest_half_step":
                if frac <= 0.5:
                    only_before = m_before & (~m_after)
                    out_mask[t_idx, only_before] = True
                    out_xy[t_idx, only_before] = spatial_xy[cursor, only_before]
                else:
                    only_after = m_after & (~m_before)
                    out_mask[t_idx, only_after] = True
                    out_xy[t_idx, only_after] = spatial_xy[cursor + 1, only_after]

    # Xác minh 0 NaN/Inf và bảo đảm mọi điểm mask==False bằng đúng 0.0
    out_xy = np.where(out_mask[:, :, None], out_xy, 0.0).astype(np.float32)
    if not np.all(np.isfinite(out_xy)) or not np.all(np.isfinite(out_ts)):
        raise ValueError("Phát hiện giá trị không hữu hạn (NaN/Inf) sau chuẩn hóa/lấy mẫu.")

    raw_any_hand = int(np.any(raw_mask[:, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_END], axis=1).sum())
    raw_lh = int(np.any(raw_mask[:, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_START], axis=1).sum())
    raw_rh = int(np.any(raw_mask[:, IDX_RIGHT_HAND_START:IDX_RIGHT_HAND_END], axis=1).sum())
    resampled_any_hand = int(np.any(out_mask[:, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_END], axis=1).sum())
    resampled_lh = int(np.any(out_mask[:, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_START], axis=1).sum())
    resampled_rh = int(np.any(out_mask[:, IDX_RIGHT_HAND_START:IDX_RIGHT_HAND_END], axis=1).sum())
    resampled_both_hands = int(
        (
            np.any(out_mask[:, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_START], axis=1)
            & np.any(out_mask[:, IDX_RIGHT_HAND_START:IDX_RIGHT_HAND_END], axis=1)
        ).sum()
    )

    stats = {
        "shoulder_valid_frames": int(shoulder_valid_frames),
        "shoulder_valid_ratio": round(shoulder_valid_frames / max(1, n_frames), 4),
        "median_shoulder_px": round(float(np.median(shoulder_scales_px)), 2) if shoulder_scales_px else None,
        "hand_frames_lost_missing_shoulder": int(hand_frames_lost_missing_shoulder),
        "raw_any_hand_frames": raw_any_hand,
        "raw_left_hand_frames": raw_lh,
        "raw_right_hand_frames": raw_rh,
        "resampled_valid_hand_frames": resampled_any_hand,
        "resampled_left_hand_frames": resampled_lh,
        "resampled_right_hand_frames": resampled_rh,
        "resampled_both_hand_frames": resampled_both_hands,
        "hip_valid_ratio": round(float(out_mask[:, 6:8].mean()), 4),
        "upper6_valid_ratio": round(float(out_mask[:, 0:6].mean()), 4),
        "overall_mask_ratio": round(float(out_mask.mean()), 4),
    }
    return out_xy, out_mask, out_ts, stats


def extract_single_clip_features(
    video_path: Path,
    hand_task_path: Path,
    pose_task_path: Path,
    cfg: VocabularyFeatureConfig,
    display_relative_path: str | None = None,
) -> dict[str, Any]:
    """Trích xuất đầy đủ chuỗi (32, 50, 2), mask (32, 50) và vector (291,) cho 1 video clip."""
    t0 = time.perf_counter()
    vcfg = VideoPreprocessConfig(
        color_space=cfg.color_space,
        respect_orientation_meta=cfg.respect_orientation_meta,
        resize_mode=cfg.resize_mode,
        max_side=cfg.max_side,
        enforce_consistent_frame_shape=True,
    )
    dec = decode_video_clip(video_path, config=vcfg, display_relative_path=display_relative_path)
    if not dec.ok or dec.frames is None or dec.timestamps_ms is None:
        empty_traj = np.zeros((cfg.target_frames, cfg.point_count, cfg.coordinate_dims), dtype=np.float32)
        empty_mask = np.zeros((cfg.target_frames, cfg.point_count), dtype=bool)
        empty_ts = np.zeros((cfg.target_frames,), dtype=np.float64)
        empty_vec = project_sequence_to_vector(empty_traj, empty_mask, num_bins=cfg.vector_temporal_bins)
        return {
            "ok": False,
            "status": "decode_error",
            "error_code": dec.error_code or "DECODE_FAILED",
            "error_message": dec.error_message,
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "decoded_frame_count": 0,
            "orig_shape": None,
            "proc_shape": None,
            "timestamp_source": dec.timestamp_source,
            "timestamps_monotonic": False,
            "trajectory": empty_traj,
            "valid_mask": empty_mask,
            "timestamps_ms": empty_ts,
            "feature_vector": empty_vec,
            "qa": {
                "resampled_valid_hand_frames": 0,
                "raw_any_hand_frames": 0,
                "warnings": [f"decode_failed:{dec.error_code}"],
            },
        }

    frames_rgb = dec.frames
    timestamps_ms = dec.timestamps_ms
    proc_h, proc_w = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])

    raw_xy, raw_mask, raw_stats = _extract_raw_landmarks_from_frames(
        frames_rgb=frames_rgb,
        timestamps_ms=timestamps_ms,
        hand_task_path=hand_task_path,
        pose_task_path=pose_task_path,
        cfg=cfg,
    )
    traj, mask, resampled_ts, norm_stats = normalize_and_resample_sequence(
        raw_xy=raw_xy,
        raw_mask=raw_mask,
        timestamps_ms=timestamps_ms,
        width=proc_w,
        height=proc_h,
        cfg=cfg,
    )
    vec = project_sequence_to_vector(traj, mask, num_bins=cfg.vector_temporal_bins)

    warnings: list[str] = []
    if dec.decoded_frame_count < cfg.target_frames:
        warnings.append(f"short_clip_lt_{cfg.target_frames}_frames({dec.decoded_frame_count})")
    if norm_stats["resampled_valid_hand_frames"] < cfg.min_valid_hand_frames:
        warnings.append(
            f"insufficient_valid_hand_frames({norm_stats['resampled_valid_hand_frames']}<{cfg.min_valid_hand_frames})"
        )
    elif norm_stats["resampled_valid_hand_frames"] < 8:
        warnings.append(f"low_valid_hand_frames({norm_stats['resampled_valid_hand_frames']})")
    if norm_stats["resampled_left_hand_frames"] == 0 and norm_stats["resampled_right_hand_frames"] > 0:
        warnings.append("right_hand_only")
    elif norm_stats["resampled_right_hand_frames"] == 0 and norm_stats["resampled_left_hand_frames"] > 0:
        warnings.append("left_hand_only")
    if norm_stats["hand_frames_lost_missing_shoulder"] > 0:
        warnings.append(f"missing_shoulder_dropped_hand_frames({norm_stats['hand_frames_lost_missing_shoulder']})")

    status_ok = norm_stats["resampled_valid_hand_frames"] >= cfg.min_valid_hand_frames

    return {
        "ok": status_ok,
        "status": "ok" if status_ok else "insufficient_data",
        "error_code": None if status_ok else "INSUFFICIENT_HAND_FRAMES",
        "error_message": None
        if status_ok
        else f"Chỉ phát hiện {norm_stats['resampled_valid_hand_frames']} khung tay hợp lệ (< {cfg.min_valid_hand_frames}).",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "decoded_frame_count": int(dec.decoded_frame_count),
        "orig_shape": list(dec.orig_shape) if dec.orig_shape else None,
        "proc_shape": list(dec.output_shape) if dec.output_shape else None,
        "letterbox_scale": dec.letterbox.scale if dec.letterbox else 1.0,
        "timestamp_source": dec.timestamp_source,
        "timestamps_monotonic": bool(dec.timestamps_monotonic),
        "trajectory": traj,
        "valid_mask": mask,
        "timestamps_ms": resampled_ts,
        "feature_vector": vec,
        "qa": {
            **raw_stats,
            **norm_stats,
            "warnings": warnings,
        },
    }


def _extract_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        row_dict,
        video_path_str,
        hand_task_str,
        pose_task_str,
        cfg_dict,
    ) = args
    cfg = VocabularyFeatureConfig(**cfg_dict)
    res = extract_single_clip_features(
        video_path=Path(video_path_str),
        hand_task_path=Path(hand_task_str),
        pose_task_path=Path(pose_task_str),
        cfg=cfg,
        display_relative_path=str(row_dict["relative_path"]),
    )
    res["meta"] = row_dict
    return res


def write_frozen_configs_and_contract(
    project_root: Path | None = None,
    cfg: VocabularyFeatureConfig | None = None,
    feature_config_rel_path: Path = DEFAULT_FEATURE_CONFIG_PATH,
    runtime_contract_rel_path: Path = DEFAULT_RUNTIME_CONTRACT_PATH,
    twinkling_motion_backend_dir: Path | None = None,
) -> dict[str, Any]:
    """Khóa và ghi đặc tả cấu hình trích đặc trưng + bản nháp hợp đồng runtime TRƯỚC khi xử lý Val/Test."""
    root = resolve_project_root(project_root)
    config = cfg or VocabularyFeatureConfig()
    assets_verif = verify_mediapipe_assets(root)
    if not assets_verif["all_assets_verified"]:
        raise FileNotFoundError(
            f"Tài sản MediaPipe .task chưa đạt xác minh checksum: {assets_verif}"
        )

    cfg_sha = compute_config_sha256(config)
    feature_names = get_feature_vector_names(num_bins=config.vector_temporal_bins)
    assert len(feature_names) == config.vector_dim

    feature_config_doc = {
        "schema_version": config.schema_version,
        "status": "FROZEN_BEFORE_VAL_TEST_EXTRACTION",
        "config_sha256": cfg_sha,
        "task": "vocabulary_isolated_sign_classification",
        "dataset": "VieSign-10K / VieSign-SI447 (15 classes, effective 218/39/44)",
        "label_mapping_path": DEFAULT_CONFIG_PATH.as_posix(),
        "classes": list(LOCKED_VOCABULARY_15_CLASSES),
        "parameters": asdict(config),
        "mediapipe_assets": assets_verif["assets"],
        "canonical_trajectory_schema": {
            "shape": [config.target_frames, config.point_count, config.coordinate_dims],
            "dtype": "float32",
            "mask_shape": [config.target_frames, config.point_count],
            "mask_dtype": "bool",
            "point_order": list(POINT_ORDER_50),
            "units": "shoulder_width_units (isotropic pixel-space; origin=shoulder_midpoint; +x right, +y down)",
            "missing_value_representation": "0.0 in trajectory paired with valid_mask == False (never fabricated)",
        },
        "classical_ml_vector_schema": {
            "projection_name": config.vector_projection_name,
            "vector_dim": len(feature_names),
            "dtype": "float32",
            "stateless_zero_fitted_parameters": True,
            "feature_names": feature_names,
            "phase05_note": (
                "Vector cố định 291 chiều là phép chiếu tất định trên từng clip (0 tham số học). "
                "Mọi phép chuẩn hóa phân bố (StandardScaler/MinMaxScaler) ở Phase 05 chỉ được fit "
                "trên training-fold bên trong 3-fold CV."
            ),
        },
    }

    tm_audit = inspect_twinkling_motion_contract_readonly(twinkling_motion_backend_dir)
    runtime_contract_doc = {
        "schema_version": FEATURE_CONTRACT_VERSION,
        "status": "DRAFT_PHASE_04_READONLY_VERIFIED",
        "target_app": "TwinklingMotion (FastAPI + MediaPipe Tasks)",
        "aligned_pipeline_version": TWINKLING_MOTION_PIPELINE_VERSION,
        "label_mapping_contract": {
            "config_path": DEFAULT_CONFIG_PATH.as_posix(),
            "num_classes": 15,
            "encoding": "UTF-8",
            "unicode_normalization": "NFC",
            "classes_0_to_14": list(LOCKED_VOCABULARY_15_CLASSES),
            "matches_twinkling_motion_practice_constants": True,
        },
        "input_preprocessing_contract": {
            "supported_containers": ["mp4", "webm"],
            "color_space": "RGB uint8 contiguous",
            "orientation": "Respect CAP_PROP_ORIENTATION_AUTO=1 / ORIENTATION_META; NO arbitrary horizontal flip (mirrored=False default).",
            "aspect_ratio_policy": "Preserve aspect ratio strictly (letterbox_max_side=640 offline; native <=1920x1920 online; pixel-space shoulder normalization is resolution & aspect-ratio invariant).",
            "timestamp_policy": "Monotonic decoded timestamp_ms with FPS fallback; strictly increasing int detector_ms for MediaPipe VIDEO mode.",
        },
        "landmark_and_feature_contract": {
            "point_order": list(POINT_ORDER_50),
            "point_count": 50,
            "pose_indices_mediapipe": list(POSE_INDICES),
            "face_landmarks_used": False,
            "alphabet_assets_used": False,
            "handedness_convention": (
                "Direct MediaPipe HandLandmarker label ('left' -> left_hand, 'right' -> right_hand), "
                "verified 98.58% consistent with anatomical pose wrists on unmirrored VieSign-10K Train clips. "
                "Duplicate labels resolved by max category.score."
            ),
            "normalized_trajectory_shape": [config.target_frames, 50, 2],
            "valid_mask_shape": [config.target_frames, 50],
            "min_valid_hand_frames": config.min_valid_hand_frames,
            "classical_ml_adapter_projection": {
                "function": "src.features.vector_projection.project_recognition_artifact_to_vector",
                "input": "TwinklingMotion RecognitionInput / artifact JSON (normalized.points + normalized.mask)",
                "output_shape": [len(feature_names)],
                "output_dtype": "float32",
                "stateless_deterministic": True,
            },
        },
        "dependencies_and_assets": {
            "model_workspace_python": "3.14.5",
            "model_workspace_packages": {
                "numpy": "2.5.5",
                "pandas": "3.1.2",
                "opencv-python": "5.1.0.95",
                "mediapipe": "1.5.0",
            },
            "twinkling_motion_backend_packages": {
                "fastapi": "0.168.1",
                "uvicorn": "0.58.0",
                "numpy": "2.5.5",
                "opencv-contrib-python": "5.1.0.95",
                "mediapipe": "1.4.0",
            },
            "mediapipe_assets": assets_verif["assets"],
        },
        "readonly_app_verification": tm_audit,
        "documented_mismatches_and_alignment_notes": [
            {
                "id": "NOTE-01",
                "severity": "low",
                "topic": "MediaPipe minor version delta (1.5.0 vs 1.4.0)",
                "detail": (
                    "TwinklingMotionModel dùng mediapipe==1.5.0 trong khi TwinklingMotion backend pin mediapipe==1.4.0 "
                    "(cùng Python 3.14.5, NumPy 2.5.5, OpenCV 5.1.0.95 và cùng 2 tệp .task giống hệt SHA-256). "
                    "Cần đối chiếu parity hoặc đồng bộ phiên bản ở Phase 07/10 trước khi bật Real Mode."
                ),
            },
            {
                "id": "NOTE-02",
                "severity": "medium",
                "topic": "Resampling boundary rule for isolated valid hand frames",
                "detail": (
                    "TwinklingMotion vision/preprocessing.py hiện chỉ nội suy khi cả 2 khung kề cùng hợp lệ "
                    "(linear_both_strict), có thể làm rơi khung tay đơn lẻ trên clip tay thưa. Phase 04 dùng "
                    "linear_both_or_nearest_half_step (chỉ bám khung gần nhất trong <= 0.5 bước khung, không nối qua khoảng mất). "
                    "Adapter Real Mode ở Phase 10 có thể tiêu thụ trực tiếp [32, 50, 2] của app, hoặc đồng bộ quy tắc "
                    "nội suy nửa bước khi chốt hợp đồng Phase 07/10."
                ),
            },
            {
                "id": "NOTE-03",
                "severity": "low",
                "topic": "MP4 VP90 declared vs decoded frame count (-1 frame) & 4K resolution cap",
                "detail": (
                    "TwinklingMotion vision/clip.py từ chối MP4 khi len(frames) < reported_count và giới hạn max_width/height=1920. "
                    "Trong VieSign-10K có 2 clip MP4 VP90 chênh -1 frame và 3 clip 4K 3840x2160. Pipeline offline dùng đọc tuần tự "
                    "Phase 03 và letterbox_max_side=640; webcam thực tế trên app thường 480p-1080p h264/WebM nên không bị ảnh hưởng "
                    "nếu không upload trực tiếp clip 4K thô."
                ),
            },
            {
                "id": "NOTE-04",
                "severity": "info",
                "topic": "Hip landmarks missingness (>80%) in upper-body clips",
                "detail": (
                    "pose.left_hip và pose.right_hip chỉ xuất hiện ~19.2%-19.5% trên mẫu Train bán thân. "
                    "Chuỗi chính tắc vẫn giữ đủ 50 điểm (khớp POINT_ORDER_50 của app), nhưng vector 291 chiều "
                    "cho classical ML chủ động loại 2 điểm hông để tránh nhiễu thiếu dữ liệu."
                ),
            },
        ],
    }

    fc_path = root / feature_config_rel_path
    rc_path = root / runtime_contract_rel_path
    fc_path.parent.mkdir(parents=True, exist_ok=True)
    rc_path.parent.mkdir(parents=True, exist_ok=True)

    fc_path.write_text(json.dumps(feature_config_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rc_path.write_text(json.dumps(runtime_contract_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "feature_config_path": feature_config_rel_path.as_posix(),
        "feature_config_sha256": compute_sha256(fc_path),
        "runtime_contract_path": runtime_contract_rel_path.as_posix(),
        "runtime_contract_sha256": compute_sha256(rc_path),
        "config_sha256": cfg_sha,
    }


def extract_effective_splits(
    project_root: Path | None = None,
    effective_rel_dir: Path = DEFAULT_EFFECTIVE_SPLIT_DIR,
    output_feature_rel_dir: Path = DEFAULT_PROCESSED_FEATURE_DIR,
    artifact_rel_dir: Path = DEFAULT_FEATURE_ARTIFACT_DIR,
    cfg: VocabularyFeatureConfig | None = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
    max_workers: int = 4,
    twinkling_motion_backend_dir: Path | None = None,
) -> dict[str, Any]:
    """Khóa cấu hình và trích xuất độc lập đặc trưng cho từng effective split (train/val/test)."""
    root = resolve_project_root(project_root)
    config = cfg or VocabularyFeatureConfig()

    # 1. Khóa cấu hình và xác minh asset MediaPipe TRƯỚC KHI xử lý bất kỳ split nào
    frozen_meta = write_frozen_configs_and_contract(
        project_root=root,
        cfg=config,
        twinkling_motion_backend_dir=twinkling_motion_backend_dir,
    )

    hand_task_str = str(root / EXPECTED_MEDIAPIPE_ASSETS["hand_landmarker.task"]["relative_path"])
    pose_task_str = str(root / EXPECTED_MEDIAPIPE_ASSETS["pose_landmarker_lite.task"]["relative_path"])

    eff_dir = root / effective_rel_dir
    out_dir = root / output_feature_rel_dir
    art_dir = root / artifact_rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    feature_names = get_feature_vector_names(num_bins=config.vector_temporal_bins)
    cfg_dict = asdict(config)
    overall_t0 = time.perf_counter()

    split_summaries: dict[str, Any] = {}
    output_file_hashes: dict[str, str] = {}

    for sp in splits:
        sp_csv = eff_dir / f"effective_{sp}.csv"
        if not sp_csv.is_file():
            raise FileNotFoundError(f"Không tìm thấy effective manifest cho split '{sp}': {sp_csv}")
        sp_df = pd.read_csv(sp_csv, encoding="utf-8")
        if "cv_fold" not in sp_df.columns:
            sp_df["cv_fold"] = -1

        sp_t0 = time.perf_counter()
        tasks = [
            (
                {
                    "video_id": str(r.video_id),
                    "meaning": str(r.meaning),
                    "label_id": int(r.label_id),
                    "split": str(r.split),
                    "signer_id": int(r.signer_id),
                    "cv_fold": int(r.cv_fold),
                    "relative_path": str(r.relative_path),
                },
                str(root / str(r.relative_path)),
                hand_task_str,
                pose_task_str,
                cfg_dict,
            )
            for r in sp_df.itertuples(index=False)
        ]

        if max_workers > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(_extract_worker, tasks))
        else:
            results = [_extract_worker(t) for t in tasks]

        sp_elapsed = time.perf_counter() - sp_t0
        n_clips = len(results)

        video_ids = np.asarray([r["meta"]["video_id"] for r in results], dtype="U32")
        label_ids = np.asarray([r["meta"]["label_id"] for r in results], dtype=np.int32)
        signer_ids = np.asarray([r["meta"]["signer_id"] for r in results], dtype=np.int32)
        cv_folds = np.asarray([r["meta"]["cv_fold"] for r in results], dtype=np.int32)
        trajectories = np.stack([r["trajectory"] for r in results], axis=0).astype(np.float32)
        valid_masks = np.stack([r["valid_mask"] for r in results], axis=0).astype(bool)
        timestamps_arr = np.stack([r["timestamps_ms"] for r in results], axis=0).astype(np.float64)
        feature_vectors = np.stack([r["feature_vector"] for r in results], axis=0).astype(np.float32)
        status_ok_arr = np.asarray([bool(r["ok"]) for r in results], dtype=bool)
        valid_hand_frames_arr = np.asarray(
            [int(r["qa"]["resampled_valid_hand_frames"]) for r in results], dtype=np.int32
        )

        # Kiểm tra 0 NaN/Inf trên toàn bộ tensor của split
        nonfinite_traj = int((~np.isfinite(trajectories)).sum())
        nonfinite_vec = int((~np.isfinite(feature_vectors)).sum())
        nonfinite_ts = int((~np.isfinite(timestamps_arr)).sum())
        if nonfinite_traj or nonfinite_vec or nonfinite_ts:
            raise ValueError(
                f"Phát hiện non-finite trên split '{sp}': traj={nonfinite_traj}, vec={nonfinite_vec}, ts={nonfinite_ts}"
            )

        npz_path = out_dir / f"{sp}_features.npz"
        np.savez_compressed(
            npz_path,
            video_ids=video_ids,
            label_ids=label_ids,
            signer_ids=signer_ids,
            cv_folds=cv_folds,
            trajectory=trajectories,
            valid_mask=valid_masks,
            timestamps_ms=timestamps_arr,
            feature_vectors=feature_vectors,
            status_ok=status_ok_arr,
            valid_hand_frames=valid_hand_frames_arr,
            point_order=np.asarray(POINT_ORDER_50, dtype="U32"),
            feature_names=np.asarray(feature_names, dtype="U64"),
            config_sha256=np.asarray(frozen_meta["config_sha256"], dtype="U64"),
        )
        output_file_hashes[f"{sp}_features.npz"] = compute_sha256(npz_path)

        # Xuất bảng QA từng clip cục bộ (gitignored)
        qa_rows = []
        failed_clips = []
        warning_clips = []
        for r in results:
            m = r["meta"]
            qa = r["qa"]
            warn_str = ";".join(qa.get("warnings", []))
            qa_rows.append(
                {
                    "video_id": m["video_id"],
                    "meaning": m["meaning"],
                    "label_id": m["label_id"],
                    "split": m["split"],
                    "signer_id": m["signer_id"],
                    "cv_fold": m["cv_fold"],
                    "status": r["status"],
                    "ok": bool(r["ok"]),
                    "error_code": r["error_code"] or "",
                    "decoded_frame_count": r["decoded_frame_count"],
                    "letterbox_scale": r.get("letterbox_scale", 1.0),
                    "timestamp_source": r["timestamp_source"],
                    "timestamps_monotonic": r["timestamps_monotonic"],
                    "shoulder_valid_ratio": qa.get("shoulder_valid_ratio", 0.0),
                    "raw_any_hand_frames": qa.get("raw_any_hand_frames", 0),
                    "resampled_valid_hand_frames": qa.get("resampled_valid_hand_frames", 0),
                    "resampled_left_hand_frames": qa.get("resampled_left_hand_frames", 0),
                    "resampled_right_hand_frames": qa.get("resampled_right_hand_frames", 0),
                    "resampled_both_hand_frames": qa.get("resampled_both_hand_frames", 0),
                    "hand_frames_lost_missing_shoulder": qa.get("hand_frames_lost_missing_shoulder", 0),
                    "hip_valid_ratio": qa.get("hip_valid_ratio", 0.0),
                    "upper6_valid_ratio": qa.get("upper6_valid_ratio", 0.0),
                    "overall_mask_ratio": qa.get("overall_mask_ratio", 0.0),
                    "duplicate_handedness_frames": qa.get("duplicate_handedness_frames", 0),
                    "handedness_checked": qa.get("handedness_checked", 0),
                    "handedness_match_anatomical": qa.get("handedness_match_anatomical", 0),
                    "elapsed_s": r["elapsed_s"],
                    "warnings": warn_str,
                }
            )
            if not r["ok"]:
                failed_clips.append(
                    {
                        "video_id": m["video_id"],
                        "meaning": m["meaning"],
                        "status": r["status"],
                        "error_code": r["error_code"],
                        "error_message": r["error_message"],
                        "raw_any_hand_frames": qa.get("raw_any_hand_frames", 0),
                        "resampled_valid_hand_frames": qa.get("resampled_valid_hand_frames", 0),
                    }
                )
            if warn_str:
                warning_clips.append(
                    {"video_id": m["video_id"], "meaning": m["meaning"], "warnings": qa["warnings"]}
                )

        qa_df = pd.DataFrame(qa_rows)
        qa_csv_path = out_dir / f"{sp}_qa.csv"
        qa_df.to_csv(qa_csv_path, index=False, encoding="utf-8")
        output_file_hashes[f"{sp}_qa.csv"] = compute_sha256(qa_csv_path)

        per_class_cov = {}
        for cls in LOCKED_VOCABULARY_15_CLASSES:
            c_sub = qa_df[qa_df["meaning"] == cls]
            per_class_cov[cls] = {
                "total": int(len(c_sub)),
                "ok": int(c_sub["ok"].sum()),
                "mean_valid_hand_frames": round(float(c_sub["resampled_valid_hand_frames"].mean()), 2)
                if len(c_sub) > 0
                else 0.0,
                "min_valid_hand_frames": int(c_sub["resampled_valid_hand_frames"].min())
                if len(c_sub) > 0
                else 0,
            }

        tot_h_chk = int(qa_df["handedness_checked"].sum())
        tot_h_anat = int(qa_df["handedness_match_anatomical"].sum())

        split_summaries[sp] = {
            "total_clips": int(n_clips),
            "ok_clips": int(status_ok_arr.sum()),
            "failed_or_insufficient_clips_count": len(failed_clips),
            "failed_or_insufficient_clips": failed_clips,
            "warning_clips_count": len(warning_clips),
            "classes_total": int(qa_df["meaning"].nunique()),
            "classes_with_ok_clip": int(qa_df.loc[qa_df["ok"], "meaning"].nunique()),
            "trajectory_shape": list(trajectories.shape),
            "trajectory_dtype": str(trajectories.dtype),
            "valid_mask_shape": list(valid_masks.shape),
            "valid_mask_dtype": str(valid_masks.dtype),
            "feature_vectors_shape": list(feature_vectors.shape),
            "feature_vectors_dtype": str(feature_vectors.dtype),
            "nonfinite_total": 0,
            "valid_hand_frames_min_median_mean_max": [
                int(valid_hand_frames_arr.min()),
                float(np.median(valid_hand_frames_arr)),
                round(float(valid_hand_frames_arr.mean()), 2),
                int(valid_hand_frames_arr.max()),
            ],
            "mean_shoulder_valid_ratio": round(float(qa_df["shoulder_valid_ratio"].mean()), 4),
            "mean_upper6_valid_ratio": round(float(qa_df["upper6_valid_ratio"].mean()), 4),
            "mean_hip_valid_ratio": round(float(qa_df["hip_valid_ratio"].mean()), 4),
            "mean_overall_mask_ratio": round(float(qa_df["overall_mask_ratio"].mean()), 4),
            "clips_right_hand_only": int((qa_df["resampled_left_hand_frames"] == 0).sum() - (qa_df["resampled_valid_hand_frames"] == 0).sum()),
            "clips_left_hand_only": int((qa_df["resampled_right_hand_frames"] == 0).sum() - (qa_df["resampled_valid_hand_frames"] == 0).sum()),
            "clips_zero_valid_hand_frames": int((qa_df["resampled_valid_hand_frames"] == 0).sum()),
            "handedness_anatomical_agreement": {
                "checked_instances": tot_h_chk,
                "matched_anatomical": tot_h_anat,
                "agreement_ratio": round(tot_h_anat / max(1, tot_h_chk), 4),
            },
            "wall_time_s": round(sp_elapsed, 2),
            "npz_size_bytes": int(npz_path.stat().st_size),
            "per_class_coverage": per_class_cov,
        }

    overall_elapsed = time.perf_counter() - overall_t0
    summary = {
        "phase": "Phase 04: Feature Extraction - Vocabulary",
        "frozen_config": frozen_meta,
        "test_split_policy": "Trích xuất bằng cấu hình đã khóa từ Train; GIỮ NGUYÊN Test cho đánh giá cuối ở Phase 06 (không tuning theo Val/Test).",
        "total_clips_processed": sum(s["total_clips"] for s in split_summaries.values()),
        "total_clips_ok": sum(s["ok_clips"] for s in split_summaries.values()),
        "total_wall_time_s": round(overall_elapsed, 2),
        "max_workers": max_workers,
        "splits": split_summaries,
        "output_feature_dir": output_feature_rel_dir.as_posix(),
        "output_file_hashes": output_file_hashes,
    }

    qa_summary_path = art_dir / "extraction_qa_summary.json"
    qa_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích xuất đặc trưng cố định cho Vocabulary (218/39/44).")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--tm-backend-dir",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn read-only tới TwinklingMotion/backend để đối chiếu hợp đồng.",
    )
    args = parser.parse_args()
    summary = extract_effective_splits(
        project_root=args.project_root,
        splits=tuple(args.splits),
        max_workers=args.workers,
        twinkling_motion_backend_dir=args.tm_backend_dir,
    )
    compact = {
        "total_clips_processed": summary["total_clips_processed"],
        "total_clips_ok": summary["total_clips_ok"],
        "total_wall_time_s": summary["total_wall_time_s"],
        "splits": {
            sp: {
                "total": s["total_clips"],
                "ok": s["ok_clips"],
                "failed": s["failed_or_insufficient_clips_count"],
                "warnings": s["warning_clips_count"],
                "traj_shape": s["trajectory_shape"],
                "vec_shape": s["feature_vectors_shape"],
                "nonfinite": s["nonfinite_total"],
                "valid_hand_frames_mmmx": s["valid_hand_frames_min_median_mean_max"],
                "wall_time_s": s["wall_time_s"],
            }
            for sp, s in summary["splits"].items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
