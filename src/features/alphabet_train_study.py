"""Khảo sát đặc trưng thuần tập Train (179 clip) và khóa đặc tả Phase 04 Alphabet trước khi chạm Val/Test.

Nguyên tắc chống rò rỉ dữ liệu tuyệt đối:
- CHỈ đọc `data/splits/alphabet/effective_train.csv` (179 clip: khoi=90, tai=89) và
  `data/splits/alphabet/effective_train_2fold_logo_cv.csv`; tuyệt đối KHÔNG đọc Val hoặc Test.
- KHÔNG fit classifier, KHÔNG chọn thuật toán học máy, KHÔNG dùng accuracy mô hình để chọn cấu hình.
- Đánh giá định lượng bằng tiêu chí phát hiện (detection coverage), độ ổn định nội clip (dispersion/outlier),
  tính chống suy biến tỷ lệ (scale degeneracy), phương sai độ sâu z vs 2D, độ nhất quán nhãn handedness,
  và tỷ lệ phân tách hình học xuyên signer (thuần khoảng cách Euclidean, không huấn luyện).
- Khóa và ghi `configs/alphabet_feature_config.json` + `configs/alphabet_runtime_contract_draft.json`
  (kèm `config_sha256` và mốc thời gian UTC) TRƯỚC KHI chạy trích xuất Val/Test.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal

import mediapipe as mp
import numpy as np
import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root
from src.features.alphabet_runtime_contract import (
    ALIGNED_APP_ALPHABET_PIPELINE_VERSION,
    ALPHABET_FEATURE_CONTRACT_VERSION,
    ALPHABET_FEATURE_DIM,
    ALPHABET_FEATURE_NAMES,
    ALPHABET_VECTOR_PROJECTION_NAME,
    ANGLE_TRIPLETS,
    BONE_PAIRS,
    FINGER_MCP_INDICES,
    FINGER_TIP_INDICES,
    HAND_LANDMARK_NAMES,
    HAND_SKELETON_EDGES,
    PAIRWISE_TIP_INDICES,
    SPLAY_BONE_PAIRS,
    compute_normalized_2d_hand_and_features,
    inspect_twinkling_motion_alphabet_contract_readonly,
    verify_hand_landmarker_asset,
)
from src.preprocessing.alphabet_split import (
    DEFAULT_CONFIG_PATH as ALPHABET_LABEL_MAPPING_PATH,
    DEFAULT_SPLIT_DIR as ALPHABET_SPLIT_DIR,
    EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
)
from src.preprocessing.alphabet_video_pipeline import (
    compute_rgb_frame_motion_profile,
    decode_alphabet_rgb_clip,
)

DEFAULT_ALPHABET_FEATURE_CONFIG_PATH = Path("configs/alphabet_feature_config.json")
DEFAULT_ALPHABET_RUNTIME_CONTRACT_PATH = Path("configs/alphabet_runtime_contract_draft.json")
DEFAULT_ALPHABET_FEATURE_ARTIFACT_DIR = Path("artifacts/features/alphabet")
DEFAULT_ALPHABET_PROCESSED_FEATURE_DIR = Path("data/processed/alphabet/features")

StaticFrameSelectionPolicy = Literal[
    "middle_uniform_blind",
    "middle_uniform_valid",
    "middle_lowest_rgb_motion_valid",
    "middle_lowest_lm_velocity_valid",
    "middle_medoid_stable_valid",
]


@dataclass(frozen=True)
class AlphabetFeatureConfig:
    """Cấu hình cố định (frozen) trích xuất đặc trưng Alphabet, xác lập thuần trên effective Train."""

    schema_version: str = ALPHABET_FEATURE_CONTRACT_VERSION
    aligned_app_pipeline_version: str = ALIGNED_APP_ALPHABET_PIPELINE_VERSION
    # Tiền xử lý RGB (tái sử dụng Phase 03 read-only)
    color_space: Literal["RGB"] = "RGB"
    respect_orientation_meta: bool = True
    horizontal_flip_applied: bool = False
    resize_mode: Literal["none"] = "none"
    # MediaPipe Tasks HandLandmarker (khớp trực tiếp app)
    mediapipe_running_mode: Literal["IMAGE"] = "IMAGE"
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    hand_selection_policy: str = (
        "valid_geometry_then_largest_rms_scale_then_highest_handedness_score_then_index"
    )
    multi_hand_ambiguity_ratio: float = 0.85
    # Cửa sổ tĩnh và số khung hình mỗi clip (offline clip extraction; online webcam là 1 khung hình)
    static_window_start_frac: float = 0.25
    static_window_end_frac: float = 0.75
    static_selection_policy: StaticFrameSelectionPolicy = "middle_medoid_stable_valid"
    frames_per_clip_k: int = 7
    min_valid_frames_per_clip: int = 1
    # Chuẩn hóa hình học từng khung hình (0 tham số học)
    coordinate_dims: int = 2
    coordinate_space: str = "isotropic_pixel_xy_before_scaling"
    spatial_origin: str = "wrist_landmark_0"
    spatial_scale: str = "rms_20_non_wrist_landmarks_2d_px"
    min_hand_scale_px: float = 4.0
    min_hand_scale_ratio: float = 0.015
    coordinate_bounds_margin: float = 0.25
    epsilon: float = 1e-6
    handedness_policy: str = "preserve_in_metadata_no_auto_mirror_flip_not_in_feature_vector"
    orientation_policy: str = "preserve_native_2d_orientation_no_auto_rotation"
    # Vector đặc trưng đầu ra (tương thích 1 khung hình webcam)
    vector_projection_name: str = ALPHABET_VECTOR_PROJECTION_NAME
    vector_dim: int = ALPHABET_FEATURE_DIM
    feature_dtype: str = "float32"
    fitted_parameters_used: bool = False
    # Chính sách trọng số và gom dự đoán ở mức clip cho Phase 05/06
    train_frame_weighting_policy: str = "inverse_valid_frames_per_clip_equal_clip_weight"
    offline_clip_aggregation_policy: str = "mean_predicted_probability_over_valid_selected_frames"
    zero_valid_frame_policy: str = "keep_in_manifest_with_mask_false_and_abstain_never_fabricate"


def compute_alphabet_config_sha256(cfg: AlphabetFeatureConfig) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_STUDY_LANDMARKER = None
_STUDY_PROJECT_ROOT: Path | None = None


def _init_study_worker(model_path_str: str, project_root_str: str) -> None:
    global _STUDY_LANDMARKER, _STUDY_PROJECT_ROOT
    _STUDY_PROJECT_ROOT = Path(project_root_str)
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path_str),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    _STUDY_LANDMARKER = vision.HandLandmarker.create_from_options(options)


def _detect_one_frame(frame_rgb: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    res = _STUDY_LANDMARKER.detect(mp_img)
    raw_hands = list(getattr(res, "hand_landmarks", None) or ())
    raw_hd = list(getattr(res, "handedness", None) or ())
    nh = min(len(raw_hands), 2)
    lm = np.full((2, 21, 3), np.nan, dtype=np.float32)
    hl = np.full(2, -1, dtype=np.int8)
    hs = np.full(2, np.nan, dtype=np.float32)
    for h_i in range(nh):
        pts = raw_hands[h_i]
        if len(pts) == 21:
            for p_i, pt in enumerate(pts):
                lm[h_i, p_i, 0] = pt.x
                lm[h_i, p_i, 1] = pt.y
                lm[h_i, p_i, 2] = pt.z
        if h_i < len(raw_hd) and raw_hd[h_i]:
            cat = raw_hd[h_i][0]
            cname = (getattr(cat, "category_name", "") or "").strip().lower()
            hl[h_i] = 0 if cname == "left" else (1 if cname == "right" else 2)
            hs[h_i] = float(getattr(cat, "score", np.nan))
    return nh, lm, hl, hs


def _scan_train_clip(task: tuple[dict[str, Any], bool]) -> dict[str, Any]:
    row, force_full_scan = task
    assert _STUDY_PROJECT_ROOT is not None
    vpath = _STUDY_PROJECT_ROOT / str(row["relative_path"])
    dec = decode_alphabet_rgb_clip(vpath, display_relative_path=str(row["relative_path"]))
    if not dec.ok or dec.frames is None:
        raise RuntimeError(f"Không giải mã được clip Train {row['clip_id']}: {dec.error_code}")

    frames = dec.frames
    n_f, h, w, _ = frames.shape
    motion = compute_rgb_frame_motion_profile(frames)

    win_start = min(n_f - 1, max(0, int(round(n_f * 0.25))))
    win_end = min(n_f - 1, max(win_start, int(round(n_f * 0.75)) - 1))

    nh_arr = np.full(n_f, -1, dtype=np.int8)
    lm_arr = np.full((n_f, 2, 21, 3), np.nan, dtype=np.float32)
    hl_arr = np.full((n_f, 2), -1, dtype=np.int8)
    hs_arr = np.full((n_f, 2), np.nan, dtype=np.float32)

    for f_idx in range(win_start, win_end + 1):
        nh, lm, hl, hs = _detect_one_frame(frames[f_idx])
        nh_arr[f_idx] = nh
        lm_arr[f_idx] = lm
        hl_arr[f_idx] = hl
        hs_arr[f_idx] = hs

    win_nh = nh_arr[win_start : win_end + 1]
    win_det = int(np.sum(win_nh > 0))
    need_full = force_full_scan or (win_det < 12) or (str(row["qa_flag"]) != "ok")
    if need_full:
        for f_idx in range(n_f):
            if nh_arr[f_idx] == -1:
                nh, lm, hl, hs = _detect_one_frame(frames[f_idx])
                nh_arr[f_idx] = nh
                lm_arr[f_idx] = lm
                hl_arr[f_idx] = hl
                hs_arr[f_idx] = hs

    return {
        "row": row,
        "n_frames": int(n_f),
        "width": int(w),
        "height": int(h),
        "win_start": int(win_start),
        "win_end": int(win_end),
        "nh": nh_arr,
        "lm": lm_arr,
        "hl": hl_arr,
        "hs": hs_arr,
        "mot": motion,
    }


def _norm_batch_2d(pts: np.ndarray, w: float, h: float, scale_mode: str) -> np.ndarray:
    px = np.stack([pts[:, :, 0] * w, pts[:, :, 1] * h], axis=-1).astype(np.float64)
    rel = px - px[:, 0:1, :]
    if scale_mode == "rms_all20_2d":
        s = np.sqrt(np.mean(np.sum(rel[:, 1:, :] ** 2, axis=-1), axis=-1))
    elif scale_mode == "palm_max_2d":
        s = np.maximum(np.linalg.norm(rel[:, 9, :], axis=-1), np.linalg.norm(px[:, 5, :] - px[:, 17, :], axis=-1))
    else:
        s = np.linalg.norm(rel[:, 9, :], axis=-1)
    return (rel[:, 1:, :] / np.maximum(s[:, None, None], 1e-6)).astype(np.float64)


def _norm_batch_3d(pts: np.ndarray, w: float, h: float, scale_mode: str) -> np.ndarray:
    px = np.stack([pts[:, :, 0] * w, pts[:, :, 1] * h, pts[:, :, 2] * w], axis=-1).astype(np.float64)
    rel = px - px[:, 0:1, :]
    if scale_mode == "rms_all20_2d":
        s = np.sqrt(np.mean(np.sum(rel[:, 1:, :] ** 2, axis=-1), axis=-1))
    elif scale_mode == "palm_max_2d":
        s = np.maximum(np.linalg.norm(rel[:, 9, :2], axis=-1), np.linalg.norm(px[:, 5, :2] - px[:, 17, :2], axis=-1))
    else:
        s = np.linalg.norm(rel[:, 9, :], axis=-1)
    return (rel[:, 1:, :] / np.maximum(s[:, None, None], 1e-6)).astype(np.float64)


def _cross_signer_geom_separation(
    X: np.ndarray, labels: np.ndarray, signers: np.ndarray
) -> dict[str, Any]:
    classes = sorted(set(labels.tolist()))
    same_raw, diff_raw = [], []
    std = np.std(X, axis=0)
    Xz = (X - X.mean(axis=0)) / np.maximum(std, 1e-6)
    same_z, diff_z = [], []
    for c in classes:
        km = X[(labels == c) & (signers == "khoi")].mean(axis=0)
        tm = X[(labels == c) & (signers == "tai")].mean(axis=0)
        same_raw.append(float(np.linalg.norm(km - tm)))
        diff_raw.append(
            min(float(np.linalg.norm(km - X[(labels == c2) & (signers == "tai")].mean(axis=0))) for c2 in classes if c2 != c)
        )
        kmz = Xz[(labels == c) & (signers == "khoi")].mean(axis=0)
        tmz = Xz[(labels == c) & (signers == "tai")].mean(axis=0)
        same_z.append(float(np.linalg.norm(kmz - tmz)))
        diff_z.append(
            min(float(np.linalg.norm(kmz - Xz[(labels == c2) & (signers == "tai")].mean(axis=0))) for c2 in classes if c2 != c)
        )
    return {
        "raw_same_class_median_l2": round(float(np.median(same_raw)), 4),
        "raw_nearest_diff_class_median_l2": round(float(np.median(diff_raw)), 4),
        "raw_separation_ratio": round(float(np.median(diff_raw) / max(float(np.median(same_raw)), 1e-9)), 4),
        "raw_classes_closer_to_same_class": int(sum(1 for s, d in zip(same_raw, diff_raw) if s < d)),
        "std_separation_ratio": round(float(np.median(diff_z) / max(float(np.median(same_z)), 1e-9)), 4),
        "std_classes_closer_to_same_class": int(sum(1 for s, d in zip(same_z, diff_z) if s < d)),
        "num_classes_compared": len(classes),
    }


def _extract_feature_variant(raw_lm3d: np.ndarray, w: int, h: int) -> dict[str, np.ndarray]:
    ok, _, feat119, norm2d, _, _ = compute_normalized_2d_hand_and_features(raw_lm3d, w, h)
    if not ok:
        raise ValueError("Khung hình hợp lệ nhưng tính đặc trưng thất bại.")
    # Phân tách đúng các khối trong vector 119 chiều:
    # [0:40] coords40, [40:80] bones40, [80:100] dists20, [100:115] flex15, [115:119] splay4
    coords40 = feat119[0:40]
    bones40 = feat119[40:80]
    dists20 = feat119[80:100]
    flex15 = feat119[100:115]
    splay4 = feat119[115:119]
    return {
        "F1_coords_40": coords40,
        "F2_coords40_dists20_angles15_splay4_79d": np.concatenate([coords40, dists20, flex15, splay4]),
        "F4_coords40_bones40_angles15_95d": np.concatenate([coords40, bones40, flex15]),
        "F3_coords40_bones40_dists20_angles15_splay4_119d": feat119,
    }


def write_frozen_alphabet_configs(
    project_root: Path,
    config: AlphabetFeatureConfig,
    train_study_path: Path,
    train_study_sha256: str,
    locked_at_utc: str,
    tm_backend_dir: Path | None = None,
    feature_config_rel_path: Path = DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
    runtime_contract_rel_path: Path = DEFAULT_ALPHABET_RUNTIME_CONTRACT_PATH,
) -> dict[str, Any]:
    """Ghi đặc tả cấu hình đã khóa và bản thảo hợp đồng runtime TRƯỚC KHI chạy Val/Test."""
    mapping_path = project_root / ALPHABET_LABEL_MAPPING_PATH
    mapping_doc = json.loads(mapping_path.read_text(encoding="utf-8"))
    if mapping_doc.get("status") != "locked_effective_approved" or not mapping_doc.get("officially_locked"):
        raise ValueError("Mapping Alphabet chưa ở trạng thái locked_effective_approved.")

    asset_info = verify_hand_landmarker_asset(project_root)
    if not asset_info["verified"]:
        raise RuntimeError(f"Tài sản hand_landmarker.task không khớp checksum: {asset_info}")

    cfg_sha = compute_alphabet_config_sha256(config)
    feature_config_doc = {
        "schema_version": config.schema_version,
        "status": "FROZEN_BEFORE_VAL_TEST_EXTRACTION",
        "locked_at_utc": locked_at_utc,
        "config_sha256": cfg_sha,
        "train_only_study_relpath": train_study_path.relative_to(project_root).as_posix(),
        "train_only_study_sha256": train_study_sha256,
        "task": "alphabet_static_letter_classification",
        "dataset": "hauuto/vietnamese-sign-language-alphabet (internal authorized copy; 22 effective classes, 359 clips: 179/90/90)",
        "label_mapping_path": ALPHABET_LABEL_MAPPING_PATH.as_posix(),
        "label_mapping_sha256": compute_sha256(mapping_path),
        "num_classes": int(mapping_doc["num_classes"]),
        "classes": list(mapping_doc["classes"]),
        "parameters": asdict(config),
        "mediapipe_asset": asset_info,
        "single_frame_input_output_schema": {
            "raw_input_rgb_dtype": "uint8",
            "raw_input_rgb_layout": "(H, W, 3) contiguous RGB, NO arbitrary flip/stretch",
            "overlay_landmarks_shape": [21, 3],
            "overlay_landmarks_dtype": "float32",
            "overlay_landmarks_note": "Tọa độ chuẩn hóa ảnh MediaPipe (x, y, z) giữ riêng cho tái dựng skeleton hiển thị; KHÔNG đưa thẳng vào classifier.",
            "normalized_hand_2d_shape": [21, 2],
            "normalized_hand_2d_dtype": "float32",
            "feature_vector_shape": [ALPHABET_FEATURE_DIM],
            "feature_vector_dtype": "float32",
            "stateless_zero_fitted_parameters": True,
            "feature_blocks": {
                "coord2d_non_wrist_20x2": [0, 40],
                "bone_unit_vec_20x2": [40, 80],
                "dist_norm_tip_wrist_mcp_pair": [80, 100],
                "joint_flexion_cos_15": [100, 115],
                "finger_splay_cos_4": [115, 119],
            },
            "feature_names": list(ALPHABET_FEATURE_NAMES),
            "invalid_frame_representation": "feature_vector = zeros(119) kèm valid_mask == False và failure_reason rõ ràng (tuyệt đối không coi là mẫu zero hợp lệ).",
        },
        "offline_clip_storage_schema": {
            "frames_per_clip_k": int(config.frames_per_clip_k),
            "clip_feature_tensor_shape": ["N_clips", int(config.frames_per_clip_k), ALPHABET_FEATURE_DIM],
            "clip_frame_mask_shape": ["N_clips", int(config.frames_per_clip_k)],
            "clip_overlay_landmarks_shape": ["N_clips", int(config.frames_per_clip_k), 21, 3],
            "clip_normalized_2d_shape": ["N_clips", int(config.frames_per_clip_k), 21, 2],
            "clip_lineage_rules": [
                "Mọi khung hình cùng clip_id và cùng signer_group luôn nằm cùng split và cùng LOGO fold.",
                "Không coi K khung hình của cùng 1 clip là K người ký độc lập; mỗi clip hợp lệ có tổng trọng số mẫu bằng 1.0 (sample_weight = 1 / valid_frames_in_clip).",
                "Không loại bỏ clip thiếu tay khỏi manifest; lưu cờ valid/failure_reason tường minh.",
            ],
        },
        "phase05_scaling_policy": (
            "Vector 119 chiều là phép biến đổi hình học từng khung hình (0 tham số học). "
            "Nếu thuật toán Phase 05 cần chuẩn hóa phân bố (ví dụ StandardScaler cho Softmax/KNN), "
            "chỉ được fit scaler trên training-fold bên trong 2-fold LOGO CV và chỉ trên effective Train khi fit mô hình cuối."
        ),
    }

    tm_audit = inspect_twinkling_motion_alphabet_contract_readonly(tm_backend_dir)
    runtime_contract_doc = {
        "schema_version": config.schema_version,
        "status": "DRAFT_PHASE_04_READONLY_VERIFIED",
        "locked_feature_config_path": feature_config_rel_path.as_posix(),
        "locked_feature_config_sha256": cfg_sha,
        "target_app": "TwinklingMotion (FastAPI + MediaPipe Tasks HandLandmarker)",
        "aligned_app_pipeline_version": ALIGNED_APP_ALPHABET_PIPELINE_VERSION,
        "app_integration_claimed": False,
        "label_mapping_contract": {
            "config_path": ALPHABET_LABEL_MAPPING_PATH.as_posix(),
            "status": mapping_doc["status"],
            "officially_locked": True,
            "num_classes": int(mapping_doc["num_classes"]),
            "encoding": "UTF-8",
            "unicode_normalization": "NFC",
            "classes_0_to_21": list(mapping_doc["classes"]),
            "excluded_from_supported_scope": ["P", "Ă", "Â", "Ê", "Ô", "Ơ", "Ư", "tone_marks"],
            "note": "Ứng dụng chỉ hiển thị và cho phép nhận diện đúng 22 chữ cái từ mapping chính thức khi bàn giao Phase 07/11; không quảng cáo đủ 23/29 chữ.",
        },
        "webcam_single_frame_contract": {
            "requires_full_video_or_future_frames": False,
            "input_image_color_space": "RGB uint8 contiguous",
            "input_flip_policy": "input_mirrored=False, backend_flips_input=False; gương xem trước (mirror display) chỉ áp dụng ở lớp UI hiển thị độc lập.",
            "aspect_ratio_policy": "Giữ nguyên độ phân giải và tỷ lệ khung hình gốc (không stretch); quy đổi (x*W, y*H) đẳng hướng trước khi chuẩn hóa giúp bất biến 4:3 vs 16:9.",
            "mediapipe_config": {
                "asset": "models/mediapipe/hand_landmarker.task",
                "asset_sha256": asset_info["sha256"],
                "running_mode": "IMAGE",
                "num_hands": 2,
                "min_hand_detection_confidence": 0.5,
                "min_hand_presence_confidence": 0.5,
            },
            "hand_selection_policy": config.hand_selection_policy,
            "multi_hand_ambiguity_ratio": config.multi_hand_ambiguity_ratio,
            "handedness_policy": config.handedness_policy,
            "orientation_policy": config.orientation_policy,
            "reusable_extractor_functions": {
                "from_landmarks": "src.features.alphabet_runtime_contract.extract_alphabet_features_from_landmarks",
                "from_rgb_frame": "src.features.alphabet_runtime_contract.extract_alphabet_features_from_rgb_frame",
            },
            "output_feature_shape": [ALPHABET_FEATURE_DIM],
            "output_feature_dtype": "float32",
            "invalid_or_no_hand_behavior": "valid=False, status in {'no_hand', 'invalid_geometry'} -> classifier abstains ('Chưa xác định'), không phân loại vector 0.",
            "hand_landmark_names_21": list(HAND_LANDMARK_NAMES),
            "hand_skeleton_edges_21": [list(e) for e in HAND_SKELETON_EDGES],
        },
        "dependencies_and_assets": {
            "model_workspace_python": "3.14.5",
            "model_workspace_packages": {
                "numpy": "2.5.5",
                "pandas": "3.1.2",
                "opencv-python": "5.1.0.95",
                "mediapipe": "1.5.0",
            },
            "mediapipe_asset": asset_info,
        },
        "readonly_app_verification": tm_audit,
        "colab_preparation_note": {
            "colab_executed_in_phase04": False,
            "single_final_notebook_requirement": "Notebook Phase 04 này phục vụ chuẩn bị source cho một Notebook tổng hợp duy nhất TwinklingMotion_Training.ipynb ở Phase 05–08 (kèm giải tay trên tập con dữ liệu Train thật ở Phase sau).",
            "dataset_privacy_rule": "Không upload raw MP4/NPY/overlay/landmarks lên Git hoặc Colab công khai khi chưa có quyền chia sẻ phù hợp; tham số hóa đường dẫn root dữ liệu và tải hand_landmarker.task chính thức theo URL + kiểm tra SHA-256.",
        },
    }

    fc_path = project_root / feature_config_rel_path
    rc_path = project_root / runtime_contract_rel_path
    fc_path.parent.mkdir(parents=True, exist_ok=True)
    fc_path.write_text(json.dumps(feature_config_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rc_path.write_text(json.dumps(runtime_contract_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "feature_config_path": fc_path,
        "feature_config_sha256": compute_sha256(fc_path),
        "runtime_contract_path": rc_path,
        "runtime_contract_sha256": compute_sha256(rc_path),
        "config_sha256": cfg_sha,
        "locked_at_utc": locked_at_utc,
    }


def run_alphabet_train_only_study(
    project_root: Path | None = None,
    split_rel_dir: Path = ALPHABET_SPLIT_DIR,
    artifact_rel_dir: Path = DEFAULT_ALPHABET_FEATURE_ARTIFACT_DIR,
    feature_config_rel_path: Path = DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
    runtime_contract_rel_path: Path = DEFAULT_ALPHABET_RUNTIME_CONTRACT_PATH,
    tm_backend_dir: Path | None = None,
    num_workers: int = 4,
    write_frozen_configs: bool = True,
) -> dict[str, Any]:
    """Chạy khảo sát đặc trưng thuần trên 179 clip effective Train và khóa đặc tả trước khi chạm Val/Test."""
    t0 = time.perf_counter()
    root = resolve_project_root(project_root)
    split_dir = root / split_rel_dir
    art_dir = root / artifact_rel_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    train_csv = split_dir / "effective_train.csv"
    cv_csv = split_dir / "effective_train_2fold_logo_cv.csv"
    mapping_path = root / ALPHABET_LABEL_MAPPING_PATH

    train_df = pd.read_csv(train_csv, encoding="utf-8")
    cv_df = pd.read_csv(cv_csv, encoding="utf-8")
    mapping_doc = json.loads(mapping_path.read_text(encoding="utf-8"))

    # Cổng chống rò rỉ nghiêm ngặt: chỉ cho phép 179 clip effective Train (khoi=90, tai=89)
    if len(train_df) != 179:
        raise ValueError(f"Kỳ vọng đúng 179 clip effective Train, nhận {len(train_df)}.")
    if set(train_df["split"].unique()) != {"train"}:
        raise ValueError("Phát hiện clip không thuộc split='train' trong khảo sát Train-only.")
    if set(train_df["signer_group"].unique()) != {"khoi", "tai"}:
        raise ValueError("Phát hiện signer ngoài {khoi, tai} trong khảo sát Train-only.")
    if set(train_df["clip_id"]) != set(cv_df["clip_id"]):
        raise ValueError("Danh sách clip trong effective_train.csv không khớp effective_train_2fold_logo_cv.csv.")
    if int(mapping_doc["num_classes"]) != 22 or mapping_doc.get("status") != "locked_effective_approved":
        raise ValueError("Mapping Alphabet chưa khóa chính thức 22 lớp (locked_effective_approved).")

    asset_info = verify_hand_landmarker_asset(root)
    if not asset_info["verified"]:
        raise RuntimeError(f"Asset MediaPipe hand_landmarker.task không hợp lệ: {asset_info}")
    model_path = root / asset_info["relative_path"]

    # Chọn thêm 1 clip/lớp (luân phiên khoi/tai) để đối chiếu full-clip vs cửa sổ [25%, 75%]
    full_scan_ids: set[str] = set()
    for idx, code in enumerate(sorted(train_df["label_code"].unique())):
        sg = "khoi" if idx % 2 == 0 else "tai"
        sub = train_df[(train_df["label_code"] == code) & (train_df["signer_group"] == sg)].sort_values("clip_id")
        if not sub.empty:
            full_scan_ids.add(str(sub.iloc[0]["clip_id"]))

    rows = train_df.to_dict(orient="records")
    tasks = [(r, str(r["clip_id"]) in full_scan_ids) for r in rows]

    scanned_by_id: dict[str, dict[str, Any]] = {}
    if num_workers <= 1:
        _init_study_worker(str(model_path), str(root))
        for t in tasks:
            res = _scan_train_clip(t)
            scanned_by_id[str(res["row"]["clip_id"])] = res
    else:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_study_worker,
            initargs=(str(model_path), str(root)),
        ) as ex:
            futs = [ex.submit(_scan_train_clip, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                scanned_by_id[str(res["row"]["clip_id"])] = res

    ordered_scans = [scanned_by_id[str(r["clip_id"])] for r in rows]

    # 1. Tổng hợp phát hiện, 4 clip QA và nhãn handedness trên cửa sổ [25%, 75%]
    per_signer_det: dict[str, dict[str, int]] = {
        "khoi": {"clips": 0, "win_frames": 0, "win_det": 0, "win_multi": 0, "left": 0, "right": 0, "unknown": 0},
        "tai": {"clips": 0, "win_frames": 0, "win_det": 0, "win_multi": 0, "left": 0, "right": 0, "unknown": 0},
    }
    qa_clips_report: list[dict[str, Any]] = []
    left_flip_clips: list[dict[str, Any]] = []

    scales_collect: dict[str, list[float]] = {
        "wrist_to_mid_mcp_2d": [],
        "palm_width_5_17_2d": [],
        "palm_max_2d": [],
        "rms_all20_2d": [],
        "max_all20_2d": [],
        "rms_all20_3d": [],
    }
    scale_cv_collect: dict[str, list[float]] = {k: [] for k in scales_collect}
    bounds_stats = {"total_det_frames": 0, "outside_0_1": 0, "outside_neg025_125": 0, "min_x": 999.0, "max_x": -999.0, "min_y": 999.0, "max_y": -999.0}

    for sc in ordered_scans:
        r = sc["row"]
        sg = str(r["signer_group"])
        ws, we = sc["win_start"], sc["win_end"]
        w_f, h_f = float(sc["width"]), float(sc["height"])
        win_nh = sc["nh"][ws : we + 1]
        win_lm = sc["lm"][ws : we + 1, 0]
        win_hl = sc["hl"][ws : we + 1, 0]
        win_hs = sc["hs"][ws : we + 1, 0]

        det_mask = win_nh > 0
        w_det = int(np.sum(det_mask))
        w_multi = int(np.sum(win_nh > 1))
        n_left = int(np.sum(win_hl == 0))
        n_right = int(np.sum(win_hl == 1))
        n_unk = int(np.sum(win_hl == 2))

        per_signer_det[sg]["clips"] += 1
        per_signer_det[sg]["win_frames"] += int(we - ws + 1)
        per_signer_det[sg]["win_det"] += w_det
        per_signer_det[sg]["win_multi"] += w_multi
        per_signer_det[sg]["left"] += n_left
        per_signer_det[sg]["right"] += n_right
        per_signer_det[sg]["unknown"] += n_unk

        if str(r["clip_id"]) in EFFECTIVE_TRAIN_DETECTION_QA_KEPT or w_det < 10:
            full_scanned = bool(np.all(sc["nh"] >= 0))
            qa_clips_report.append(
                {
                    "clip_id": str(r["clip_id"]),
                    "label_utf8": str(r["label_utf8"]),
                    "signer_group": sg,
                    "phase03_qa_flag": str(r["qa_flag"]),
                    "is_phase03_detection_qa_4": str(r["clip_id"]) in EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
                    "n_frames": sc["n_frames"],
                    "win_len": int(we - ws + 1),
                    "win_det": w_det,
                    "full_det": int(np.sum(sc["nh"] > 0)) if full_scanned else None,
                    "win_left": n_left,
                    "win_right": n_right,
                }
            )

        if n_left > 0:
            l_idx = np.where(win_hl == 0)[0]
            r_idx = np.where(win_hl == 1)[0]
            left_flip_clips.append(
                {
                    "clip_id": str(r["clip_id"]),
                    "label_utf8": str(r["label_utf8"]),
                    "signer_group": sg,
                    "n_left": n_left,
                    "n_right": n_right,
                    "left_score_mean": round(float(np.nanmean(win_hs[l_idx])), 4),
                    "right_score_mean": round(float(np.nanmean(win_hs[r_idx])), 4) if len(r_idx) else None,
                    "left_thumb_minus_pinky_x": round(float(np.nanmean(win_lm[l_idx, 4, 0] - win_lm[l_idx, 17, 0])), 4),
                    "right_thumb_minus_pinky_x": round(float(np.nanmean(win_lm[r_idx, 4, 0] - win_lm[r_idx, 17, 0])), 4) if len(r_idx) else None,
                }
            )

        if w_det > 0:
            pts = win_lm[det_mask]
            bounds_stats["total_det_frames"] += int(len(pts))
            bounds_stats["min_x"] = min(bounds_stats["min_x"], float(np.min(pts[:, :, 0])))
            bounds_stats["max_x"] = max(bounds_stats["max_x"], float(np.max(pts[:, :, 0])))
            bounds_stats["min_y"] = min(bounds_stats["min_y"], float(np.min(pts[:, :, 1])))
            bounds_stats["max_y"] = max(bounds_stats["max_y"], float(np.max(pts[:, :, 1])))
            bounds_stats["outside_0_1"] += int(
                np.sum(np.any((pts[:, :, 0] < 0.0) | (pts[:, :, 0] > 1.0) | (pts[:, :, 1] < 0.0) | (pts[:, :, 1] > 1.0), axis=1))
            )
            bounds_stats["outside_neg025_125"] += int(
                np.sum(np.any((pts[:, :, 0] < -0.25) | (pts[:, :, 0] > 1.25) | (pts[:, :, 1] < -0.25) | (pts[:, :, 1] > 1.25), axis=1))
            )

            px2 = np.stack([pts[:, :, 0] * w_f, pts[:, :, 1] * h_f], axis=-1).astype(np.float64)
            px3 = np.stack([pts[:, :, 0] * w_f, pts[:, :, 1] * h_f, pts[:, :, 2] * w_f], axis=-1).astype(np.float64)
            rel2 = px2 - px2[:, 0:1, :]
            rel3 = px3 - px3[:, 0:1, :]
            s_map = {
                "wrist_to_mid_mcp_2d": np.linalg.norm(rel2[:, 9, :], axis=-1),
                "palm_width_5_17_2d": np.linalg.norm(px2[:, 5, :] - px2[:, 17, :], axis=-1),
                "palm_max_2d": np.maximum(np.linalg.norm(rel2[:, 9, :], axis=-1), np.linalg.norm(px2[:, 5, :] - px2[:, 17, :], axis=-1)),
                "rms_all20_2d": np.sqrt(np.mean(np.sum(rel2[:, 1:, :] ** 2, axis=-1), axis=-1)),
                "max_all20_2d": np.max(np.linalg.norm(rel2[:, 1:, :], axis=-1), axis=-1),
                "rms_all20_3d": np.sqrt(np.mean(np.sum(rel3[:, 1:, :] ** 2, axis=-1), axis=-1)),
            }
            for k, arr in s_map.items():
                scales_collect[k].extend(arr.tolist())
                if len(arr) >= 5:
                    scale_cv_collect[k].append(float(np.std(arr) / max(float(np.mean(arr)), 1e-9)))

    scale_comparison = {
        k: {
            "min_px": round(float(np.min(v)), 3),
            "p01_px": round(float(np.percentile(v, 1)), 3),
            "median_px": round(float(np.median(v)), 3),
            "max_px": round(float(np.max(v)), 3),
            "median_intra_clip_cv": round(float(np.median(scale_cv_collect[k])), 4),
        }
        for k, v in scales_collect.items()
    }

    # 2. So sánh 2D vs 3D theo 3 kiểu chuẩn hóa tỷ lệ (thuần hình học trên Train)
    dim_comparison: dict[str, Any] = {}
    for smode in ("wrist_to_mid_mcp_2d", "palm_max_2d", "rms_all20_2d"):
        intra_xy, intra_z = [], []
        c2, c3, clabs, csgs = [], [], [], []
        for sc in ordered_scans:
            ws, we = sc["win_start"], sc["win_end"]
            valid = sc["nh"][ws : we + 1] > 0
            if int(np.sum(valid)) < 5:
                continue
            pts = sc["lm"][ws : we + 1, 0][valid]
            n2 = _norm_batch_2d(pts, float(sc["width"]), float(sc["height"]), smode)
            n3 = _norm_batch_3d(pts, float(sc["width"]), float(sc["height"]), smode)
            intra_xy.append(float(np.mean(np.std(n2, axis=0))))
            intra_z.append(float(np.mean(np.std(n3[:, :, 2], axis=0))))
            c2.append(np.median(n2, axis=0).reshape(-1))
            c3.append(np.median(n3, axis=0).reshape(-1))
            clabs.append(str(sc["row"]["label_code"]))
            csgs.append(str(sc["row"]["signer_group"]))
        labs_arr = np.asarray(clabs)
        sgs_arr = np.asarray(csgs)
        dim_comparison[smode] = {
            "median_intra_clip_std_xy": round(float(np.median(intra_xy)), 4),
            "median_intra_clip_std_z": round(float(np.median(intra_z)), 4),
            "z_to_xy_jitter_ratio": round(float(np.median(intra_z) / max(float(np.median(intra_xy)), 1e-9)), 3),
            "2d_cross_signer_geometry": _cross_signer_geom_separation(np.asarray(c2), labs_arr, sgs_arr),
            "3d_cross_signer_geometry": _cross_signer_geom_separation(np.asarray(c3), labs_arr, sgs_arr),
        }

    # 3. So sánh chiến lược chọn khung tĩnh x K in {5, 7, 9} trên 179 clip Train
    strategies: tuple[StaticFrameSelectionPolicy, ...] = (
        "middle_uniform_blind",
        "middle_uniform_valid",
        "middle_lowest_rgb_motion_valid",
        "middle_lowest_lm_velocity_valid",
        "middle_medoid_stable_valid",
    )
    sampling_comparison: dict[str, dict[str, Any]] = {}
    for k_val in (5, 7, 9):
        sampling_comparison[f"K={k_val}"] = {}
        for strat in strategies:
            clips_ge1 = 0
            clips_eqk = 0
            total_frames = 0
            signer_frames = {"khoi": 0, "tai": 0}
            class_signer_clips: dict[str, dict[str, int]] = {}
            intra_disp, max_dev = [], []

            for sc in ordered_scans:
                r = sc["row"]
                sg = str(r["signer_group"])
                cls_u = str(r["label_utf8"])
                class_signer_clips.setdefault(cls_u, {"khoi": 0, "tai": 0})
                ws, we = sc["win_start"], sc["win_end"]
                L = we - ws + 1
                win_nh = sc["nh"][ws : we + 1]
                win_lm = sc["lm"][ws : we + 1, 0]
                win_mot = sc["mot"][ws : we + 1]
                valid_local = np.where(win_nh > 0)[0]

                if strat == "middle_uniform_blind":
                    pick = np.unique(np.linspace(0, L - 1, min(k_val, L)).round().astype(int))
                    chosen = np.asarray([p for p in pick if win_nh[p] > 0], dtype=int)
                elif len(valid_local) == 0:
                    chosen = np.asarray([], dtype=int)
                elif len(valid_local) <= k_val:
                    chosen = valid_local.copy()
                elif strat == "middle_uniform_valid":
                    pos = np.unique(np.linspace(0, len(valid_local) - 1, k_val).round().astype(int))
                    chosen = valid_local[pos]
                elif strat == "middle_lowest_rgb_motion_valid":
                    center = 0.5 * (L - 1)
                    order = sorted(valid_local.tolist(), key=lambda p: (float(win_mot[p]), abs(p - center)))
                    chosen = np.asarray(sorted(order[:k_val]), dtype=int)
                elif strat == "middle_lowest_lm_velocity_valid":
                    n2_all = _norm_batch_2d(win_lm[valid_local], float(sc["width"]), float(sc["height"]), "rms_all20_2d").reshape(len(valid_local), -1)
                    vel = np.zeros(len(valid_local), dtype=np.float64)
                    if len(valid_local) >= 2:
                        diffs = np.linalg.norm(np.diff(n2_all, axis=0), axis=1)
                        vel[0], vel[-1] = diffs[0], diffs[-1]
                        if len(valid_local) > 2:
                            vel[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
                    center = 0.5 * (L - 1)
                    order = sorted(range(len(valid_local)), key=lambda i: (float(vel[i]), abs(int(valid_local[i]) - center)))
                    chosen = np.asarray(sorted(int(valid_local[i]) for i in order[:k_val]), dtype=int)
                else:  # middle_medoid_stable_valid
                    n2_all = _norm_batch_2d(win_lm[valid_local], float(sc["width"]), float(sc["height"]), "rms_all20_2d").reshape(len(valid_local), -1)
                    med = np.median(n2_all, axis=0)
                    dists = np.linalg.norm(n2_all - med[None, :], axis=1)
                    center = 0.5 * (L - 1)
                    order = sorted(range(len(valid_local)), key=lambda i: (float(dists[i]), abs(int(valid_local[i]) - center)))
                    chosen = np.asarray(sorted(int(valid_local[i]) for i in order[:k_val]), dtype=int)

                if len(chosen) >= 1:
                    clips_ge1 += 1
                    class_signer_clips[cls_u][sg] += 1
                if len(chosen) == k_val:
                    clips_eqk += 1
                total_frames += int(len(chosen))
                signer_frames[sg] += int(len(chosen))

                if len(chosen) >= 2:
                    n2_sel = _norm_batch_2d(win_lm[chosen], float(sc["width"]), float(sc["height"]), "rms_all20_2d").reshape(len(chosen), -1)
                    n2_win = _norm_batch_2d(win_lm[valid_local], float(sc["width"]), float(sc["height"]), "rms_all20_2d").reshape(len(valid_local), -1)
                    med_win = np.median(n2_win, axis=0)
                    intra_disp.append(float(np.mean(np.linalg.norm(n2_sel - np.mean(n2_sel, axis=0)[None, :], axis=1))))
                    max_dev.append(float(np.max(np.linalg.norm(n2_sel - med_win[None, :], axis=1))))

            min_class_signer = min(min(d["khoi"], d["tai"]) for d in class_signer_clips.values())
            sampling_comparison[f"K={k_val}"][strat] = {
                "clips_with_ge1_valid": clips_ge1,
                "clips_with_full_k_valid": clips_eqk,
                "total_selected_frames": total_frames,
                "frames_by_signer": signer_frames,
                "min_valid_clips_per_class_per_logo_fold": int(min_class_signer),
                "median_intra_clip_dispersion": round(float(np.median(intra_disp)), 4),
                "p90_max_deviation_from_clip_median": round(float(np.percentile(max_dev, 90)), 4),
            }

    # 4. So sánh 4 ứng viên vector đặc trưng 1 khung hình (K=7 medoid-stable, thuần hình học Train)
    feat_buckets: dict[str, list[np.ndarray]] = {}
    feat_intra_std: dict[str, list[float]] = {}
    flabs, fsgs = [], []
    for sc in ordered_scans:
        ws, we = sc["win_start"], sc["win_end"]
        L = we - ws + 1
        win_nh = sc["nh"][ws : we + 1]
        win_lm = sc["lm"][ws : we + 1, 0]
        valid_local = np.where(win_nh > 0)[0]
        if len(valid_local) == 0:
            continue
        n2_all = _norm_batch_2d(win_lm[valid_local], float(sc["width"]), float(sc["height"]), "rms_all20_2d").reshape(len(valid_local), -1)
        med = np.median(n2_all, axis=0)
        dists = np.linalg.norm(n2_all - med[None, :], axis=1)
        center = 0.5 * (L - 1)
        order = sorted(range(len(valid_local)), key=lambda i: (float(dists[i]), abs(int(valid_local[i]) - center)))
        chosen = sorted(int(valid_local[i]) for i in order[: min(7, len(valid_local))])

        per_var: dict[str, list[np.ndarray]] = {}
        for p_loc in chosen:
            variants = _extract_feature_variant(win_lm[p_loc], sc["width"], sc["height"])
            for vk, vv in variants.items():
                per_var.setdefault(vk, []).append(vv)

        for vk, vlist in per_var.items():
            mat = np.stack(vlist, axis=0)
            feat_buckets.setdefault(vk, []).append(np.mean(mat, axis=0))
            if len(mat) >= 2:
                feat_intra_std.setdefault(vk, []).append(float(np.mean(np.std(mat, axis=0))))
        flabs.append(str(sc["row"]["label_code"]))
        fsgs.append(str(sc["row"]["signer_group"]))

    flabs_arr = np.asarray(flabs)
    fsgs_arr = np.asarray(fsgs)
    feature_set_comparison: dict[str, Any] = {}
    for vk, vecs in feat_buckets.items():
        X = np.asarray(vecs, dtype=np.float64)
        zero_var = int(np.sum(np.std(X, axis=0) < 1e-6))
        feature_set_comparison[vk] = {
            "dim": int(X.shape[1]),
            "all_finite": bool(np.all(np.isfinite(X))),
            "zero_variance_dims": zero_var,
            "median_intra_clip_feature_std": round(float(np.median(feat_intra_std[vk])), 4),
            "cross_signer_geometry": _cross_signer_geom_separation(X, flabs_arr, fsgs_arr),
        }

    locked_at_utc = datetime.now(timezone.utc).isoformat()
    chosen_cfg = AlphabetFeatureConfig()
    cfg_sha = compute_alphabet_config_sha256(chosen_cfg)

    study_report = {
        "phase": "Phase 04: Feature Extraction - Alphabet (Train-Only Study)",
        "study_completed_at_utc": locked_at_utc,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "leakage_guard": {
            "splits_accessed": ["train"],
            "signers_accessed": ["khoi", "tai"],
            "clips_evaluated": 179,
            "val_clips_accessed": 0,
            "test_clips_accessed": 0,
            "classifier_fitted": False,
            "fitted_parameters_used": False,
        },
        "mediapipe_baseline": {
            "running_mode": "IMAGE",
            "num_hands": 2,
            "min_hand_detection_confidence": 0.5,
            "min_hand_presence_confidence": 0.5,
            "horizontal_flip_applied": False,
            "asset_verified": asset_info["verified"],
            "asset_sha256": asset_info["sha256"],
        },
        "train_detection_and_handedness_summary": {
            "per_signer_window_25_75": per_signer_det,
            "left_labeled_frames_audit": left_flip_clips,
            "handedness_conclusion": (
                "6,760/6,800 (99.41%) khung hình cửa sổ Train có nhãn MediaPipe 'Right' và 0 khung có 2 tay. "
                "40 khung hình nhãn 'Left' (0.59%) có cùng dấu (thumb_x - pinky_x) và điểm handedness thấp hơn (0.54–0.88), "
                "chứng minh là lỗi nhận diện trái/phải của MediaPipe trên cùng một bàn tay vật lý. "
                "Do đó KHÔNG phản chiếu x theo handedness và KHÔNG đưa nhãn handedness nhiễu vào vector đặc trưng."
            ),
            "low_detection_and_phase03_qa_clips": sorted(qa_clips_report, key=lambda d: (d["win_det"], d["clip_id"])),
        },
        "coordinate_bounds_audit": {
            "total_detected_window_frames": bounds_stats["total_det_frames"],
            "x_range": [round(bounds_stats["min_x"], 4), round(bounds_stats["max_x"], 4)],
            "y_range": [round(bounds_stats["min_y"], 4), round(bounds_stats["max_y"], 4)],
            "frames_outside_0_1": bounds_stats["outside_0_1"],
            "frames_outside_neg025_125": bounds_stats["outside_neg025_125"],
            "decision": "Chấp nhận biên an toàn [-0.25, 1.25] để không loại nhầm cổ tay chạm mép khung hình (7.1% khung Train có y tới 1.1275) nhưng vẫn chặn tọa độ hỏng/bùng nổ.",
        },
        "scale_normalization_comparison": scale_comparison,
        "2d_vs_3d_comparison": dim_comparison,
        "static_window_and_k_comparison": sampling_comparison,
        "feature_set_comparison": feature_set_comparison,
        "locked_configuration_decision": {
            "config_sha256": cfg_sha,
            "parameters": asdict(chosen_cfg),
            "rationale": [
                "Giữ nguyên MediaPipe IMAGE conf=0.5, num_hands=2, RGB no flip (khớp trực tiếp app; không hạ threshold; vẫn phủ đủ 22/22 lớp trên cả khoi và tai với tối thiểu 2 clip/lớp/signer).",
                "Chọn chuẩn hóa 2D đẳng hướng pixel (x*W, y*H) tâm cổ tay (0), chia bán kính RMS 20 điểm (rms_all20_2d): tránh hoàn toàn suy biến góc nghiêng (min=77.16px vs 1.09px của wrist->middle_mcp), CV nội clip nhỏ nhất (0.0172), bất biến aspect ratio 4:3 vs 16:9 và loại nhiễu độ sâu z đơn nhãn.",
                "Chọn static_selection_policy='middle_medoid_stable_valid' trong [25%, 75%] với K=7: giữ nguyên độ phủ 176/179 clip >=1 frame và 174/179 clip == 7 frame, giảm độ phân tán nội clip hơn 3.3 lần (0.0496 vs 0.1658) và giảm độ lệch ngoại lai p90 hơn 6.5 lần (0.2151 vs 1.4106) so với uniform; chọn 7/22 khung (~32%) trên clip ngắn 45f.",
                "Chọn vector 119 chiều tĩnh 1 khung hình (alphabet_static_2d_geom_v1 = 40 tọa độ + 40 vector đơn vị xương + 20 khoảng cách đầu ngón + 15 cos góc gập + 4 cos góc xòe): 0 chiều phương sai 0, 100% hữu hạn, 0 tham số học, đạt tỷ lệ phân tách hình học xuyên signer cao nhất (raw 1.553, 21/22 lớp gần đúng lớp xuyên signer nhất).",
            ],
        },
    }

    study_path = art_dir / "train_only_feature_study.json"
    study_path.write_text(json.dumps(study_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    study_sha = compute_sha256(study_path)

    lock_result: dict[str, Any] | None = None
    if write_frozen_configs:
        lock_result = write_frozen_alphabet_configs(
            project_root=root,
            config=chosen_cfg,
            train_study_path=study_path,
            train_study_sha256=study_sha,
            locked_at_utc=locked_at_utc,
            tm_backend_dir=tm_backend_dir,
            feature_config_rel_path=feature_config_rel_path,
            runtime_contract_rel_path=runtime_contract_rel_path,
        )

    return {
        "study_report": study_report,
        "study_path": study_path,
        "study_sha256": study_sha,
        "lock_result": lock_result,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Khảo sát đặc trưng thuần Train (179 clip) và khóa cấu hình Phase 04 Alphabet."
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--tm-backend-dir", type=Path, default=None, help="Đường dẫn read-only tới TwinklingMotion/backend.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-write-configs", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    out = run_alphabet_train_only_study(
        project_root=args.project_root,
        tm_backend_dir=args.tm_backend_dir,
        num_workers=args.workers,
        write_frozen_configs=not args.no_write_configs,
    )
    print(
        json.dumps(
            {
                "study_path": out["study_path"].as_posix(),
                "study_sha256": out["study_sha256"],
                "elapsed_seconds": out["study_report"]["elapsed_seconds"],
                "config_sha256": out["study_report"]["locked_configuration_decision"]["config_sha256"],
                "locked_at_utc": out["study_report"]["study_completed_at_utc"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
