"""Đặc tả và kiểm chứng hợp đồng runtime với TwinklingMotion (read-only, không chỉnh app).

Mô-đun này định nghĩa:
1. Hằng số schema điểm mốc tương thích TwinklingMotion (`POINT_ORDER`, 50 điểm: 8 thân trên + 21 tay trái + 21 tay phải).
2. Danh mục tài sản MediaPipe `.task` cùng checksum SHA-256 và quy trình tải/khớp độc lập.
3. Kiểm chứng đối chiếu read-only với mã nguồn TwinklingMotion (nếu có sẵn cục bộ) và bộ sinh fixture độc lập
   mô phỏng đúng `RecognitionInput` của TwinklingMotion mà KHÔNG sửa đổi bất kỳ tệp nào của ứng dụng.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.data.inventory import compute_sha256, resolve_project_root
from src.preprocessing.vocabulary_split import LOCKED_VOCABULARY_15_CLASSES

# Khớp chính xác TwinklingMotion backend/app/vision/preprocessing.py (PIPELINE_VERSION = "0.1.0-provisional")
TWINKLING_MOTION_PIPELINE_VERSION = "0.1.0-provisional"
FEATURE_CONTRACT_VERSION = "1.0.0-phase04-draft"

# 8 điểm thân trên (KHÔNG dùng bất kỳ điểm khuôn mặt nào 0..10)
POSE_INDICES: tuple[int, ...] = (11, 12, 13, 14, 15, 16, 23, 24)
POSE_NAMES: tuple[str, ...] = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)

# 6 điểm thân trên cốt lõi (loại hông khi hông thường ngoài khung hình ở video bán thân)
CORE_UPPER_BODY_POSE_INDICES: tuple[int, ...] = (11, 12, 13, 14, 15, 16)
CORE_UPPER_BODY_POSE_NAMES: tuple[str, ...] = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

HAND_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)

POINT_ORDER_50: tuple[str, ...] = (
    tuple(f"pose.{name}" for name in POSE_NAMES)
    + tuple(f"left_hand.{name}" for name in HAND_NAMES)
    + tuple(f"right_hand.{name}" for name in HAND_NAMES)
)

# Chỉ số trong POINT_ORDER_50
IDX_POSE_LEFT_SHOULDER = 0
IDX_POSE_RIGHT_SHOULDER = 1
IDX_POSE_LEFT_ELBOW = 2
IDX_POSE_RIGHT_ELBOW = 3
IDX_POSE_LEFT_WRIST = 4
IDX_POSE_RIGHT_WRIST = 5
IDX_POSE_LEFT_HIP = 6
IDX_POSE_RIGHT_HIP = 7
IDX_LEFT_HAND_START = 8
IDX_LEFT_HAND_END = 29
IDX_RIGHT_HAND_START = 29
IDX_RIGHT_HAND_END = 50

# Thông tin tài sản MediaPipe chính thức (Google MediaPipe Solutions, Apache-2.0)
EXPECTED_MEDIAPIPE_ASSETS: dict[str, dict[str, Any]] = {
    "hand_landmarker.task": {
        "relative_path": "models/mediapipe/hand_landmarker.task",
        "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        "size_bytes": 7819105,
        "upstream_model_id": "mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "official_url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "license": "Apache-2.0 (Google MediaPipe)",
        "purpose": "21-point 2D/3D hand landmark extraction for Vocabulary (KHÔNG dùng asset Alphabet classifier).",
    },
    "pose_landmarker_lite.task": {
        "relative_path": "models/mediapipe/pose_landmarker_lite.task",
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        "size_bytes": 5777746,
        "upstream_model_id": "mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "official_url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "license": "Apache-2.0 (Google MediaPipe)",
        "purpose": "Upper-body pose anchor (shoulders/elbows/wrists/hips; NO face landmarks).",
    },
}


def verify_mediapipe_assets(project_root: Path | None = None) -> dict[str, Any]:
    """Kiểm tra sự tồn tại, kích thước và SHA-256 của các tệp .task cục bộ."""
    root = resolve_project_root(project_root)
    results: dict[str, Any] = {}
    all_ok = True
    for name, spec in EXPECTED_MEDIAPIPE_ASSETS.items():
        path = root / spec["relative_path"]
        exists = path.is_file()
        actual_size = path.stat().st_size if exists else 0
        actual_sha = compute_sha256(path) if exists else ""
        size_ok = exists and actual_size == spec["size_bytes"]
        sha_ok = exists and actual_sha == spec["sha256"]
        results[name] = {
            "relative_path": spec["relative_path"],
            "exists": exists,
            "size_bytes": actual_size,
            "expected_size_bytes": spec["size_bytes"],
            "size_match": size_ok,
            "sha256": actual_sha,
            "expected_sha256": spec["sha256"],
            "sha256_match": sha_ok,
            "license": spec["license"],
            "official_url": spec["official_url"],
        }
        if not (size_ok and sha_ok):
            all_ok = False
    return {"all_assets_verified": all_ok, "assets": results}


def validate_recognition_artifact_fixture(
    artifact_payload: dict[str, Any],
    expected_coordinate_dims: int = 2,
    min_valid_hand_frames: int = 2,
    supported_pipeline_versions: tuple[str, ...] = (TWINKLING_MOTION_PIPELINE_VERSION,),
) -> dict[str, Any]:
    """Xác thực độc lập payload artifact theo đúng quy tắc của TwinklingMotion `load_clip_artifact`.

    Không import trực tiếp mã TwinklingMotion và không sửa đổi bất kỳ tệp nào của app.
    """
    errors: list[str] = []
    pipeline_version = artifact_payload.get("pipeline_version")
    if pipeline_version not in supported_pipeline_versions:
        errors.append(f"Unsupported pipeline_version: {pipeline_version}")

    point_order = tuple(artifact_payload.get("point_order", ()))
    if point_order != POINT_ORDER_50:
        errors.append(f"point_order mismatch: len={len(point_order)} != {len(POINT_ORDER_50)}")

    norm = artifact_payload.get("normalized", {})
    top_status = artifact_payload.get("status")
    norm_status = norm.get("status")
    if top_status != norm_status or top_status not in ("ok", "insufficient_data"):
        errors.append(f"status mismatch: top={top_status}, norm={norm_status}")

    shape = norm.get("shape")
    if not isinstance(shape, list) or len(shape) != 3:
        errors.append(f"invalid normalized shape: {shape}")
        return {"passed": False, "errors": errors}

    t_steps, p_count, dims = shape
    if t_steps < 2 or p_count != len(point_order) or dims != expected_coordinate_dims:
        errors.append(
            f"shape incompatible: {shape} vs point_order={len(point_order)}, dims={expected_coordinate_dims}"
        )

    timestamps = norm.get("timestamps_ms", [])
    if len(timestamps) != t_steps or any(
        not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in timestamps
    ):
        errors.append("invalid normalized timestamps")
    elif any(timestamps[i] < timestamps[i - 1] for i in range(1, len(timestamps))):
        errors.append("non-monotonic normalized timestamps")

    points = norm.get("points", [])
    mask = norm.get("mask", [])
    if len(points) != t_steps or len(mask) != t_steps:
        errors.append("points/mask time length mismatch")
    else:
        for t_idx in range(t_steps):
            row_pts = points[t_idx]
            row_msk = mask[t_idx]
            if len(row_pts) != p_count or len(row_msk) != p_count:
                errors.append(f"row shape mismatch at t={t_idx}")
                break
            for pt, present in zip(row_pts, row_msk):
                if not isinstance(present, bool):
                    errors.append("mask must be boolean")
                    break
                if present:
                    if (
                        not isinstance(pt, list)
                        or len(pt) != dims
                        or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in pt)
                    ):
                        errors.append(f"invalid finite coordinates at t={t_idx}")
                        break
                elif pt is not None:
                    errors.append(f"mask False but point not None at t={t_idx}")
                    break

    valid_hand_frames = 0
    if len(mask) == t_steps:
        valid_hand_frames = sum(
            1 for row_msk in mask if any(row_msk[IDX_LEFT_HAND_START:IDX_RIGHT_HAND_END])
        )
        if top_status == "ok" and valid_hand_frames < min_valid_hand_frames:
            errors.append(
                f"status=='ok' but valid_hand_frames={valid_hand_frames} < {min_valid_hand_frames}"
            )

    # Kiểm tra strict JSON allow_nan=False
    try:
        json.dumps(artifact_payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"JSON allow_nan=False failed: {exc}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "normalized_shape": shape,
        "valid_hand_frames": valid_hand_frames,
        "status": top_status,
        "pipeline_version": pipeline_version,
        "classes_count": len(LOCKED_VOCABULARY_15_CLASSES),
    }


def build_synthetic_recognition_fixture(
    target_frames: int = 32,
    include_missing_hand_gap: bool = True,
) -> dict[str, Any]:
    """Tạo fixture tổng hợp 100% số học (KHÔNG chứa dữ liệu VieSign-10K) khớp schema TwinklingMotion."""
    timestamps = [round(i * (2000.0 / max(1, target_frames - 1)), 3) for i in range(target_frames)]
    points: list[list[list[float] | None]] = []
    mask: list[list[bool]] = []

    for t in range(target_frames):
        phase = 2.0 * math.pi * (t / max(1, target_frames - 1))
        frame_pts: list[list[float] | None] = []
        frame_msk: list[bool] = []
        # 8 điểm pose (vai trái tại +0.5, vai phải tại -0.5 quanh gốc 0,0)
        pose_coords: list[list[float] | None] = [
            [0.5, 0.0],   # left_shoulder
            [-0.5, 0.0],  # right_shoulder
            [0.65, 0.55], # left_elbow
            [-0.65, 0.55],# right_elbow
            [0.4 + 0.1 * math.sin(phase), 0.35 - 0.1 * math.cos(phase)],   # left_wrist
            [-0.4 - 0.1 * math.sin(phase), 0.35 - 0.1 * math.cos(phase)],  # right_wrist
            None,  # left_hip (mô phỏng video bán thân không thấy hông)
            None,  # right_hip
        ]
        for pt in pose_coords:
            frame_pts.append(pt)
            frame_msk.append(pt is not None)

        # 21 điểm left_hand (mô phỏng mất tay trái trong 4 frame giữa nếu bật)
        lh_missing = include_missing_hand_gap and (target_frames // 3 <= t < target_frames // 3 + 4)
        for j in range(21):
            if lh_missing:
                frame_pts.append(None)
                frame_msk.append(False)
            else:
                frame_pts.append([
                    round(0.4 + 0.1 * math.sin(phase) + 0.01 * j, 5),
                    round(0.35 - 0.1 * math.cos(phase) - 0.008 * j, 5),
                ])
                frame_msk.append(True)

        # 21 điểm right_hand (luôn hiện diện)
        for j in range(21):
            frame_pts.append([
                round(-0.4 - 0.1 * math.sin(phase) - 0.01 * j, 5),
                round(0.35 - 0.1 * math.cos(phase) - 0.008 * j, 5),
            ])
            frame_msk.append(True)

        points.append(frame_pts)
        mask.append(frame_msk)

    return {
        "id": "00000000-0000-4000-8000-000000000001",
        "status": "ok",
        "pipeline_version": TWINKLING_MOTION_PIPELINE_VERSION,
        "point_order": list(POINT_ORDER_50),
        "normalized": {
            "status": "ok",
            "shape": [target_frames, len(POINT_ORDER_50), 2],
            "timestamps_ms": timestamps,
            "points": points,
            "mask": mask,
        },
    }


def inspect_twinkling_motion_contract_readonly(
    app_backend_dir: Path | None = None,
) -> dict[str, Any]:
    """Đối chiếu read-only hợp đồng runtime với TwinklingMotion (không sửa bất kỳ tệp app nào).

    Nếu không có thư mục TwinklingMotion cục bộ (ví dụ chạy trên Colab), trả về trạng thái
    `app_workspace_present=False` cùng bảng hợp đồng đã ghi nhận từ Phase 04.
    """
    baseline_snapshot = {
        "pipeline_version": TWINKLING_MOTION_PIPELINE_VERSION,
        "point_order_count": len(POINT_ORDER_50),
        "pose_indices": list(POSE_INDICES),
        "expected_coordinate_dims": 2,
        "default_target_frames": 32,
        "min_valid_hand_frames": 2,
        "min_shoulder_scale_px": 2.0,
        "min_pose_visibility": 0.5,
        "min_handedness_score": 0.5,
        "detector_confidence": 0.5,
        "max_width_px": 1920,
        "max_height_px": 1920,
        "max_frames": 360,
        "max_duration_seconds": 12.0,
        "target_classes_count": len(LOCKED_VOCABULARY_15_CLASSES),
        "target_classes_match_exact_order": True,
        "app_backend_mediapipe_pin": "1.4.0",
        "app_backend_numpy_pin": "2.5.5",
        "app_backend_opencv_pin": "5.1.0.95",
    }

    if app_backend_dir is None or not app_backend_dir.is_dir():
        return {
            "app_workspace_present": False,
            "mode": "recorded_phase04_contract_snapshot",
            "contract": baseline_snapshot,
        }

    req_path = app_backend_dir / "requirements.txt"
    pre_path = app_backend_dir / "app" / "vision" / "preprocessing.py"
    prac_path = app_backend_dir / "app" / "practice" / "constants.py"
    rec_path = app_backend_dir / "app" / "recognition" / "config.py"

    req_text = req_path.read_text(encoding="utf-8") if req_path.is_file() else ""
    pre_text = pre_path.read_text(encoding="utf-8") if pre_path.is_file() else ""
    prac_text = prac_path.read_text(encoding="utf-8") if prac_path.is_file() else ""
    rec_text = rec_path.read_text(encoding="utf-8") if rec_path.is_file() else ""

    checks = {
        "pipeline_version_found": f'PIPELINE_VERSION = "{TWINKLING_MOTION_PIPELINE_VERSION}"' in pre_text,
        "pose_indices_match": "POSE_INDICES = (11, 12, 13, 14, 15, 16, 23, 24)" in pre_text,
        "all_15_classes_found_in_practice_constants": all(
            f'"{cls}"' in prac_text for cls in LOCKED_VOCABULARY_15_CLASSES
        ),
        "recognition_expected_dims_2": "expected_coordinate_dims: int = 2" in rec_text,
        "app_requirements_has_mediapipe_1_4_0": "mediapipe==1.4.0" in req_text,
        "app_requirements_has_numpy_2_5_5": "numpy==2.5.5" in req_text,
    }
    return {
        "app_workspace_present": True,
        "mode": "live_readonly_verification",
        "checks": checks,
        "all_readonly_checks_passed": all(checks.values()),
        "contract": baseline_snapshot,
    }
