"""Hợp đồng đặc trưng một khung hình (single-frame) và kiểm chứng tương thích ứng dụng cho Alphabet (Phase 04).

Nguyên tắc thiết kế:
- Tách biệt hoàn toàn với luồng Vocabulary; không chỉnh sửa mã ứng dụng TwinklingMotion hoặc Vocabulary.
- Tương thích cấu trúc 1:1 với `AlphabetClassifierInput` trong `TwinklingMotion/backend/app/alphabet/`:
  MediaPipe Tasks HandLandmarker chế độ `IMAGE`, `num_hands=2`, `min_hand_detection_confidence=0.5`,
  `min_hand_presence_confidence=0.5`, giải mã RGB uint8 KHÔNG lật ngang (`input_mirrored=False`,
  preview mirror ở UI chỉ mang tính hiển thị độc lập với dữ liệu đầu vào).
- Chuẩn hóa hình học thuần trên từng khung hình (0 tham số học từ tập dữ liệu):
  chuyển tọa độ chuẩn hóa (x, y) sang không gian pixel đẳng hướng (x*W, y*H), dịch gốc về cổ tay (landmark 0),
  chia theo bán kính RMS 2D của 20 điểm còn lại (chống suy biến góc nghiêng/foreshortening và bất biến
  dịch chuyển, tỷ lệ đồng nhất, tỷ lệ khung hình 4:3 vs 16:9).
- KHÔNG tự động phản chiếu ngang theo nhãn `handedness` của MediaPipe và KHÔNG ép xoay bàn tay,
  nhằm tránh làm sai lệch các khung hình bị MediaPipe nhầm nhãn trái/phải và bảo toàn hướng ký hiệu VSL.
- Tách bạch tọa độ hiển thị skeleton thô `(21, 3)` với vector đặc trưng phân loại `119` chiều `float32`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from src.data.inventory import compute_sha256, resolve_project_root
from src.preprocessing.alphabet_split import DEFAULT_CONFIG_PATH as ALPHABET_LABEL_MAPPING_PATH

ALPHABET_FEATURE_CONTRACT_VERSION = "1.0.0-phase04-alphabet"
ALPHABET_VECTOR_PROJECTION_NAME = "alphabet_static_2d_geom_v1"
ALIGNED_APP_ALPHABET_PIPELINE_VERSION = "alphabet-landmarks-v1-provisional"

HAND_LANDMARK_NAMES: tuple[str, ...] = (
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

HAND_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)

# 20 đoạn xương giải phẫu từ gốc đến đầu ngón tay -> 40 chiều vector đơn vị 2D
BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

# 15 khớp gập ngón tay (cos góc tại điểm giữa b giữa vectơ b->a và b->c)
ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
)

FINGER_TIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_MCP_INDICES: tuple[int, ...] = (1, 5, 9, 13, 17)
PAIRWISE_TIP_INDICES: tuple[tuple[int, int], ...] = tuple(
    (FINGER_TIP_INDICES[i], FINGER_TIP_INDICES[j])
    for i in range(len(FINGER_TIP_INDICES))
    for j in range(i + 1, len(FINGER_TIP_INDICES))
)

# 4 góc xòe giữa các đốt gần kề (cos góc giữa cặp xương liên ngón)
SPLAY_BONE_PAIRS: tuple[tuple[int, int, int, int], ...] = (
    (5, 6, 9, 10),
    (9, 10, 13, 14),
    (13, 14, 17, 18),
    (1, 2, 5, 6),
)

EXPECTED_HAND_LANDMARKER_ASSET: dict[str, Any] = {
    "name": "hand_landmarker.task",
    "relative_path": "models/mediapipe/hand_landmarker.task",
    "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "size_bytes": 7819105,
    "upstream_model_id": "mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "official_url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "license": "Apache-2.0 (Google MediaPipe)",
    "purpose": "Single-frame 21-point hand landmark extraction for Alphabet (IMAGE mode, conf=0.5, num_hands=2).",
}

HandednessLabel = Literal["left", "right", "unknown"]
SingleFrameStatus = Literal["ok", "no_hand", "invalid_geometry"]

HANDEDNESS_TO_ID: dict[str, int] = {"left": 0, "right": 1, "unknown": 2, "none": -1}
ID_TO_HANDEDNESS: dict[int, str] = {-1: "none", 0: "left", 1: "right", 2: "unknown"}


def get_alphabet_feature_names() -> list[str]:
    """Trả về danh sách cố định đúng 119 tên đặc trưng theo đúng thứ tự vector float32."""
    names: list[str] = []
    # 1. 40 chiều: tọa độ 2D chuẩn hóa của 20 mốc (1..20) quanh cổ tay (0)
    for idx in range(1, 21):
        lm = HAND_LANDMARK_NAMES[idx]
        names.append(f"coord2d.{lm}.x")
        names.append(f"coord2d.{lm}.y")
    # 2. 40 chiều: vector đơn vị 2D của 20 đoạn xương giải phẫu
    for a, b in BONE_PAIRS:
        la, lb = HAND_LANDMARK_NAMES[a], HAND_LANDMARK_NAMES[b]
        names.append(f"bone_uvec.{la}_to_{lb}.ux")
        names.append(f"bone_uvec.{la}_to_{lb}.uy")
    # 3. 20 chiều: khoảng cách 2D chuẩn hóa (5 đầu ngón->cổ tay, 5 đầu ngón->MCP, 10 cặp đầu ngón)
    for tip in FINGER_TIP_INDICES:
        names.append(f"dist.wrist_to_{HAND_LANDMARK_NAMES[tip]}")
    for tip, mcp in zip(FINGER_TIP_INDICES, FINGER_MCP_INDICES):
        names.append(f"dist.{HAND_LANDMARK_NAMES[mcp]}_to_{HAND_LANDMARK_NAMES[tip]}")
    for a, b in PAIRWISE_TIP_INDICES:
        names.append(f"dist.{HAND_LANDMARK_NAMES[a]}_to_{HAND_LANDMARK_NAMES[b]}")
    # 4. 15 chiều: cos góc gập tại 15 khớp ngón tay
    for a, b, c in ANGLE_TRIPLETS:
        names.append(
            f"flex_cos.{HAND_LANDMARK_NAMES[a]}_{HAND_LANDMARK_NAMES[b]}_{HAND_LANDMARK_NAMES[c]}"
        )
    # 5. 4 chiều: cos góc xòe giữa 4 cặp ngón kề nhau
    for a1, b1, a2, b2 in SPLAY_BONE_PAIRS:
        names.append(
            f"splay_cos.{HAND_LANDMARK_NAMES[a1]}_{HAND_LANDMARK_NAMES[b1]}__"
            f"{HAND_LANDMARK_NAMES[a2]}_{HAND_LANDMARK_NAMES[b2]}"
        )
    return names


ALPHABET_FEATURE_NAMES: tuple[str, ...] = tuple(get_alphabet_feature_names())
ALPHABET_FEATURE_DIM: int = len(ALPHABET_FEATURE_NAMES)
assert ALPHABET_FEATURE_DIM == 119


@dataclass(frozen=True)
class SingleFrameFeatureResult:
    """Kết quả trích xuất đặc trưng chuẩn hóa trên 1 khung hình RGB/Landmarks đơn lẻ."""

    valid: bool
    status: SingleFrameStatus
    failure_reason: str | None
    feature_vector: np.ndarray  # shape (119,), float32; bằng 0 khi valid=False
    normalized_landmarks_2d: np.ndarray  # shape (21, 2), float32; wrist=(0,0), RMS=1
    raw_landmarks_norm_3d: np.ndarray  # shape (21, 3), float32; tọa độ chuẩn hóa ảnh để vẽ overlay
    selected_hand_index: int  # -1 nếu không có tay hợp lệ
    detected_hands_count: int
    valid_hands_count: int
    handedness: str  # "left" | "right" | "unknown" | "none"
    handedness_score: float | None
    scale_px: float
    multi_hand_flag: bool
    multi_hand_ambiguous: bool
    in_frame_bounds: bool


def verify_hand_landmarker_asset(
    project_root: Path | None = None,
    asset_rel_path: Path | None = None,
) -> dict[str, Any]:
    """Xác minh tồn tại, kích thước và SHA-256 của tài sản `hand_landmarker.task` cục bộ."""
    root = resolve_project_root(project_root)
    rel = asset_rel_path or Path(EXPECTED_HAND_LANDMARKER_ASSET["relative_path"])
    full_path = rel if rel.is_absolute() else (root / rel)
    exists = full_path.is_file()
    size_bytes = int(full_path.stat().st_size) if exists else 0
    actual_sha = compute_sha256(full_path) if exists else None
    size_match = exists and size_bytes == int(EXPECTED_HAND_LANDMARKER_ASSET["size_bytes"])
    sha_match = exists and actual_sha == str(EXPECTED_HAND_LANDMARKER_ASSET["sha256"])
    return {
        "name": EXPECTED_HAND_LANDMARKER_ASSET["name"],
        "relative_path": rel.as_posix() if not rel.is_absolute() else rel.name,
        "exists": exists,
        "size_bytes": size_bytes,
        "expected_size_bytes": int(EXPECTED_HAND_LANDMARKER_ASSET["size_bytes"]),
        "size_match": size_match,
        "sha256": actual_sha,
        "expected_sha256": str(EXPECTED_HAND_LANDMARKER_ASSET["sha256"]),
        "sha256_match": sha_match,
        "verified": bool(exists and size_match and sha_match),
        "license": EXPECTED_HAND_LANDMARKER_ASSET["license"],
        "official_url": EXPECTED_HAND_LANDMARKER_ASSET["official_url"],
        "upstream_model_id": EXPECTED_HAND_LANDMARKER_ASSET["upstream_model_id"],
    }


def _extract_raw_hand_record(hand_obj: Any, fallback_idx: int) -> tuple[int, str, float | None, np.ndarray | None, str | None]:
    """Chuẩn hóa đối tượng bàn tay (dict hoặc DetectedHand của TwinklingMotion) về mảng (21, 3) float64."""
    if isinstance(hand_obj, Mapping):
        hand_idx = int(hand_obj.get("hand_index", fallback_idx))
        raw_hd = str(hand_obj.get("handedness", "unknown") or "unknown").strip().lower()
        raw_score = hand_obj.get("handedness_score", None)
        raw_lms = hand_obj.get("landmarks", None)
    else:
        hand_idx = int(getattr(hand_obj, "hand_index", fallback_idx))
        raw_hd = str(getattr(hand_obj, "handedness", "unknown") or "unknown").strip().lower()
        raw_score = getattr(hand_obj, "handedness_score", None)
        raw_lms = getattr(hand_obj, "landmarks", None)

    handedness = raw_hd if raw_hd in {"left", "right"} else "unknown"
    score_val: float | None = None
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) and math.isfinite(float(raw_score)):
        s_f = float(raw_score)
        if 0.0 <= s_f <= 1.0:
            score_val = s_f

    if raw_lms is None:
        return hand_idx, handedness, score_val, None, "MISSING_LANDMARKS"

    # Hỗ trợ numpy ndarray (21, 2/3) hoặc sequence 21 điểm (dict / HandLandmarkPoint / tuple)
    if isinstance(raw_lms, np.ndarray):
        arr = np.asarray(raw_lms, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 21 or arr.shape[1] not in (2, 3):
            return hand_idx, handedness, score_val, None, "INVALID_LANDMARK_SHAPE"
        if arr.shape[1] == 2:
            arr = np.concatenate([arr, np.zeros((21, 1), dtype=np.float64)], axis=1)
        if not np.all(np.isfinite(arr)):
            return hand_idx, handedness, score_val, None, "NON_FINITE_LANDMARK"
        return hand_idx, handedness, score_val, arr, None

    if len(raw_lms) != 21:
        return hand_idx, handedness, score_val, None, "INCOMPLETE_LANDMARK_COUNT"

    pts = np.empty((21, 3), dtype=np.float64)
    for i, pt in enumerate(raw_lms):
        if pt is None:
            return hand_idx, handedness, score_val, None, "MISSING_LANDMARK_POINT"
        if isinstance(pt, Mapping):
            x, y, z = pt.get("x"), pt.get("y"), pt.get("z", 0.0)
        elif isinstance(pt, (tuple, list, np.ndarray)):
            if len(pt) < 2:
                return hand_idx, handedness, score_val, None, "INVALID_POINT_TUPLE"
            x, y = pt[0], pt[1]
            z = pt[2] if len(pt) >= 3 else 0.0
        else:
            x = getattr(pt, "x", None)
            y = getattr(pt, "y", None)
            z = getattr(pt, "z", 0.0)

        if any(v is None or isinstance(v, bool) for v in (x, y, z)):
            return hand_idx, handedness, score_val, None, "MISSING_COORDINATE_VALUE"
        fx, fy, fz = float(x), float(y), float(z)
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
            return hand_idx, handedness, score_val, None, "NON_FINITE_LANDMARK"
        pts[i, 0] = fx
        pts[i, 1] = fy
        pts[i, 2] = fz

    return hand_idx, handedness, score_val, pts, None


def compute_normalized_2d_hand_and_features(
    raw_landmarks_3d: np.ndarray,
    image_width: int,
    image_height: int,
    *,
    min_hand_scale_px: float = 4.0,
    min_hand_scale_ratio: float = 0.015,
    bounds_margin: float = 0.25,
    eps: float = 1e-6,
) -> tuple[bool, str | None, np.ndarray, np.ndarray, float, bool]:
    """Chuẩn hóa hình học 2D đẳng hướng và tính vector đặc trưng 119 chiều cho 1 bàn tay (0 tham số học)."""
    zero_feat = np.zeros(ALPHABET_FEATURE_DIM, dtype=np.float32)
    zero_norm = np.zeros((21, 2), dtype=np.float32)

    if image_width <= 0 or image_height <= 0:
        return False, "INVALID_IMAGE_DIMENSIONS", zero_feat, zero_norm, 0.0, False
    if raw_landmarks_3d.shape != (21, 3) or not np.all(np.isfinite(raw_landmarks_3d)):
        return False, "NON_FINITE_LANDMARK", zero_feat, zero_norm, 0.0, False

    xs = raw_landmarks_3d[:, 0]
    ys = raw_landmarks_3d[:, 1]
    in_bounds = bool(np.all((xs >= 0.0) & (xs <= 1.0) & (ys >= 0.0) & (ys <= 1.0)))

    lo = -float(bounds_margin)
    hi = 1.0 + float(bounds_margin)
    if bool(np.any((xs < lo) | (xs > hi) | (ys < lo) | (ys > hi))):
        return False, "OUT_OF_SAFE_BOUNDS", zero_feat, zero_norm, 0.0, in_bounds

    # Chuyển sang không gian pixel đẳng hướng trước khi chuẩn hóa để bất biến aspect ratio (4:3 vs 16:9)
    px = np.empty((21, 2), dtype=np.float64)
    px[:, 0] = xs * float(image_width)
    px[:, 1] = ys * float(image_height)

    # Dịch gốc về cổ tay (landmark 0)
    rel = px - px[0:1, :]
    # Bán kính RMS 2D của 20 điểm còn lại (chống suy biến góc nghiêng/foreshortening)
    scale_px = float(np.sqrt(np.mean(np.sum(rel[1:, :] ** 2, axis=1))))
    effective_min_scale = max(float(min_hand_scale_px), float(min_hand_scale_ratio) * float(min(image_width, image_height)))
    if (not math.isfinite(scale_px)) or scale_px < effective_min_scale or scale_px <= eps:
        return False, "DEGENERATE_HAND_SCALE", zero_feat, zero_norm, scale_px if math.isfinite(scale_px) else 0.0, in_bounds

    norm_2d = (rel / scale_px).astype(np.float64)  # (21, 2), norm_2d[0] == [0, 0]

    # 1. Tọa độ chuẩn hóa 20 điểm (40 dims)
    coords_40 = norm_2d[1:, :].reshape(-1)

    # 2. Vector đơn vị 20 đoạn xương giải phẫu (40 dims)
    bones = np.empty((len(BONE_PAIRS), 2), dtype=np.float64)
    for idx, (a, b) in enumerate(BONE_PAIRS):
        v = norm_2d[b] - norm_2d[a]
        n = float(np.linalg.norm(v))
        if n > eps:
            bones[idx] = v / n
        else:
            bones[idx] = 0.0
    bones_40 = bones.reshape(-1)

    # 3. Khoảng cách 2D chuẩn hóa (20 dims: 5 tip-wrist + 5 tip-mcp + 10 pairwise tips)
    d_tip_wrist = [float(np.linalg.norm(norm_2d[t])) for t in FINGER_TIP_INDICES]
    d_tip_mcp = [
        float(np.linalg.norm(norm_2d[t] - norm_2d[m]))
        for t, m in zip(FINGER_TIP_INDICES, FINGER_MCP_INDICES)
    ]
    d_pair_tips = [float(np.linalg.norm(norm_2d[a] - norm_2d[b])) for a, b in PAIRWISE_TIP_INDICES]
    dists_20 = np.asarray(d_tip_wrist + d_tip_mcp + d_pair_tips, dtype=np.float64)

    # 4. Cos góc gập 15 khớp ngón tay (15 dims)
    flex_15 = np.empty(len(ANGLE_TRIPLETS), dtype=np.float64)
    for idx, (a, b, c) in enumerate(ANGLE_TRIPLETS):
        v1 = norm_2d[a] - norm_2d[b]
        v2 = norm_2d[c] - norm_2d[b]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom > eps:
            flex_15[idx] = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        else:
            flex_15[idx] = 0.0

    # 5. Cos góc xòe 4 cặp ngón liên tiếp (4 dims)
    splay_4 = np.empty(len(SPLAY_BONE_PAIRS), dtype=np.float64)
    for idx, (a1, b1, a2, b2) in enumerate(SPLAY_BONE_PAIRS):
        v1 = norm_2d[b1] - norm_2d[a1]
        v2 = norm_2d[b2] - norm_2d[a2]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom > eps:
            splay_4[idx] = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        else:
            splay_4[idx] = 0.0

    feat = np.concatenate([coords_40, bones_40, dists_20, flex_15, splay_4], axis=0).astype(np.float32)
    if feat.shape != (ALPHABET_FEATURE_DIM,) or not np.all(np.isfinite(feat)):
        return False, "NON_FINITE_FEATURE_OUTPUT", zero_feat, zero_norm, scale_px, in_bounds

    return True, None, feat, norm_2d.astype(np.float32), scale_px, in_bounds


def extract_alphabet_features_from_landmarks(
    hands: Sequence[Any],
    image_width: int,
    image_height: int,
    *,
    min_hand_scale_px: float = 4.0,
    min_hand_scale_ratio: float = 0.015,
    bounds_margin: float = 0.25,
    multi_hand_ambiguity_ratio: float = 0.85,
    eps: float = 1e-6,
) -> SingleFrameFeatureResult:
    """Hàm hợp đồng một khung hình: từ danh sách bàn tay MediaPipe (tương thích `AlphabetClassifierInput`) -> vector 119 chiều."""
    zero_feat = np.zeros(ALPHABET_FEATURE_DIM, dtype=np.float32)
    zero_norm = np.zeros((21, 2), dtype=np.float32)
    zero_raw = np.zeros((21, 3), dtype=np.float32)

    detected_count = len(hands)
    if detected_count == 0:
        return SingleFrameFeatureResult(
            valid=False,
            status="no_hand",
            failure_reason="NO_HAND_DETECTED",
            feature_vector=zero_feat,
            normalized_landmarks_2d=zero_norm,
            raw_landmarks_norm_3d=zero_raw,
            selected_hand_index=-1,
            detected_hands_count=0,
            valid_hands_count=0,
            handedness="none",
            handedness_score=None,
            scale_px=0.0,
            multi_hand_flag=False,
            multi_hand_ambiguous=False,
            in_frame_bounds=False,
        )

    valid_candidates: list[dict[str, Any]] = []
    first_error: str | None = None

    for idx, hand_obj in enumerate(hands):
        hand_idx, handedness, hd_score, raw_pts, parse_err = _extract_raw_hand_record(hand_obj, idx)
        if parse_err is not None or raw_pts is None:
            if first_error is None:
                first_error = parse_err or "INVALID_HAND_RECORD"
            continue

        ok, geom_err, feat, norm_2d, scale_px, in_bounds = compute_normalized_2d_hand_and_features(
            raw_pts,
            image_width=image_width,
            image_height=image_height,
            min_hand_scale_px=min_hand_scale_px,
            min_hand_scale_ratio=min_hand_scale_ratio,
            bounds_margin=bounds_margin,
            eps=eps,
        )
        if not ok:
            if first_error is None:
                first_error = geom_err or "INVALID_GEOMETRY"
            continue

        valid_candidates.append(
            {
                "hand_index": hand_idx,
                "handedness": handedness,
                "handedness_score": hd_score,
                "raw_pts": raw_pts.astype(np.float32),
                "norm_2d": norm_2d,
                "feat": feat,
                "scale_px": scale_px,
                "in_bounds": in_bounds,
            }
        )

    if not valid_candidates:
        return SingleFrameFeatureResult(
            valid=False,
            status="invalid_geometry",
            failure_reason=first_error or "INVALID_GEOMETRY",
            feature_vector=zero_feat,
            normalized_landmarks_2d=zero_norm,
            raw_landmarks_norm_3d=zero_raw,
            selected_hand_index=-1,
            detected_hands_count=detected_count,
            valid_hands_count=0,
            handedness="none",
            handedness_score=None,
            scale_px=0.0,
            multi_hand_flag=detected_count > 1,
            multi_hand_ambiguous=False,
            in_frame_bounds=False,
        )

    # Chính sách chọn 1 tay chính tất định khi có nhiều tay:
    # ưu tiên bàn tay lớn hơn (scale_px giảm dần -> gần camera hơn), sau đó handedness_score giảm dần, cuối cùng hand_index tăng dần.
    valid_candidates.sort(
        key=lambda c: (
            -float(c["scale_px"]),
            -(float(c["handedness_score"]) if c["handedness_score"] is not None else -1.0),
            int(c["hand_index"]),
        )
    )
    primary = valid_candidates[0]
    multi_hand_flag = detected_count > 1
    multi_hand_ambiguous = False
    if len(valid_candidates) >= 2 and primary["scale_px"] > 0.0:
        second_ratio = float(valid_candidates[1]["scale_px"]) / float(primary["scale_px"])
        multi_hand_ambiguous = second_ratio >= float(multi_hand_ambiguity_ratio)

    return SingleFrameFeatureResult(
        valid=True,
        status="ok",
        failure_reason=None,
        feature_vector=primary["feat"],
        normalized_landmarks_2d=primary["norm_2d"],
        raw_landmarks_norm_3d=primary["raw_pts"],
        selected_hand_index=int(primary["hand_index"]),
        detected_hands_count=detected_count,
        valid_hands_count=len(valid_candidates),
        handedness=str(primary["handedness"]),
        handedness_score=primary["handedness_score"],
        scale_px=float(primary["scale_px"]),
        multi_hand_flag=multi_hand_flag,
        multi_hand_ambiguous=multi_hand_ambiguous,
        in_frame_bounds=bool(primary["in_bounds"]),
    )


def mediapipe_result_to_hand_records(mp_result: Any) -> list[dict[str, Any]]:
    """Chuyển đổi kết quả thô `HandLandmarkerResult` sang danh sách bàn tay chuẩn khớp detector ứng dụng."""
    raw_hands = list(getattr(mp_result, "hand_landmarks", None) or ())
    raw_handedness = list(getattr(mp_result, "handedness", None) or ())
    records: list[dict[str, Any]] = []
    for idx, raw_lms in enumerate(raw_hands):
        categories = raw_handedness[idx] if idx < len(raw_handedness) else ()
        handedness = "unknown"
        hd_score: float | None = None
        if categories:
            first = categories[0]
            cname = (getattr(first, "category_name", None) or "").strip().lower()
            handedness = cname if cname in {"left", "right"} else "unknown"
            s = getattr(first, "score", None)
            if isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(float(s)):
                if 0.0 <= float(s) <= 1.0:
                    hd_score = float(s)
        records.append(
            {
                "hand_index": idx,
                "handedness": handedness,
                "handedness_score": hd_score,
                "landmarks": raw_lms,
            }
        )
    return records


def extract_alphabet_features_from_rgb_frame(
    rgb_frame: np.ndarray,
    landmarker: Any,
    *,
    min_hand_scale_px: float = 4.0,
    min_hand_scale_ratio: float = 0.015,
    bounds_margin: float = 0.25,
    multi_hand_ambiguity_ratio: float = 0.85,
    eps: float = 1e-6,
) -> SingleFrameFeatureResult:
    """Hàm tái sử dụng trọn luồng 1 khung ảnh RGB (H, W, 3) uint8 -> MediaPipe IMAGE -> vector 119 chiều."""
    import mediapipe as mp

    if rgb_frame is None or rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise ValueError("rgb_frame phải có shape (H, W, 3) định dạng RGB uint8.")
    if rgb_frame.dtype != np.uint8:
        raise ValueError(f"rgb_frame phải có dtype uint8, nhận {rgb_frame.dtype}.")

    rgb_contig = np.ascontiguousarray(rgb_frame)
    height, width = int(rgb_contig.shape[0]), int(rgb_contig.shape[1])
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)
    mp_result = landmarker.detect(mp_image)
    hand_records = mediapipe_result_to_hand_records(mp_result)
    return extract_alphabet_features_from_landmarks(
        hand_records,
        image_width=width,
        image_height=height,
        min_hand_scale_px=min_hand_scale_px,
        min_hand_scale_ratio=min_hand_scale_ratio,
        bounds_margin=bounds_margin,
        multi_hand_ambiguity_ratio=multi_hand_ambiguity_ratio,
        eps=eps,
    )


def build_synthetic_hand_landmarks(
    image_width: int = 640,
    image_height: int = 480,
    center_px: tuple[float, float] = (320.0, 260.0),
    scale_px: float = 120.0,
    angle_rad: float = 0.0,
    mirror_x: bool = False,
) -> list[dict[str, float]]:
    """Tạo bộ 21 mốc bàn tay tổng hợp có cấu trúc giải phẫu thực tế để kiểm thử bất biến/hợp đồng."""
    # Tọa độ mẫu đơn vị quanh cổ tay (0, 0), +x sang phải, +y hướng xuống (quy ước ảnh)
    base_xy = np.asarray(
        [
            [0.00, 0.00],  # 0 wrist
            [-0.25, -0.15], [-0.45, -0.35], [-0.60, -0.55], [-0.72, -0.72],  # 1..4 thumb
            [-0.22, -0.75], [-0.26, -1.15], [-0.28, -1.42], [-0.29, -1.65],  # 5..8 index
            [-0.02, -0.82], [-0.02, -1.28], [-0.02, -1.58], [-0.02, -1.85],  # 9..12 middle
            [0.18, -0.76], [0.21, -1.18], [0.23, -1.46], [0.24, -1.70],      # 13..16 ring
            [0.36, -0.62], [0.43, -0.96], [0.48, -1.18], [0.52, -1.38],      # 17..20 pinky
        ],
        dtype=np.float64,
    )
    if mirror_x:
        base_xy[:, 0] = -base_xy[:, 0]
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    pts_px = (base_xy @ rot.T) * float(scale_px) + np.asarray(center_px, dtype=np.float64)
    out: list[dict[str, float]] = []
    for idx in range(21):
        out.append(
            {
                "index": idx,
                "name": HAND_LANDMARK_NAMES[idx],
                "x": float(pts_px[idx, 0] / float(image_width)),
                "y": float(pts_px[idx, 1] / float(image_height)),
                "z": -0.01 * float(idx) / 20.0,
            }
        )
    return out


def inspect_twinkling_motion_alphabet_contract_readonly(
    tm_backend_dir: Path | None = None,
) -> dict[str, Any]:
    """Kiểm tra đối chiếu chỉ đọc (read-only) với cấu hình Alphabet của ứng dụng TwinklingMotion nếu tồn tại."""
    if tm_backend_dir is None:
        return {
            "checked": False,
            "reason": "Không truyền đường dẫn read-only tới TwinklingMotion/backend.",
        }

    backend_dir = Path(tm_backend_dir)
    alpha_dir = backend_dir / "app" / "alphabet"
    if not alpha_dir.is_dir():
        return {
            "checked": False,
            "reason": "Không tìm thấy thư mục app/alphabet tại đường dẫn được chỉ định.",
        }

    cfg_text = (alpha_dir / "config.py").read_text(encoding="utf-8") if (alpha_dir / "config.py").is_file() else ""
    det_text = (alpha_dir / "detector.py").read_text(encoding="utf-8") if (alpha_dir / "detector.py").is_file() else ""
    svc_text = (alpha_dir / "service.py").read_text(encoding="utf-8") if (alpha_dir / "service.py").is_file() else ""
    adp_text = (alpha_dir / "adapter.py").read_text(encoding="utf-8") if (alpha_dir / "adapter.py").is_file() else ""
    req_text = (backend_dir / "requirements.txt").read_text(encoding="utf-8") if (backend_dir / "requirements.txt").is_file() else ""

    app_asset = backend_dir.parent / "storage" / "models" / "hand_landmarker.task"
    app_asset_sha = compute_sha256(app_asset) if app_asset.is_file() else None
    app_asset_matches = app_asset_sha == EXPECTED_HAND_LANDMARKER_ASSET["sha256"]

    return {
        "checked": True,
        "readonly_only": True,
        "app_alphabet_files_present": sorted(p.name for p in alpha_dir.glob("*.py")),
        "app_uses_running_mode_image": "RunningMode.IMAGE" in det_text,
        "app_max_num_hands_2": "max_num_hands: int = 2" in cfg_text,
        "app_min_detection_conf_0_5": "min_hand_detection_confidence: float = 0.5" in cfg_text,
        "app_min_presence_conf_0_5": "min_hand_presence_confidence: float = 0.5" in cfg_text,
        "app_backend_flips_input_false": "backend_flipped=False" in svc_text and '"backend_flips_input": False' in svc_text,
        "app_default_input_mirrored_false": '"default_input_mirrored": False' in svc_text,
        "app_classifier_input_landmarks_only": "class AlphabetClassifierInput:" in adp_text and "hands: tuple[DetectedHand, ...]" in adp_text,
        "app_hand_landmarker_asset_exists": app_asset.is_file(),
        "app_hand_landmarker_asset_sha256_match": app_asset_matches,
        "app_hand_landmarker_asset_sha256": app_asset_sha,
        "app_mediapipe_requirement_line": next(
            (line.strip() for line in req_text.splitlines() if line.strip().lower().startswith("mediapipe")),
            None,
        ),
        "known_phase07_handoff_alignment_items": [
            "App hiện giữ hằng số tạm 23 chữ cái (Phase 08 trước Label Lock); khi tích hợp Phase 07/11 phải nạp đúng configs/alphabet_label_mapping.json 22 lớp chính thức (không hỗ trợ P).",
            "App pin mediapipe==1.4.0 trong backend/requirements.txt, trong khi workspace ML dùng mediapipe==1.5.0 trên cùng tệp hand_landmarker.task (SHA-256 trùng 100%); cần xác minh parity thực tế khi bàn giao Phase 07/11.",
            "Chưa chỉnh sửa ứng dụng và chưa tuyên bố đã tích hợp runtime ở Phase 04.",
        ],
    }
