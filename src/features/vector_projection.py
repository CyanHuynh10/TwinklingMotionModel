"""Chiếu chuỗi tọa độ chuẩn hóa (T, 50, 2) + valid_mask (T, 50) sang vector đặc trưng cố định.

Thiết kế Phase 04 (không khóa thuật toán Phase 05, không fit scaler/PCA từ dữ liệu):
- Thuần tất định trên từng clip đơn lẻ (stateless, 0 tham số học từ dataset).
- Bảo toàn tuyệt đối danh tính tay trái (`left_hand.*`) và tay phải (`right_hand.*`).
- Không dùng điểm mốc khuôn mặt; loại hông (`pose.left_hip`, `pose.right_hip`) khỏi vector
  động học khi tỷ lệ thấy hông thấp ở video bán thân, nhưng vẫn giữ đủ 50 điểm trong tensor
  chuỗi chuẩn hóa để khớp 100% hợp đồng `RecognitionInput` của TwinklingMotion.
- Xử lý an toàn mọi ca thiếu tay, thiếu khung, clip tĩnh hoặc không phát hiện tay (0 NaN/Inf,
  luôn kèm tỷ lệ hiện diện `presence_ratio` để không nhầm dữ liệu thiếu với tọa độ 0).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.features.runtime_contract import (
    IDX_LEFT_HAND_START,
    IDX_POSE_LEFT_ELBOW,
    IDX_POSE_LEFT_WRIST,
    IDX_POSE_RIGHT_ELBOW,
    IDX_POSE_RIGHT_WRIST,
    IDX_RIGHT_HAND_START,
    POINT_ORDER_50,
)

# 15 bộ ba khớp giải phẫu trong mỗi bàn tay (chỉ số cục bộ 0..20, khớp TwinklingMotion analysis/config.py)
HAND_JOINT_TRIPLES_LOCAL: tuple[tuple[str, int, int, int], ...] = (
    ("thumb_cmc", 0, 1, 2),
    ("thumb_mcp", 1, 2, 3),
    ("thumb_ip", 2, 3, 4),
    ("index_mcp", 0, 5, 6),
    ("index_pip", 5, 6, 7),
    ("index_dip", 6, 7, 8),
    ("middle_mcp", 0, 9, 10),
    ("middle_pip", 9, 10, 11),
    ("middle_dip", 10, 11, 12),
    ("ring_mcp", 0, 13, 14),
    ("ring_pip", 13, 14, 15),
    ("ring_dip", 14, 15, 16),
    ("pinky_mcp", 0, 17, 18),
    ("pinky_pip", 17, 18, 19),
    ("pinky_dip", 18, 19, 20),
)

# 5 đầu ngón tay (chỉ số cục bộ trong bàn tay 0..20)
FINGERTIP_LOCAL_INDICES: tuple[tuple[str, int], ...] = (
    ("thumb_tip", 4),
    ("index_tip", 8),
    ("middle_tip", 12),
    ("ring_tip", 16),
    ("pinky_tip", 20),
)

# 16 điểm mấu chốt cho tóm tắt theo 4 phân đoạn thời gian (bins)
TEMPORAL_BIN_KEYPOINTS: tuple[tuple[str, int], ...] = (
    ("pose_left_elbow", IDX_POSE_LEFT_ELBOW),
    ("pose_right_elbow", IDX_POSE_RIGHT_ELBOW),
    ("pose_left_wrist", IDX_POSE_LEFT_WRIST),
    ("pose_right_wrist", IDX_POSE_RIGHT_WRIST),
    ("lh_wrist", IDX_LEFT_HAND_START + 0),
    ("lh_thumb_tip", IDX_LEFT_HAND_START + 4),
    ("lh_index_tip", IDX_LEFT_HAND_START + 8),
    ("lh_middle_tip", IDX_LEFT_HAND_START + 12),
    ("lh_ring_tip", IDX_LEFT_HAND_START + 16),
    ("lh_pinky_tip", IDX_LEFT_HAND_START + 20),
    ("rh_wrist", IDX_RIGHT_HAND_START + 0),
    ("rh_thumb_tip", IDX_RIGHT_HAND_START + 4),
    ("rh_index_tip", IDX_RIGHT_HAND_START + 8),
    ("rh_middle_tip", IDX_RIGHT_HAND_START + 12),
    ("rh_ring_tip", IDX_RIGHT_HAND_START + 16),
    ("rh_pinky_tip", IDX_RIGHT_HAND_START + 20),
)

ARM_KINEMATIC_POINTS: tuple[tuple[str, int], ...] = (
    ("pose_left_elbow", IDX_POSE_LEFT_ELBOW),
    ("pose_right_elbow", IDX_POSE_RIGHT_ELBOW),
    ("pose_left_wrist", IDX_POSE_LEFT_WRIST),
    ("pose_right_wrist", IDX_POSE_RIGHT_WRIST),
)

NUM_TEMPORAL_BINS = 4
MIN_PALM_SCALE = 1e-4
MIN_BONE_NORM = 1e-4


def get_feature_vector_names(num_bins: int = NUM_TEMPORAL_BINS) -> list[str]:
    """Trả về danh sách tên cột chính xác theo thứ tự của vector đặc trưng cố định."""
    names: list[str] = []

    # A. Tóm tắt chuỗi theo phân đoạn thời gian (num_bins phân đoạn bằng nhau)
    for b in range(num_bins):
        for kp_name, _ in TEMPORAL_BIN_KEYPOINTS:
            names.append(f"bin{b}_{kp_name}_mean_x")
            names.append(f"bin{b}_{kp_name}_mean_y")
        names.append(f"bin{b}_left_hand_presence")
        names.append(f"bin{b}_right_hand_presence")

    # B. Động học và hình dạng từng bàn tay (tách riêng trái/phải)
    for side in ("left_hand", "right_hand"):
        names.extend(
            [
                f"{side}_presence_ratio",
                f"{side}_first_valid_rel_t",
                f"{side}_last_valid_rel_t",
                f"{side}_active_span_rel_t",
                f"{side}_wrist_start_x",
                f"{side}_wrist_start_y",
                f"{side}_wrist_mid_x",
                f"{side}_wrist_mid_y",
                f"{side}_wrist_end_x",
                f"{side}_wrist_end_y",
                f"{side}_wrist_disp_x",
                f"{side}_wrist_disp_y",
                f"{side}_wrist_path_length",
                f"{side}_wrist_mean_step_speed",
                f"{side}_wrist_max_step_speed",
                f"{side}_wrist_min_x",
                f"{side}_wrist_max_x",
                f"{side}_wrist_min_y",
                f"{side}_wrist_max_y",
                f"{side}_wrist_span_x",
                f"{side}_wrist_span_y",
                f"{side}_wrist_mean_x",
                f"{side}_wrist_mean_y",
                f"{side}_wrist_std_x",
                f"{side}_wrist_std_y",
            ]
        )
        for tip_name, _ in FINGERTIP_LOCAL_INDICES:
            names.extend(
                [
                    f"{side}_{tip_name}_rel_mean_x",
                    f"{side}_{tip_name}_rel_mean_y",
                    f"{side}_{tip_name}_rel_std_x",
                    f"{side}_{tip_name}_rel_std_y",
                ]
            )
        for joint_name, _, _, _ in HAND_JOINT_TRIPLES_LOCAL:
            names.append(f"{side}_joint_{joint_name}_mean_cos")

    # C. Tương tác hai bàn tay
    names.extend(
        [
            "two_hands_both_present_ratio",
            "two_hands_wrist_dist_mean",
            "two_hands_wrist_dist_min",
            "two_hands_wrist_dist_max",
            "two_hands_wrist_delta_mean_x",
            "two_hands_wrist_delta_mean_y",
            "two_hands_wrist_height_diff_abs_mean",
        ]
    )

    # D. Động học cánh tay thân trên (pose khuỷu/cổ tay)
    for arm_name, _ in ARM_KINEMATIC_POINTS:
        names.extend(
            [
                f"{arm_name}_mean_x",
                f"{arm_name}_mean_y",
                f"{arm_name}_std_x",
                f"{arm_name}_std_y",
                f"{arm_name}_disp_x",
                f"{arm_name}_disp_y",
                f"{arm_name}_path_length",
            ]
        )

    return names


def _safe_mean_xy(pts: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    if not np.any(mask):
        return 0.0, 0.0
    valid = pts[mask]
    return float(np.mean(valid[:, 0])), float(np.mean(valid[:, 1]))


def project_sequence_to_vector(
    trajectory: np.ndarray,
    valid_mask: np.ndarray,
    num_bins: int = NUM_TEMPORAL_BINS,
) -> np.ndarray:
    """Chiếu tensor (T, 50, 2) + valid_mask (T, 50) thành vector float32 cố định (không NaN/Inf)."""
    if trajectory.ndim != 3 or trajectory.shape[1] != len(POINT_ORDER_50) or trajectory.shape[2] != 2:
        raise ValueError(f"trajectory phải có shape (T, 50, 2), nhận được {trajectory.shape}.")
    if valid_mask.shape != trajectory.shape[:2]:
        raise ValueError(f"valid_mask phải có shape (T, 50), nhận được {valid_mask.shape}.")

    t_steps = int(trajectory.shape[0])
    pts = np.asarray(trajectory, dtype=np.float64)
    msk = np.asarray(valid_mask, dtype=bool)
    vals: list[float] = []

    # A. 4 phân đoạn thời gian (bins)
    bin_edges = np.linspace(0, t_steps, num_bins + 1).round().astype(int)
    for b in range(num_bins):
        s_idx = int(bin_edges[b])
        e_idx = max(s_idx + 1, int(bin_edges[b + 1])) if s_idx < t_steps else t_steps
        sub_pts = pts[s_idx:e_idx]
        sub_msk = msk[s_idx:e_idx]
        for _, kp_idx in TEMPORAL_BIN_KEYPOINTS:
            mx, my = _safe_mean_xy(sub_pts[:, kp_idx, :], sub_msk[:, kp_idx])
            vals.extend([mx, my])
        lh_any = np.any(sub_msk[:, IDX_LEFT_HAND_START : IDX_LEFT_HAND_START + 21], axis=1)
        rh_any = np.any(sub_msk[:, IDX_RIGHT_HAND_START : IDX_RIGHT_HAND_START + 21], axis=1)
        vals.append(float(np.mean(lh_any)) if len(lh_any) > 0 else 0.0)
        vals.append(float(np.mean(rh_any)) if len(rh_any) > 0 else 0.0)

    # B. Động học & hình dạng từng bàn tay
    denom_t = float(max(1, t_steps - 1))
    for hand_start in (IDX_LEFT_HAND_START, IDX_RIGHT_HAND_START):
        h_pts = pts[:, hand_start : hand_start + 21, :]  # (T, 21, 2)
        h_msk = msk[:, hand_start : hand_start + 21]     # (T, 21)
        w_pts = h_pts[:, 0, :]
        w_msk = h_msk[:, 0]
        valid_idxs = np.flatnonzero(w_msk)

        if len(valid_idxs) == 0:
            vals.extend([0.0] * 25)
        else:
            pres_ratio = float(len(valid_idxs) / max(1, t_steps))
            first_t = float(valid_idxs[0] / denom_t)
            last_t = float(valid_idxs[-1] / denom_t)
            span_t = float(last_t - first_t)

            w_valid = w_pts[valid_idxs]
            start_xy = w_valid[0]
            mid_xy = w_valid[len(w_valid) // 2]
            end_xy = w_valid[-1]
            disp = end_xy - start_xy

            # Tính vận tốc chỉ trên các bước liên tiếp có cổ tay hợp lệ (không bịa bước nhảy qua khoảng mất)
            step_speeds: list[float] = []
            for t in range(1, t_steps):
                if w_msk[t] and w_msk[t - 1]:
                    step_speeds.append(float(np.linalg.norm(w_pts[t] - w_pts[t - 1])))
            path_len = float(sum(step_speeds))
            mean_spd = float(np.mean(step_speeds)) if step_speeds else 0.0
            max_spd = float(np.max(step_speeds)) if step_speeds else 0.0

            min_x, max_x = float(np.min(w_valid[:, 0])), float(np.max(w_valid[:, 0]))
            min_y, max_y = float(np.min(w_valid[:, 1])), float(np.max(w_valid[:, 1]))
            mean_x, mean_y = float(np.mean(w_valid[:, 0])), float(np.mean(w_valid[:, 1]))
            std_x, std_y = float(np.std(w_valid[:, 0])), float(np.std(w_valid[:, 1]))

            vals.extend(
                [
                    pres_ratio,
                    first_t,
                    last_t,
                    span_t,
                    float(start_xy[0]),
                    float(start_xy[1]),
                    float(mid_xy[0]),
                    float(mid_xy[1]),
                    float(end_xy[0]),
                    float(end_xy[1]),
                    float(disp[0]),
                    float(disp[1]),
                    path_len,
                    mean_spd,
                    max_spd,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    max_x - min_x,
                    max_y - min_y,
                    mean_x,
                    mean_y,
                    std_x,
                    std_y,
                ]
            )

        # Hình dạng bàn tay chuẩn hóa theo kích thước lòng bàn tay dist(wrist, middle_mcp)
        palm_ok = h_msk[:, 0] & h_msk[:, 9]
        palm_scales = np.linalg.norm(h_pts[:, 9, :] - h_pts[:, 0, :], axis=1)
        valid_palm = palm_ok & (palm_scales >= MIN_PALM_SCALE)

        for _, tip_local_idx in FINGERTIP_LOCAL_INDICES:
            m_tip = valid_palm & h_msk[:, tip_local_idx]
            if np.any(m_tip):
                rel = (h_pts[m_tip, tip_local_idx, :] - h_pts[m_tip, 0, :]) / palm_scales[m_tip, None]
                vals.extend(
                    [
                        float(np.mean(rel[:, 0])),
                        float(np.mean(rel[:, 1])),
                        float(np.std(rel[:, 0])),
                        float(np.std(rel[:, 1])),
                    ]
                )
            else:
                vals.extend([0.0, 0.0, 0.0, 0.0])

        # 15 góc gập khớp giải phẫu (cosin góc giữa hai đoạn xương kề)
        for _, a_idx, v_idx, c_idx in HAND_JOINT_TRIPLES_LOCAL:
            m_tri = h_msk[:, a_idx] & h_msk[:, v_idx] & h_msk[:, c_idx]
            if np.any(m_tri):
                va = h_pts[m_tri, a_idx, :] - h_pts[m_tri, v_idx, :]
                vc = h_pts[m_tri, c_idx, :] - h_pts[m_tri, v_idx, :]
                na = np.linalg.norm(va, axis=1)
                nc = np.linalg.norm(vc, axis=1)
                ok_n = (na >= MIN_BONE_NORM) & (nc >= MIN_BONE_NORM)
                if np.any(ok_n):
                    cos_vals = np.sum(va[ok_n] * vc[ok_n], axis=1) / (na[ok_n] * nc[ok_n])
                    cos_vals = np.clip(cos_vals, -1.0, 1.0)
                    vals.append(float(np.mean(cos_vals)))
                else:
                    vals.append(0.0)
            else:
                vals.append(0.0)

    # C. Tương tác hai bàn tay
    lw_msk = msk[:, IDX_LEFT_HAND_START]
    rw_msk = msk[:, IDX_RIGHT_HAND_START]
    both_w = lw_msk & rw_msk
    if np.any(both_w):
        delta = pts[both_w, IDX_LEFT_HAND_START, :] - pts[both_w, IDX_RIGHT_HAND_START, :]
        dists = np.linalg.norm(delta, axis=1)
        vals.extend(
            [
                float(np.mean(both_w)),
                float(np.mean(dists)),
                float(np.min(dists)),
                float(np.max(dists)),
                float(np.mean(delta[:, 0])),
                float(np.mean(delta[:, 1])),
                float(np.mean(np.abs(delta[:, 1]))),
            ]
        )
    else:
        vals.extend([0.0] * 7)

    # D. Động học cánh tay thân trên (pose khuỷu/cổ tay)
    for _, p_idx in ARM_KINEMATIC_POINTS:
        p_msk = msk[:, p_idx]
        p_pts = pts[:, p_idx, :]
        v_idx = np.flatnonzero(p_msk)
        if len(v_idx) == 0:
            vals.extend([0.0] * 7)
        else:
            vp = p_pts[v_idx]
            disp = vp[-1] - vp[0]
            steps = [
                float(np.linalg.norm(p_pts[t] - p_pts[t - 1]))
                for t in range(1, t_steps)
                if p_msk[t] and p_msk[t - 1]
            ]
            vals.extend(
                [
                    float(np.mean(vp[:, 0])),
                    float(np.mean(vp[:, 1])),
                    float(np.std(vp[:, 0])),
                    float(np.std(vp[:, 1])),
                    float(disp[0]),
                    float(disp[1]),
                    float(sum(steps)),
                ]
            )

    vec = np.asarray(vals, dtype=np.float32)
    if not np.all(np.isfinite(vec)):
        raise ValueError("Vector đặc trưng sinh ra chứa giá trị không hữu hạn (NaN/Inf).")
    expected_dim = len(get_feature_vector_names(num_bins=num_bins))
    if vec.shape != (expected_dim,):
        raise ValueError(f"Kích thước vector sai lệch: {vec.shape} != ({expected_dim},)")
    return vec


def project_recognition_artifact_to_vector(artifact_payload: dict[str, Any]) -> np.ndarray:
    """Chuyển trực tiếp payload JSON chuẩn TwinklingMotion `RecognitionInput` sang vector đặc trưng."""
    norm = artifact_payload["normalized"]
    t_steps, p_count, dims = norm["shape"]
    if p_count != len(POINT_ORDER_50) or dims != 2:
        raise ValueError(f"Shape không tương thích hợp đồng 50 điểm 2D: {norm['shape']}")

    traj = np.zeros((t_steps, p_count, 2), dtype=np.float32)
    mask = np.zeros((t_steps, p_count), dtype=bool)
    for t_idx, (row_pts, row_msk) in enumerate(zip(norm["points"], norm["mask"])):
        for p_idx, (pt, present) in enumerate(zip(row_pts, row_msk)):
            if present and pt is not None and len(pt) == 2 and all(math.isfinite(c) for c in pt):
                traj[t_idx, p_idx, 0] = float(pt[0])
                traj[t_idx, p_idx, 1] = float(pt[1])
                mask[t_idx, p_idx] = True

    return project_sequence_to_vector(traj, mask)
