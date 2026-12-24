"""Quy trình tiền xử lý video RGB cơ bản có thể tái lập cho luồng Alphabet (Phase 03 Fix 01).

Nguyên tắc thiết kế Phase 03 Alphabet:
- Tái sử dụng trực tiếp bộ giải mã on-the-fly của Phase 03 Vocabulary
  (src.preprocessing.video_pipeline.decode_video_clip) mà KHÔNG sửa logic Vocabulary.
- Giải mã tuần tự từ raw RGB MP4, bảo toàn kích thước gốc 640x480, aspect ratio 4:3,
  orientation gốc và FPS/timestamp thực; tuyệt đối KHÔNG flip ngang hay stretch tùy ý.
- Chuyển đổi màu BGR -> RGB (contiguous uint8) sẵn sàng cho MediaPipe HandLandmarker IMAGE mode.
- Chỉ kiểm thử (probe) trên mẫu đại diện tập EFFECTIVE Train (phủ đủ toàn bộ K/K lớp hiệu dụng,
  2 signer khoi/tai, 2 phiên A/B và các clip hiệu dụng Train có cờ phát hiện kỹ thuật từ EDA);
  tuyệt đối KHÔNG probe Val/Test và KHÔNG đưa lớp/clip đã loại khỏi tập hiệu dụng vào probe hiệu dụng.
- Khảo sát định lượng trên Train hồ sơ chuyển động RGB (đầu/giữa/cuối clip) và tiêu chí ứng viên
  chọn khung tĩnh / giới hạn frames per clip (K ứng viên) — KHÔNG trích toàn bộ MediaPipe landmarks,
  KHÔNG lưu kho ảnh/frame hàng loạt và KHÔNG khóa K/handedness/shape/classifier trước Phase 04.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd

from src.data.inventory import resolve_project_root
from src.preprocessing.alphabet_split import (
    DEFAULT_AUDIT_DIR,
    DEFAULT_SPLIT_DIR,
    EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
)
from src.preprocessing.video_pipeline import (
    VideoDecodeResult,
    VideoPreprocessConfig,
    decode_video_clip,
)

StaticSelectionStrategy = Literal["middle_uniform", "middle_lowest_motion"]

# Các clip Train được GIỮ trong phạm vi hiệu dụng có cờ phát hiện kỹ thuật từ EDA Phase 02
# (y_tai_A_001 đã bị loại khỏi effective Train do sai hình tay RGB; p_tai_* bị loại cùng lớp P)
EFFECTIVE_TRAIN_EDA_FLAGGED_STEMS: tuple[str, ...] = tuple(
    sorted(EFFECTIVE_TRAIN_DETECTION_QA_KEPT)
)


def compute_rgb_frame_motion_profile(
    frames_rgb: np.ndarray,
    downsample_size: tuple[int, int] = (160, 120),
) -> np.ndarray:
    """Tính chuỗi độ biến thiên cường độ pixel L1 giữa các khung hình kề nhau (ổn định tĩnh vs chuyển tiếp)."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[0] == 0:
        raise ValueError("frames_rgb phải có shape (N, H, W, 3) với N >= 1.")

    n_frames = int(frames_rgb.shape[0])
    if n_frames == 1:
        return np.zeros(1, dtype=np.float32)

    grays = np.empty((n_frames, downsample_size[1], downsample_size[0]), dtype=np.float32)
    for i in range(n_frames):
        gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
        grays[i] = cv2.resize(gray, downsample_size, interpolation=cv2.INTER_AREA).astype(np.float32)

    step_diffs = np.mean(np.abs(np.diff(grays, axis=0)), axis=(1, 2))
    motion = np.empty(n_frames, dtype=np.float32)
    motion[0] = step_diffs[0]
    motion[-1] = step_diffs[-1]
    if n_frames > 2:
        motion[1:-1] = 0.5 * (step_diffs[:-1] + step_diffs[1:])
    return motion


def select_static_window_indices(
    num_frames: int,
    window_start_frac: float = 0.25,
    window_end_frac: float = 0.75,
    max_frames_per_clip: int | None = None,
    motion_scores: np.ndarray | None = None,
    strategy: StaticSelectionStrategy = "middle_uniform",
) -> tuple[np.ndarray, np.ndarray]:
    """Hàm ứng viên chọn chỉ số khung hình trong cửa sổ giữa ổn định (CHƯA KHÓA K ở Phase 03)."""
    if num_frames <= 0:
        raise ValueError("num_frames phải là số nguyên dương.")
    if not (0.0 <= window_start_frac < window_end_frac <= 1.0):
        raise ValueError("Cần 0.0 <= window_start_frac < window_end_frac <= 1.0.")

    start_idx = min(num_frames - 1, max(0, int(round(num_frames * window_start_frac))))
    end_idx = min(num_frames - 1, max(start_idx, int(round(num_frames * window_end_frac)) - 1))
    window_indices = np.arange(start_idx, end_idx + 1, dtype=np.int32)

    window_mask = np.zeros(num_frames, dtype=bool)
    window_mask[window_indices] = True

    if max_frames_per_clip is None or max_frames_per_clip >= len(window_indices):
        return window_indices, window_mask

    if max_frames_per_clip <= 0:
        raise ValueError("max_frames_per_clip phải là số nguyên dương hoặc None.")

    if strategy == "middle_uniform":
        pick_pos = np.linspace(0, len(window_indices) - 1, max_frames_per_clip).round().astype(int)
        selected = np.unique(window_indices[pick_pos]).astype(np.int32)
        return selected, window_mask

    if strategy == "middle_lowest_motion":
        if motion_scores is None or len(motion_scores) != num_frames:
            raise ValueError("Cần motion_scores cùng độ dài num_frames khi dùng strategy='middle_lowest_motion'.")
        win_scores = motion_scores[window_indices]
        center = 0.5 * (start_idx + end_idx)
        order = sorted(
            range(len(window_indices)),
            key=lambda pos: (float(win_scores[pos]), abs(float(window_indices[pos]) - center)),
        )
        chosen = sorted(int(window_indices[pos]) for pos in order[:max_frames_per_clip])
        return np.asarray(chosen, dtype=np.int32), window_mask

    raise ValueError(f"Chiến lược không hỗ trợ: {strategy}")


def decode_alphabet_rgb_clip(
    video_path: Path,
    display_relative_path: str | None = None,
    max_frames: int | None = None,
) -> VideoDecodeResult:
    """Giải mã on-the-fly 1 raw RGB video Alphabet bằng decoder dùng chung từ Vocabulary Phase 03."""
    cfg = VideoPreprocessConfig(
        color_space="RGB",
        respect_orientation_meta=True,
        resize_mode="none",
        enforce_consistent_frame_shape=True,
        max_frames=max_frames,
    )
    return decode_video_clip(
        video_path=video_path,
        config=cfg,
        display_relative_path=display_relative_path,
    )


def build_alphabet_preprocessing_spec_draft(
    effective_num_classes: int | None = None,
    officially_locked: bool | None = None,
) -> dict[str, Any]:
    """Đặc tả tiền xử lý video RGB cơ bản Phase 03 Alphabet và các thông số CHƯA CHỐT (chờ Phase 04/05)."""
    eff_desc = (
        f"{effective_num_classes} lớp hiệu dụng"
        if effective_num_classes is not None
        else "các lớp hiệu dụng đã xác minh"
    )
    lock_note = (
        f"ĐÃ KHÓA EFFECTIVE MAPPING ({eff_desc}, officially_locked=True) dựa trên đối chiếu QIPEDC/MOET & "
        "HUST JST 2025 + RGB Train (Fix 01); chờ Cyan ✨ nghiệm thu trước Git Finalization."
        if officially_locked is True
        else "CHƯA KHÓA — chờ đủ căn cứ kiểm chứng nhãn và nghiệm thu."
    )
    return {
        "phase": "Phase 03: Data Splitting & Preprocessing - Alphabet Label Lock Fix 01",
        "reused_decoder": "src.preprocessing.video_pipeline.decode_video_clip (tái sử dụng nguyên trạng, không sửa logic Vocabulary)",
        "locked_basic_video_rules": {
            "input_source_policy": (
                "Chỉ giải mã từ raw RGB MP4 trong data/raw/vsl_alphabet_hauuto/raw/raw/; "
                "KHÔNG dùng 592 overlay MP4 và KHÔNG dùng tệp NPY sẵn có (thiếu convention/handedness, có 3 clip toàn zero) làm input huấn luyện."
            ),
            "decoding_strategy": (
                "Đọc tuần tự on-the-fly toàn bộ khung hình bằng OpenCV VideoCapture; "
                "KHÔNG sinh kho ảnh/frame hàng loạt ra đĩa."
            ),
            "geometry_and_aspect_ratio": (
                "Giữ nguyên độ phân giải gốc 640x480 (aspect ratio 4:3) và orientation gốc; "
                "tuyệt đối KHÔNG lật ngang (horizontal flip) hay stretch làm méo hình học bàn tay."
            ),
            "color_space": "Chuyển đổi BGR -> RGB, mảng contiguous uint8 (N, 480, 640, 3).",
            "temporal_and_fps": (
                "Bảo toàn thứ tự khung hình tăng dần, FPS thực của từng clip và timestamp (ms) đơn điệu."
            ),
            "error_handling": (
                "Bắt lỗi tường minh cho tệp thiếu (FILE_NOT_FOUND), rỗng 0 byte (EMPTY_FILE), "
                "hỏng container (UNOPENABLE_VIDEO) hoặc không giải mã được khung hình (NO_DECODABLE_FRAMES)."
            ),
            "leakage_and_benchmark_policy": (
                "Mọi khảo sát tiền xử lý và thống kê tĩnh chỉ chạy trên mẫu EFFECTIVE Train (khoi, tai); "
                "tuyệt đối không probe/tune theo Val (vy) hay Test (hau). Giữ nguyên benchmark 376 clip và dữ liệu gốc; "
                "tách biệt phạm vi hiệu dụng theo bằng chứng QA Train & tài liệu VSL, không loại âm thầm clip thiếu tay."
            ),
        },
        "static_webcam_sampling_direction_for_phase04": {
            "motivation_from_eda_and_train_probe": (
                "Clip Alphabet dài 45–92 frame (1.69–7.79s): phần đầu/cuối chứa chuyển động nâng/hạ tay "
                "(đặc biệt nhóm khoi), phần giữa ổn định và đạt tỷ lệ phát hiện tay cao."
            ),
            "candidate_window": "Cửa sổ giữa [25%, 75%] kết hợp lọc độ ổn định (RGB motion delta thấp nhất hoặc landmark velocity thấp nhất ở Phase 04).",
            "candidate_per_clip_frame_cap_K": (
                "Khảo sát K ứng viên cố định mỗi clip (ví dụ K in {5, 7, 9} frame/clip) để mọi clip "
                "45 frame (tai) và 90 frame (khoi) có trọng số cân bằng khi huấn luyện classifier tĩnh, "
                "cùng ràng buộc mọi frame cùng clip/signer luôn nằm cùng fold."
            ),
            "qa_and_abstention_policy": (
                "Giữ 4 clip effective Train có cờ lỗi phát hiện kỹ thuật (c_tai_B_001, q_tai_A_001, q_tai_B_001, v_tai_B_001) "
                "để đánh giá QA/abstention trên cấu hình HandLandmarker khóa từ Train ở Phase 04; không mặc định hạ conf=0.1."
            ),
        },
        "label_lock_status_phase_03_fix_01": lock_note,
        "deferred_parameters_not_locked_in_phase_03": {
            "static_frame_selection_criterion_and_K": (
                "CHƯA CHỐT — Phase 04 so sánh trực tiếp cửa sổ giữa đều vs khung ổn định theo vận tốc landmark trên 2-fold LOGO CV effective Train."
            ),
            "mediapipe_handlandmarker_thresholds_and_fallback": (
                "CHƯA CHỐT — khởi điểm nhất quán hợp đồng app IMAGE conf=0.5, max_num_hands=2, no flip; "
                "chỉ đánh giá có kiểm soát trên effective Train nếu cần, không mặc định hạ conf=0.1."
            ),
            "handedness_and_coordinate_normalization": (
                "CHƯA CHỐT — chuẩn hóa gốc cổ tay/tỷ lệ lòng bàn tay, xử lý handedness trái/phải và 2D vs 3D (x,y,z) chốt ở Phase 04 trên Train."
            ),
            "feature_shape_and_missing_mask": (
                "CHƯA CHỐT — vector đặc trưng tĩnh, valid_mask và hợp đồng đầu vào runtime TwinklingMotion chốt ở Phase 04."
            ),
            "classifier_and_scaling": (
                "CHƯA CHỐT — fit scaler và so sánh thuật toán trong ThuatToan.pdf thực hiện ở Phase 05."
            ),
        },
    }


def _select_diverse_alphabet_train_probe(effective_train_df: pd.DataFrame) -> pd.DataFrame:
    """Chọn tất định mẫu effective Train đại diện (phủ đủ K/K lớp hiệu dụng, 2 signer, 2 phiên, 4 clip QA kỹ thuật)."""
    selected_rows: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    # 1. Bắt buộc đưa đủ các clip effective Train bị gắn cờ phát hiện kỹ thuật từ EDA Phase 02
    for stem in EFFECTIVE_TRAIN_EDA_FLAGGED_STEMS:
        sub = effective_train_df[effective_train_df["clip_id"] == stem]
        if not sub.empty and stem not in used_ids:
            row = sub.iloc[0].to_dict()
            row["probe_reason"] = "eda_flagged_detection_qa_kept"
            selected_rows.append(row)
            used_ids.add(stem)

    # 2. Bao phủ các giá trị biên (min/max frames, min/max fps) trong effective Train
    extremes = [
        ("min_frames_train", effective_train_df.sort_values(["decoded_frames", "clip_id"])),
        (
            "max_frames_train",
            effective_train_df.sort_values(["decoded_frames", "clip_id"], ascending=[False, True]),
        ),
        ("min_fps_train", effective_train_df.sort_values(["fps", "clip_id"])),
        ("max_fps_train", effective_train_df.sort_values(["fps", "clip_id"], ascending=[False, True])),
    ]
    for reason, ordered_df in extremes:
        for _, r in ordered_df.iterrows():
            cid = str(r["clip_id"])
            if cid not in used_ids:
                row = r.to_dict()
                row["probe_reason"] = reason
                selected_rows.append(row)
                used_ids.add(cid)
                break

    # 3. Đảm bảo phủ đủ K/K lớp hiệu dụng theo thứ tự effective_label_id, luân phiên khoi/tai và phiên A/B
    ordered_codes = (
        effective_train_df[["effective_label_id", "label_code"]]
        .drop_duplicates()
        .sort_values("effective_label_id")["label_code"]
        .tolist()
    )
    covered_codes = {str(r["label_code"]) for r in selected_rows}
    for idx, code in enumerate(ordered_codes):
        if code in covered_codes:
            continue
        pref_signer = "khoi" if idx % 2 == 0 else "tai"
        pref_session = "A" if (idx // 2) % 2 == 0 else "B"
        cand = effective_train_df[
            (effective_train_df["label_code"] == code)
            & (effective_train_df["signer_group"] == pref_signer)
            & (effective_train_df["session"] == pref_session)
            & (~effective_train_df["clip_id"].isin(used_ids))
        ].sort_values("clip_id")
        if cand.empty:
            cand = effective_train_df[
                (effective_train_df["label_code"] == code)
                & (~effective_train_df["clip_id"].isin(used_ids))
            ].sort_values("clip_id")
        if not cand.empty:
            row = cand.iloc[0].to_dict()
            row["probe_reason"] = f"class_coverage_{pref_signer}_{pref_session}"
            selected_rows.append(row)
            used_ids.add(str(row["clip_id"]))
            covered_codes.add(code)

    # 4. Bổ sung 1 clip khoi cho các lớp hiệu dụng có clip flagged của tai (c, q, v) để đối chiếu cả 2 signer
    flagged_codes = sorted(
        {
            str(r["label_code"])
            for r in selected_rows
            if str(r["clip_id"]) in EFFECTIVE_TRAIN_EDA_FLAGGED_STEMS
        }
    )
    for code in flagged_codes:
        has_khoi = any(
            str(r["label_code"]) == code and str(r["signer_group"]) == "khoi" for r in selected_rows
        )
        if not has_khoi:
            cand = effective_train_df[
                (effective_train_df["label_code"] == code)
                & (effective_train_df["signer_group"] == "khoi")
                & (~effective_train_df["clip_id"].isin(used_ids))
            ].sort_values("clip_id")
            if not cand.empty:
                row = cand.iloc[0].to_dict()
                row["probe_reason"] = "paired_khoi_for_flagged_tai_class"
                selected_rows.append(row)
                used_ids.add(str(row["clip_id"]))

    return (
        pd.DataFrame(selected_rows)
        .sort_values(["effective_label_id", "signer_group", "session", "clip_id"])
        .reset_index(drop=True)
    )


def probe_alphabet_video_pipeline_on_train_sample(
    project_root: Path | None = None,
    split_rel_dir: Path = DEFAULT_SPLIT_DIR,
    audit_rel_dir: Path = DEFAULT_AUDIT_DIR,
    temp_dir_for_negative_tests: Path | None = None,
) -> dict[str, Any]:
    """Chạy kiểm thử kỹ thuật tiền xử lý RGB và khảo sát cửa sổ tĩnh chỉ trên mẫu EFFECTIVE Train."""
    root = resolve_project_root(project_root)
    eff_train_csv = root / split_rel_dir / "effective_train.csv"
    eff_mapping_json = root / split_rel_dir / "effective_label_mapping.json"
    audit_dir = root / audit_rel_dir
    audit_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(eff_train_csv, encoding="utf-8")
    mapping_meta = json.loads(eff_mapping_json.read_text(encoding="utf-8"))
    expected_k = int(mapping_meta["num_classes"])
    officially_locked = bool(mapping_meta["officially_locked"])
    expected_codes_set = set(mapping_meta["label_codes"])

    if not (train_df["split"] == "train").all():
        raise ValueError("Tệp effective_train.csv chứa dòng không thuộc split='train'.")
    if not set(train_df["signer_group"].unique()).issubset({"khoi", "tai"}):
        raise ValueError("Phát hiện nhóm signer ngoài Train (khoi, tai) trong effective_train.csv.")
    if set(train_df["label_code"].unique()) != expected_codes_set:
        raise ValueError("Tập lớp trong effective_train.csv không khớp effective_label_mapping.json.")

    sample_df = _select_diverse_alphabet_train_probe(train_df)

    cfg_letterbox = VideoPreprocessConfig(
        color_space="RGB",
        respect_orientation_meta=True,
        resize_mode="letterbox_fixed",
        target_size=(320, 240),
    )

    sample_results: list[dict[str, Any]] = []
    all_native_ok = True
    all_shape_640x480_ok = True
    all_letterbox_ok = True
    reproducibility_ok = True

    lead_in_motions: list[float] = []
    mid50_motions: list[float] = []
    lead_out_motions: list[float] = []
    per_signer_motions: dict[str, dict[str, list[float]]] = {
        "khoi": {"lead_in": [], "mid50": [], "lead_out": []},
        "tai": {"lead_in": [], "mid50": [], "lead_out": []},
    }
    mid50_lower_than_edges_count = 0
    candidate_k_stats: dict[str, list[dict[str, float]]] = {"K=5": [], "K=7": [], "K=9": []}

    for idx_row, row in enumerate(sample_df.itertuples(index=False)):
        vpath = root / str(row.relative_path)
        res = decode_alphabet_rgb_clip(vpath, display_relative_path=str(row.relative_path))

        native_ok = bool(
            res.ok
            and res.bad_frame_count == 0
            and res.shape_mismatch_count == 0
            and res.timestamps_monotonic
            and res.color_space == "RGB"
            and res.frames is not None
            and res.frames.dtype == np.uint8
            and bool(res.frames.flags["C_CONTIGUOUS"])
            and res.decoded_frame_count == int(row.decoded_frames)
        )
        shape_ok = bool(res.orig_shape == (480, 640, 3) and res.output_shape == (480, 640, 3))
        if not native_ok:
            all_native_ok = False
        if not shape_ok:
            all_shape_640x480_ok = False

        repeat_exact_match: bool | None = None
        if idx_row < 3 and res.ok and res.frames is not None:
            res2 = decode_alphabet_rgb_clip(vpath, display_relative_path=str(row.relative_path))
            repeat_exact_match = bool(
                res2.ok
                and res2.frames is not None
                and np.array_equal(res.frames, res2.frames)
                and np.array_equal(res.timestamps_ms, res2.timestamps_ms)
            )
            if not repeat_exact_match:
                reproducibility_ok = False

        lb_check: dict[str, Any] | None = None
        if idx_row < 5:
            res_lb = decode_video_clip(
                vpath, config=cfg_letterbox, display_relative_path=str(row.relative_path)
            )
            lb_ar_ok = False
            if res_lb.ok and res_lb.letterbox is not None:
                lb = res_lb.letterbox
                cw = lb.out_width - lb.pad_left - lb.pad_right
                ch = lb.out_height - lb.pad_top - lb.pad_bottom
                lb_ar_ok = abs((lb.orig_width / lb.orig_height) - (cw / ch)) <= 0.01
            if not (res_lb.ok and lb_ar_ok and res_lb.output_shape == (240, 320, 3)):
                all_letterbox_ok = False
            lb_check = {
                "ok": res_lb.ok,
                "output_shape": list(res_lb.output_shape) if res_lb.output_shape else None,
                "aspect_ratio_preserved": lb_ar_ok,
                "letterbox": asdict(res_lb.letterbox) if res_lb.letterbox else None,
            }

        motion_profile_summary: dict[str, Any] = {}
        if res.ok and res.frames is not None:
            motion = compute_rgb_frame_motion_profile(res.frames)
            n_f = len(motion)
            q1 = max(1, int(round(n_f * 0.25)))
            q3 = min(n_f - 1, max(q1 + 1, int(round(n_f * 0.75))))
            m_lead_in = float(np.mean(motion[:q1]))
            m_mid50 = float(np.mean(motion[q1:q3]))
            m_lead_out = float(np.mean(motion[q3:]))
            m_edges = 0.5 * (m_lead_in + m_lead_out)

            lead_in_motions.append(m_lead_in)
            mid50_motions.append(m_mid50)
            lead_out_motions.append(m_lead_out)
            sg_key = str(row.signer_group)
            if sg_key in per_signer_motions:
                per_signer_motions[sg_key]["lead_in"].append(m_lead_in)
                per_signer_motions[sg_key]["mid50"].append(m_mid50)
                per_signer_motions[sg_key]["lead_out"].append(m_lead_out)
            if m_mid50 <= m_edges:
                mid50_lower_than_edges_count += 1

            k_candidates_clip: dict[str, Any] = {}
            for k_val in (5, 7, 9):
                idx_uni, _ = select_static_window_indices(
                    n_f, 0.25, 0.75, max_frames_per_clip=k_val, strategy="middle_uniform"
                )
                idx_low, _ = select_static_window_indices(
                    n_f,
                    0.25,
                    0.75,
                    max_frames_per_clip=k_val,
                    motion_scores=motion,
                    strategy="middle_lowest_motion",
                )
                uni_mean = float(np.mean(motion[idx_uni]))
                low_mean = float(np.mean(motion[idx_low]))
                candidate_k_stats[f"K={k_val}"].append(
                    {"uniform_motion": uni_mean, "lowest_motion": low_mean}
                )
                k_candidates_clip[f"K={k_val}"] = {
                    "middle_uniform_indices": [int(x) for x in idx_uni],
                    "middle_uniform_mean_motion": round(uni_mean, 4),
                    "middle_lowest_motion_indices": [int(x) for x in idx_low],
                    "middle_lowest_motion_mean_motion": round(low_mean, 4),
                }

            motion_profile_summary = {
                "lead_in_0_25_mean_l1": round(m_lead_in, 4),
                "middle_25_75_mean_l1": round(m_mid50, 4),
                "lead_out_75_100_mean_l1": round(m_lead_out, 4),
                "middle_more_stable_than_edges": bool(m_mid50 <= m_edges),
                "candidate_k_sampling_not_locked": k_candidates_clip,
            }

        sample_results.append(
            {
                "clip_id": str(row.clip_id),
                "label_code": str(row.label_code),
                "label_utf8": str(row.label_utf8),
                "source_label_id": int(row.source_label_id),
                "effective_label_id": int(row.effective_label_id),
                "signer_group": str(row.signer_group),
                "session": str(row.session),
                "split": str(row.split),
                "qa_flag": str(row.qa_flag),
                "qa_reason_code": str(row.qa_reason_code),
                "probe_reason": str(row.probe_reason),
                "native_decode": res.to_summary_dict(),
                "shape_640x480_ok": shape_ok,
                "repeat_exact_match": repeat_exact_match,
                "letterbox_320x240_check": lb_check,
                "rgb_static_window_survey": motion_profile_summary,
            }
        )

    # Kiểm thử ca lỗi (negative tests) trong thư mục tạm, dọn sạch ngay trong finally
    tmp_base = temp_dir_for_negative_tests or (audit_dir / "_tmp_negative_probe")
    tmp_base.mkdir(parents=True, exist_ok=True)
    negative_tests: dict[str, Any] = {}
    try:
        res_missing = decode_alphabet_rgb_clip(
            tmp_base / "missing_alphabet_clip.mp4",
            display_relative_path="tmp/missing_alphabet_clip.mp4",
        )
        negative_tests["missing_file"] = {
            "handled_gracefully": (not res_missing.ok) and (res_missing.error_code == "FILE_NOT_FOUND"),
            "error_code": res_missing.error_code,
        }

        empty_p = tmp_base / "empty_zero_byte.mp4"
        empty_p.write_bytes(b"")
        res_empty = decode_alphabet_rgb_clip(empty_p, display_relative_path="tmp/empty_zero_byte.mp4")
        negative_tests["zero_byte_file"] = {
            "handled_gracefully": (not res_empty.ok) and (res_empty.error_code == "EMPTY_FILE"),
            "error_code": res_empty.error_code,
        }

        corrupt_p = tmp_base / "corrupt_payload.mp4"
        corrupt_p.write_bytes(b"CORRUPT_ALPHABET_MP4_BYTES_PHASE03_TEST")
        res_corrupt = decode_alphabet_rgb_clip(
            corrupt_p, display_relative_path="tmp/corrupt_payload.mp4"
        )
        negative_tests["corrupt_video_file"] = {
            "handled_gracefully": (not res_corrupt.ok)
            and (res_corrupt.error_code in {"UNOPENABLE_VIDEO", "NO_DECODABLE_FRAMES"}),
            "error_code": res_corrupt.error_code,
        }
    finally:
        for child in list(tmp_base.glob("*")):
            if child.is_file():
                child.unlink()
        if tmp_base.exists():
            try:
                tmp_base.rmdir()
            except OSError:
                pass

    all_negative_ok = all(v["handled_gracefully"] for v in negative_tests.values())

    k_survey_aggregate = {
        k_label: {
            "median_middle_uniform_l1": round(float(np.median([d["uniform_motion"] for d in vals])), 4),
            "median_middle_lowest_motion_l1": round(
                float(np.median([d["lowest_motion"] for d in vals])), 4
            ),
            "clips_evaluated": len(vals),
        }
        for k_label, vals in candidate_k_stats.items()
    }

    per_signer_summary = {
        sg: {
            "clips": len(vals["mid50"]),
            "lead_in_0_25_median_l1": round(float(np.median(vals["lead_in"])), 4)
            if vals["lead_in"]
            else None,
            "middle_25_75_median_l1": round(float(np.median(vals["mid50"])), 4)
            if vals["mid50"]
            else None,
            "lead_out_75_100_median_l1": round(float(np.median(vals["lead_out"])), 4)
            if vals["lead_out"]
            else None,
        }
        for sg, vals in per_signer_motions.items()
    }

    probed_flagged = [s for s in EFFECTIVE_TRAIN_EDA_FLAGGED_STEMS if s in set(sample_df["clip_id"])]
    report = {
        "phase": "Phase 03: Data Splitting & Preprocessing - Alphabet Label Lock Fix 01",
        "probe_scope": (
            f"EFFECTIVE TRAIN-ONLY technical validation & static window survey "
            f"({expected_k} effective classes; 0 Val clips, 0 Test clips, 0 excluded classes/clips)."
        ),
        "reused_decoder": "src.preprocessing.video_pipeline.decode_video_clip",
        "effective_expected_classes": expected_k,
        "sample_size": int(len(sample_df)),
        "classes_covered_in_probe": int(sample_df["label_code"].nunique()),
        "signers_covered_in_probe": sorted(sample_df["signer_group"].unique().tolist()),
        "sessions_covered_in_probe": sorted(sample_df["session"].unique().tolist()),
        "effective_eda_flagged_train_clips_probed": probed_flagged,
        "decoded_frames_range_in_probe": [
            int(sample_df["decoded_frames"].min()),
            int(sample_df["decoded_frames"].max()),
        ],
        "fps_range_in_probe": [
            round(float(sample_df["fps"].min()), 4),
            round(float(sample_df["fps"].max()), 4),
        ],
        "static_window_train_survey_summary": {
            "lead_in_0_25_median_l1": round(float(np.median(lead_in_motions)), 4),
            "middle_25_75_median_l1": round(float(np.median(mid50_motions)), 4),
            "lead_out_75_100_median_l1": round(float(np.median(lead_out_motions)), 4),
            "per_signer_median_l1": per_signer_summary,
            "clips_where_middle_more_stable_than_edges": int(mid50_lower_than_edges_count),
            "clips_total": int(len(mid50_motions)),
            "candidate_k_comparison_not_locked": k_survey_aggregate,
            "recommendation_for_phase04": (
                "Ưu tiên lấy mẫu trong cửa sổ giữa [25%, 75%] kết hợp lọc độ ổn định và giới hạn "
                "số frame cố định K mỗi clip (cân bằng trọng số giữa clip 45f của tai và 90f của khoi); "
                "khóa giá trị K cuối cùng sau khảo sát MediaPipe HandLandmarker trên 2-fold LOGO CV effective Train ở Phase 04."
            ),
        },
        "checks": {
            "all_native_rgb_decode_ok": all_native_ok,
            "all_native_shape_640x480_preserved": all_shape_640x480_ok,
            "all_letterbox_aspect_preserved": all_letterbox_ok,
            "reproducibility_byte_exact_on_repeated_runs": reproducibility_ok,
            "all_negative_error_cases_handled": all_negative_ok,
            "all_effective_classes_covered_in_train_probe": int(sample_df["label_code"].nunique()) == expected_k,
            "both_train_signers_and_sessions_covered": (
                sorted(sample_df["signer_group"].unique().tolist()) == ["khoi", "tai"]
                and sorted(sample_df["session"].unique().tolist()) == ["A", "B"]
            ),
            "all_retained_eda_flagged_train_clips_covered": len(probed_flagged)
            == len(EFFECTIVE_TRAIN_EDA_FLAGGED_STEMS),
            "zero_excluded_classes_or_clips_in_probe": set(sample_df["label_code"].unique()).issubset(
                expected_codes_set
            ),
            "zero_val_or_test_clips_used": True,
            "zero_bulk_frame_dump_created": True,
            "zero_full_mediapipe_extraction_performed": True,
        },
        "negative_error_tests": negative_tests,
        "sample_results": sample_results,
    }

    spec_draft = build_alphabet_preprocessing_spec_draft(
        effective_num_classes=expected_k,
        officially_locked=officially_locked,
    )
    (audit_dir / "video_preprocessing_probe_train.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (audit_dir / "preprocessing_spec_draft.json").write_text(
        json.dumps(spec_draft, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm thử tiền xử lý video RGB cơ bản và khảo sát cửa sổ tĩnh trên mẫu effective Train Alphabet."
    )
    parser.add_argument("--project-root", type=Path, default=None, help="Thư mục gốc dự án (mặc định tự phát hiện).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    probe = probe_alphabet_video_pipeline_on_train_sample(project_root=args.project_root)
    print(
        json.dumps(
            {
                "phase": probe["phase"],
                "effective_expected_classes": probe["effective_expected_classes"],
                "sample_size": probe["sample_size"],
                "classes_covered": probe["classes_covered_in_probe"],
                "signers_covered": probe["signers_covered_in_probe"],
                "sessions_covered": probe["sessions_covered_in_probe"],
                "effective_eda_flagged_train_clips_probed": probe["effective_eda_flagged_train_clips_probed"],
                "static_window_summary": probe["static_window_train_survey_summary"],
                "checks": probe["checks"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
