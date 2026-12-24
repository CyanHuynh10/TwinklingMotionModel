"""Khảo sát đặc trưng trên mẫu đại diện tập Train (15 lớp, đa signer/FPS/aspect ratio/thời lượng).

Nguyên tắc Phase 04 (Nhiệm vụ 3):
- TUYỆT ĐỐI chỉ đọc effective Train (218 clip); KHÔNG chạm Val hay Test.
- KHÔNG huấn luyện mô hình để so sánh; chỉ đánh giá dựa trên khả năng biểu diễn ký hiệu động,
  tỷ lệ phát hiện/thiếu mốc (detection/missingness), hình học (handedness, tỷ lệ khung hình,
  tâm tham chiếu vai, quan hệ tay-vai, 2D vs 3D z), bảo toàn quỹ đạo theo T và hiệu năng CPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from pathlib import Path
from typing import Any

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

from src.data.inventory import resolve_project_root
from src.features.effective_split import (
    DEFAULT_EFFECTIVE_SPLIT_DIR,
    DEFAULT_FEATURE_ARTIFACT_DIR,
)
from src.features.runtime_contract import (
    EXPECTED_MEDIAPIPE_ASSETS,
    POSE_INDICES,
    POSE_NAMES,
)
from src.preprocessing.video_pipeline import VideoPreprocessConfig, decode_video_clip
from src.preprocessing.vocabulary_split import LOCKED_VOCABULARY_15_CLASSES


def select_representative_train_sample(
    eff_train_df: pd.DataFrame,
    clips_per_class: int = 2,
) -> pd.DataFrame:
    """Chọn tất định mẫu đại diện từ effective Train (mặc định 30 clip = 2 clip/lớp x 15 lớp)."""
    if not (eff_train_df["split"] == "train").all():
        raise ValueError("Khảo sát Train-only chỉ được phép dùng dữ liệu split='train'.")
    if "W03720T" in set(eff_train_df["video_id"].astype(str)):
        raise ValueError("Phát hiện clip bị loại W03720T trong effective Train.")

    selected_ids: list[str] = []
    for cls in LOCKED_VOCABULARY_15_CLASSES:
        sub = (
            eff_train_df[eff_train_df["meaning"] == cls]
            .sort_values(["decoded_frame_count", "video_id"])
            .reset_index(drop=True)
        )
        special = sub[
            (sub["fourcc"] != "h264")
            | (sub["fps"] < 24.5)
            | (sub["fps"] >= 30.0)
            | (sub["height"] > sub["width"])
        ]
        c1 = special.iloc[0] if not special.empty else sub.iloc[0]
        selected_ids.append(str(c1["video_id"]))

        if clips_per_class >= 2 and len(sub) >= 2:
            rem = sub[sub["video_id"] != c1["video_id"]]
            diff_signer = rem[rem["signer_id"] != c1["signer_id"]]
            pool = diff_signer if not diff_signer.empty else rem
            c1_portrait = bool(c1["height"] > c1["width"])
            opp = pool[(pool["height"] > pool["width"]) != c1_portrait]
            c2 = opp.iloc[-1] if not opp.empty else pool.iloc[-1]
            selected_ids.append(str(c2["video_id"]))

    return (
        eff_train_df[eff_train_df["video_id"].isin(selected_ids)]
        .sort_values(["label_id", "video_id"])
        .reset_index(drop=True)
    )


def _resample_trajectory_linear_bounded(
    points_xy: np.ndarray,
    valid_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Lấy mẫu lại chuỗi [N, P, D] theo timestamp_ms về target_frames, chỉ nội suy giữa 2 khung kề hợp lệ."""
    n_frames, n_points, dims = points_xy.shape
    out_pts = np.zeros((target_frames, n_points, dims), dtype=np.float32)
    out_mask = np.zeros((target_frames, n_points), dtype=bool)
    if n_frames == 0:
        return out_pts, out_mask
    if n_frames == 1:
        out_pts[0] = np.where(valid_mask[0, :, None], points_xy[0], 0.0)
        out_mask[0] = valid_mask[0]
        return out_pts, out_mask

    start_ts = float(timestamps_ms[0])
    end_ts = float(timestamps_ms[-1])
    if end_ts <= start_ts:
        timeline = np.arange(n_frames, dtype=np.float64)
        start_ts, end_ts = 0.0, float(n_frames - 1)
    else:
        timeline = timestamps_ms.astype(np.float64)

    target_ts = np.linspace(start_ts, end_ts, target_frames, dtype=np.float64)
    target_ts[-1] = end_ts

    cursor = 0
    for t_idx, ts in enumerate(target_ts):
        while cursor + 1 < n_frames and timeline[cursor + 1] <= ts:
            cursor += 1
        if abs(timeline[cursor] - ts) <= 1e-6 or cursor + 1 >= n_frames:
            m = valid_mask[cursor]
            out_mask[t_idx] = m
            out_pts[t_idx, m] = points_xy[cursor, m]
            continue
        if abs(timeline[cursor + 1] - ts) <= 1e-6:
            m = valid_mask[cursor + 1]
            out_mask[t_idx] = m
            out_pts[t_idx, m] = points_xy[cursor + 1, m]
            continue

        frac = float((ts - timeline[cursor]) / (timeline[cursor + 1] - timeline[cursor]))
        both = valid_mask[cursor] & valid_mask[cursor + 1]
        out_mask[t_idx] = both
        out_pts[t_idx, both] = (
            points_xy[cursor, both] + frac * (points_xy[cursor + 1, both] - points_xy[cursor, both])
        )
    return out_pts, out_mask


def _evaluate_temporal_preservation(
    wrist_norm_xy: np.ndarray,
    wrist_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    candidate_lengths: tuple[int, ...] = (16, 24, 32, 48),
) -> dict[str, dict[str, float]]:
    def _path_len(seq: np.ndarray, msk: np.ndarray) -> float:
        total = 0.0
        for side in range(seq.shape[1]):
            valid = msk[:, side]
            for i in range(1, len(valid)):
                if valid[i] and valid[i - 1]:
                    total += float(np.linalg.norm(seq[i, side] - seq[i - 1, side]))
        return total

    native_len = _path_len(wrist_norm_xy, wrist_mask)
    res: dict[str, dict[str, float]] = {}
    for t_len in candidate_lengths:
        rs_xy, rs_m = _resample_trajectory_linear_bounded(wrist_norm_xy, wrist_mask, timestamps_ms, t_len)
        rs_len = _path_len(rs_xy, rs_m)
        ratio = (rs_len / native_len) if native_len > 1e-6 else 1.0
        valid_f = int(np.any(rs_m, axis=1).sum())
        res[str(t_len)] = {
            "path_preservation_ratio": ratio,
            "valid_hand_frame_ratio": valid_f / t_len,
            "valid_hand_frames": float(valid_f),
        }
    return res


def _probe_single_clip_worker(task_args: tuple[Any, ...]) -> dict[str, Any]:
    (
        video_path_str,
        video_id,
        meaning,
        hand_task_str,
        pose_task_str,
        running_mode,
        resize_mode,
        max_side,
        det_conf,
        min_pose_vis,
        min_hand_score,
        compute_temporal,
    ) = task_args

    vcfg = VideoPreprocessConfig(color_space="RGB", resize_mode=resize_mode, max_side=max_side)
    dec = decode_video_clip(Path(video_path_str), config=vcfg)
    if not dec.ok or dec.frames is None or dec.timestamps_ms is None:
        return {"video_id": video_id, "ok": False, "error": dec.error_code}

    frames_rgb = dec.frames
    timestamps_ms = dec.timestamps_ms
    n_frames, h, w, _ = frames_rgb.shape

    mode_enum = vision.RunningMode.VIDEO if running_mode == "VIDEO" else vision.RunningMode.IMAGE
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hand_task_str),
        running_mode=mode_enum,
        num_hands=2,
        min_hand_detection_confidence=det_conf,
        min_hand_presence_confidence=det_conf,
        min_tracking_confidence=det_conf,
    )
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_task_str),
        running_mode=mode_enum,
        num_poses=1,
        min_pose_detection_confidence=det_conf,
        min_pose_presence_confidence=det_conf,
        min_tracking_confidence=det_conf,
    )

    pose_strict = np.zeros((n_frames, 8), dtype=bool)
    pose_oob = np.zeros((n_frames, 8), dtype=bool)
    pose_xy = np.full((n_frames, 8, 2), np.nan, dtype=np.float32)

    hand_present = np.zeros((n_frames, 2), dtype=bool)  # 0=mp_left, 1=mp_right
    hand_wrist_xy = np.full((n_frames, 2, 2), np.nan, dtype=np.float32)
    hand_z_std_vals: list[float] = []
    hand_oob_points = 0
    dup_hand_frames = 0
    checked = 0
    match_anat = 0
    match_swap = 0
    shoulder_px_vals: list[float] = []
    frame_anchor_px = np.full((n_frames, 2), np.nan, dtype=np.float32)
    frame_scale_px = np.full((n_frames,), np.nan, dtype=np.float32)

    t0 = time.perf_counter()
    with (
        vision.HandLandmarker.create_from_options(hand_opts) as hl,
        vision.PoseLandmarker.create_from_options(pose_opts) as pl,
    ):
        prev_ms = -1
        for i in range(n_frames):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames_rgb[i])
            if running_mode == "VIDEO":
                ts_int = max(int(round(float(timestamps_ms[i]))), prev_ms + 1)
                prev_ms = ts_int
                pres = pl.detect_for_video(img, ts_int)
                hres = hl.detect_for_video(img, ts_int)
            else:
                pres = pl.detect(img)
                hres = hl.detect(img)

            if pres.pose_landmarks:
                plm = pres.pose_landmarks[0]
                for k, mp_idx in enumerate(POSE_INDICES):
                    pt = plm[mp_idx]
                    vis = pt.visibility if pt.visibility is not None else 1.0
                    pres_v = pt.presence if pt.presence is not None else 1.0
                    finite = all(math.isfinite(v) for v in (pt.x, pt.y, pt.z))
                    in_bounds = 0.0 <= pt.x <= 1.0 and 0.0 <= pt.y <= 1.0
                    if finite and vis >= min_pose_vis and pres_v >= min_pose_vis:
                        pose_oob[i, k] = True
                        pose_xy[i, k, 0] = pt.x
                        pose_xy[i, k, 1] = pt.y
                        if in_bounds:
                            pose_strict[i, k] = True

            if pose_strict[i, 0] and pose_strict[i, 1]:
                lx, ly = pose_xy[i, 0, 0] * w, pose_xy[i, 0, 1] * h
                rx, ry = pose_xy[i, 1, 0] * w, pose_xy[i, 1, 1] * h
                sc = math.hypot(lx - rx, ly - ry)
                if sc >= 2.0:
                    shoulder_px_vals.append(sc)
                    frame_anchor_px[i, 0] = (lx + rx) / 2.0
                    frame_anchor_px[i, 1] = (ly + ry) / 2.0
                    frame_scale_px[i] = sc

            if hres.hand_landmarks:
                seen_sides = []
                best_scores: dict[str, float] = {}
                for cats, lms in zip(hres.handedness, hres.hand_landmarks):
                    if not cats:
                        continue
                    cat = cats[0]
                    side = (cat.category_name or "").lower()
                    score = float(cat.score) if cat.score is not None else 0.0
                    if side not in {"left", "right"} or score < min_hand_score:
                        continue
                    seen_sides.append(side)
                    if side in best_scores and score <= best_scores[side]:
                        continue
                    best_scores[side] = score
                    side_idx = 0 if side == "left" else 1
                    hand_present[i, side_idx] = True
                    hand_wrist_xy[i, side_idx, 0] = lms[0].x
                    hand_wrist_xy[i, side_idx, 1] = lms[0].y
                    z_vals = [pt.z for pt in lms if math.isfinite(pt.z)]
                    if z_vals:
                        hand_z_std_vals.append(float(np.std(z_vals)))
                    for pt in lms:
                        if not (0.0 <= pt.x <= 1.0 and 0.0 <= pt.y <= 1.0):
                            hand_oob_points += 1
                if len(seen_sides) == 2 and seen_sides[0] == seen_sides[1]:
                    dup_hand_frames += 1

                # Đối chiếu cổ tay của HandLandmarker với pose.left_wrist (4) và pose.right_wrist (5)
                if pose_oob[i, 4] and pose_oob[i, 5]:
                    plw = pose_xy[i, 4] * np.array([w, h])
                    prw = pose_xy[i, 5] * np.array([w, h])
                    for side_idx in (0, 1):
                        if not hand_present[i, side_idx]:
                            continue
                        hw = hand_wrist_xy[i, side_idx] * np.array([w, h])
                        d_left = float(np.linalg.norm(hw - plw))
                        d_right = float(np.linalg.norm(hw - prw))
                        if abs(d_left - d_right) > 10.0:
                            checked += 1
                            if side_idx == 0:
                                if d_left < d_right:
                                    match_anat += 1
                                else:
                                    match_swap += 1
                            else:
                                if d_right < d_left:
                                    match_anat += 1
                                else:
                                    match_swap += 1

    elapsed = time.perf_counter() - t0

    # Kiểm tra hiệu quả của fallback tâm vai theo trung vị clip khi một số khung thiếu vai
    both_sh = pose_strict[:, 0] & pose_strict[:, 1]
    any_hand = hand_present[:, 0] | hand_present[:, 1]
    hand_lost_due_to_missing_shoulders = int((any_hand & (~both_sh)).sum())

    temporal_metrics = None
    if compute_temporal:
        wrist_norm = np.zeros((n_frames, 2, 2), dtype=np.float32)
        wrist_msk = np.zeros((n_frames, 2), dtype=bool)
        med_anchor = (
            np.nanmedian(frame_anchor_px, axis=0)
            if np.any(np.isfinite(frame_scale_px))
            else np.array([w / 2.0, h / 2.0], dtype=np.float32)
        )
        med_scale = (
            float(np.nanmedian(frame_scale_px))
            if np.any(np.isfinite(frame_scale_px))
            else float(max(w, h) * 0.25)
        )
        for i in range(n_frames):
            anc = frame_anchor_px[i] if math.isfinite(float(frame_scale_px[i])) else med_anchor
            sc = float(frame_scale_px[i]) if math.isfinite(float(frame_scale_px[i])) else med_scale
            for s in (0, 1):
                if hand_present[i, s]:
                    wrist_norm[i, s, 0] = (hand_wrist_xy[i, s, 0] * w - anc[0]) / sc
                    wrist_norm[i, s, 1] = (hand_wrist_xy[i, s, 1] * h - anc[1]) / sc
                    wrist_msk[i, s] = True
        temporal_metrics = _evaluate_temporal_preservation(wrist_norm, wrist_msk, timestamps_ms)

    return {
        "video_id": video_id,
        "meaning": meaning,
        "ok": True,
        "n_frames": n_frames,
        "width": w,
        "height": h,
        "elapsed_s": elapsed,
        "pose_strict_rates": pose_strict.mean(axis=0).tolist(),
        "pose_oob_rates": pose_oob.mean(axis=0).tolist(),
        "shoulders_both_strict_rate": float(both_sh.mean()),
        "shoulders_both_oob_rate": float((pose_oob[:, 0] & pose_oob[:, 1]).mean()),
        "any_hand_rate": float(any_hand.mean()),
        "both_hands_rate": float((hand_present[:, 0] & hand_present[:, 1]).mean()),
        "mp_left_rate": float(hand_present[:, 0].mean()),
        "mp_right_rate": float(hand_present[:, 1].mean()),
        "any_hand_frames": int(any_hand.sum()),
        "hand_lost_due_to_missing_shoulders": hand_lost_due_to_missing_shoulders,
        "hand_oob_points": int(hand_oob_points),
        "dup_hand_frames": int(dup_hand_frames),
        "handedness_checked": int(checked),
        "handedness_match_anat": int(match_anat),
        "handedness_match_swap": int(match_swap),
        "median_shoulder_px": float(np.median(shoulder_px_vals)) if shoulder_px_vals else float("nan"),
        "mean_hand_z_std": float(np.mean(hand_z_std_vals)) if hand_z_std_vals else float("nan"),
        "temporal_metrics": temporal_metrics,
    }


def run_train_only_feature_study(
    project_root: Path | None = None,
    effective_rel_dir: Path = DEFAULT_EFFECTIVE_SPLIT_DIR,
    artifact_rel_dir: Path = DEFAULT_FEATURE_ARTIFACT_DIR,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Chạy khảo sát so sánh trên 30 clip đại diện effective Train (KHÔNG dùng Val/Test)."""
    root = resolve_project_root(project_root)
    eff_train_path = root / effective_rel_dir / "effective_train.csv"
    eff_train_df = pd.read_csv(eff_train_path, encoding="utf-8")
    sample_df = select_representative_train_sample(eff_train_df, clips_per_class=2)

    hand_task = str(root / EXPECTED_MEDIAPIPE_ASSETS["hand_landmarker.task"]["relative_path"])
    pose_task = str(root / EXPECTED_MEDIAPIPE_ASSETS["pose_landmarker_lite.task"]["relative_path"])

    configs = [
        ("VIDEO_max640_conf0.5", "VIDEO", "letterbox_max_side", 640, 0.5, True),
        ("VIDEO_max640_conf0.3", "VIDEO", "letterbox_max_side", 640, 0.3, False),
        ("VIDEO_native_conf0.5", "VIDEO", "none", None, 0.5, False),
        ("IMAGE_max640_conf0.5", "IMAGE", "letterbox_max_side", 640, 0.5, False),
    ]

    comparison: dict[str, Any] = {}
    temporal_summary: dict[str, Any] = {}

    for cname, mode, rmode, maxs, conf, do_temp in configs:
        wall_t0 = time.perf_counter()
        tasks = [
            (
                str(root / str(row.relative_path)),
                str(row.video_id),
                str(row.meaning),
                hand_task,
                pose_task,
                mode,
                rmode,
                maxs,
                conf,
                0.5,
                0.5,
                do_temp,
            )
            for row in sample_df.itertuples(index=False)
        ]
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            clip_results = list(pool.map(_probe_single_clip_worker, tasks))
        wall_elapsed = time.perf_counter() - wall_t0

        ok_res = [r for r in clip_results if r["ok"]]
        total_frames = sum(r["n_frames"] for r in ok_res)
        sum_cpu_s = sum(r["elapsed_s"] for r in ok_res)
        ps_mean = np.mean([r["pose_strict_rates"] for r in ok_res], axis=0)
        po_mean = np.mean([r["pose_oob_rates"] for r in ok_res], axis=0)
        tot_checked = sum(r["handedness_checked"] for r in ok_res)
        tot_anat = sum(r["handedness_match_anat"] for r in ok_res)
        tot_swap = sum(r["handedness_match_swap"] for r in ok_res)
        sh_pxs = [r["median_shoulder_px"] for r in ok_res if math.isfinite(r["median_shoulder_px"])]

        comparison[cname] = {
            "clips_evaluated": len(ok_res),
            "total_frames": int(total_frames),
            "wall_time_s": round(wall_elapsed, 2),
            "sum_worker_time_s": round(sum_cpu_s, 2),
            "effective_fps_throughput": round(total_frames / max(1e-6, wall_elapsed), 2),
            "shoulders_both_strict_mean": round(float(np.mean([r["shoulders_both_strict_rate"] for r in ok_res])), 4),
            "shoulders_both_strict_min": round(float(np.min([r["shoulders_both_strict_rate"] for r in ok_res])), 4),
            "shoulders_both_oob_mean": round(float(np.mean([r["shoulders_both_oob_rate"] for r in ok_res])), 4),
            "pose_strict_by_name": {n: round(float(v), 4) for n, v in zip(POSE_NAMES, ps_mean)},
            "pose_oob_by_name": {n: round(float(v), 4) for n, v in zip(POSE_NAMES, po_mean)},
            "any_hand_rate_mean": round(float(np.mean([r["any_hand_rate"] for r in ok_res])), 4),
            "any_hand_rate_min": round(float(np.min([r["any_hand_rate"] for r in ok_res])), 4),
            "both_hands_rate_mean": round(float(np.mean([r["both_hands_rate"] for r in ok_res])), 4),
            "mp_left_hand_rate_mean": round(float(np.mean([r["mp_left_rate"] for r in ok_res])), 4),
            "mp_right_hand_rate_mean": round(float(np.mean([r["mp_right_rate"] for r in ok_res])), 4),
            "min_any_hand_frames_in_clip": int(min(r["any_hand_frames"] for r in ok_res)),
            "clips_lt_2_hand_frames": [
                {"video_id": r["video_id"], "meaning": r["meaning"], "any_hand_frames": r["any_hand_frames"]}
                for r in ok_res
                if r["any_hand_frames"] < 2
            ],
            "hand_frames_lost_if_no_shoulder_fallback": int(
                sum(r["hand_lost_due_to_missing_shoulders"] for r in ok_res)
            ),
            "hand_oob_landmark_points": int(sum(r["hand_oob_points"] for r in ok_res)),
            "duplicate_handedness_frames": int(sum(r["dup_hand_frames"] for r in ok_res)),
            "handedness_checked_instances": int(tot_checked),
            "handedness_matches_anatomical_pose_wrist": int(tot_anat),
            "handedness_swapped_vs_anatomical_pose_wrist": int(tot_swap),
            "handedness_swapped_ratio": round(tot_swap / max(1, tot_checked), 4),
            "shoulder_px_min_median_max": [
                round(float(np.min(sh_pxs)), 1),
                round(float(np.median(sh_pxs)), 1),
                round(float(np.max(sh_pxs)), 1),
            ]
            if sh_pxs
            else None,
        }

        if do_temp:
            for t_str in ("16", "24", "32", "48"):
                ratios = [
                    r["temporal_metrics"][t_str]["path_preservation_ratio"]
                    for r in ok_res
                    if r["temporal_metrics"] is not None
                ]
                vratios = [
                    r["temporal_metrics"][t_str]["valid_hand_frame_ratio"]
                    for r in ok_res
                    if r["temporal_metrics"] is not None
                ]
                min_vf = min(
                    r["temporal_metrics"][t_str]["valid_hand_frames"]
                    for r in ok_res
                    if r["temporal_metrics"] is not None
                )
                temporal_summary[f"T={t_str}"] = {
                    "mean_path_preservation_ratio": round(float(np.mean(ratios)), 4),
                    "p10_path_preservation_ratio": round(float(np.percentile(ratios, 10)), 4),
                    "mean_valid_hand_frame_ratio": round(float(np.mean(vratios)), 4),
                    "min_valid_hand_frames_across_30_clips": int(min_vf),
                }

    report = {
        "phase": "Phase 04: Feature Extraction - Vocabulary (Train-Only Study)",
        "data_scope": "Strictly effective Train sample (0 Val clips, 0 Test clips, NO model training).",
        "sample_profile": {
            "num_clips": int(len(sample_df)),
            "num_classes": int(sample_df["meaning"].nunique()),
            "num_signers": int(sample_df["signer_id"].nunique()),
            "codecs": {str(k): int(v) for k, v in sample_df["fourcc"].value_counts().items()},
            "fps_values": sorted(float(x) for x in sample_df["fps"].unique()),
            "portrait_clips": int((sample_df["height"] > sample_df["width"]).sum()),
            "landscape_or_square_clips": int((sample_df["width"] >= sample_df["height"]).sum()),
            "decoded_frames_min_median_max": [
                int(sample_df["decoded_frame_count"].min()),
                int(sample_df["decoded_frame_count"].median()),
                int(sample_df["decoded_frame_count"].max()),
            ],
            "sample_video_ids": sample_df["video_id"].astype(str).tolist(),
        },
        "detector_and_resolution_comparison": comparison,
        "temporal_length_comparison_on_VIDEO_max640_conf0.5": temporal_summary,
    }

    artifact_dir = root / artifact_rel_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / "train_feature_study.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Khảo sát đặc trưng trên 30 clip đại diện effective Train.")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rep = run_train_only_feature_study(project_root=args.project_root, max_workers=args.workers)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
