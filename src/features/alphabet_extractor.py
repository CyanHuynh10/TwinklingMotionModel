"""Pipeline trích xuất đặc trưng cố định (frozen) cho 359 clip hiệu dụng Alphabet (Phase 04).

Nguyên tắc chống rò rỉ dữ liệu & tái lập:
1. Chỉ thực thi sau khi `configs/alphabet_feature_config.json` đã khóa (`FROZEN_BEFORE_VAL_TEST_EXTRACTION`)
   từ khảo sát thuần Train (`src.features.alphabet_train_study`). Xác minh `config_sha256` và SHA-256
   tệp `models/mediapipe/hand_landmarker.task` trước khi xử lý bất kỳ split nào.
2. Tái sử dụng nguyên trạng bộ giải mã RGB không flip của Phase 03 (`decode_alphabet_rgb_clip`)
   và hàm trích đặc trưng một khung hình của hợp đồng runtime (`extract_alphabet_features_from_landmarks`).
3. Trích xuất độc lập theo thứ tự `train` (179) -> `val` (90) -> `test` (90) bằng cùng cấu hình bất biến;
   tuyệt đối không thay đổi tham số hay loại âm thầm bất kỳ clip nào dựa trên kết quả Val/Test.
4. Giữ đủ 359 clip trong manifest và mảng đặc trưng cục bộ (`data/processed/alphabet/features/`),
   đi kèm mặt nạ `frame_valid_mask`, trạng thái, lý do lỗi và bảng độ phủ 22 lớp x 4 signer/split/2-fold LOGO.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
import time
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np
import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root
from src.features.alphabet_runtime_contract import (
    ALPHABET_FEATURE_DIM,
    ALPHABET_FEATURE_NAMES,
    HANDEDNESS_TO_ID,
    SingleFrameFeatureResult,
    extract_alphabet_features_from_landmarks,
    mediapipe_result_to_hand_records,
    verify_hand_landmarker_asset,
)
from src.features.alphabet_train_study import (
    DEFAULT_ALPHABET_FEATURE_ARTIFACT_DIR,
    DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
    DEFAULT_ALPHABET_PROCESSED_FEATURE_DIR,
    AlphabetFeatureConfig,
    compute_alphabet_config_sha256,
)
from src.preprocessing.alphabet_split import (
    DEFAULT_CONFIG_PATH as ALPHABET_LABEL_MAPPING_PATH,
    DEFAULT_SPLIT_DIR as ALPHABET_SPLIT_DIR,
    EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
)
from src.preprocessing.alphabet_video_pipeline import (
    decode_alphabet_rgb_clip,
    select_static_window_indices,
)

_EXT_LANDMARKER = None
_EXT_PROJECT_ROOT: Path | None = None
_EXT_CFG_DICT: dict[str, Any] | None = None


def _init_extract_worker(model_path_str: str, project_root_str: str, cfg_dict: dict[str, Any]) -> None:
    global _EXT_LANDMARKER, _EXT_PROJECT_ROOT, _EXT_CFG_DICT
    _EXT_PROJECT_ROOT = Path(project_root_str)
    _EXT_CFG_DICT = cfg_dict
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path_str),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=int(cfg_dict["num_hands"]),
        min_hand_detection_confidence=float(cfg_dict["min_hand_detection_confidence"]),
        min_hand_presence_confidence=float(cfg_dict["min_hand_presence_confidence"]),
    )
    _EXT_LANDMARKER = vision.HandLandmarker.create_from_options(options)


def load_and_verify_frozen_alphabet_config(
    project_root: Path,
    feature_config_rel_path: Path = DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
) -> tuple[AlphabetFeatureConfig, dict[str, Any], dict[str, Any]]:
    """Đọc và xác minh cấu hình Alphabet đã khóa trước khi chạy trích xuất Val/Test."""
    cfg_path = project_root / feature_config_rel_path
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Chưa tìm thấy cấu hình đã khóa: {feature_config_rel_path.as_posix()}. "
            "Cần chạy src.features.alphabet_train_study trước."
        )
    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    if doc.get("status") != "FROZEN_BEFORE_VAL_TEST_EXTRACTION":
        raise ValueError(f"Trạng thái cấu hình không hợp lệ để trích xuất: {doc.get('status')}")

    params = dict(doc["parameters"])
    cfg = AlphabetFeatureConfig(**params)
    expected_sha = compute_alphabet_config_sha256(cfg)
    if doc.get("config_sha256") != expected_sha:
        raise ValueError(
            f"config_sha256 không khớp ({doc.get('config_sha256')} != {expected_sha}); dừng trích xuất."
        )

    asset_info = verify_hand_landmarker_asset(project_root)
    if not asset_info["verified"]:
        raise RuntimeError(f"Tài sản MediaPipe hand_landmarker.task không khớp checksum: {asset_info}")
    if doc.get("mediapipe_asset", {}).get("sha256") != asset_info["sha256"]:
        raise ValueError("SHA-256 hand_landmarker.task trên đĩa khác bản đã khóa trong config.")

    return cfg, doc, asset_info


def select_clip_static_frames(
    valid_records: list[tuple[int, SingleFrameFeatureResult]],
    window_start: int,
    window_end: int,
    k_frames: int,
    policy: str,
) -> list[tuple[int, SingleFrameFeatureResult]]:
    """Chọn tất định tối đa K khung hình hợp lệ trong cửa sổ tĩnh [window_start, window_end]."""
    if not valid_records:
        return []
    if len(valid_records) <= k_frames:
        return sorted(valid_records, key=lambda item: item[0])

    center = 0.5 * (float(window_start) + float(window_end))
    if policy == "middle_medoid_stable_valid":
        # Dùng tọa độ 2D chuẩn hóa của 20 điểm ngoài cổ tay (40 chiều đầu tiên) để tính medoid ổn định
        coords = np.stack([rec.normalized_landmarks_2d[1:, :].reshape(-1) for _, rec in valid_records], axis=0).astype(np.float64)
        median_pose = np.median(coords, axis=0)
        dists = np.linalg.norm(coords - median_pose[None, :], axis=1)
        ranked = sorted(
            range(len(valid_records)),
            key=lambda i: (float(dists[i]), abs(float(valid_records[i][0]) - center), int(valid_records[i][0])),
        )
        chosen_idx = sorted(ranked[:k_frames], key=lambda i: valid_records[i][0])
        return [valid_records[i] for i in chosen_idx]

    if policy == "middle_uniform_valid":
        pos = np.unique(np.linspace(0, len(valid_records) - 1, k_frames).round().astype(int))
        return [valid_records[int(i)] for i in pos]

    raise ValueError(f"Chính sách chọn khung hình không hỗ trợ trong extractor cố định: {policy}")


def extract_single_alphabet_clip(
    clip_row: dict[str, Any],
    config: AlphabetFeatureConfig,
    landmarker: Any,
    project_root: Path,
) -> dict[str, Any]:
    """Trích xuất đặc trưng tĩnh (tối đa K khung hình) cho 1 clip Alphabet từ raw RGB MP4."""
    k_slots = int(config.frames_per_clip_k)
    rel_path = str(clip_row["relative_path"])
    video_path = project_root / rel_path

    # Mảng đầu ra cố định cho 1 clip
    features = np.zeros((k_slots, ALPHABET_FEATURE_DIM), dtype=np.float32)
    frame_valid_mask = np.zeros((k_slots,), dtype=bool)
    overlay_landmarks_3d = np.zeros((k_slots, 21, 3), dtype=np.float32)
    normalized_landmarks_2d = np.zeros((k_slots, 21, 2), dtype=np.float32)
    selected_frame_indices = np.full((k_slots,), -1, dtype=np.int32)
    selected_timestamps_ms = np.full((k_slots,), np.nan, dtype=np.float64)
    selected_handedness_id = np.full((k_slots,), HANDEDNESS_TO_ID["none"], dtype=np.int8)
    selected_handedness_score = np.full((k_slots,), np.nan, dtype=np.float32)
    selected_scale_px = np.full((k_slots,), np.nan, dtype=np.float32)
    selected_multi_hand_flag = np.zeros((k_slots,), dtype=bool)
    selected_multi_hand_ambiguous = np.zeros((k_slots,), dtype=bool)

    dec = decode_alphabet_rgb_clip(video_path, display_relative_path=rel_path)
    if not dec.ok or dec.frames is None or dec.decoded_frame_count <= 0:
        return {
            "meta": {
                "clip_id": str(clip_row["clip_id"]),
                "source_manifest_index": int(clip_row.get("source_manifest_index", -1)),
                "split": str(clip_row["split"]),
                "signer_group": str(clip_row["signer_group"]),
                "session": str(clip_row["session"]),
                "take_num": int(clip_row["take_num"]),
                "val_fold": int(clip_row["train_cv_fold"]) if pd.notna(clip_row.get("train_cv_fold")) else -1,
                "label_code": str(clip_row["label_code"]),
                "label_utf8": str(clip_row["label_utf8"]),
                "source_label_id": int(clip_row["source_label_id"]),
                "effective_label_id": int(clip_row["effective_label_id"]),
                "phase03_qa_flag": str(clip_row.get("qa_flag", "")),
                "is_phase03_detection_qa_4": str(clip_row["clip_id"]) in EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
                "relative_path": rel_path,
                "decoded_frames": 0,
                "width": 0,
                "height": 0,
                "window_start_idx": -1,
                "window_end_idx": -1,
                "window_frames_total": 0,
                "window_frames_detected": 0,
                "window_frames_valid": 0,
                "window_frames_no_hand": 0,
                "window_frames_invalid_geometry": 0,
                "window_frames_multi_hand": 0,
                "window_frames_multi_hand_ambiguous": 0,
                "window_frames_out_of_0_1_bounds": 0,
                "window_handedness_left": 0,
                "window_handedness_right": 0,
                "window_handedness_unknown": 0,
                "selected_valid_frames": 0,
                "target_k_frames": k_slots,
                "clip_valid": False,
                "clip_full_k": False,
                "clip_status": "decode_failed",
                "failure_reason": dec.error_code or "DECODE_FAILED",
                "selected_frame_indices_json": "[]",
            },
            "arrays": {
                "features": features,
                "frame_valid_mask": frame_valid_mask,
                "overlay_landmarks_3d": overlay_landmarks_3d,
                "normalized_landmarks_2d": normalized_landmarks_2d,
                "selected_frame_indices": selected_frame_indices,
                "selected_timestamps_ms": selected_timestamps_ms,
                "selected_handedness_id": selected_handedness_id,
                "selected_handedness_score": selected_handedness_score,
                "selected_scale_px": selected_scale_px,
                "selected_multi_hand_flag": selected_multi_hand_flag,
                "selected_multi_hand_ambiguous": selected_multi_hand_ambiguous,
            },
        }

    frames = dec.frames
    timestamps = dec.timestamps_ms
    n_frames, height, width, _ = frames.shape
    window_indices, _ = select_static_window_indices(
        num_frames=n_frames,
        window_start_frac=float(config.static_window_start_frac),
        window_end_frac=float(config.static_window_end_frac),
        max_frames_per_clip=None,
        strategy="middle_uniform",
    )
    win_start = int(window_indices[0])
    win_end = int(window_indices[-1])

    valid_records: list[tuple[int, SingleFrameFeatureResult]] = []
    win_detected = 0
    win_no_hand = 0
    win_invalid_geom = 0
    win_multi = 0
    win_multi_ambig = 0
    win_oob = 0
    win_left = 0
    win_right = 0
    win_unk = 0
    first_geom_error: str | None = None

    for f_idx_raw in window_indices:
        f_idx = int(f_idx_raw)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[f_idx])
        mp_res = landmarker.detect(mp_img)
        hand_records = mediapipe_result_to_hand_records(mp_res)
        sf = extract_alphabet_features_from_landmarks(
            hand_records,
            image_width=width,
            image_height=height,
            min_hand_scale_px=float(config.min_hand_scale_px),
            min_hand_scale_ratio=float(config.min_hand_scale_ratio),
            bounds_margin=float(config.coordinate_bounds_margin),
            multi_hand_ambiguity_ratio=float(config.multi_hand_ambiguity_ratio),
            eps=float(config.epsilon),
        )
        if sf.detected_hands_count > 0:
            win_detected += 1
        if sf.multi_hand_flag:
            win_multi += 1
        if sf.multi_hand_ambiguous:
            win_multi_ambig += 1

        if sf.valid:
            valid_records.append((f_idx, sf))
            if not sf.in_frame_bounds:
                win_oob += 1
            if sf.handedness == "left":
                win_left += 1
            elif sf.handedness == "right":
                win_right += 1
            else:
                win_unk += 1
        elif sf.status == "no_hand":
            win_no_hand += 1
        else:
            win_invalid_geom += 1
            if first_geom_error is None:
                first_geom_error = sf.failure_reason

    selected = select_clip_static_frames(
        valid_records=valid_records,
        window_start=win_start,
        window_end=win_end,
        k_frames=k_slots,
        policy=str(config.static_selection_policy),
    )

    for slot_i, (f_idx, sf) in enumerate(selected):
        features[slot_i] = sf.feature_vector
        frame_valid_mask[slot_i] = True
        overlay_landmarks_3d[slot_i] = sf.raw_landmarks_norm_3d
        normalized_landmarks_2d[slot_i] = sf.normalized_landmarks_2d
        selected_frame_indices[slot_i] = int(f_idx)
        selected_timestamps_ms[slot_i] = float(timestamps[f_idx]) if timestamps is not None and f_idx < len(timestamps) else np.nan
        selected_handedness_id[slot_i] = int(HANDEDNESS_TO_ID.get(sf.handedness, HANDEDNESS_TO_ID["unknown"]))
        selected_handedness_score[slot_i] = float(sf.handedness_score) if sf.handedness_score is not None else np.nan
        selected_scale_px[slot_i] = float(sf.scale_px)
        selected_multi_hand_flag[slot_i] = bool(sf.multi_hand_flag)
        selected_multi_hand_ambiguous[slot_i] = bool(sf.multi_hand_ambiguous)

    n_sel = len(selected)
    clip_valid = n_sel >= int(config.min_valid_frames_per_clip)
    clip_full_k = n_sel == k_slots

    if clip_full_k:
        clip_status = "valid_full_k"
        failure_reason = ""
    elif clip_valid:
        clip_status = "valid_partial_k"
        failure_reason = f"INSUFFICIENT_VALID_FRAMES_BELOW_K({n_sel}/{k_slots})"
    else:
        clip_status = "no_valid_frames"
        if win_detected == 0:
            failure_reason = "NO_HAND_IN_STATIC_WINDOW"
        else:
            failure_reason = f"ALL_DETECTED_HANDS_INVALID_GEOMETRY({first_geom_error or 'UNKNOWN'})"

    raw_fold = clip_row.get("train_cv_fold", None)
    val_fold_int = int(raw_fold) if pd.notna(raw_fold) and str(raw_fold).strip() != "" else -1

    return {
        "meta": {
            "clip_id": str(clip_row["clip_id"]),
            "source_manifest_index": int(clip_row.get("source_manifest_index", -1)),
            "split": str(clip_row["split"]),
            "signer_group": str(clip_row["signer_group"]),
            "session": str(clip_row["session"]),
            "take_num": int(clip_row["take_num"]),
            "val_fold": val_fold_int,
            "label_code": str(clip_row["label_code"]),
            "label_utf8": str(clip_row["label_utf8"]),
            "source_label_id": int(clip_row["source_label_id"]),
            "effective_label_id": int(clip_row["effective_label_id"]),
            "phase03_qa_flag": str(clip_row.get("qa_flag", "")),
            "is_phase03_detection_qa_4": str(clip_row["clip_id"]) in EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
            "relative_path": rel_path,
            "decoded_frames": int(n_frames),
            "width": int(width),
            "height": int(height),
            "window_start_idx": win_start,
            "window_end_idx": win_end,
            "window_frames_total": int(len(window_indices)),
            "window_frames_detected": int(win_detected),
            "window_frames_valid": int(len(valid_records)),
            "window_frames_no_hand": int(win_no_hand),
            "window_frames_invalid_geometry": int(win_invalid_geom),
            "window_frames_multi_hand": int(win_multi),
            "window_frames_multi_hand_ambiguous": int(win_multi_ambig),
            "window_frames_out_of_0_1_bounds": int(win_oob),
            "window_handedness_left": int(win_left),
            "window_handedness_right": int(win_right),
            "window_handedness_unknown": int(win_unk),
            "selected_valid_frames": int(n_sel),
            "target_k_frames": k_slots,
            "clip_valid": bool(clip_valid),
            "clip_full_k": bool(clip_full_k),
            "clip_status": clip_status,
            "failure_reason": failure_reason,
            "selected_frame_indices_json": json.dumps([int(f_idx) for f_idx, _ in selected]),
        },
        "arrays": {
            "features": features,
            "frame_valid_mask": frame_valid_mask,
            "overlay_landmarks_3d": overlay_landmarks_3d,
            "normalized_landmarks_2d": normalized_landmarks_2d,
            "selected_frame_indices": selected_frame_indices,
            "selected_timestamps_ms": selected_timestamps_ms,
            "selected_handedness_id": selected_handedness_id,
            "selected_handedness_score": selected_handedness_score,
            "selected_scale_px": selected_scale_px,
            "selected_multi_hand_flag": selected_multi_hand_flag,
            "selected_multi_hand_ambiguous": selected_multi_hand_ambiguous,
        },
    }


def _worker_extract_clip(clip_row: dict[str, Any]) -> dict[str, Any]:
    assert _EXT_LANDMARKER is not None and _EXT_PROJECT_ROOT is not None and _EXT_CFG_DICT is not None
    cfg = AlphabetFeatureConfig(**_EXT_CFG_DICT)
    return extract_single_alphabet_clip(clip_row, cfg, _EXT_LANDMARKER, _EXT_PROJECT_ROOT)


def _run_split_extraction(
    split_name: str,
    split_df: pd.DataFrame,
    config: AlphabetFeatureConfig,
    model_path: Path,
    project_root: Path,
    out_npz_path: Path,
    num_workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    rows = split_df.to_dict(orient="records")
    results_by_id: dict[str, dict[str, Any]] = {}
    cfg_dict = asdict(config)

    if num_workers <= 1:
        _init_extract_worker(str(model_path), str(project_root), cfg_dict)
        for r in rows:
            res = _worker_extract_clip(r)
            results_by_id[str(res["meta"]["clip_id"])] = res
    else:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_extract_worker,
            initargs=(str(model_path), str(project_root), cfg_dict),
        ) as ex:
            futs = [ex.submit(_worker_extract_clip, r) for r in rows]
            for fut in as_completed(futs):
                res = fut.result()
                results_by_id[str(res["meta"]["clip_id"])] = res

    # Giữ đúng thứ tự tất định theo manifest nguồn
    ordered = [results_by_id[str(r["clip_id"])] for r in rows]

    meta_rows = [item["meta"] for item in ordered]
    n_clips = len(ordered)
    k_slots = int(config.frames_per_clip_k)

    clip_ids = np.asarray([m["clip_id"] for m in meta_rows], dtype="<U64")
    source_manifest_indices = np.asarray([m["source_manifest_index"] for m in meta_rows], dtype=np.int32)
    effective_label_ids = np.asarray([m["effective_label_id"] for m in meta_rows], dtype=np.int32)
    source_label_ids = np.asarray([m["source_label_id"] for m in meta_rows], dtype=np.int32)
    signer_groups = np.asarray([m["signer_group"] for m in meta_rows], dtype="<U16")
    val_folds = np.asarray([m["val_fold"] for m in meta_rows], dtype=np.int8)
    clip_valid_mask = np.asarray([m["clip_valid"] for m in meta_rows], dtype=bool)
    clip_full_k_mask = np.asarray([m["clip_full_k"] for m in meta_rows], dtype=bool)

    features = np.stack([item["arrays"]["features"] for item in ordered], axis=0)
    frame_valid_mask = np.stack([item["arrays"]["frame_valid_mask"] for item in ordered], axis=0)
    overlay_landmarks_3d = np.stack([item["arrays"]["overlay_landmarks_3d"] for item in ordered], axis=0)
    normalized_landmarks_2d = np.stack([item["arrays"]["normalized_landmarks_2d"] for item in ordered], axis=0)
    selected_frame_indices = np.stack([item["arrays"]["selected_frame_indices"] for item in ordered], axis=0)
    selected_timestamps_ms = np.stack([item["arrays"]["selected_timestamps_ms"] for item in ordered], axis=0)
    selected_handedness_id = np.stack([item["arrays"]["selected_handedness_id"] for item in ordered], axis=0)
    selected_handedness_score = np.stack([item["arrays"]["selected_handedness_score"] for item in ordered], axis=0)
    selected_scale_px = np.stack([item["arrays"]["selected_scale_px"] for item in ordered], axis=0)
    selected_multi_hand_flag = np.stack([item["arrays"]["selected_multi_hand_flag"] for item in ordered], axis=0)
    selected_multi_hand_ambiguous = np.stack([item["arrays"]["selected_multi_hand_ambiguous"] for item in ordered], axis=0)

    # Bảng phẳng cấp khung hình (chỉ chứa khung hợp lệ + trọng số 1 / n_valid_frames để cân bằng cấp clip)
    flat_rows: list[dict[str, Any]] = []
    flat_feat_list: list[np.ndarray] = []
    flat_clip_idx: list[int] = []
    flat_label_ids: list[int] = []
    flat_val_folds: list[int] = []
    flat_weights: list[float] = []

    for c_i, m in enumerate(meta_rows):
        n_v = int(m["selected_valid_frames"])
        if n_v <= 0:
            continue
        w_sample = 1.0 / float(n_v)
        for slot_i in range(k_slots):
            if not bool(frame_valid_mask[c_i, slot_i]):
                continue
            flat_feat_list.append(features[c_i, slot_i])
            flat_clip_idx.append(c_i)
            flat_label_ids.append(int(m["effective_label_id"]))
            flat_val_folds.append(int(m["val_fold"]))
            flat_weights.append(w_sample)
            flat_rows.append(
                {
                    "split": split_name,
                    "clip_index_in_split": c_i,
                    "clip_id": m["clip_id"],
                    "source_manifest_index": m["source_manifest_index"],
                    "signer_group": m["signer_group"],
                    "session": m["session"],
                    "val_fold": m["val_fold"],
                    "label_code": m["label_code"],
                    "label_utf8": m["label_utf8"],
                    "source_label_id": m["source_label_id"],
                    "effective_label_id": m["effective_label_id"],
                    "slot_index": slot_i,
                    "source_frame_index": int(selected_frame_indices[c_i, slot_i]),
                    "timestamp_ms": round(float(selected_timestamps_ms[c_i, slot_i]), 3)
                    if np.isfinite(selected_timestamps_ms[c_i, slot_i])
                    else None,
                    "handedness_id": int(selected_handedness_id[c_i, slot_i]),
                    "scale_px": round(float(selected_scale_px[c_i, slot_i]), 3),
                    "multi_hand_flag": bool(selected_multi_hand_flag[c_i, slot_i]),
                    "multi_hand_ambiguous": bool(selected_multi_hand_ambiguous[c_i, slot_i]),
                    "clip_valid_frames_count": n_v,
                    "sample_weight": round(w_sample, 8),
                }
            )

    flat_features = (
        np.stack(flat_feat_list, axis=0).astype(np.float32)
        if flat_feat_list
        else np.zeros((0, ALPHABET_FEATURE_DIM), dtype=np.float32)
    )

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        # Cấp clip (N_clips, K, ...) — giữ đủ toàn bộ clip kể cả clip 0 khung hợp lệ
        clip_ids=clip_ids,
        source_manifest_indices=source_manifest_indices,
        effective_label_ids=effective_label_ids,
        source_label_ids=source_label_ids,
        signer_groups=signer_groups,
        val_folds=val_folds,
        clip_valid_mask=clip_valid_mask,
        clip_full_k_mask=clip_full_k_mask,
        features=features,
        frame_valid_mask=frame_valid_mask,
        overlay_landmarks_3d=overlay_landmarks_3d,
        normalized_landmarks_2d=normalized_landmarks_2d,
        selected_frame_indices=selected_frame_indices,
        selected_timestamps_ms=selected_timestamps_ms,
        selected_handedness_id=selected_handedness_id,
        selected_handedness_score=selected_handedness_score,
        selected_scale_px=selected_scale_px,
        selected_multi_hand_flag=selected_multi_hand_flag,
        selected_multi_hand_ambiguous=selected_multi_hand_ambiguous,
        # Cấp khung hình hợp lệ phẳng (M_valid_frames, 119) — sẵn sàng cho Phase 05 kèm trọng số cân bằng clip
        flat_features=flat_features,
        flat_clip_index=np.asarray(flat_clip_idx, dtype=np.int32),
        flat_effective_label_ids=np.asarray(flat_label_ids, dtype=np.int32),
        flat_val_folds=np.asarray(flat_val_folds, dtype=np.int8),
        flat_sample_weights=np.asarray(flat_weights, dtype=np.float32),
        feature_names=np.asarray(ALPHABET_FEATURE_NAMES, dtype="<U64"),
        config_sha256=np.asarray([compute_alphabet_config_sha256(config)], dtype="<U64"),
    )

    completed_utc = datetime.now(timezone.utc).isoformat()
    elapsed_sec = round(time.perf_counter() - t0, 2)
    npz_sha = compute_sha256(out_npz_path)

    split_summary = {
        "split": split_name,
        "started_at_utc": started_utc,
        "completed_at_utc": completed_utc,
        "elapsed_seconds": elapsed_sec,
        "eligible_clips_total": n_clips,
        "valid_clips_ge1_frame": int(np.sum(clip_valid_mask)),
        "valid_clips_full_k": int(np.sum(clip_full_k_mask)),
        "valid_clips_partial_k": int(np.sum(clip_valid_mask & (~clip_full_k_mask))),
        "failed_clips_zero_valid_frames": int(np.sum(~clip_valid_mask)),
        "total_selected_valid_frames": int(flat_features.shape[0]),
        "clip_valid_rate": round(float(np.mean(clip_valid_mask)), 4) if n_clips > 0 else 0.0,
        "npz_relpath": out_npz_path.relative_to(project_root).as_posix(),
        "npz_size_bytes": int(out_npz_path.stat().st_size),
        "npz_sha256": npz_sha,
    }
    return meta_rows, flat_rows, split_summary


def build_coverage_table_22x4_and_folds(
    clip_manifest_df: pd.DataFrame,
    classes_ordered: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tạo bảng độ phủ 22 lớp x 4 signer / 3 splits / 2 LOGO folds trước & sau trích xuất."""
    rows: list[dict[str, Any]] = []
    blocked_items: list[dict[str, Any]] = []

    for eff_id, label_utf8 in enumerate(classes_ordered):
        sub = clip_manifest_df[clip_manifest_df["effective_label_id"] == eff_id]

        def _cnt(mask: pd.Series) -> tuple[int, int, int, int]:
            s = sub[mask]
            return (
                int(len(s)),
                int(s["clip_valid"].sum()),
                int(s["clip_full_k"].sum()),
                int(s["selected_valid_frames"].sum()),
            )

        tr_tot, tr_val, tr_fk, tr_fr = _cnt(sub["split"] == "train")
        k_tot, k_val, k_fk, k_fr = _cnt(sub["signer_group"] == "khoi")
        t_tot, t_val, t_fk, t_fr = _cnt(sub["signer_group"] == "tai")
        va_tot, va_val, va_fk, va_fr = _cnt(sub["split"] == "val")
        te_tot, te_val, te_fk, te_fr = _cnt(sub["split"] == "test")

        # 2-fold LOGO: Fold 0 (val=khoi, train=tai); Fold 1 (val=tai, train=khoi)
        fold0_ok = (k_val >= 1) and (t_val >= 1)
        fold1_ok = (t_val >= 1) and (k_val >= 1)
        all_splits_ok = (tr_val >= 1) and (va_val >= 1) and (te_val >= 1) and fold0_ok and fold1_ok

        if not all_splits_ok:
            blocked_items.append(
                {
                    "effective_label_id": eff_id,
                    "label_utf8": label_utf8,
                    "train_khoi_valid": k_val,
                    "train_tai_valid": t_val,
                    "val_vy_valid": va_val,
                    "test_hau_valid": te_val,
                }
            )

        rows.append(
            {
                "effective_label_id": eff_id,
                "label_utf8": label_utf8,
                "train_before": tr_tot,
                "train_valid_clips": tr_val,
                "train_full_k_clips": tr_fk,
                "train_valid_frames": tr_fr,
                "fold0_khoi_before": k_tot,
                "fold0_khoi_valid_clips": k_val,
                "fold0_khoi_valid_frames": k_fr,
                "fold1_tai_before": t_tot,
                "fold1_tai_valid_clips": t_val,
                "fold1_tai_valid_frames": t_fr,
                "val_vy_before": va_tot,
                "val_vy_valid_clips": va_val,
                "val_vy_full_k_clips": va_fk,
                "val_vy_valid_frames": va_fr,
                "test_hau_before": te_tot,
                "test_hau_valid_clips": te_val,
                "test_hau_full_k_clips": te_fk,
                "test_hau_valid_frames": te_fr,
                "total_before": int(len(sub)),
                "total_valid_clips": int(sub["clip_valid"].sum()),
                "total_valid_frames": int(sub["selected_valid_frames"].sum()),
                "coverage_gate_class_ok": bool(all_splits_ok),
            }
        )

    cov_df = pd.DataFrame(rows)
    gate_summary = {
        "coverage_gate_passed": len(blocked_items) == 0,
        "classes_total": len(classes_ordered),
        "classes_covered_train": int((cov_df["train_valid_clips"] >= 1).sum()),
        "classes_covered_fold0_khoi": int((cov_df["fold0_khoi_valid_clips"] >= 1).sum()),
        "classes_covered_fold1_tai": int((cov_df["fold1_tai_valid_clips"] >= 1).sum()),
        "classes_covered_val_vy": int((cov_df["val_vy_valid_clips"] >= 1).sum()),
        "classes_covered_test_hau": int((cov_df["test_hau_valid_clips"] >= 1).sum()),
        "min_valid_clips_per_class": {
            "train_total": int(cov_df["train_valid_clips"].min()),
            "fold0_khoi": int(cov_df["fold0_khoi_valid_clips"].min()),
            "fold1_tai": int(cov_df["fold1_tai_valid_clips"].min()),
            "val_vy": int(cov_df["val_vy_valid_clips"].min()),
            "test_hau": int(cov_df["test_hau_valid_clips"].min()),
        },
        "blocked_classes": blocked_items,
    }
    return cov_df, gate_summary


def extract_effective_alphabet_splits(
    project_root: Path | None = None,
    split_rel_dir: Path = ALPHABET_SPLIT_DIR,
    feature_config_rel_path: Path = DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
    processed_rel_dir: Path = DEFAULT_ALPHABET_PROCESSED_FEATURE_DIR,
    artifact_rel_dir: Path = DEFAULT_ALPHABET_FEATURE_ARTIFACT_DIR,
    num_workers: int = 4,
) -> dict[str, Any]:
    """Chạy trích xuất cố định cho toàn bộ 359 clip hiệu dụng (Train -> Val -> Test) theo config đã khóa."""
    root = resolve_project_root(project_root)
    cfg, cfg_doc, asset_info = load_and_verify_frozen_alphabet_config(root, feature_config_rel_path)
    model_path = root / asset_info["relative_path"]

    split_dir = root / split_rel_dir
    out_dir = root / processed_rel_dir
    art_dir = root / artifact_rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    # Đối chiếu chỉ số dòng gốc từ benchmark manifest 376 clip để giữ trọn vẹn lineage
    bench_df = pd.read_csv(split_dir / "alphabet_23_manifest.csv", encoding="utf-8")
    source_idx_map = {str(cid): int(idx) for idx, cid in enumerate(bench_df["clip_id"].tolist())}

    eff_manifest = pd.read_csv(split_dir / "effective_manifest.csv", encoding="utf-8")
    if len(eff_manifest) != 359:
        raise ValueError(f"Kỳ vọng 359 clip hiệu dụng, nhận {len(eff_manifest)}.")

    split_files = {
        "train": split_dir / "effective_train.csv",
        "val": split_dir / "effective_val.csv",
        "test": split_dir / "effective_test.csv",
    }
    expected_counts = {"train": 179, "val": 90, "test": 90}

    all_clip_meta: list[dict[str, Any]] = []
    all_flat_rows: list[dict[str, Any]] = []
    split_summaries: dict[str, Any] = {}

    for sp_name in ("train", "val", "test"):
        sp_df = pd.read_csv(split_files[sp_name], encoding="utf-8")
        if len(sp_df) != expected_counts[sp_name]:
            raise ValueError(f"Split {sp_name} kỳ vọng {expected_counts[sp_name]} clip, nhận {len(sp_df)}.")
        sp_df["source_manifest_index"] = [source_idx_map[str(c)] for c in sp_df["clip_id"]]
        meta_rows, flat_rows, sp_sum = _run_split_extraction(
            split_name=sp_name,
            split_df=sp_df,
            config=cfg,
            model_path=model_path,
            project_root=root,
            out_npz_path=out_dir / f"{sp_name}_features.npz",
            num_workers=num_workers,
        )
        all_clip_meta.extend(meta_rows)
        all_flat_rows.extend(flat_rows)
        split_summaries[sp_name] = sp_sum

    # Kiểm tra lại config không bị thay đổi sau khi trích Val/Test
    cfg_after_doc = json.loads((root / feature_config_rel_path).read_text(encoding="utf-8"))
    if cfg_after_doc.get("config_sha256") != cfg_doc.get("config_sha256"):
        raise RuntimeError("Cấu hình bị biến đổi trong quá trình trích xuất!")

    clip_df = pd.DataFrame(all_clip_meta)
    flat_df = pd.DataFrame(all_flat_rows)

    clip_manifest_path = out_dir / "effective_clip_manifest_features.csv"
    frame_manifest_path = out_dir / "effective_frame_samples_manifest.csv"
    clip_df.to_csv(clip_manifest_path, index=False, encoding="utf-8")
    flat_df.to_csv(frame_manifest_path, index=False, encoding="utf-8")

    mapping_doc = json.loads((root / ALPHABET_LABEL_MAPPING_PATH).read_text(encoding="utf-8"))
    cov_df, gate_summary = build_coverage_table_22x4_and_folds(clip_df, list(mapping_doc["classes"]))
    cov_csv_path = art_dir / "coverage_22x4_and_folds.csv"
    cov_df.to_csv(cov_csv_path, index=False, encoding="utf-8")

    # Tóm tắt chi tiết 4 clip QA Train + mọi clip không đủ K hoặc 0 khung ở cả 3 split
    qa4_detail = clip_df[clip_df["is_phase03_detection_qa_4"]].sort_values("clip_id").to_dict(orient="records")
    non_full_k_clips = clip_df[~clip_df["clip_full_k"]].sort_values(["split", "selected_valid_frames", "clip_id"]).to_dict(orient="records")
    failed_zero_clips = clip_df[~clip_df["clip_valid"]].sort_values(["split", "clip_id"]).to_dict(orient="records")

    summary = {
        "phase": "Phase 04: Feature Extraction - Alphabet (Full 359 Effective Clips)",
        "frozen_config_relpath": feature_config_rel_path.as_posix(),
        "frozen_config_sha256": cfg_doc["config_sha256"],
        "config_locked_at_utc": cfg_doc["locked_at_utc"],
        "config_unchanged_after_val_test": True,
        "lock_precedes_val_extraction": str(cfg_doc["locked_at_utc"]) <= str(split_summaries["val"]["started_at_utc"]),
        "lock_precedes_test_extraction": str(cfg_doc["locked_at_utc"]) <= str(split_summaries["test"]["started_at_utc"]),
        "mediapipe_asset_sha256": asset_info["sha256"],
        "benchmark_denominator_note": (
            "Benchmark 23 lớp / 376 clip và dữ liệu gốc giữ nguyên bất biến. "
            "Trích xuất thực hiện trên toàn bộ 359 clip hiệu dụng (22 lớp: 179 Train / 90 Val / 90 Test). "
            "Tỷ lệ phát hiện/độ phủ (coverage) là chỉ số kỹ thuật trích xuất đặc trưng, KHÔNG phải độ chính xác (accuracy) mô hình."
        ),
        "totals": {
            "effective_clips_total": int(len(clip_df)),
            "valid_clips_ge1_frame": int(clip_df["clip_valid"].sum()),
            "valid_clips_full_k": int(clip_df["clip_full_k"].sum()),
            "valid_clips_partial_k": int((clip_df["clip_valid"] & (~clip_df["clip_full_k"])).sum()),
            "failed_clips_zero_valid_frames": int((~clip_df["clip_valid"]).sum()),
            "total_selected_valid_frames": int(len(flat_df)),
            "window_multi_hand_frames_total": int(clip_df["window_frames_multi_hand"].sum()),
            "window_multi_hand_ambiguous_frames_total": int(clip_df["window_frames_multi_hand_ambiguous"].sum()),
            "window_invalid_geometry_frames_total": int(clip_df["window_frames_invalid_geometry"].sum()),
        },
        "splits": split_summaries,
        "coverage_gate": gate_summary,
        "phase03_4_detection_qa_clips_detail": qa4_detail,
        "all_failed_zero_valid_clips": failed_zero_clips,
        "all_non_full_k_clips_count": len(non_full_k_clips),
        "all_non_full_k_clips": non_full_k_clips,
        "abstention_and_evaluation_policy_for_phase05_06": {
            "train_policy": (
                "Clip Train có 0 khung hợp lệ (frame_valid_mask toàn False) vẫn giữ trong manifest nhưng không "
                "đưa vector 0 giả vào bộ fit classifier; mọi clip Train có >=1 khung hợp lệ đều dùng trọng số "
                "sample_weight = 1 / selected_valid_frames để cân bằng cấp clip."
            ),
            "val_test_policy": (
                "Không loại âm thầm clip Val/Test thiếu tay khỏi mẫu số đánh giá. Báo đồng thời: "
                "(1) End-to-end metrics trên đủ mẫu số 90 Val / 90 Test (clip 0 khung hợp lệ -> abstain 'Chưa xác định', "
                "KHÔNG tính là dự đoán đúng), và (2) Conditional metrics trên tập con clip có >=1 khung hợp lệ."
            ),
        },
        "output_artifacts_checksums": {
            clip_manifest_path.relative_to(root).as_posix(): {
                "size_bytes": int(clip_manifest_path.stat().st_size),
                "sha256": compute_sha256(clip_manifest_path),
            },
            frame_manifest_path.relative_to(root).as_posix(): {
                "size_bytes": int(frame_manifest_path.stat().st_size),
                "sha256": compute_sha256(frame_manifest_path),
            },
            cov_csv_path.relative_to(root).as_posix(): {
                "size_bytes": int(cov_csv_path.stat().st_size),
                "sha256": compute_sha256(cov_csv_path),
            },
            **{
                split_summaries[sp]["npz_relpath"]: {
                    "size_bytes": split_summaries[sp]["npz_size_bytes"],
                    "sha256": split_summaries[sp]["npz_sha256"],
                }
                for sp in ("train", "val", "test")
            },
        },
    }

    qa_summary_path = art_dir / "extraction_qa_summary.json"
    qa_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất đặc trưng Alphabet cố định trên toàn bộ 359 clip hiệu dụng (Phase 04)."
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    out = extract_effective_alphabet_splits(project_root=args.project_root, num_workers=args.workers)
    print(
        json.dumps(
            {
                "frozen_config_sha256": out["frozen_config_sha256"],
                "lock_precedes_val": out["lock_precedes_val_extraction"],
                "lock_precedes_test": out["lock_precedes_test_extraction"],
                "totals": out["totals"],
                "coverage_gate": out["coverage_gate"],
                "splits": {
                    sp: {
                        "valid_ge1": d["valid_clips_ge1_frame"],
                        "valid_full_k": d["valid_clips_full_k"],
                        "failed_zero": d["failed_clips_zero_valid_frames"],
                        "frames": d["total_selected_valid_frames"],
                        "elapsed_s": d["elapsed_seconds"],
                    }
                    for sp, d in out["splits"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
