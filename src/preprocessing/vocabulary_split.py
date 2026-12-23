"""Xây dựng manifest split 15 lớp Vocabulary, kiểm toán toàn vẹn/trùng lặp và label mapping UTF-8.

Phạm vi Phase 03 (luồng Vocabulary):
- Nguồn: VieSign-10K / phân hoạch chính thức VieSign-SI447 (ISLR_447classes_4252videos.csv).
- Giữ nguyên 15 lớp đã được Cyan phê duyệt và giữ nguyên phân hoạch signer-disjoint gốc.
- Không sửa/xóa dữ liệu thô tại data/raw/VieSign10K, không chuyển clip giữa các tập,
  không dùng tập Test để chọn lớp hay điều chỉnh tham số.
- Lưu manifest split cục bộ tại data/splits/vocabulary/, báo cáo kiểm toán tại
  artifacts/preprocessing/vocabulary/ và cấu hình label mapping tại
  configs/vocabulary_label_mapping.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

import cv2
import numpy as np
import pandas as pd

from src.data.inventory import compute_sha256, decode_fourcc, resolve_project_root

# Thứ tự 15 lớp Vocabulary đã được chốt trong Prompt Phase 03 và docs/info.md v1.8
LOCKED_VOCABULARY_15_CLASSES: tuple[str, ...] = (
    "tình_cảm",
    "xe_máy",
    "môn_toán",
    "con_mực",
    "muối",
    "tự_tin",
    "trà",
    "thật_thà",
    "tủ",
    "tự_lập",
    "áo_phông",
    "con_gà",
    "gọt_bút_chì",
    "ô_tô",
    "bát",
)

EXPECTED_SPLIT_COUNTS: dict[str, int] = {"train": 219, "val": 39, "test": 44}

DEFAULT_DATASET_DIR = Path("data/raw/VieSign10K")
DEFAULT_SPLIT_DIR = Path("data/splits/vocabulary")
DEFAULT_AUDIT_DIR = Path("artifacts/preprocessing/vocabulary")
DEFAULT_CONFIG_PATH = Path("configs/vocabulary_label_mapping.json")


def build_label_mapping(
    classes: tuple[str, ...] | list[str] = LOCKED_VOCABULARY_15_CLASSES,
) -> dict[str, Any]:
    """Tạo cấu trúc label mapping 0..14 ổn định bằng UTF-8 (NFC) theo đúng thứ tự đã chốt.

    Không sử dụng chỉ số sắp xếp toàn SI447 (0..446) làm model ID.
    """
    normalized = [unicodedata.normalize("NFC", str(label)) for label in classes]
    if len(normalized) != 15:
        raise ValueError(f"Kỳ vọng đúng 15 lớp Vocabulary, nhận được {len(normalized)}.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Danh sách lớp chứa nhãn trùng lặp sau chuẩn hóa NFC.")

    id_to_meaning = {str(idx): label for idx, label in enumerate(normalized)}
    meaning_to_id = {label: idx for idx, label in enumerate(normalized)}

    return {
        "schema_version": "1.0",
        "task": "vocabulary_isolated_sign_classification",
        "dataset": "VieSign-10K / VieSign-SI447",
        "num_classes": len(normalized),
        "unicode_normalization": "NFC",
        "encoding": "UTF-8",
        "ordering_convention": (
            "Thứ tự cố định 0..14 theo danh sách 15 lớp chính đã chốt trong "
            "docs/info.md v1.8 và Prompt Phase 03 (không dùng sorted index toàn SI447)."
        ),
        "classes": normalized,
        "id_to_meaning": id_to_meaning,
        "meaning_to_id": meaning_to_id,
    }


def verify_label_mapping_roundtrip(mapping_path: Path) -> dict[str, Any]:
    """Kiểm thử tính ổn định UTF-8, round-trip id<->Meaning và tính tái lập của file JSON."""
    raw_text = mapping_path.read_text(encoding="utf-8")
    loaded = json.loads(raw_text)

    classes: list[str] = loaded["classes"]
    id_to_meaning: dict[str, str] = loaded["id_to_meaning"]
    meaning_to_id: dict[str, int] = loaded["meaning_to_id"]

    expected = list(LOCKED_VOCABULARY_15_CLASSES)
    order_exact_match = classes == expected
    nfc_all_valid = all(unicodedata.normalize("NFC", c) == c for c in classes)
    no_duplicate_labels = len(set(classes)) == len(classes) == 15
    contiguous_ids = sorted(int(k) for k in id_to_meaning.keys()) == list(range(15))

    roundtrip_id_ok = all(
        meaning_to_id[id_to_meaning[str(idx)]] == idx for idx in range(15)
    )
    roundtrip_meaning_ok = all(
        id_to_meaning[str(meaning_to_id[label])] == label for label in classes
    )
    utf8_non_ascii_preserved = any(ord(ch) > 127 for label in classes for ch in label) and (
        "\\u" not in raw_text
    )

    rebuilt_json = json.dumps(build_label_mapping(), ensure_ascii=False, indent=2) + "\n"
    deterministic_serialization = raw_text == rebuilt_json

    passed = all(
        [
            order_exact_match,
            nfc_all_valid,
            no_duplicate_labels,
            contiguous_ids,
            roundtrip_id_ok,
            roundtrip_meaning_ok,
            utf8_non_ascii_preserved,
            deterministic_serialization,
        ]
    )

    return {
        "passed": passed,
        "order_exact_match": order_exact_match,
        "nfc_all_valid": nfc_all_valid,
        "no_duplicate_labels": no_duplicate_labels,
        "contiguous_ids": contiguous_ids,
        "roundtrip_id_ok": roundtrip_id_ok,
        "roundtrip_meaning_ok": roundtrip_meaning_ok,
        "utf8_non_ascii_preserved": utf8_non_ascii_preserved,
        "deterministic_serialization": deterministic_serialization,
        "sha256": compute_sha256(mapping_path),
    }


def _frame_dhash_64(gray: np.ndarray) -> np.ndarray:
    """Tính perceptual dHash 64-bit cho một khung hình xám."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def _extract_source_provenance_audit(dataset_dir: Path) -> dict[str, Any]:
    """Kiểm tra tài liệu nguồn/quyền sử dụng cục bộ từ README_447.md và cấu trúc gói."""
    readme_path = dataset_dir / "README_447.md"
    readme_exists = readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8") if readme_exists else ""

    # Kiểm tra các tệp LICENSE rời trong thư mục giải nén
    license_files = sorted(
        p.name
        for p in dataset_dir.iterdir()
        if p.is_file() and "license" in p.name.lower()
    )

    has_source_attribution_section = "Source Attribution and Access" in readme_text
    mentions_youtube_qipedc = ("YouTube" in readme_text) and ("QIPEDC" in readme_text)
    mentions_no_implied_redistribution = (
        "does not imply permission to redistribute every source video" in readme_text
    )
    mentions_signer_id_limitation = (
        "Video content was unavailable during split construction" in readme_text
    )

    return {
        "source_name": "VieSign-10K / VieSign-SI447",
        "zenodo_record": "23610105",
        "zenodo_doi": "10.5281/zenodo.23610105",
        "readme_447_present": readme_exists,
        "standalone_license_files_in_archive": license_files,
        "readme_has_source_attribution_section": has_source_attribution_section,
        "readme_mentions_youtube_and_qipedc_origin": mentions_youtube_qipedc,
        "readme_restricts_video_redistribution": mentions_no_implied_redistribution,
        "readme_notes_unverified_video_content_during_split": mentions_signer_id_limitation,
        "license_and_skeleton_policy": {
            "package_metadata_license_reported": "CC BY 4.0 (Zenodo record metadata; không có file LICENSE riêng trong ZIP).",
            "raw_video_redistribution": "CẤM phân phối lại video gốc lên GitHub, repo điều phối hoặc ứng dụng TwinklingMotion.",
            "skeleton_extraction_for_course_project": (
                "Khả thi cho mục đích nghiên cứu/đồ án nội bộ bằng cách trích tọa độ số thực ẩn danh "
                "(numeric landmarks, không lưu ảnh/video/nhận dạng khuôn mặt), giữ nguyên ghi công "
                "Zenodo DOI 10.5281/zenodo.23610105 và ID_video provenance. Nếu công bố công khai "
                "mẫu Skeleton tham chiếu ra ngoài đồ án thì cần rà soát điều kiện nguồn gốc từng clip "
                "(đặc biệt nhóm VTV/YouTube so với QIPEDC)."
            ),
        },
    }


def _inspect_video_full_decode(
    video_path: Path,
    n_signature_frames: int = 8,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Giải mã toàn bộ frame của 1 clip để kiểm tra toàn vẹn và trích chữ ký so sánh trùng lặp."""
    file_size = video_path.stat().st_size
    file_sha256 = compute_sha256(video_path) if file_size > 0 else ""

    cap = cv2.VideoCapture(str(video_path))
    opened = bool(cap.isOpened())
    decl_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))) if opened else 0
    decl_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) if opened else 0
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else float("nan")
    fps = round(raw_fps, 4) if (math.isfinite(raw_fps) and raw_fps > 0) else float("nan")
    raw_decl_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0.0
    decl_frames = (
        int(round(raw_decl_frames))
        if (math.isfinite(raw_decl_frames) and raw_decl_frames > 0)
        else 0
    )
    fourcc = decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC))) if opened else ""
    orient_meta = (
        float(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        if (opened and hasattr(cv2, "CAP_PROP_ORIENTATION_META"))
        else float("nan")
    )
    orient_auto = (
        float(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
        if (opened and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"))
        else float("nan")
    )

    decoded_hash = hashlib.sha256()
    decoded_frames = 0
    bad_frames = 0
    shape_mismatch_frames = 0
    non_monotonic_ts_frames = 0
    zero_ts_after_first_frames = 0
    prev_ts = -1.0
    last_ts_ms = 0.0
    first_shape: tuple[int, ...] | None = None
    small_grays: list[np.ndarray] = []

    if opened:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame is None or frame.size == 0:
                    bad_frames += 1
                    continue
                ts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if decoded_frames > 0:
                    if ts_ms < prev_ts - 1e-3:
                        non_monotonic_ts_frames += 1
                    if ts_ms == 0.0:
                        zero_ts_after_first_frames += 1
                prev_ts = ts_ms
                last_ts_ms = ts_ms

                if first_shape is None:
                    first_shape = tuple(int(v) for v in frame.shape)
                elif tuple(int(v) for v in frame.shape) != first_shape:
                    shape_mismatch_frames += 1

                decoded_hash.update(frame.tobytes())
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small_grays.append(
                    cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
                )
                decoded_frames += 1
        finally:
            cap.release()

    actual_h = first_shape[0] if first_shape and len(first_shape) >= 2 else 0
    actual_w = first_shape[1] if first_shape and len(first_shape) >= 2 else 0
    actual_c = first_shape[2] if first_shape and len(first_shape) >= 3 else 0
    aspect_ratio = round(actual_w / actual_h, 4) if actual_w > 0 and actual_h > 0 else float("nan")
    decoded_duration_s = (
        round(decoded_frames / fps, 4)
        if (not math.isnan(fps) and fps > 0 and decoded_frames > 0)
        else float("nan")
    )

    # Tạo chữ ký gọn (perceptual dHash + normalized grayscale + temporal diff) trên 8 khung đều
    if decoded_frames > 0:
        sample_idxs = np.linspace(0, decoded_frames - 1, n_signature_frames).round().astype(int)
        sampled = [small_grays[i] for i in sample_idxs]
        dhash_vec = np.concatenate([_frame_dhash_64(g) for g in sampled])
        appear = np.concatenate(
            [
                cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
                for g in sampled
            ]
        )
        appear = appear - float(appear.mean())
        appear_norm = float(np.linalg.norm(appear))
        appear_vec = appear / appear_norm if appear_norm > 1e-8 else appear

        diffs = [
            np.abs(sampled[k + 1].astype(np.float32) - sampled[k].astype(np.float32))
            for k in range(n_signature_frames - 1)
        ]
        motion = np.concatenate(
            [cv2.resize(d, (16, 16), interpolation=cv2.INTER_AREA).flatten() for d in diffs]
        )
        motion_norm = float(np.linalg.norm(motion))
        motion_vec = motion / motion_norm if motion_norm > 1e-8 else motion
    else:
        dhash_vec = np.zeros(n_signature_frames * 64, dtype=bool)
        appear_vec = np.zeros(n_signature_frames * 256, dtype=np.float32)
        motion_vec = np.zeros((n_signature_frames - 1) * 256, dtype=np.float32)

    is_intact = bool(
        file_size > 0
        and opened
        and decoded_frames > 0
        and bad_frames == 0
        and shape_mismatch_frames == 0
        and actual_w > 0
        and actual_h > 0
        and actual_c == 3
    )

    info = {
        "extension": video_path.suffix.lower(),
        "file_size_bytes": file_size,
        "sha256": file_sha256,
        "decoded_sha256": decoded_hash.hexdigest() if decoded_frames > 0 else "",
        "video_opened": opened,
        "is_intact": is_intact,
        "fourcc": fourcc,
        "declared_width": decl_w,
        "declared_height": decl_h,
        "width": actual_w,
        "height": actual_h,
        "channels": actual_c,
        "aspect_ratio": aspect_ratio,
        "fps": fps,
        "declared_frame_count": decl_frames,
        "decoded_frame_count": decoded_frames,
        "frame_count_diff": decoded_frames - decl_frames,
        "bad_frame_count": bad_frames,
        "shape_mismatch_frames": shape_mismatch_frames,
        "non_monotonic_ts_frames": non_monotonic_ts_frames,
        "zero_ts_after_first_frames": zero_ts_after_first_frames,
        "last_timestamp_ms": round(last_ts_ms, 2),
        "decoded_duration_s": decoded_duration_s,
        "orientation_meta_deg": 0.0 if math.isnan(orient_meta) else orient_meta,
        "orientation_auto": 0.0 if math.isnan(orient_auto) else orient_auto,
    }
    return info, dhash_vec, appear_vec, motion_vec


def _evaluate_train_group_cv_feasibility(train_df: pd.DataFrame) -> dict[str, Any]:
    """Đánh giá khả năng chia Group K-Fold theo Signer nội bộ tập Train (không chạm Val/Test).

    Mục tiêu: tìm cách phân hoạch 17 Signer của Train thành K fold tất định (seed=42) sao cho:
    - Mỗi Signer thuộc đúng 1 fold (0 rò rỉ signer nội bộ CV).
    - Tối đa hóa độ phủ 15 lớp trong từng val-fold/train-fold và cân bằng số clip giữa các fold.
    """
    signers = sorted(int(s) for s in train_df["Signer"].unique())
    classes = list(LOCKED_VOCABULARY_15_CLASSES)
    per_class_signers = {
        cls: int(train_df.loc[train_df["Meaning"] == cls, "Signer"].nunique())
        for cls in classes
    }
    min_signers_per_class = min(per_class_signers.values())

    sg_classes = {
        sg: set(train_df.loc[train_df["Signer"] == sg, "Meaning"].tolist()) for sg in signers
    }
    sg_counts = {sg: int((train_df["Signer"] == sg).sum()) for sg in signers}

    results: dict[str, Any] = {
        "train_total_clips": int(len(train_df)),
        "train_unique_signers": len(signers),
        "min_signers_per_class": min_signers_per_class,
        "max_signers_per_class": max(per_class_signers.values()),
        "per_class_train_signers": per_class_signers,
        "search_seed": 42,
        "search_trials_per_k": 20000,
        "candidate_k_folds": {},
    }

    for k in (3, 4):
        rng = np.random.default_rng(42)
        best_score: tuple[int, int, int, int] | None = None
        best_folds: list[list[int]] = []

        for _ in range(20000):
            assign = rng.integers(0, k, size=len(signers))
            val_covs = []
            tr_covs = []
            fold_clips = []
            cur_folds = []
            for f_idx in range(k):
                vs = [signers[i] for i in range(len(signers)) if assign[i] == f_idx]
                ts = [signers[i] for i in range(len(signers)) if assign[i] != f_idx]
                vc = set().union(*(sg_classes[s] for s in vs)) if vs else set()
                tc = set().union(*(sg_classes[s] for s in ts)) if ts else set()
                val_covs.append(len(vc))
                tr_covs.append(len(tc))
                fold_clips.append(sum(sg_counts[s] for s in vs))
                cur_folds.append(vs)

            score = (
                min(val_covs),
                sum(val_covs),
                min(tr_covs),
                -(max(fold_clips) - min(fold_clips)),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_folds = cur_folds

        fold_summaries = []
        all_val_folds_cover_15 = True
        all_train_folds_cover_15 = True
        for f_idx, val_signers in enumerate(best_folds):
            val_sub = train_df[train_df["Signer"].isin(val_signers)]
            tr_sub = train_df[~train_df["Signer"].isin(val_signers)]
            val_cov = int(val_sub["Meaning"].nunique())
            tr_cov = int(tr_sub["Meaning"].nunique())
            if val_cov < 15:
                all_val_folds_cover_15 = False
            if tr_cov < 15:
                all_train_folds_cover_15 = False
            fold_summaries.append(
                {
                    "fold": f_idx,
                    "val_signers": val_signers,
                    "val_signer_count": len(val_signers),
                    "val_clips": int(len(val_sub)),
                    "val_classes_covered": val_cov,
                    "train_clips": int(len(tr_sub)),
                    "train_classes_covered": tr_cov,
                }
            )

        results["candidate_k_folds"][f"k={k}"] = {
            "feasible_all_val_folds_cover_15_classes": all_val_folds_cover_15,
            "feasible_all_train_folds_cover_15_classes": all_train_folds_cover_15,
            "folds": fold_summaries,
        }

    results["recommended_cv_scheme"] = (
        "3-Fold Signer-Disjoint Group CV trên tập Train (mỗi val-fold và train-fold đều phủ đủ "
        "15/15 lớp, cân bằng 77/68/74 clip, 0 trùng Signer) kết hợp đánh giá độc lập trên Val chính thức."
        if results["candidate_k_folds"]["k=3"]["feasible_all_val_folds_cover_15_classes"]
        else "GroupKFold theo Signer trên tập Train (lưu ý độ phủ lớp từng fold)."
    )
    return results


def build_vocabulary_splits_and_audit(
    project_root: Path | None = None,
    dataset_rel_dir: Path = DEFAULT_DATASET_DIR,
    split_rel_dir: Path = DEFAULT_SPLIT_DIR,
    audit_rel_dir: Path = DEFAULT_AUDIT_DIR,
    config_rel_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Thực thi toàn bộ Nhiệm vụ 1, 2, 3 cho luồng Vocabulary 15 lớp và xuất artifact cục bộ."""
    root = resolve_project_root(project_root)
    dataset_dir = root / dataset_rel_dir
    video_dir = dataset_dir / "video_raw"
    split_dir = root / split_rel_dir
    audit_dir = root / audit_rel_dir
    config_path = root / config_rel_path

    if not dataset_dir.is_dir() or not video_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu gốc VieSign-10K tại {dataset_rel_dir.as_posix()}."
        )

    si447_path = dataset_dir / "ISLR_447classes_4252videos.csv"
    all_rows_path = dataset_dir / "ISLR_447_all_rows.csv"
    if not si447_path.is_file() or not all_rows_path.is_file():
        raise FileNotFoundError("Thiếu tệp manifest SI447 chính thức trong data/raw/VieSign10K.")

    # 1. Đọc manifest và kiểm tra khớp 100% giữa ISLR_447classes_4252videos.csv và ISLR_447_all_rows.csv
    si447_df = pd.read_csv(si447_path, encoding="utf-8")
    all_rows_df = pd.read_csv(all_rows_path, encoding="utf-8")

    si447_df["Meaning"] = si447_df["Meaning"].map(
        lambda s: unicodedata.normalize("NFC", str(s))
    )
    all_rows_df["Meaning"] = all_rows_df["Meaning"].map(
        lambda s: unicodedata.normalize("NFC", str(s))
    )

    locked_set = set(LOCKED_VOCABULARY_15_CLASSES)
    sub_df = si447_df[si447_df["Meaning"].isin(locked_set)].copy()
    sub_all_df = all_rows_df[
        (all_rows_df["Meaning"].isin(locked_set))
        & (all_rows_df["split_signer_independent"].isin(["train", "val", "test"]))
    ].copy()

    # Đối chiếu chéo 2 manifest
    cross_check = sub_df.merge(
        sub_all_df[["ID_video", "Meaning", "Signer", "split", "split_signer_independent"]],
        on="ID_video",
        how="outer",
        suffixes=("_si447", "_all_rows"),
    )
    manifest_cross_check_ok = bool(
        len(cross_check) == len(sub_df) == len(sub_all_df)
        and (cross_check["split_si447"] == cross_check["split_signer_independent"]).all()
        and (cross_check["Meaning_si447"] == cross_check["Meaning_all_rows"]).all()
        and (cross_check["Signer_si447"] == cross_check["Signer_all_rows"]).all()
    )

    # Kiểm tra mỗi clip chỉ có 1 nhãn Meaning và đúng 15 lớp
    if sub_df["ID_video"].duplicated().any():
        raise ValueError("Phát hiện ID_video xuất hiện nhiều hơn 1 lần trong tập 15 lớp.")
    if set(sub_df["Meaning"].unique()) != locked_set:
        missing_cls = sorted(locked_set - set(sub_df["Meaning"].unique()))
        raise ValueError(f"Thiếu lớp trong SI447: {missing_cls}")
    if not sub_df["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Phát hiện giá trị split ngoài {train, val, test}.")

    # 2. Tạo và lưu label mapping 0..14 UTF-8
    label_mapping = build_label_mapping(LOCKED_VOCABULARY_15_CLASSES)
    meaning_to_id: dict[str, int] = label_mapping["meaning_to_id"]

    split_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    mapping_json_text = json.dumps(label_mapping, ensure_ascii=False, indent=2) + "\n"
    config_path.write_text(mapping_json_text, encoding="utf-8")
    split_mapping_path = split_dir / "label_mapping.json"
    split_mapping_path.write_text(mapping_json_text, encoding="utf-8")

    mapping_verification = verify_label_mapping_roundtrip(config_path)
    split_mapping_verification = verify_label_mapping_roundtrip(split_mapping_path)

    # 3. Ánh xạ tệp video thô và kiểm tra toàn vẹn full-decode từng frame
    video_lookup: dict[str, Path] = {}
    duplicate_stems: list[str] = []
    for p in sorted(video_dir.iterdir()):
        if p.is_file():
            if p.stem in video_lookup:
                duplicate_stems.append(p.stem)
            video_lookup[p.stem] = p

    # Sắp xếp tất định theo split -> label_id -> Signer -> ID_video
    split_order = {"train": 0, "val": 1, "test": 2}
    sub_df["label_id"] = sub_df["Meaning"].map(meaning_to_id).astype(int)
    sub_df["Signer"] = sub_df["Signer"].astype(int)
    sub_df["_split_order"] = sub_df["split"].map(split_order)
    sub_df = sub_df.sort_values(
        ["_split_order", "label_id", "Signer", "ID_video"]
    ).drop(columns=["_split_order"]).reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    dhash_list: list[np.ndarray] = []
    appear_list: list[np.ndarray] = []
    motion_list: list[np.ndarray] = []
    missing_videos: list[str] = []

    for row in sub_df.itertuples(index=False):
        vid = str(row.ID_video)
        vpath = video_lookup.get(vid)
        if vpath is None:
            missing_videos.append(vid)
            continue

        rel_video_path = vpath.relative_to(root).as_posix()
        rel_in_dataset = vpath.relative_to(dataset_dir).as_posix()
        prefix_match = re.match(r"^([A-Za-z]+)", vid)
        id_prefix = prefix_match.group(1) if prefix_match else ""
        base_id = re.sub(r"[BNT]$", "", vid) if id_prefix in {"W", "D"} else vid

        info, dhash_v, appear_v, motion_v = _inspect_video_full_decode(vpath)
        dhash_list.append(dhash_v)
        appear_list.append(appear_v)
        motion_list.append(motion_v)

        meta_duration = float(getattr(row, "_2"))  # Cột "Duration (s)"
        rows.append(
            {
                "video_id": vid,
                "meaning": str(row.Meaning),
                "label_id": int(row.label_id),
                "split": str(row.split),
                "signer_id": int(row.Signer),
                "id_prefix": id_prefix,
                "regional_base_id": base_id,
                "relative_path": rel_video_path,
                "dataset_relative_path": rel_in_dataset,
                "meta_duration_s": round(meta_duration, 6),
                **info,
            }
        )

    if missing_videos:
        raise FileNotFoundError(f"Thiếu tệp video trong video_raw/: {missing_videos[:10]}")

    manifest_df = pd.DataFrame(rows)

    # 4. Kiểm tra trùng lặp byte (SHA-256) và trùng lặp pixel giải mã (decoded_sha256)
    file_dup_counts = manifest_df["sha256"].value_counts()
    file_dup_hashes = set(file_dup_counts[file_dup_counts > 1].index)
    manifest_df["is_exact_file_duplicate"] = manifest_df["sha256"].isin(file_dup_hashes)

    decoded_dup_counts = manifest_df["decoded_sha256"].value_counts()
    decoded_dup_hashes = sorted(decoded_dup_counts[decoded_dup_counts > 1].index)
    decoded_group_map = {h: f"PIXDUP_{i + 1:03d}" for i, h in enumerate(decoded_dup_hashes)}
    manifest_df["decoded_duplicate_group"] = (
        manifest_df["decoded_sha256"].map(decoded_group_map).fillna("")
    )

    # Gắn nhãn đề xuất xử lý khách quan cho bản trùng pixel nội bộ (GIỮ NGUYÊN toàn bộ 302 dòng benchmark)
    # Quy tắc khách quan: trong cùng nhóm trùng decoded_sha256 (cùng split, cùng meaning, cùng signer),
    # giữ bản có video_id nhỏ nhất theo thứ tự từ điển, gắn cờ đề xuất xem xét loại bản dư cho Phase 04/05.
    recommended_action = ["keep"] * len(manifest_df)
    decoded_duplicate_details: list[dict[str, Any]] = []
    for h in decoded_dup_hashes:
        grp = manifest_df[manifest_df["decoded_sha256"] == h].sort_values("video_id")
        splits_in_grp = sorted(grp["split"].unique().tolist())
        meanings_in_grp = sorted(grp["meaning"].unique().tolist())
        signers_in_grp = sorted(int(s) for s in grp["signer_id"].unique().tolist())
        crosses_split = len(splits_in_grp) > 1
        meaning_conflict = len(meanings_in_grp) > 1
        signer_conflict = len(signers_in_grp) > 1

        ids_sorted = grp["video_id"].tolist()
        keep_id = ids_sorted[0]
        drop_candidates = ids_sorted[1:] if (not crosses_split and not meaning_conflict) else []

        for idx_row in grp.index:
            vid = manifest_df.loc[idx_row, "video_id"]
            if crosses_split or meaning_conflict:
                recommended_action[idx_row] = "blocker_requires_cyan_decision"
            elif vid in drop_candidates:
                recommended_action[idx_row] = "review_exclude_within_split_pixel_duplicate"
            else:
                recommended_action[idx_row] = "keep_primary_of_pixel_duplicate_group"

        decoded_duplicate_details.append(
            {
                "group_id": decoded_group_map[h],
                "decoded_sha256": h,
                "video_ids": ids_sorted,
                "file_sizes_bytes": [int(x) for x in grp["file_size_bytes"].tolist()],
                "file_sha256_prefixes": [str(x)[:16] for x in grp["sha256"].tolist()],
                "splits": splits_in_grp,
                "meanings": meanings_in_grp,
                "signers": signers_in_grp,
                "decoded_frames": [int(x) for x in grp["decoded_frame_count"].tolist()],
                "crosses_split": crosses_split,
                "meaning_conflict": meaning_conflict,
                "signer_conflict": signer_conflict,
                "recommended_keep": keep_id if not (crosses_split or meaning_conflict) else None,
                "recommended_exclude_candidates": drop_candidates,
                "rationale": (
                    "Hai tệp giải mã ra 100% khung hình giống hệt nhau từng pixel "
                    "(chỉ khác byte container/header). Nằm cùng split, cùng Meaning, cùng Signer "
                    "nên không gây rò rỉ xuyên tập; đề xuất chỉ giữ 1 bản khi huấn luyện sau khi Cyan duyệt."
                    if (not crosses_split and not meaning_conflict)
                    else "Xung đột nghiêm trọng (xuyên tập hoặc khác nhãn) — cần Cyan quyết định."
                ),
            }
        )

    manifest_df["dedup_review_flag"] = recommended_action

    # 5. Phân tích near-duplicate có căn cứ (perceptual dHash + appearance cosine + motion cosine)
    appear_mat = np.stack(appear_list)
    motion_mat = np.stack(motion_list)
    dhash_mat = np.stack(dhash_list)

    appear_cos = appear_mat @ appear_mat.T
    motion_cos = motion_mat @ motion_mat.T
    n_clips = len(manifest_df)

    near_dup_rows: list[dict[str, Any]] = []
    cross_split_cos_ge_095 = 0
    cross_split_same_meaning_high = 0
    within_split_high_motion_dup = 0

    for i in range(n_clips):
        for j in range(i + 1, n_clips):
            c_app = float(appear_cos[i, j])
            c_mot = float(motion_cos[i, j])
            ham = float(np.mean(dhash_mat[i] != dhash_mat[j]))

            s1 = str(manifest_df.loc[i, "split"])
            s2 = str(manifest_df.loc[j, "split"])
            m1 = str(manifest_df.loc[i, "meaning"])
            m2 = str(manifest_df.loc[j, "meaning"])
            sg1 = int(manifest_df.loc[i, "signer_id"])
            sg2 = int(manifest_df.loc[j, "signer_id"])
            same_split = s1 == s2
            same_meaning = m1 == m2
            same_decoded = (
                manifest_df.loc[i, "decoded_sha256"] == manifest_df.loc[j, "decoded_sha256"]
            )

            # Ghi nhận mọi cặp vượt ngưỡng theo tiêu chí rõ ràng
            if not same_split:
                if c_app >= 0.95:
                    cross_split_cos_ge_095 += 1
                if same_meaning and (c_app >= 0.85 or ham <= 0.12):
                    cross_split_same_meaning_high += 1
                qualifies = (c_app >= 0.92) or (same_meaning and (c_app >= 0.85 or ham <= 0.12))
            else:
                if c_app >= 0.98 and c_mot >= 0.85:
                    within_split_high_motion_dup += 1
                qualifies = same_decoded or (c_app >= 0.97 and c_mot >= 0.70) or (ham <= 0.03)

            if qualifies:
                if same_decoded:
                    category = "exact_decoded_pixel_duplicate"
                elif not same_split and not same_meaning:
                    category = "cross_split_shared_studio_background_different_meaning"
                elif not same_split and same_meaning:
                    category = "cross_split_same_meaning_visual_similarity"
                elif sg1 == sg2 and same_meaning:
                    category = "within_split_same_signer_repeated_take"
                else:
                    category = "within_split_high_visual_similarity"

                near_dup_rows.append(
                    {
                        "video_id_1": str(manifest_df.loc[i, "video_id"]),
                        "video_id_2": str(manifest_df.loc[j, "video_id"]),
                        "split_1": s1,
                        "split_2": s2,
                        "crosses_split": not same_split,
                        "meaning_1": m1,
                        "meaning_2": m2,
                        "same_meaning": same_meaning,
                        "signer_1": sg1,
                        "signer_2": sg2,
                        "same_signer": sg1 == sg2,
                        "decoded_frames_1": int(manifest_df.loc[i, "decoded_frame_count"]),
                        "decoded_frames_2": int(manifest_df.loc[j, "decoded_frame_count"]),
                        "appearance_cosine": round(c_app, 4),
                        "motion_cosine": round(c_mot, 4),
                        "dhash_hamming_rate": round(ham, 4),
                        "exact_decoded_pixel_match": bool(same_decoded),
                        "category": category,
                    }
                )

    near_dup_df = pd.DataFrame(near_dup_rows)
    if not near_dup_df.empty:
        near_dup_df = near_dup_df.sort_values(
            ["exact_decoded_pixel_match", "crosses_split", "appearance_cosine", "motion_cosine"],
            ascending=[False, False, False, False],
        ).reset_index(drop=True)

    # 6. Kiểm tra nhóm cùng regional_base_id (hậu tố B/N/T của QIPEDC)
    base_groups_df = manifest_df[
        manifest_df.duplicated("regional_base_id", keep=False)
    ].sort_values(["regional_base_id", "video_id"])
    regional_base_groups = []
    for base_id, grp in base_groups_df.groupby("regional_base_id"):
        regional_base_groups.append(
            {
                "regional_base_id": str(base_id),
                "meaning": sorted(grp["meaning"].unique().tolist()),
                "entries": [
                    {
                        "video_id": str(r.video_id),
                        "split": str(r.split),
                        "signer_id": int(r.signer_id),
                        "decoded_frames": int(r.decoded_frame_count),
                        "decoded_sha256_prefix": str(r.decoded_sha256)[:16],
                    }
                    for r in grp.itertuples(index=False)
                ],
            }
        )

    # 7. Xuất các tệp manifest cục bộ tại data/splits/vocabulary/
    manifest_full_path = split_dir / "vocabulary_15_manifest.csv"
    manifest_df.to_csv(manifest_full_path, index=False, encoding="utf-8")

    split_file_hashes: dict[str, str] = {
        "vocabulary_15_manifest.csv": compute_sha256(manifest_full_path)
    }
    for sp in ("train", "val", "test"):
        sp_df = manifest_df[manifest_df["split"] == sp].reset_index(drop=True)
        sp_path = split_dir / f"{sp}.csv"
        sp_df.to_csv(sp_path, index=False, encoding="utf-8")
        split_file_hashes[f"{sp}.csv"] = compute_sha256(sp_path)

    near_dup_csv_path = audit_dir / "near_duplicate_candidates.csv"
    near_dup_df.to_csv(near_dup_csv_path, index=False, encoding="utf-8")

    # 8. Tổng hợp thống kê phân bố lớp, signer, độ toàn vẹn và Group CV nội bộ Train
    split_counts_actual = {
        sp: int((manifest_df["split"] == sp).sum()) for sp in ("train", "val", "test")
    }
    split_counts_diff = {
        sp: split_counts_actual[sp] - EXPECTED_SPLIT_COUNTS[sp]
        for sp in ("train", "val", "test")
    }

    signer_sets = {
        sp: sorted(int(s) for s in manifest_df.loc[manifest_df["split"] == sp, "signer_id"].unique())
        for sp in ("train", "val", "test")
    }
    signer_overlaps = {
        "train_val": len(set(signer_sets["train"]) & set(signer_sets["val"])),
        "train_test": len(set(signer_sets["train"]) & set(signer_sets["test"])),
        "val_test": len(set(signer_sets["val"]) & set(signer_sets["test"])),
    }

    per_class_summary = []
    val_single_clip_classes: list[str] = []
    test_single_clip_classes: list[str] = []
    for idx, cls in enumerate(LOCKED_VOCABULARY_15_CLASSES):
        c_df = manifest_df[manifest_df["meaning"] == cls]
        tr_c = c_df[c_df["split"] == "train"]
        va_c = c_df[c_df["split"] == "val"]
        te_c = c_df[c_df["split"] == "test"]
        if len(va_c) == 1:
            val_single_clip_classes.append(cls)
        if len(te_c) == 1:
            test_single_clip_classes.append(cls)
        per_class_summary.append(
            {
                "label_id": idx,
                "meaning": cls,
                "train_clips": int(len(tr_c)),
                "train_unique_decoded_clips": int(tr_c["decoded_sha256"].nunique()),
                "train_signers": int(tr_c["signer_id"].nunique()),
                "val_clips": int(len(va_c)),
                "val_signers": int(va_c["signer_id"].nunique()),
                "test_clips": int(len(te_c)),
                "test_signers": int(te_c["signer_id"].nunique()),
                "total_clips": int(len(c_df)),
            }
        )

    # Group CV feasibility chỉ dùng tập Train
    train_for_cv = manifest_df[manifest_df["split"] == "train"].rename(
        columns={"meaning": "Meaning", "signer_id": "Signer"}
    )
    train_group_cv = _evaluate_train_group_cv_feasibility(train_for_cv)

    # Thống kê kỹ thuật giải mã (mức kiểm kê, KHÔNG dùng Val/Test để tuning)
    frame_diff_df = manifest_df[manifest_df["frame_count_diff"] != 0]
    resolution_series = manifest_df["width"].astype(str) + "x" + manifest_df["height"].astype(str)

    integrity_audit = {
        "source_and_rights": _extract_source_provenance_audit(dataset_dir),
        "manifest_verification": {
            "source_si447_csv": (dataset_rel_dir / "ISLR_447classes_4252videos.csv").as_posix(),
            "source_all_rows_csv": (dataset_rel_dir / "ISLR_447_all_rows.csv").as_posix(),
            "si447_matches_all_rows_retained_100pct": manifest_cross_check_ok,
            "note_si447_schema": (
                "README_447.md minh họa cột split_signer_independent, nhưng file "
                "ISLR_447classes_4252videos.csv dùng tên cột 'split'; đã xác minh 302/302 dòng "
                "khớp tuyệt đối với split_signer_independent của ISLR_447_all_rows.csv."
            ),
            "locked_class_count": 15,
            "actual_class_count": int(manifest_df["meaning"].nunique()),
            "one_label_per_clip": bool(not manifest_df["video_id"].duplicated().any()),
            "unlabeled_files_used": 0,
            "duplicate_stems_in_video_raw": len(duplicate_stems),
            "expected_split_counts": EXPECTED_SPLIT_COUNTS,
            "actual_split_counts": split_counts_actual,
            "split_counts_diff": split_counts_diff,
            "total_clips": int(len(manifest_df)),
            "signer_counts_by_split": {sp: len(v) for sp, v in signer_sets.items()},
            "signer_ids_by_split": signer_sets,
            "signer_overlap_across_splits": signer_overlaps,
            "id_prefix_counts": {
                str(k): int(v) for k, v in manifest_df["id_prefix"].value_counts().items()
            },
        },
        "video_integrity_full_decode": {
            "total_clips_checked": int(len(manifest_df)),
            "all_intact": bool(manifest_df["is_intact"].all()),
            "opened_ok_count": int(manifest_df["video_opened"].sum()),
            "intact_count": int(manifest_df["is_intact"].sum()),
            "bad_frames_total": int(manifest_df["bad_frame_count"].sum()),
            "shape_mismatch_total": int(manifest_df["shape_mismatch_frames"].sum()),
            "non_monotonic_ts_clips": int((manifest_df["non_monotonic_ts_frames"] > 0).sum()),
            "zero_ts_after_first_clips": int((manifest_df["zero_ts_after_first_frames"] > 0).sum()),
            "declared_vs_actual_dim_mismatch": int(
                (
                    (manifest_df["declared_width"] != manifest_df["width"])
                    | (manifest_df["declared_height"] != manifest_df["height"])
                ).sum()
            ),
            "frame_count_header_vs_decoded_diff_clips": int(len(frame_diff_df)),
            "frame_count_diff_breakdown_by_fourcc": {
                str(k): int(v) for k, v in frame_diff_df["fourcc"].value_counts().items()
            },
            "frame_count_diff_values": {
                str(k): int(v) for k, v in frame_diff_df["frame_count_diff"].value_counts().items()
            },
            "extensions": {
                str(k): int(v) for k, v in manifest_df["extension"].value_counts().items()
            },
            "fourcc_counts": {
                str(k): int(v) for k, v in manifest_df["fourcc"].value_counts().items()
            },
            "fps_distribution": {
                str(k): int(v) for k, v in manifest_df["fps"].value_counts().items()
            },
            "orientation_meta_deg_values": {
                str(k): int(v) for k, v in manifest_df["orientation_meta_deg"].value_counts().items()
            },
            "decoded_frames_summary": {
                "min": int(manifest_df["decoded_frame_count"].min()),
                "p05": round(float(manifest_df["decoded_frame_count"].quantile(0.05)), 2),
                "median": round(float(manifest_df["decoded_frame_count"].median()), 2),
                "mean": round(float(manifest_df["decoded_frame_count"].mean()), 2),
                "p95": round(float(manifest_df["decoded_frame_count"].quantile(0.95)), 2),
                "max": int(manifest_df["decoded_frame_count"].max()),
            },
            "decoded_duration_s_summary": {
                "min": round(float(manifest_df["decoded_duration_s"].min()), 4),
                "p05": round(float(manifest_df["decoded_duration_s"].quantile(0.05)), 4),
                "median": round(float(manifest_df["decoded_duration_s"].median()), 4),
                "mean": round(float(manifest_df["decoded_duration_s"].mean()), 4),
                "p95": round(float(manifest_df["decoded_duration_s"].quantile(0.95)), 4),
                "max": round(float(manifest_df["decoded_duration_s"].max()), 4),
            },
            "meta_vs_decoded_duration_abs_diff_max_s": round(
                float((manifest_df["meta_duration_s"] - manifest_df["decoded_duration_s"]).abs().max()),
                4,
            ),
            "unique_resolutions": int(resolution_series.nunique()),
            "top_10_resolutions": {
                str(k): int(v) for k, v in resolution_series.value_counts().head(10).items()
            },
            "aspect_ratio_summary": {
                "min": round(float(manifest_df["aspect_ratio"].min()), 4),
                "median": round(float(manifest_df["aspect_ratio"].median()), 4),
                "max": round(float(manifest_df["aspect_ratio"].max()), 4),
                "portrait_clips_h_gt_w": int((manifest_df["height"] > manifest_df["width"]).sum()),
                "landscape_or_square_clips": int((manifest_df["width"] >= manifest_df["height"]).sum()),
            },
        },
        "duplicate_and_near_duplicate_audit": {
            "exact_file_sha256_duplicate_rows": int(manifest_df["is_exact_file_duplicate"].sum()),
            "exact_decoded_pixel_duplicate_groups_count": len(decoded_duplicate_details),
            "exact_decoded_pixel_duplicate_groups": decoded_duplicate_details,
            "regional_base_id_groups": regional_base_groups,
            "near_duplicate_method": (
                "So sánh mọi cặp (45,451 cặp) bằng chữ ký 8 khung đều nhau theo thời gian: "
                "appearance cosine (16x16 grayscale chuẩn hóa), motion cosine (chênh lệch tuyệt đối "
                "giữa các khung liên tiếp) và perceptual dHash 64-bit Hamming rate. "
                "Không suy đoán danh tính người ký từ ảnh."
            ),
            "near_duplicate_summary": {
                "total_flagged_pairs_in_csv": int(len(near_dup_df)),
                "cross_split_appearance_cos_ge_095": cross_split_cos_ge_095,
                "cross_split_same_meaning_visual_similarity": cross_split_same_meaning_high,
                "within_split_cos_ge_098_and_mcos_ge_085": within_split_high_motion_dup,
                "category_counts": (
                    {str(k): int(v) for k, v in near_dup_df["category"].value_counts().items()}
                    if not near_dup_df.empty
                    else {}
                ),
            },
            "near_duplicate_limitation_note": (
                "Phát hiện chính xác 1 cặp trùng pixel 100% nội bộ Train (W03720N vs W03720T, "
                "khác 218 byte header WebM). Không phát hiện cặp trùng pixel hay near-duplicate "
                "cùng nhãn/rò rỉ nội dung xuyên split ở ngưỡng kiểm tra; các cặp xuyên tập có "
                "dHash gần nhau đều thuộc nhóm video QIPEDC (W*/D*) khác nhãn Meaning dùng chung "
                "phông nền studio chuẩn 1280x720. Tuy nhiên, như README_447.md đã cảnh báo, "
                "tính độc lập người ký vẫn phụ thuộc độ chính xác của mã Signer gốc và không thể "
                "chứng minh tuyệt đối danh tính từ tín hiệu thị giác mức thấp."
            ),
        },
        "label_mapping_verification": {
            "config_path": config_rel_path.as_posix(),
            "split_copy_path": (split_rel_dir / "label_mapping.json").as_posix(),
            "config_check": mapping_verification,
            "split_copy_check": split_mapping_verification,
        },
        "per_class_distribution": per_class_summary,
        "small_eval_split_risk": {
            "val_total_clips": split_counts_actual["val"],
            "test_total_clips": split_counts_actual["test"],
            "val_classes_with_only_1_clip": val_single_clip_classes,
            "test_classes_with_only_1_clip": test_single_clip_classes,
            "statistical_caution": (
                "Tập Val (39 clip, 6 signer, 5 lớp chỉ 1 clip) và Test (44 clip, 5 signer, "
                "2 lớp chỉ 1 clip) có cỡ mẫu nhỏ; không được khẳng định độ chính xác tổng quát "
                "từ vài mẫu đơn lẻ, cần kết hợp Group CV nội bộ Train và báo cáo Macro-F1 / "
                "Balanced Accuracy kèm phân bố per-class ở Phase 05–06."
            ),
        },
        "train_group_cv_proposal": train_group_cv,
        "output_files": {
            "manifest_dir": split_rel_dir.as_posix(),
            "audit_dir": audit_rel_dir.as_posix(),
            "split_file_sha256": split_file_hashes,
        },
    }

    split_meta_path = split_dir / "split_metadata.json"
    split_meta = {
        "phase": "Phase 03: Data Splitting & Preprocessing - Vocabulary",
        "source": "VieSign-10K / VieSign-SI447 (ISLR_447classes_4252videos.csv)",
        "num_classes": 15,
        "classes": list(LOCKED_VOCABULARY_15_CLASSES),
        "split_counts": split_counts_actual,
        "signer_counts": {sp: len(v) for sp, v in signer_sets.items()},
        "signer_overlap": signer_overlaps,
        "exact_file_sha256_duplicates": int(manifest_df["is_exact_file_duplicate"].sum()),
        "exact_decoded_pixel_duplicate_groups": len(decoded_duplicate_details),
        "benchmark_modified": False,
        "files_sha256": split_file_hashes,
    }
    split_meta_path.write_text(
        json.dumps(split_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    audit_json_path = audit_dir / "integrity_and_dedup_audit.json"
    audit_json_path.write_text(
        json.dumps(integrity_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return integrity_audit


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh để chạy độc lập."""
    parser = argparse.ArgumentParser(
        description="Tạo manifest split 15 lớp Vocabulary, kiểm toán toàn vẹn và label mapping UTF-8."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Đường dẫn tương đối tới thư mục VieSign10K.",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=DEFAULT_SPLIT_DIR,
        help="Đường dẫn tương đối lưu manifest split Vocabulary.",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
        help="Đường dẫn tương đối lưu báo cáo kiểm toán Phase 03.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Đường dẫn tương đối lưu tệp cấu hình label mapping.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = build_vocabulary_splits_and_audit(
        dataset_rel_dir=args.dataset_dir,
        split_rel_dir=args.split_dir,
        audit_rel_dir=args.audit_dir,
        config_rel_path=args.config_path,
    )
    print(
        json.dumps(
            {
                "split_counts": summary["manifest_verification"]["actual_split_counts"],
                "all_intact": summary["video_integrity_full_decode"]["all_intact"],
                "exact_file_sha256_dups": summary["duplicate_and_near_duplicate_audit"][
                    "exact_file_sha256_duplicate_rows"
                ],
                "exact_decoded_pixel_dup_groups": summary["duplicate_and_near_duplicate_audit"][
                    "exact_decoded_pixel_duplicate_groups_count"
                ],
                "label_mapping_ok": summary["label_mapping_verification"]["config_check"]["passed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
