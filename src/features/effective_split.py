"""Xây dựng effective manifest (218/39/44) và 3-fold signer-disjoint Group CV nội bộ Train.

Phạm vi Phase 04 (Nhiệm vụ 1 — luồng Vocabulary):
- Xác minh toàn vẹn manifest benchmark Phase 03 (219/39/44), label mapping 0..14 và provenance/hash.
- Tạo effective split dẫn xuất 218/39/44 bằng cách chỉ loại trừ W03720T (trùng pixel 100% với W03720N,
  nhóm PIXDUP_001, cùng nhãn tự_tin, cùng signer 23 trong Train) khỏi tập Train hiệu lực theo quyết
  định Approved của Cyan ngày 24/12/2026. Giữ nguyên W03720N, 39 Val, 44 Test, benchmark 302 dòng
  và toàn bộ dữ liệu gốc tại data/raw/VieSign10K.
- Xây dựng và xác minh 3-fold signer-disjoint Group CV nội bộ effective Train (seed=42), ưu tiên
  giữ phân nhóm đã khảo sát ở Phase 03 khi thỏa mãn đầy đủ ràng buộc (15/15 lớp mỗi train/val-fold,
  0 trùng signer, mỗi clip validation đúng một lần). Không dùng Val/Test để chọn fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root
from src.preprocessing.vocabulary_split import (
    DEFAULT_AUDIT_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_SPLIT_DIR,
    LOCKED_VOCABULARY_15_CLASSES,
    verify_label_mapping_roundtrip,
)

DEFAULT_EFFECTIVE_SPLIT_DIR = Path("data/splits/vocabulary/effective")
DEFAULT_SELECTION_CONFIG_PATH = Path("configs/vocabulary_effective_selection.json")
DEFAULT_FEATURE_ARTIFACT_DIR = Path("artifacts/features/vocabulary")

# Quy tắc loại trừ duy nhất đã được Cyan Approved ngày 24/12/2026 (chỉ áp dụng cho effective Train)
APPROVED_TRAIN_EXCLUSIONS: tuple[dict[str, Any], ...] = (
    {
        "video_id": "W03720T",
        "split": "train",
        "meaning": "tự_tin",
        "label_id": 5,
        "signer_id": 23,
        "duplicate_group_id": "PIXDUP_001",
        "kept_counterpart_video_id": "W03720N",
        "reason": "exact_decoded_pixel_duplicate_within_train",
        "detail": (
            "135/135 khung hình giải mã giống hệt từng pixel với W03720N (cùng lớp tự_tin, "
            "cùng signer 23 trong Train; chỉ khác 218 byte header WebM). Loại khỏi effective "
            "Train theo Approved ngày 24/12/2026; giữ nguyên W03720N, benchmark 302 dòng và raw."
        ),
        "approved_by": "Cyan",
        "approved_date": "2026-12-24",
    },
)

# Phân nhóm 3-fold Signer-Disjoint đã khảo sát từ Phase 03 (seed=42, 20,000 trials trên 17 Train signers)
APPROVED_SURVEYED_3FOLD_SIGNERS: dict[int, tuple[int, ...]] = {
    0: (1, 2, 56),
    1: (3, 7, 8, 22, 25, 29, 30),
    2: (4, 9, 13, 18, 23, 51, 55),
}

CV_SEED = 42
CV_NUM_FOLDS = 3
EXPECTED_BENCHMARK_COUNTS: dict[str, int] = {"train": 219, "val": 39, "test": 44}
EXPECTED_EFFECTIVE_COUNTS: dict[str, int] = {"train": 218, "val": 39, "test": 44}


def _canonical_assignment_sha256(df: pd.DataFrame) -> str:
    """Tính SHA-256 tất định cho bảng phân hoạch fold (video_id, label_id, signer_id, cv_fold)."""
    ordered = df[["video_id", "label_id", "signer_id", "cv_fold"]].sort_values(
        ["cv_fold", "label_id", "signer_id", "video_id"]
    )
    payload = ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_phase03_inputs(
    root: Path,
    split_rel_dir: Path = DEFAULT_SPLIT_DIR,
    audit_rel_dir: Path = DEFAULT_AUDIT_DIR,
    config_rel_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Xác minh toàn vẹn benchmark manifest Phase 03, checksum, mapping 15 lớp và provenance."""
    split_dir = root / split_rel_dir
    audit_dir = root / audit_rel_dir
    config_path = root / config_rel_path

    meta_path = split_dir / "split_metadata.json"
    audit_path = audit_dir / "integrity_and_dedup_audit.json"
    if not meta_path.is_file() or not audit_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            "Thiếu artifact Phase 03 bắt buộc (split_metadata.json / integrity_and_dedup_audit.json / label mapping)."
        )

    split_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    mapping_check = verify_label_mapping_roundtrip(config_path)
    if not mapping_check["passed"]:
        raise ValueError("Kiểm thử round-trip configs/vocabulary_label_mapping.json thất bại.")

    file_hash_checks: dict[str, dict[str, Any]] = {}
    for fname, expected_sha in split_meta["files_sha256"].items():
        fpath = split_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Thiếu tệp manifest Phase 03: {fpath}")
        actual_sha = compute_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum manifest Phase 03 không khớp cho {fname}: {actual_sha} != {expected_sha}"
            )
        file_hash_checks[fname] = {"sha256": actual_sha, "matches_phase03_metadata": True}

    manifest_df = pd.read_csv(split_dir / "vocabulary_15_manifest.csv", encoding="utf-8")
    actual_counts = {
        sp: int((manifest_df["split"] == sp).sum()) for sp in ("train", "val", "test")
    }
    if actual_counts != EXPECTED_BENCHMARK_COUNTS:
        raise ValueError(
            f"Benchmark counts sai lệch: {actual_counts} != {EXPECTED_BENCHMARK_COUNTS}"
        )

    # Kiểm tra độc lập signer xuyên split
    signer_sets = {
        sp: set(int(s) for s in manifest_df.loc[manifest_df["split"] == sp, "signer_id"].unique())
        for sp in ("train", "val", "test")
    }
    overlaps = {
        "train_val": len(signer_sets["train"] & signer_sets["val"]),
        "train_test": len(signer_sets["train"] & signer_sets["test"]),
        "val_test": len(signer_sets["val"] & signer_sets["test"]),
    }
    if any(v > 0 for v in overlaps.values()):
        raise ValueError(f"Phát hiện rò rỉ signer xuyên split: {overlaps}")

    # Kiểm tra không trùng byte SHA-256 toàn cục và không trùng pixel xuyên split
    exact_byte_dups = int(manifest_df["sha256"].duplicated().sum())
    cross_split_pixel_dups = 0
    for _, grp in manifest_df.groupby("decoded_sha256"):
        if grp["split"].nunique() > 1:
            cross_split_pixel_dups += 1
    if exact_byte_dups != 0 or cross_split_pixel_dups != 0:
        raise ValueError(
            f"Phát hiện trùng byte ({exact_byte_dups}) hoặc trùng pixel xuyên split ({cross_split_pixel_dups})."
        )

    # Xác minh tệp video gốc vẫn tồn tại (read-only, không ghi/xóa)
    missing_raw = [
        str(r.video_id)
        for r in manifest_df.itertuples(index=False)
        if not (root / str(r.relative_path)).is_file()
    ]
    if missing_raw:
        raise FileNotFoundError(f"Thiếu tệp video gốc trong data/raw/VieSign10K: {missing_raw[:5]}")

    return {
        "benchmark_counts": actual_counts,
        "benchmark_total": int(len(manifest_df)),
        "benchmark_classes_by_split": {
            sp: int(manifest_df.loc[manifest_df["split"] == sp, "meaning"].nunique())
            for sp in ("train", "val", "test")
        },
        "signer_overlap_across_splits": overlaps,
        "exact_file_sha256_duplicates": exact_byte_dups,
        "cross_split_pixel_duplicates": cross_split_pixel_dups,
        "all_302_raw_videos_present": True,
        "label_mapping_verification": mapping_check,
        "phase03_file_hashes": file_hash_checks,
        "provenance_and_rights": audit_data.get("source_and_rights", {}),
    }


def build_effective_splits_and_cv(
    project_root: Path | None = None,
    split_rel_dir: Path = DEFAULT_SPLIT_DIR,
    effective_rel_dir: Path = DEFAULT_EFFECTIVE_SPLIT_DIR,
    audit_rel_dir: Path = DEFAULT_AUDIT_DIR,
    config_rel_path: Path = DEFAULT_CONFIG_PATH,
    selection_config_rel_path: Path = DEFAULT_SELECTION_CONFIG_PATH,
    artifact_rel_dir: Path = DEFAULT_FEATURE_ARTIFACT_DIR,
) -> dict[str, Any]:
    """Tạo effective manifest 218/39/44 và 3-fold signer-disjoint Group CV nội bộ effective Train."""
    root = resolve_project_root(project_root)
    phase03_verif = verify_phase03_inputs(
        root=root,
        split_rel_dir=split_rel_dir,
        audit_rel_dir=audit_rel_dir,
        config_rel_path=config_rel_path,
    )

    split_dir = root / split_rel_dir
    effective_dir = root / effective_rel_dir
    artifact_dir = root / artifact_rel_dir
    selection_cfg_path = root / selection_config_rel_path

    effective_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    selection_cfg_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(split_dir / "vocabulary_15_manifest.csv", encoding="utf-8")

    # 1. Áp dụng danh sách loại trừ đã được Cyan phê duyệt (CHỈ trong Train)
    excluded_ids = {item["video_id"] for item in APPROVED_TRAIN_EXCLUSIONS}
    excl_mask = manifest_df["video_id"].isin(excluded_ids)
    excluded_df = manifest_df[excl_mask].copy().reset_index(drop=True)
    if len(excluded_df) != len(APPROVED_TRAIN_EXCLUSIONS):
        raise ValueError("Không khớp danh sách clip loại trừ đã phê duyệt trong manifest.")
    if not (excluded_df["split"] == "train").all():
        raise ValueError("Quy tắc loại trừ chỉ được phép áp dụng cho split='train'.")

    # Bổ sung cột lý do loại trừ rõ ràng vào bảng exclusions
    excl_meta_by_id = {item["video_id"]: item for item in APPROVED_TRAIN_EXCLUSIONS}
    excluded_df["exclusion_reason"] = excluded_df["video_id"].map(
        lambda v: excl_meta_by_id[str(v)]["reason"]
    )
    excluded_df["kept_counterpart_video_id"] = excluded_df["video_id"].map(
        lambda v: excl_meta_by_id[str(v)]["kept_counterpart_video_id"]
    )
    excluded_df["approved_date"] = excluded_df["video_id"].map(
        lambda v: excl_meta_by_id[str(v)]["approved_date"]
    )

    # Xác minh counterpart W03720N vẫn được giữ lại trong effective Train
    eff_manifest_df = manifest_df[~excl_mask].copy().reset_index(drop=True)
    for item in APPROVED_TRAIN_EXCLUSIONS:
        kept_id = item["kept_counterpart_video_id"]
        if kept_id not in set(eff_manifest_df.loc[eff_manifest_df["split"] == "train", "video_id"]):
            raise ValueError(f"Thiếu clip counterpart cần giữ lại trong effective Train: {kept_id}")

    eff_counts = {
        sp: int((eff_manifest_df["split"] == sp).sum()) for sp in ("train", "val", "test")
    }
    if eff_counts != EXPECTED_EFFECTIVE_COUNTS:
        raise ValueError(f"Effective counts sai lệch: {eff_counts} != {EXPECTED_EFFECTIVE_COUNTS}")

    # Kiểm tra đủ 15 lớp ở mọi effective split và 0 trùng pixel/byte nội bộ lẫn xuyên split
    eff_classes_by_split = {
        sp: int(eff_manifest_df.loc[eff_manifest_df["split"] == sp, "meaning"].nunique())
        for sp in ("train", "val", "test")
    }
    if any(v != 15 for v in eff_classes_by_split.values()):
        raise ValueError(f"Thiếu coverage 15 lớp trong effective split: {eff_classes_by_split}")

    eff_pixel_dups = int(eff_manifest_df["decoded_sha256"].duplicated().sum())
    eff_byte_dups = int(eff_manifest_df["sha256"].duplicated().sum())
    if eff_pixel_dups != 0 or eff_byte_dups != 0:
        raise ValueError(
            f"Effective manifest vẫn còn trùng lặp: pixel={eff_pixel_dups}, byte={eff_byte_dups}"
        )

    eff_signers = {
        sp: sorted(int(s) for s in eff_manifest_df.loc[eff_manifest_df["split"] == sp, "signer_id"].unique())
        for sp in ("train", "val", "test")
    }
    eff_signer_overlap = {
        "train_val": len(set(eff_signers["train"]) & set(eff_signers["val"])),
        "train_test": len(set(eff_signers["train"]) & set(eff_signers["test"])),
        "val_test": len(set(eff_signers["val"]) & set(eff_signers["test"])),
    }
    if any(v > 0 for v in eff_signer_overlap.values()):
        raise ValueError(f"Rò rỉ signer xuyên effective split: {eff_signer_overlap}")

    # 2. Xây dựng và xác minh 3-Fold Signer-Disjoint Group CV CHỈ trên effective Train (218 clip)
    eff_train_df = eff_manifest_df[eff_manifest_df["split"] == "train"].copy().reset_index(drop=True)
    eff_val_df = eff_manifest_df[eff_manifest_df["split"] == "val"].copy().reset_index(drop=True)
    eff_test_df = eff_manifest_df[eff_manifest_df["split"] == "test"].copy().reset_index(drop=True)

    signer_to_fold: dict[int, int] = {}
    for fold_idx, signer_tuple in APPROVED_SURVEYED_3FOLD_SIGNERS.items():
        for sg in signer_tuple:
            if sg in signer_to_fold:
                raise ValueError(f"Signer {sg} xuất hiện ở nhiều hơn 1 fold.")
            signer_to_fold[int(sg)] = int(fold_idx)

    actual_train_signers = sorted(int(s) for s in eff_train_df["signer_id"].unique())
    if sorted(signer_to_fold.keys()) != actual_train_signers:
        raise ValueError(
            f"Tập signer của phân nhóm 3-fold không khớp effective Train: "
            f"{sorted(signer_to_fold.keys())} != {actual_train_signers}"
        )

    eff_train_df["cv_fold"] = eff_train_df["signer_id"].map(signer_to_fold).astype(int)

    # Xác minh từng fold: đủ 15 lớp train-fold & val-fold, 0 giao signer, mỗi clip val đúng 1 lần
    fold_details: list[dict[str, Any]] = []
    seen_val_video_ids: list[str] = []
    for fold_idx in range(CV_NUM_FOLDS):
        val_sub = eff_train_df[eff_train_df["cv_fold"] == fold_idx]
        tr_sub = eff_train_df[eff_train_df["cv_fold"] != fold_idx]

        val_signers_set = set(int(s) for s in val_sub["signer_id"].unique())
        tr_signers_set = set(int(s) for s in tr_sub["signer_id"].unique())
        overlap_cnt = len(val_signers_set & tr_signers_set)
        val_cls_cnt = int(val_sub["meaning"].nunique())
        tr_cls_cnt = int(tr_sub["meaning"].nunique())

        if overlap_cnt != 0:
            raise ValueError(f"Fold {fold_idx} bị giao signer ({overlap_cnt}).")
        if val_cls_cnt != 15 or tr_cls_cnt != 15:
            raise ValueError(
                f"Fold {fold_idx} không phủ đủ 15 lớp: val={val_cls_cnt}, train={tr_cls_cnt}."
            )

        seen_val_video_ids.extend(val_sub["video_id"].astype(str).tolist())
        per_class_val = {
            cls: int((val_sub["meaning"] == cls).sum()) for cls in LOCKED_VOCABULARY_15_CLASSES
        }
        per_class_tr = {
            cls: int((tr_sub["meaning"] == cls).sum()) for cls in LOCKED_VOCABULARY_15_CLASSES
        }

        fold_details.append(
            {
                "fold": fold_idx,
                "val_signers": sorted(val_signers_set),
                "train_signers": sorted(tr_signers_set),
                "signer_overlap": overlap_cnt,
                "val_clips": int(len(val_sub)),
                "train_clips": int(len(tr_sub)),
                "val_classes_covered": val_cls_cnt,
                "train_classes_covered": tr_cls_cnt,
                "min_val_clips_per_class": min(per_class_val.values()),
                "min_train_clips_per_class": min(per_class_tr.values()),
                "val_clips_per_class": per_class_val,
                "train_clips_per_class": per_class_tr,
            }
        )

    # Xác minh mỗi clip effective Train xuất hiện trong validation fold ĐÚNG 1 lần
    each_clip_validated_once = (
        len(seen_val_video_ids) == len(eff_train_df)
        and len(set(seen_val_video_ids)) == len(eff_train_df)
        and set(seen_val_video_ids) == set(eff_train_df["video_id"].astype(str))
    )
    if not each_clip_validated_once:
        raise ValueError("Không đảm bảo mỗi clip effective Train xuất hiện ở val-fold đúng 1 lần.")

    cv_assignment_sha256 = _canonical_assignment_sha256(eff_train_df)

    # Gắn cột cv_fold vào effective_manifest (-1 cho val/test để tuyệt đối không lẫn với CV nội bộ Train)
    fold_map_by_vid = dict(zip(eff_train_df["video_id"], eff_train_df["cv_fold"]))
    eff_manifest_df["cv_fold"] = (
        eff_manifest_df["video_id"].map(fold_map_by_vid).fillna(-1).astype(int)
    )

    # 3. Xuất effective manifests cục bộ (nằm trong data/ đã gitignore)
    eff_manifest_path = effective_dir / "effective_manifest.csv"
    eff_train_path = effective_dir / "effective_train.csv"
    eff_val_path = effective_dir / "effective_val.csv"
    eff_test_path = effective_dir / "effective_test.csv"
    exclusions_path = effective_dir / "exclusions.csv"

    eff_manifest_df.to_csv(eff_manifest_path, index=False, encoding="utf-8")
    eff_train_df.to_csv(eff_train_path, index=False, encoding="utf-8")
    eff_val_df.to_csv(eff_val_path, index=False, encoding="utf-8")
    eff_test_df.to_csv(eff_test_path, index=False, encoding="utf-8")
    excluded_df.to_csv(exclusions_path, index=False, encoding="utf-8")

    effective_file_hashes = {
        "effective_manifest.csv": compute_sha256(eff_manifest_path),
        "effective_train.csv": compute_sha256(eff_train_path),
        "effective_val.csv": compute_sha256(eff_val_path),
        "effective_test.csv": compute_sha256(eff_test_path),
        "exclusions.csv": compute_sha256(exclusions_path),
    }

    # 4. Xuất cấu hình tái lập selection + 3-fold CV vào configs/ (KHÔNG chứa landmark/ảnh/đường dẫn cá nhân)
    selection_config = {
        "schema_version": "1.0",
        "phase": "Phase 04: Feature Extraction - Vocabulary",
        "task": "vocabulary_isolated_sign_classification",
        "dataset": "VieSign-10K / VieSign-SI447",
        "zenodo_doi": "10.5281/zenodo.23610105",
        "num_classes": 15,
        "classes": list(LOCKED_VOCABULARY_15_CLASSES),
        "benchmark_preserved": True,
        "benchmark_split_counts": EXPECTED_BENCHMARK_COUNTS,
        "effective_split_counts": eff_counts,
        "exclusions": list(APPROVED_TRAIN_EXCLUSIONS),
        "internal_train_cv": {
            "scheme": "3-fold_signer_disjoint_group_cv",
            "applied_to_split": "effective_train_only",
            "val_and_test_used_for_fold_selection": False,
            "seed": CV_SEED,
            "num_folds": CV_NUM_FOLDS,
            "source_grouping": "Phase 03 surveyed 3-fold signer grouping preserved and re-verified on 218 effective Train clips",
            "signer_groups_by_fold": {
                str(k): list(v) for k, v in APPROVED_SURVEYED_3FOLD_SIGNERS.items()
            },
            "assignment_sha256": cv_assignment_sha256,
            "all_folds_cover_15_classes": True,
            "zero_signer_overlap": True,
            "each_effective_train_clip_validated_exactly_once": each_clip_validated_once,
        },
    }
    selection_cfg_path.write_text(
        json.dumps(selection_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 5. Xuất báo cáo xác minh chi tiết cục bộ vào artifacts/features/vocabulary/
    summary = {
        "phase": "Phase 04: Feature Extraction - Vocabulary",
        "phase03_verification": phase03_verif,
        "effective_split_verification": {
            "effective_counts": eff_counts,
            "effective_total_clips": int(len(eff_manifest_df)),
            "effective_classes_by_split": eff_classes_by_split,
            "effective_signer_counts_by_split": {k: len(v) for k, v in eff_signers.items()},
            "effective_signer_overlap_across_splits": eff_signer_overlap,
            "effective_exact_file_sha256_duplicates": eff_byte_dups,
            "effective_exact_decoded_pixel_duplicates": eff_pixel_dups,
            "excluded_count": int(len(excluded_df)),
            "excluded_video_ids": excluded_df["video_id"].astype(str).tolist(),
            "kept_counterparts_verified": [
                item["kept_counterpart_video_id"] for item in APPROVED_TRAIN_EXCLUSIONS
            ],
            "benchmark_and_raw_unmodified": True,
        },
        "train_group_cv_verification": {
            "seed": CV_SEED,
            "num_folds": CV_NUM_FOLDS,
            "effective_train_clips": int(len(eff_train_df)),
            "effective_train_signers": len(actual_train_signers),
            "val_and_test_used_for_fold_selection": False,
            "each_clip_validated_exactly_once": each_clip_validated_once,
            "assignment_sha256": cv_assignment_sha256,
            "folds": fold_details,
        },
        "output_files": {
            "selection_config_path": selection_config_rel_path.as_posix(),
            "selection_config_sha256": compute_sha256(selection_cfg_path),
            "effective_split_dir": effective_rel_dir.as_posix(),
            "effective_file_hashes": effective_file_hashes,
        },
    }

    (artifact_dir / "effective_split_and_cv_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (effective_dir / "train_group_cv_folds.json").write_text(
        json.dumps(
            {
                "seed": CV_SEED,
                "num_folds": CV_NUM_FOLDS,
                "assignment_sha256": cv_assignment_sha256,
                "folds": fold_details,
                "clip_assignments": [
                    {
                        "video_id": str(r.video_id),
                        "meaning": str(r.meaning),
                        "label_id": int(r.label_id),
                        "signer_id": int(r.signer_id),
                        "cv_fold": int(r.cv_fold),
                    }
                    for r in eff_train_df.itertuples(index=False)
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Xác minh Phase 03 và tạo effective split 218/39/44 + 3-fold Group CV nội bộ Train."
    )
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    summary = build_effective_splits_and_cv(project_root=args.project_root)
    print(
        json.dumps(
            {
                "benchmark_counts": summary["phase03_verification"]["benchmark_counts"],
                "effective_counts": summary["effective_split_verification"]["effective_counts"],
                "excluded_video_ids": summary["effective_split_verification"]["excluded_video_ids"],
                "cv_assignment_sha256": summary["train_group_cv_verification"]["assignment_sha256"],
                "folds_summary": [
                    {
                        "fold": f["fold"],
                        "val_clips": f["val_clips"],
                        "train_clips": f["train_clips"],
                        "val_classes": f["val_classes_covered"],
                        "train_classes": f["train_classes_covered"],
                        "signer_overlap": f["signer_overlap"],
                    }
                    for f in summary["train_group_cv_verification"]["folds"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
