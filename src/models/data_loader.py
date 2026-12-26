"""Nạp và xác minh provenance dữ liệu đặc trưng Train/Val Phase 04 (không đọc Test cho classifier).

Hỗ trợ hai cơ chế minh bạch cho Notebook TwinklingMotion_Training.ipynb:
1. Đường nhanh qua validated feature cache Phase 04 có kiểm tra SHA-256 config, split/fold và độ toàn vẹn.
2. Đường chạy đầy đủ từ dữ liệu gốc raw/assets (`run_raw_to_feature_pipeline`): tái tạo EDA/audit,
   split/CV manifests và đặc trưng đóng băng Phase 02–04 cho cả hai luồng Vocabulary & Alphabet
   bằng đúng các module đã duyệt (không dùng alias giả, không phụ thuộc cache cũ hay Notebook trước).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_MEDIAPIPE_ASSET_SHA256: dict[str, str] = {
    "models/mediapipe/hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "models/mediapipe/pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
}


def sha256_file(path: Path) -> str:
    """Tính SHA-256 nhị phân cho tệp."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_and_asset_preconditions(
    project_root: Path,
    protocol: dict[str, Any],
    alphabet_archive_path: Path | None = None,
) -> dict[str, Any]:
    """Xác minh các đầu vào bất biến bắt buộc cho đường chạy raw-root (raw, assets, frozen configs).

    Phân biệt rõ:
    - Nguồn bất biến (immutable inputs): dữ liệu raw hợp pháp, tài sản MediaPipe `.task`,
      các cấu hình đặc trưng & giao thức đã khóa ở Phase 04–05 (`configs/*_feature_config.json`,
      `configs/training_protocol_phase05.json`). Không phải feature cache.
    - Tài nguyên tái tạo (regenerated artifacts): EDA/audit (`artifacts/eda/`), split/CV
      (`data/splits/`), tiền xử lý (`artifacts/preprocessing/`), đặc trưng (`data/processed/*/features/`)
      và bảng độ phủ/QA (`artifacts/features/`).
    """
    root = project_root.resolve()
    missing: list[str] = []

    # 1. Kiểm tra dữ liệu gốc Vocabulary (VieSign-10K / SI447)
    vocab_raw_dir = root / "data/raw/VieSign10K"
    for req_rel in (
        "data/raw/VieSign10K/video_raw",
        "data/raw/VieSign10K/ISLR_447classes_4252videos.csv",
        "data/raw/VieSign10K/ISLR_447_all_rows.csv",
    ):
        if not (root / req_rel).exists():
            missing.append(req_rel)

    # 2. Kiểm tra dữ liệu gốc Alphabet (hauuto) hoặc archive.zip hợp lệ do người dùng truyền vào
    alpha_raw_dir = root / "data/raw/vsl_alphabet_hauuto"
    alpha_raw_videos_dir = alpha_raw_dir / "raw/raw"
    alpha_extracted_from_archive = False
    if not alpha_raw_videos_dir.is_dir():
        if alphabet_archive_path is not None and alphabet_archive_path.is_file():
            from src.data.alphabet_hauuto_audit import verify_and_safe_extract_archive

            verify_and_safe_extract_archive(
                alphabet_archive_path, alpha_raw_dir, extract_if_missing=True
            )
            alpha_extracted_from_archive = True
        else:
            missing.append(
                "data/raw/vsl_alphabet_hauuto/raw/raw (hoặc truyền ALPHABET_ARCHIVE_PATH trỏ tới archive.zip hợp lệ)"
            )

    # 3. Kiểm tra 2 tệp tài sản MediaPipe .task và SHA-256
    asset_checks: dict[str, dict[str, Any]] = {}
    for rel_path, expected_sha in EXPECTED_MEDIAPIPE_ASSET_SHA256.items():
        p = root / rel_path
        exists = p.is_file()
        actual_sha = sha256_file(p) if exists else None
        matched = bool(exists and actual_sha == expected_sha)
        asset_checks[rel_path] = {
            "exists": exists,
            "sha256": actual_sha,
            "expected_sha256": expected_sha,
            "matched": matched,
        }
        if not matched:
            missing.append(f"{rel_path} (expected sha256={expected_sha[:16]}...)")

    # 4. Kiểm tra các frozen config bất biến đã duyệt ở Phase 04 (không phải feature cache)
    frozen_config_checks: dict[str, dict[str, Any]] = {}
    for stream_name, cfg_rel in (
        ("vocabulary", "configs/vocabulary_feature_config.json"),
        ("alphabet", "configs/alphabet_feature_config.json"),
    ):
        cfg_p = root / cfg_rel
        if not cfg_p.is_file():
            missing.append(cfg_rel)
            continue
        cfg_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
        exp_sha = protocol["streams"][stream_name]["expected_feature_config_sha256"]
        status_ok = cfg_doc.get("status") == "FROZEN_BEFORE_VAL_TEST_EXTRACTION"
        sha_ok = cfg_doc.get("config_sha256") == exp_sha
        frozen_config_checks[cfg_rel] = {
            "status": cfg_doc.get("status"),
            "config_sha256": cfg_doc.get("config_sha256"),
            "expected_config_sha256": exp_sha,
            "verified": bool(status_ok and sha_ok),
        }
        if not (status_ok and sha_ok):
            missing.append(f"{cfg_rel} (trạng thái/config_sha256 không khớp bản khóa Phase 04)")

    if missing:
        raise FileNotFoundError(
            "Thiếu đầu vào nguồn bất biến cho đường chạy raw-root:\n- " + "\n- ".join(missing)
        )

    return {
        "project_root_name": root.name,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_raw_relpath": vocab_raw_dir.relative_to(root).as_posix(),
        "alphabet_raw_relpath": alpha_raw_dir.relative_to(root).as_posix(),
        "alphabet_extracted_from_archive": alpha_extracted_from_archive,
        "mediapipe_assets": asset_checks,
        "immutable_frozen_configs": frozen_config_checks,
    }


def run_raw_to_feature_pipeline(
    project_root: Path,
    protocol: dict[str, Any],
    *,
    run_eda_audit: bool = True,
    max_workers: int = 4,
    alphabet_archive_path: Path | None = None,
    vocabulary_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, Any]:
    """Tái thực thi đầy đủ đường ống Phase 02–04 từ raw/assets cho cả Vocabulary và Alphabet.

    Quy tắc tái lập & chống rò rỉ:
    - Gọi trực tiếp các module đã duyệt ở Phase 02–04 (không dựng alias giả, không bỏ qua lỗi,
      không phụ thuộc cache đặc trưng/split có sẵn hay Notebook phase trước).
    - Với Test provenance: cả hai luồng đều trích `test_features.npz` bằng bộ trích xuất đặc trưng
      đóng băng không tham số học (`fitted_parameters_used=False`) của Phase 04 để đảm bảo nhất quán
      và đáp ứng cổng kiểm tra SHA-256 tệp Test; `load_vocabulary_train_val` và `load_alphabet_train_val`
      chỉ băm tệp `test_features.npz` và TUYỆT ĐỐI KHÔNG mở/nạp đặc trưng Test vào classifier.
    """
    from src.data.alphabet_hauuto_audit import run_full_audit
    from src.data.eda import run_eda
    from src.data.inventory import build_inventory
    from src.features.alphabet_extractor import extract_effective_alphabet_splits
    from src.features.effective_split import build_effective_splits_and_cv
    from src.features.vocabulary_extractor import extract_effective_splits
    from src.preprocessing.alphabet_split import build_alphabet_splits_and_audit
    from src.preprocessing.vocabulary_split import build_vocabulary_splits_and_audit

    root = project_root.resolve()
    t_total = time.perf_counter()
    started_at_utc = datetime.now(timezone.utc).isoformat()

    preconditions = verify_raw_and_asset_preconditions(
        project_root=root,
        protocol=protocol,
        alphabet_archive_path=alphabet_archive_path,
    )

    steps: list[dict[str, Any]] = []

    def _record_step(stream: str, name: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        ts_start = datetime.now(timezone.utc).isoformat()
        result = fn()
        elapsed = round(time.perf_counter() - t0, 3)
        steps.append(
            {
                "stream": stream,
                "step": name,
                "started_at_utc": ts_start,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": elapsed,
                "status": "ok",
            }
        )
        return result

    # --- LUỒNG 1: VOCABULARY (EDA -> Split 302 -> Effective 218/39/44 + 3-Fold CV -> Frozen Features) ---
    vocab_eda_summary_path = root / "artifacts/eda/eda_summary.json"
    if run_eda_audit or not vocab_eda_summary_path.is_file():
        _record_step(
            "vocabulary",
            "phase02_inventory_and_eda",
            lambda: (
                build_inventory(
                    dataset_dir=root / "data/raw/VieSign10K",
                    output_dir=root / "artifacts/eda",
                    max_workers=max(1, min(8, int(max_workers) * 2)),
                ),
                run_eda(output_dir=root / "artifacts/eda"),
            ),
        )

    _record_step(
        "vocabulary",
        "phase03_splits_and_audit",
        lambda: build_vocabulary_splits_and_audit(project_root=root),
    )
    _record_step(
        "vocabulary",
        "phase04_effective_splits_and_cv",
        lambda: build_effective_splits_and_cv(project_root=root),
    )
    _record_step(
        "vocabulary",
        "phase04_frozen_feature_extraction",
        lambda: extract_effective_splits(
            project_root=root,
            splits=vocabulary_splits,
            max_workers=int(max_workers),
        ),
    )

    # --- LUỒNG 2: ALPHABET (EDA Audit -> Split 376/359 + 2-Fold LOGO CV -> Frozen Features) ---
    alpha_eda_summary_path = root / "artifacts/eda/alphabet_hauuto/hauuto_audit_summary.json"
    if run_eda_audit or not alpha_eda_summary_path.is_file():
        # Lưu ý: truyền zip_path=None để tái tạo đúng schema hauuto_audit_summary.json khớp
        # EXPECTED_EDA_SUMMARY_SHA256 của Phase 03; archive_path (nếu có) được kiểm chứng tại bước split.
        _record_step(
            "alphabet",
            "phase02_hauuto_eda_audit",
            lambda: run_full_audit(project_root=root, zip_path=None),
        )

    _record_step(
        "alphabet",
        "phase03_splits_and_audit",
        lambda: build_alphabet_splits_and_audit(
            project_root=root,
            archive_path=alphabet_archive_path,
        ),
    )
    _record_step(
        "alphabet",
        "phase04_frozen_feature_extraction",
        lambda: extract_effective_alphabet_splits(
            project_root=root,
            num_workers=int(max_workers),
        ),
    )

    return {
        "mode": "full_raw_to_feature_reextraction",
        "started_at_utc": started_at_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": round(time.perf_counter() - t_total, 3),
        "vocabulary_extracted_splits": list(vocabulary_splits),
        "alphabet_extracted_splits": ["train", "val", "test"],
        "test_provenance_policy": (
            "Test features được tái tạo bằng bộ trích xuất đặc trưng đóng băng 0 tham số học của Phase 04 "
            "chỉ để giữ tính nhất quán hai luồng và xác minh hash provenance mức tệp; loader Phase 05 "
            "tuyệt đối KHÔNG mở/nạp test_features.npz vào bất kỳ scaler hay classifier nào."
        ),
        "immutable_source_inputs": preconditions,
        "steps": steps,
    }


@dataclass
class VocabularyDataset:
    """Tập dữ liệu đặc trưng Vocabulary chỉ gồm Train và Val (Test bị khóa cho Phase 06)."""

    class_names: list[str]
    feature_names: list[str]
    config_sha256: str
    provenance: dict[str, Any]
    train_video_ids: np.ndarray
    train_X: np.ndarray
    train_y: np.ndarray
    train_valid_mask: np.ndarray
    train_signer_ids: np.ndarray
    train_cv_folds: np.ndarray
    val_video_ids: np.ndarray
    val_X: np.ndarray
    val_y: np.ndarray
    val_valid_mask: np.ndarray
    val_signer_ids: np.ndarray


@dataclass
class AlphabetDataset:
    """Tập dữ liệu đặc trưng Alphabet chỉ gồm Train và Val (Test bị khóa cho Phase 06)."""

    class_names: list[str]
    feature_names: list[str]
    config_sha256: str
    provenance: dict[str, Any]
    train_clip_ids: np.ndarray
    train_features_3d: np.ndarray
    train_frame_valid_mask: np.ndarray
    train_clip_valid_mask: np.ndarray
    train_y_clip: np.ndarray
    train_signer_groups: np.ndarray
    train_val_folds: np.ndarray
    train_selected_frame_indices: np.ndarray
    train_flat_X: np.ndarray
    train_flat_clip_index: np.ndarray
    train_flat_y: np.ndarray
    train_flat_val_folds: np.ndarray
    train_flat_sample_weights: np.ndarray
    val_clip_ids: np.ndarray
    val_features_3d: np.ndarray
    val_frame_valid_mask: np.ndarray
    val_clip_valid_mask: np.ndarray
    val_y_clip: np.ndarray
    val_signer_groups: np.ndarray
    val_selected_frame_indices: np.ndarray


def load_vocabulary_train_val(
    project_root: Path,
    protocol: dict[str, Any],
) -> VocabularyDataset:
    """Nạp Train/Val Vocabulary từ artifacts Phase 04 đã xác minh, tuyệt đối không nạp Test features."""
    cfg_path = project_root / "configs/vocabulary_feature_config.json"
    map_path = project_root / "configs/vocabulary_label_mapping.json"
    train_npz_path = project_root / "data/processed/vocabulary/features/train_features.npz"
    val_npz_path = project_root / "data/processed/vocabulary/features/val_features.npz"
    test_npz_path = project_root / "data/processed/vocabulary/features/test_features.npz"
    train_csv_path = project_root / "data/splits/vocabulary/effective/effective_train.csv"
    val_csv_path = project_root / "data/splits/vocabulary/effective/effective_val.csv"
    test_csv_path = project_root / "data/splits/vocabulary/effective/effective_test.csv"

    for req_p in (
        cfg_path,
        map_path,
        train_npz_path,
        val_npz_path,
        test_npz_path,
        train_csv_path,
        val_csv_path,
        test_csv_path,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(
                f"Thiếu tệp Phase 04 bắt buộc cho Vocabulary: {req_p.relative_to(project_root).as_posix()}. "
                "Đặt USE_VALIDATED_FEATURE_CACHE=False hoặc RUN_FULL_RAW_REEXTRACTION=True để tái tạo đầy đủ từ raw/assets "
                "(gồm frozen test_features.npz chỉ phục vụ hash provenance, không đọc vào classifier)."
            )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    stream_spec = protocol["streams"]["vocabulary"]

    if cfg.get("status") != "FROZEN_BEFORE_VAL_TEST_EXTRACTION":
        raise ValueError(f"Vocabulary config không ở trạng thái khóa: {cfg.get('status')}")
    if cfg.get("config_sha256") != stream_spec["expected_feature_config_sha256"]:
        raise ValueError("Vocabulary config_sha256 không khớp baseline Phase 04 đã duyệt.")

    tr_npz = np.load(train_npz_path, allow_pickle=False)
    va_npz = np.load(val_npz_path, allow_pickle=False)

    if str(tr_npz["config_sha256"]) != cfg["config_sha256"]:
        raise ValueError("config_sha256 trong train_features.npz Vocabulary không khớp.")
    if str(va_npz["config_sha256"]) != cfg["config_sha256"]:
        raise ValueError("config_sha256 trong val_features.npz Vocabulary không khớp.")

    class_names = list(mapping["classes"])
    if len(class_names) != stream_spec["num_classes"]:
        raise ValueError(f"Số lớp Vocabulary phải là {stream_spec['num_classes']}.")

    train_X = np.asarray(tr_npz["feature_vectors"], dtype=np.float32)
    train_y = np.asarray(tr_npz["label_ids"], dtype=np.int64)
    train_ok = np.asarray(tr_npz["status_ok"], dtype=bool)
    train_signers = np.asarray(tr_npz["signer_ids"], dtype=np.int64)
    train_folds = np.asarray(tr_npz["cv_folds"], dtype=np.int64)
    train_ids = np.asarray(tr_npz["video_ids"], dtype=str)

    val_X = np.asarray(va_npz["feature_vectors"], dtype=np.float32)
    val_y = np.asarray(va_npz["label_ids"], dtype=np.int64)
    val_ok = np.asarray(va_npz["status_ok"], dtype=bool)
    val_signers = np.asarray(va_npz["signer_ids"], dtype=np.int64)
    val_ids = np.asarray(va_npz["video_ids"], dtype=str)
    feature_names = [str(x) for x in tr_npz["feature_names"].tolist()]

    # Xác minh đếm mẫu, hữu hạn, không rò rỉ signer, không đọc Test vào classifier
    assert train_X.shape == (stream_spec["expected_effective_counts"]["train"], stream_spec["feature_dim"])
    assert val_X.shape == (stream_spec["expected_effective_counts"]["val"], stream_spec["feature_dim"])
    assert int(train_ok.sum()) == stream_spec["expected_valid_counts"]["train"]
    assert int(val_ok.sum()) == stream_spec["expected_valid_counts"]["val"]
    assert np.isfinite(train_X[train_ok]).all()
    assert np.isfinite(val_X[val_ok]).all()
    assert len(set(train_signers.tolist()) & set(val_signers.tolist())) == 0

    tr_csv = pd.read_csv(train_csv_path)
    va_csv = pd.read_csv(val_csv_path)
    te_csv = pd.read_csv(test_csv_path)
    assert len(tr_csv) == stream_spec["expected_effective_counts"]["train"]
    assert len(va_csv) == stream_spec["expected_effective_counts"]["val"]
    assert len(te_csv) == stream_spec["expected_effective_counts"]["test"]
    assert len(set(tr_csv["signer_id"].tolist()) & set(te_csv["signer_id"].tolist())) == 0

    for fold_id in sorted(np.unique(train_folds).tolist()):
        vm = train_folds == fold_id
        tm = ~vm
        assert len(set(train_signers[tm].tolist()) & set(train_signers[vm].tolist())) == 0
        assert len(np.unique(train_y[tm])) == len(class_names)
        assert len(np.unique(train_y[vm])) == len(class_names)

    provenance = {
        "feature_config_relpath": "configs/vocabulary_feature_config.json",
        "feature_config_file_sha256": sha256_file(cfg_path),
        "feature_config_logical_sha256": cfg["config_sha256"],
        "label_mapping_file_sha256": sha256_file(map_path),
        "train_npz_sha256": sha256_file(train_npz_path),
        "val_npz_sha256": sha256_file(val_npz_path),
        "test_npz_sha256_hash_only_unopened": sha256_file(test_npz_path),
        "test_npz_size_bytes": int(test_npz_path.stat().st_size),
        "test_features_loaded_for_classifier": False,
        "train_clips_total": int(len(train_ids)),
        "train_clips_valid": int(train_ok.sum()),
        "val_clips_total": int(len(val_ids)),
        "val_clips_valid": int(val_ok.sum()),
        "val_invalid_video_ids": [str(val_ids[i]) for i in range(len(val_ids)) if not val_ok[i]],
        "cv_folds": sorted(int(f) for f in np.unique(train_folds).tolist()),
    }

    return VocabularyDataset(
        class_names=class_names,
        feature_names=feature_names,
        config_sha256=cfg["config_sha256"],
        provenance=provenance,
        train_video_ids=train_ids,
        train_X=train_X,
        train_y=train_y,
        train_valid_mask=train_ok,
        train_signer_ids=train_signers,
        train_cv_folds=train_folds,
        val_video_ids=val_ids,
        val_X=val_X,
        val_y=val_y,
        val_valid_mask=val_ok,
        val_signer_ids=val_signers,
    )


def load_alphabet_train_val(
    project_root: Path,
    protocol: dict[str, Any],
) -> AlphabetDataset:
    """Nạp Train/Val Alphabet từ artifacts Phase 04 đã xác minh, tuyệt đối không nạp Test features."""
    cfg_path = project_root / "configs/alphabet_feature_config.json"
    map_path = project_root / "configs/alphabet_label_mapping.json"
    train_npz_path = project_root / "data/processed/alphabet/features/train_features.npz"
    val_npz_path = project_root / "data/processed/alphabet/features/val_features.npz"
    test_npz_path = project_root / "data/processed/alphabet/features/test_features.npz"
    train_csv_path = project_root / "data/splits/alphabet/effective_train.csv"
    val_csv_path = project_root / "data/splits/alphabet/effective_val.csv"
    test_csv_path = project_root / "data/splits/alphabet/effective_test.csv"

    for req_p in (
        cfg_path,
        map_path,
        train_npz_path,
        val_npz_path,
        test_npz_path,
        train_csv_path,
        val_csv_path,
        test_csv_path,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(
                f"Thiếu tệp Phase 04 bắt buộc cho Alphabet: {req_p.relative_to(project_root).as_posix()}. "
                "Đặt USE_VALIDATED_FEATURE_CACHE=False hoặc RUN_FULL_RAW_REEXTRACTION=True để tái tạo đầy đủ từ raw/assets "
                "(gồm frozen test_features.npz chỉ phục vụ hash provenance, không đọc vào classifier)."
            )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    stream_spec = protocol["streams"]["alphabet"]

    if cfg.get("status") != "FROZEN_BEFORE_VAL_TEST_EXTRACTION":
        raise ValueError(f"Alphabet config không ở trạng thái khóa: {cfg.get('status')}")
    if cfg.get("config_sha256") != stream_spec["expected_feature_config_sha256"]:
        raise ValueError("Alphabet config_sha256 không khớp baseline Phase 04 đã duyệt.")

    tr_npz = np.load(train_npz_path, allow_pickle=False)
    va_npz = np.load(val_npz_path, allow_pickle=False)

    if str(tr_npz["config_sha256"][0]) != cfg["config_sha256"]:
        raise ValueError("config_sha256 trong train_features.npz Alphabet không khớp.")
    if str(va_npz["config_sha256"][0]) != cfg["config_sha256"]:
        raise ValueError("config_sha256 trong val_features.npz Alphabet không khớp.")

    class_names = list(cfg["classes"])
    if len(class_names) != stream_spec["num_classes"]:
        raise ValueError(f"Số lớp Alphabet phải là {stream_spec['num_classes']}.")

    tr_feat = np.asarray(tr_npz["features"], dtype=np.float32)
    tr_fmask = np.asarray(tr_npz["frame_valid_mask"], dtype=bool)
    tr_cmask = np.asarray(tr_npz["clip_valid_mask"], dtype=bool)
    tr_y = np.asarray(tr_npz["effective_label_ids"], dtype=np.int64)
    tr_signers = np.asarray(tr_npz["signer_groups"], dtype=str)
    tr_folds = np.asarray(tr_npz["val_folds"], dtype=np.int64)
    tr_ids = np.asarray(tr_npz["clip_ids"], dtype=str)
    tr_sel_idx = np.asarray(tr_npz["selected_frame_indices"], dtype=np.int64)

    tr_flat_X = np.asarray(tr_npz["flat_features"], dtype=np.float32)
    tr_flat_cidx = np.asarray(tr_npz["flat_clip_index"], dtype=np.int64)
    tr_flat_y = np.asarray(tr_npz["flat_effective_label_ids"], dtype=np.int64)
    tr_flat_folds = np.asarray(tr_npz["flat_val_folds"], dtype=np.int64)
    tr_flat_w = np.asarray(tr_npz["flat_sample_weights"], dtype=np.float64)

    va_feat = np.asarray(va_npz["features"], dtype=np.float32)
    va_fmask = np.asarray(va_npz["frame_valid_mask"], dtype=bool)
    va_cmask = np.asarray(va_npz["clip_valid_mask"], dtype=bool)
    va_y = np.asarray(va_npz["effective_label_ids"], dtype=np.int64)
    va_signers = np.asarray(va_npz["signer_groups"], dtype=str)
    va_ids = np.asarray(va_npz["clip_ids"], dtype=str)
    va_sel_idx = np.asarray(va_npz["selected_frame_indices"], dtype=np.int64)

    feature_names = [str(x) for x in tr_npz["feature_names"].tolist()]

    # Xác minh đếm mẫu, mặt nạ zero, trọng số bằng 1 mỗi clip hợp lệ, không rò rỉ signer
    assert tr_feat.shape == (
        stream_spec["expected_effective_counts"]["train"],
        stream_spec["frames_per_clip_k"],
        stream_spec["feature_dim"],
    )
    assert va_feat.shape == (
        stream_spec["expected_effective_counts"]["val"],
        stream_spec["frames_per_clip_k"],
        stream_spec["feature_dim"],
    )
    assert int(tr_cmask.sum()) == stream_spec["expected_valid_counts"]["train"]
    assert int(va_cmask.sum()) == stream_spec["expected_valid_counts"]["val"]
    assert int(tr_fmask.sum()) == stream_spec["expected_valid_frames"]["train"]
    assert int(va_fmask.sum()) == stream_spec["expected_valid_frames"]["val"]
    assert tr_flat_X.shape == (stream_spec["expected_valid_frames"]["train"], stream_spec["feature_dim"])
    assert np.isfinite(tr_feat).all() and np.isfinite(va_feat).all() and np.isfinite(tr_flat_X).all()
    assert np.all(tr_feat[~tr_fmask] == 0.0)
    assert np.all(va_feat[~va_fmask] == 0.0)
    assert np.array_equal(tr_flat_X, tr_feat[tr_fmask])
    assert len(set(tr_signers.tolist()) & set(va_signers.tolist())) == 0

    # Kiểm tra tổng sample_weight = 1.0 cho từng valid clip
    weight_sums = np.zeros(len(tr_ids), dtype=np.float64)
    np.add.at(weight_sums, tr_flat_cidx, tr_flat_w)
    assert np.allclose(weight_sums[tr_cmask], 1.0, atol=1e-6)
    assert np.all(weight_sums[~tr_cmask] == 0.0)

    tr_csv = pd.read_csv(train_csv_path)
    va_csv = pd.read_csv(val_csv_path)
    te_csv = pd.read_csv(test_csv_path)
    assert len(tr_csv) == stream_spec["expected_effective_counts"]["train"]
    assert len(va_csv) == stream_spec["expected_effective_counts"]["val"]
    assert len(te_csv) == stream_spec["expected_effective_counts"]["test"]
    assert len(set(tr_csv["signer_group"].tolist()) & set(te_csv["signer_group"].tolist())) == 0

    for fold_id in sorted(np.unique(tr_folds).tolist()):
        vm = tr_folds == fold_id
        tm = ~vm
        assert len(set(tr_signers[tm].tolist()) & set(tr_signers[vm].tolist())) == 0
        assert len(np.unique(tr_y[tm & tr_cmask])) == len(class_names)
        assert len(np.unique(tr_y[vm & tr_cmask])) == len(class_names)

    provenance = {
        "feature_config_relpath": "configs/alphabet_feature_config.json",
        "feature_config_file_sha256": sha256_file(cfg_path),
        "feature_config_logical_sha256": cfg["config_sha256"],
        "label_mapping_file_sha256": sha256_file(map_path),
        "train_npz_sha256": sha256_file(train_npz_path),
        "val_npz_sha256": sha256_file(val_npz_path),
        "test_npz_sha256_hash_only_unopened": sha256_file(test_npz_path),
        "test_npz_size_bytes": int(test_npz_path.stat().st_size),
        "test_features_loaded_for_classifier": False,
        "train_clips_total": int(len(tr_ids)),
        "train_clips_valid": int(tr_cmask.sum()),
        "train_valid_frames": int(tr_fmask.sum()),
        "train_failed_clip_ids": [str(tr_ids[i]) for i in range(len(tr_ids)) if not tr_cmask[i]],
        "val_clips_total": int(len(va_ids)),
        "val_clips_valid": int(va_cmask.sum()),
        "val_valid_frames": int(va_fmask.sum()),
        "cv_folds": sorted(int(f) for f in np.unique(tr_folds).tolist()),
    }

    return AlphabetDataset(
        class_names=class_names,
        feature_names=feature_names,
        config_sha256=cfg["config_sha256"],
        provenance=provenance,
        train_clip_ids=tr_ids,
        train_features_3d=tr_feat,
        train_frame_valid_mask=tr_fmask,
        train_clip_valid_mask=tr_cmask,
        train_y_clip=tr_y,
        train_signer_groups=tr_signers,
        train_val_folds=tr_folds,
        train_selected_frame_indices=tr_sel_idx,
        train_flat_X=tr_flat_X,
        train_flat_clip_index=tr_flat_cidx,
        train_flat_y=tr_flat_y,
        train_flat_val_folds=tr_flat_folds,
        train_flat_sample_weights=tr_flat_w,
        val_clip_ids=va_ids,
        val_features_3d=va_feat,
        val_frame_valid_mask=va_fmask,
        val_clip_valid_mask=va_cmask,
        val_y_clip=va_y,
        val_signer_groups=va_signers,
        val_selected_frame_indices=va_sel_idx,
    )
