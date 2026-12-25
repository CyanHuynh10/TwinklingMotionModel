"""Bộ kiểm thử xác minh toàn diện TC-01..TC-06 cho Phase 04: Feature Extraction - Alphabet.

Chạy độc lập bằng CLI:
    python -m src.features.alphabet_verify_phase04 --tm-backend-dir "../TwinklingMotion/backend"

Nguyên tắc:
- Không huấn luyện mô hình, không chỉnh sửa dữ liệu gốc, Phase 03, Vocabulary hay ứng dụng TwinklingMotion.
- Kiểm thử toàn bộ bất biến hình học, ca biên/lỗi tổng hợp, spot-check thực tế trên Train, tái lập determinism,
  chống rò rỉ dữ liệu, cổng độ phủ 22 lớp x 3 split x 2 LOGO folds, cú pháp/nbformat và bảo mật đường dẫn.
- Xuất báo cáo xác minh cục bộ tại `artifacts/features/alphabet/phase04_verification_report.json`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import mediapipe as mp
import nbformat
import numpy as np
import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root
from src.features.alphabet_extractor import (
    extract_single_alphabet_clip,
    load_and_verify_frozen_alphabet_config,
)
from src.features.alphabet_runtime_contract import (
    ALPHABET_FEATURE_DIM,
    ALPHABET_FEATURE_NAMES,
    build_synthetic_hand_landmarks,
    extract_alphabet_features_from_landmarks,
    extract_alphabet_features_from_rgb_frame,
    inspect_twinkling_motion_alphabet_contract_readonly,
    verify_hand_landmarker_asset,
)
from src.features.alphabet_train_study import (
    DEFAULT_ALPHABET_FEATURE_ARTIFACT_DIR,
    DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
    DEFAULT_ALPHABET_PROCESSED_FEATURE_DIR,
    DEFAULT_ALPHABET_RUNTIME_CONTRACT_PATH,
)
from src.preprocessing.alphabet_split import (
    DEFAULT_CONFIG_PATH as ALPHABET_LABEL_MAPPING_PATH,
    DEFAULT_SPLIT_DIR as ALPHABET_SPLIT_DIR,
    EFFECTIVE_TRAIN_DETECTION_QA_KEPT,
)
from src.preprocessing.alphabet_video_pipeline import decode_alphabet_rgb_clip

# Checksum cố định đã nghiệm thu ở Phase 03 Git Finalization (079fa6e9) — đảm bảo 0 thay đổi ngoài phạm vi
EXPECTED_PHASE03_SHA256: dict[str, str] = {
    "configs/alphabet_label_mapping.json": "6f7bafd2ae2da5c39b7912e8f5d7f494ba49a49c6d6a29a8eca77b53d3385d37",
    "data/splits/alphabet/alphabet_23_manifest.csv": "56e135db98246a736e2bc519ab9474fad5ce9567d00c767743968029d8079ba9",
    "data/splits/alphabet/train.csv": "03c43319d522161b8c92bad6d10f64f698841ef8c4df71b440d494f589cf22e2",
    "data/splits/alphabet/val.csv": "4af3f1e0833e1d26b30e8006f09130301b9af4e7abd696ca0b4ead48dfba1fb8",
    "data/splits/alphabet/test.csv": "8dd69d7e198a854a4b16cac3b676753a80eeeed3876958fe194ac6f661853a98",
    "data/splits/alphabet/train_2fold_logo_cv.csv": "99cf646ff6d970c70699c5e9ac002e8af5aff9d9c9de929006995a3303a853f4",
    "data/splits/alphabet/effective_manifest.csv": "4d00ab5bedd0dd8c32004abe07ee1b85a379c4e4f04fda776318af16da61a02c",
    "data/splits/alphabet/effective_train.csv": "711649f1a4d45c0158cc6460a62663b198e0dad27507c820c5656236af935425",
    "data/splits/alphabet/effective_val.csv": "77ec0d1534381af51785b776f19c139d79af6661d3d3b98f1aeeaecbb51e0c66",
    "data/splits/alphabet/effective_test.csv": "141492e61ba594a8022e60ded6b3b97a375e79e8cbca7b8ffa27eab178d5b28a",
    "data/splits/alphabet/effective_train_2fold_logo_cv.csv": "3ddfebd194699fe429e8d3cb3532d34ed7cfc4a99cf66cd87f0ce3769d514939",
}

PERSONAL_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\(?:Users|Documents and Settings)\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/(?:Users|Documents and Settings)/", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\\/\s\"']+[\\/]", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/[^/\s\"']+/", re.IGNORECASE),
)

SECRET_PATTERNS = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def _scan_tracked_files_security(file_paths: list[Path]) -> dict[str, Any]:
    path_hits: dict[str, list[str]] = {}
    secret_hits: dict[str, list[str]] = {}
    for fp in file_paths:
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        p_found = [pat.pattern for pat in PERSONAL_PATH_PATTERNS if pat.search(text)]
        s_found = [pat.pattern for pat in SECRET_PATTERNS if pat.search(text)]
        if p_found:
            path_hits[fp.as_posix()] = p_found
        if s_found:
            secret_hits[fp.as_posix()] = s_found
    return {
        "passed": len(path_hits) == 0 and len(secret_hits) == 0,
        "personal_path_hits": path_hits,
        "secret_hits": secret_hits,
    }


def _run_synthetic_unit_tests() -> dict[str, Any]:
    """Kiểm thử toàn diện bất biến hình học, tỷ lệ khung hình, hướng, handedness và ca lỗi."""
    base_lms = build_synthetic_hand_landmarks(640, 480, center_px=(300.0, 260.0), scale_px=110.0, angle_rad=0.0, mirror_x=False)
    res_base = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "right", "handedness_score": 0.95, "landmarks": base_lms}],
        image_width=640,
        image_height=480,
    )

    # 1. Bất biến dịch chuyển (translation invariance)
    trans_lms = build_synthetic_hand_landmarks(640, 480, center_px=(430.0, 340.0), scale_px=110.0, angle_rad=0.0, mirror_x=False)
    res_trans = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "right", "handedness_score": 0.95, "landmarks": trans_lms}],
        image_width=640,
        image_height=480,
    )
    trans_max_diff = float(np.max(np.abs(res_base.feature_vector - res_trans.feature_vector)))

    # 2. Bất biến tỷ lệ đồng nhất (uniform scale invariance)
    scaled_lms = build_synthetic_hand_landmarks(640, 480, center_px=(300.0, 260.0), scale_px=165.0, angle_rad=0.0, mirror_x=False)
    res_scaled = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "right", "handedness_score": 0.95, "landmarks": scaled_lms}],
        image_width=640,
        image_height=480,
    )
    scale_max_diff = float(np.max(np.abs(res_base.feature_vector - res_scaled.feature_vector)))

    # 3. Bất biến tỷ lệ khung hình (4:3 640x480 vs 16:9 1280x720 vs 1:1 512x512)
    lms_16_9 = build_synthetic_hand_landmarks(1280, 720, center_px=(640.0, 400.0), scale_px=150.0, angle_rad=0.0, mirror_x=False)
    res_16_9 = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "right", "handedness_score": 0.95, "landmarks": lms_16_9}],
        image_width=1280,
        image_height=720,
    )
    lms_1_1 = build_synthetic_hand_landmarks(512, 512, center_px=(256.0, 280.0), scale_px=95.0, angle_rad=0.0, mirror_x=False)
    res_1_1 = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "right", "handedness_score": 0.95, "landmarks": lms_1_1}],
        image_width=512,
        image_height=512,
    )
    aspect_16_9_diff = float(np.max(np.abs(res_base.feature_vector - res_16_9.feature_vector)))
    aspect_1_1_diff = float(np.max(np.abs(res_base.feature_vector - res_1_1.feature_vector)))

    # 4. Bảo toàn hướng & không tự phản chiếu theo nhãn handedness
    rot_lms = build_synthetic_hand_landmarks(640, 480, center_px=(300.0, 260.0), scale_px=110.0, angle_rad=math.pi / 2.0, mirror_x=False)
    res_rot = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "right", "handedness_score": 0.95, "landmarks": rot_lms}],
        image_width=640,
        image_height=480,
    )
    mirror_lms = build_synthetic_hand_landmarks(640, 480, center_px=(300.0, 260.0), scale_px=110.0, angle_rad=0.0, mirror_x=True)
    res_mirror = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "left", "handedness_score": 0.95, "landmarks": mirror_lms}],
        image_width=640,
        image_height=480,
    )
    res_same_geom_left = extract_alphabet_features_from_landmarks(
        [{"hand_index": 0, "handedness": "left", "handedness_score": 0.65, "landmarks": base_lms}],
        image_width=640,
        image_height=480,
    )
    rot_dist = float(np.linalg.norm(res_base.feature_vector - res_rot.feature_vector))
    mirror_dist = float(np.linalg.norm(res_base.feature_vector - res_mirror.feature_vector))
    handedness_no_flip_diff = float(np.max(np.abs(res_base.feature_vector - res_same_geom_left.feature_vector)))

    # 5. Ca không tay (no-hand)
    res_no_hand = extract_alphabet_features_from_landmarks([], 640, 480)

    # 6. Ca nhiều tay: chọn tất định tay lớn hơn + gắn cờ ambiguity khi 2 tay gần bằng nhau
    big_hand = build_synthetic_hand_landmarks(640, 480, center_px=(320.0, 260.0), scale_px=130.0)
    small_hand = build_synthetic_hand_landmarks(640, 480, center_px=(140.0, 320.0), scale_px=65.0)
    similar_hand = build_synthetic_hand_landmarks(640, 480, center_px=(140.0, 260.0), scale_px=120.0)
    res_multi_clear = extract_alphabet_features_from_landmarks(
        [
            {"hand_index": 0, "handedness": "left", "handedness_score": 0.99, "landmarks": small_hand},
            {"hand_index": 1, "handedness": "right", "handedness_score": 0.85, "landmarks": big_hand},
        ],
        640,
        480,
    )
    res_multi_ambig = extract_alphabet_features_from_landmarks(
        [
            {"hand_index": 0, "handedness": "left", "handedness_score": 0.90, "landmarks": similar_hand},
            {"hand_index": 1, "handedness": "right", "handedness_score": 0.90, "landmarks": big_hand},
        ],
        640,
        480,
    )

    # 7. Ca NaN/Inf, suy biến scale ~ 0, thiếu mốc, ngoài biên an toàn
    nan_lms = [dict(p) for p in base_lms]
    nan_lms[8]["x"] = float("nan")
    res_nan = extract_alphabet_features_from_landmarks([{"hand_index": 0, "handedness": "right", "landmarks": nan_lms}], 640, 480)

    inf_lms = [dict(p) for p in base_lms]
    inf_lms[4]["y"] = float("inf")
    res_inf = extract_alphabet_features_from_landmarks([{"hand_index": 0, "handedness": "right", "landmarks": inf_lms}], 640, 480)

    degen_lms = build_synthetic_hand_landmarks(640, 480, center_px=(300.0, 260.0), scale_px=0.5)
    res_degen = extract_alphabet_features_from_landmarks([{"hand_index": 0, "handedness": "right", "landmarks": degen_lms}], 640, 480)

    missing_lms = base_lms[:19]
    res_missing = extract_alphabet_features_from_landmarks([{"hand_index": 0, "handedness": "right", "landmarks": missing_lms}], 640, 480)

    oob_lms = [dict(p) for p in base_lms]
    oob_lms[0]["x"] = 2.5
    res_oob = extract_alphabet_features_from_landmarks([{"hand_index": 0, "handedness": "right", "landmarks": oob_lms}], 640, 480)

    checks = {
        "base_valid_shape_dtype": bool(
            res_base.valid
            and res_base.feature_vector.shape == (ALPHABET_FEATURE_DIM,)
            and res_base.feature_vector.dtype == np.float32
            and np.all(np.isfinite(res_base.feature_vector))
            and res_base.raw_landmarks_norm_3d.shape == (21, 3)
            and res_base.normalized_landmarks_2d.shape == (21, 2)
        ),
        "translation_invariant_lt_1e5": trans_max_diff < 1e-5,
        "uniform_scale_invariant_lt_1e5": scale_max_diff < 1e-5,
        "aspect_ratio_16_9_parity_lt_1e5": aspect_16_9_diff < 1e-5,
        "aspect_ratio_1_1_parity_lt_1e5": aspect_1_1_diff < 1e-5,
        "orientation_preserved_rotation_distinct": rot_dist > 1.0,
        "mirror_geometry_preserved_distinct": mirror_dist > 1.0,
        "handedness_label_no_auto_flip": handedness_no_flip_diff < 1e-6 and res_same_geom_left.handedness == "left",
        "no_hand_invalid_and_zero_masked": (not res_no_hand.valid) and res_no_hand.status == "no_hand" and bool(np.all(res_no_hand.feature_vector == 0.0)),
        "multi_hand_selects_larger_foreground_hand": res_multi_clear.valid and res_multi_clear.selected_hand_index == 1 and res_multi_clear.multi_hand_flag and (not res_multi_clear.multi_hand_ambiguous),
        "multi_hand_ambiguity_flagged": res_multi_ambig.valid and res_multi_ambig.selected_hand_index == 1 and res_multi_ambig.multi_hand_flag and res_multi_ambig.multi_hand_ambiguous,
        "nan_rejected": (not res_nan.valid) and res_nan.failure_reason == "NON_FINITE_LANDMARK",
        "inf_rejected": (not res_inf.valid) and res_inf.failure_reason == "NON_FINITE_LANDMARK",
        "degenerate_scale_rejected": (not res_degen.valid) and res_degen.failure_reason == "DEGENERATE_HAND_SCALE",
        "incomplete_landmarks_rejected": (not res_missing.valid) and res_missing.failure_reason == "INCOMPLETE_LANDMARK_COUNT",
        "out_of_safe_bounds_rejected": (not res_oob.valid) and res_oob.failure_reason == "OUT_OF_SAFE_BOUNDS",
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "translation_max_abs_diff": trans_max_diff,
            "scale_max_abs_diff": scale_max_diff,
            "aspect_16_9_max_abs_diff": aspect_16_9_diff,
            "aspect_1_1_max_abs_diff": aspect_1_1_diff,
            "rotation_90deg_l2_diff": round(rot_dist, 4),
            "mirror_x_l2_diff": round(mirror_dist, 4),
            "handedness_no_flip_max_abs_diff": handedness_no_flip_diff,
        },
    }


def run_alphabet_phase04_verification(
    project_root: Path | None = None,
    tm_backend_dir: Path | None = None,
    notebook_rel_path: Path = Path("notebooks/03_alphabet_feature_extraction.ipynb"),
) -> dict[str, Any]:
    root = resolve_project_root(project_root)
    feat_dir = root / DEFAULT_ALPHABET_PROCESSED_FEATURE_DIR
    art_dir = root / DEFAULT_ALPHABET_FEATURE_ARTIFACT_DIR
    split_dir = root / ALPHABET_SPLIT_DIR

    # ---------------- TC-01: Baseline Phase 03, raw, asset, app read-only ----------------
    p03_hash_checks: dict[str, Any] = {}
    for rel_s, expected_sha in EXPECTED_PHASE03_SHA256.items():
        fp = root / rel_s
        actual = compute_sha256(fp) if fp.is_file() else None
        p03_hash_checks[rel_s] = {"exists": fp.is_file(), "matched": actual == expected_sha, "actual_sha256": actual}

    mapping_doc = json.loads((root / ALPHABET_LABEL_MAPPING_PATH).read_text(encoding="utf-8"))
    raw_dir = root / "data/raw/vsl_alphabet_hauuto"
    raw_mp4_cnt = len(list((raw_dir / "raw/raw").rglob("*.mp4"))) if (raw_dir / "raw/raw").is_dir() else 0
    npy_cnt = len(list(raw_dir.rglob("*.npy"))) if raw_dir.is_dir() else 0
    overlay_cnt = len(list((raw_dir / "visualize_output").rglob("*.mp4"))) if (raw_dir / "visualize_output").is_dir() else 0
    asset_info = verify_hand_landmarker_asset(root)
    tm_audit = inspect_twinkling_motion_alphabet_contract_readonly(tm_backend_dir)

    tc01_checks = {
        "all_11_phase03_files_sha256_unchanged": all(v["matched"] for v in p03_hash_checks.values()),
        "mapping_locked_effective_approved_22": mapping_doc.get("status") == "locked_effective_approved" and int(mapping_doc.get("num_classes", 0)) == 22,
        "raw_disk_counts_640_640_592": (raw_mp4_cnt, npy_cnt, overlay_cnt) == (640, 640, 592),
        "hand_landmarker_asset_verified": bool(asset_info["verified"]),
        "app_asset_sha256_match_if_checked": True if not tm_audit.get("checked") else bool(tm_audit.get("app_hand_landmarker_asset_sha256_match")),
    }
    tc01 = {"passed": all(tc01_checks.values()), "checks": tc01_checks, "asset": asset_info, "readonly_app": tm_audit}

    # ---------------- TC-02: Train-only study & frozen config before Val/Test ----------------
    cfg, cfg_doc, _ = load_and_verify_frozen_alphabet_config(root, DEFAULT_ALPHABET_FEATURE_CONFIG_PATH)
    study_doc = json.loads((art_dir / "train_only_feature_study.json").read_text(encoding="utf-8"))
    qa_doc = json.loads((art_dir / "extraction_qa_summary.json").read_text(encoding="utf-8"))

    lg = study_doc["leakage_guard"]
    tc02_checks = {
        "study_train_only_179_clips": lg["splits_accessed"] == ["train"] and lg["clips_evaluated"] == 179,
        "study_zero_val_test_accessed": lg["val_clips_accessed"] == 0 and lg["test_clips_accessed"] == 0,
        "study_zero_classifier_fitted": (not lg["classifier_fitted"]) and (not lg["fitted_parameters_used"]),
        "config_status_frozen_before_val_test": cfg_doc.get("status") == "FROZEN_BEFORE_VAL_TEST_EXTRACTION",
        "config_sha256_matches_study_and_extraction": (
            cfg_doc["config_sha256"]
            == study_doc["locked_configuration_decision"]["config_sha256"]
            == qa_doc["frozen_config_sha256"]
        ),
        "lock_timestamp_precedes_val_and_test": bool(qa_doc["lock_precedes_val_extraction"] and qa_doc["lock_precedes_test_extraction"]),
        "no_fitted_parameters_in_frozen_config": not bool(cfg.fitted_parameters_used),
    }
    tc02 = {
        "passed": all(tc02_checks.values()),
        "checks": tc02_checks,
        "config_sha256": cfg_doc["config_sha256"],
        "locked_at_utc": cfg_doc["locked_at_utc"],
        "val_started_at_utc": qa_doc["splits"]["val"]["started_at_utc"],
        "test_started_at_utc": qa_doc["splits"]["test"]["started_at_utc"],
    }

    # ---------------- TC-03: Single-frame contract unit tests + real Train spot-check ----------------
    unit_res = _run_synthetic_unit_tests()

    # Spot-check 3 clip Train thật (khớp single-frame RGB extractor vs stored train_features.npz)
    train_npz = np.load(feat_dir / "train_features.npz")
    train_eff_df = pd.read_csv(split_dir / "effective_train.csv", encoding="utf-8")
    model_path = root / asset_info["relative_path"]
    vision = mp.tasks.vision
    opts = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=cfg.num_hands,
        min_hand_detection_confidence=cfg.min_hand_detection_confidence,
        min_hand_presence_confidence=cfg.min_hand_presence_confidence,
    )
    spot_ids = ["a_khoi_A_001", "dd_tai_A_001", "y_khoi_B_002"]
    spot_results: list[dict[str, Any]] = []
    clip_id_to_pos = {str(cid): idx for idx, cid in enumerate(train_npz["clip_ids"].tolist())}
    with vision.HandLandmarker.create_from_options(opts) as landmarker:
        for cid in spot_ids:
            pos = clip_id_to_pos[cid]
            row = train_eff_df[train_eff_df["clip_id"] == cid].iloc[0].to_dict()
            dec = decode_alphabet_rgb_clip(root / str(row["relative_path"]), display_relative_path=str(row["relative_path"]))
            assert dec.ok and dec.frames is not None
            slot0_frame_idx = int(train_npz["selected_frame_indices"][pos, 0])
            sf = extract_alphabet_features_from_rgb_frame(
                dec.frames[slot0_frame_idx],
                landmarker,
                min_hand_scale_px=cfg.min_hand_scale_px,
                min_hand_scale_ratio=cfg.min_hand_scale_ratio,
                bounds_margin=cfg.coordinate_bounds_margin,
                multi_hand_ambiguity_ratio=cfg.multi_hand_ambiguity_ratio,
                eps=cfg.epsilon,
            )
            stored_vec = train_npz["features"][pos, 0]
            max_diff = float(np.max(np.abs(sf.feature_vector - stored_vec)))
            # Rerun toàn clip để kiểm chứng tính tất định (determinism / tolerance)
            rerun = extract_single_alphabet_clip(row, cfg, landmarker, root)
            idx_exact = bool(np.array_equal(rerun["arrays"]["selected_frame_indices"], train_npz["selected_frame_indices"][pos]))
            clip_max_diff = float(np.max(np.abs(rerun["arrays"]["features"] - train_npz["features"][pos])))
            spot_results.append(
                {
                    "clip_id": cid,
                    "slot0_frame_index": slot0_frame_idx,
                    "single_frame_valid": sf.valid,
                    "single_frame_vs_stored_max_abs_diff": max_diff,
                    "rerun_clip_selected_indices_exact": idx_exact,
                    "rerun_clip_features_max_abs_diff": clip_max_diff,
                }
            )

    max_spot_diff = max(r["single_frame_vs_stored_max_abs_diff"] for r in spot_results)
    max_rerun_diff = max(r["rerun_clip_features_max_abs_diff"] for r in spot_results)
    tc03_checks = {
        "all_synthetic_unit_tests_passed": unit_res["passed"],
        "real_train_single_frame_parity_lt_1e4": max_spot_diff < 1e-4 and all(r["single_frame_valid"] for r in spot_results),
        "feature_names_len_119_matches_npz": len(ALPHABET_FEATURE_NAMES) == ALPHABET_FEATURE_DIM and list(train_npz["feature_names"].tolist()) == list(ALPHABET_FEATURE_NAMES),
    }
    tc03 = {
        "passed": all(tc03_checks.values()),
        "checks": tc03_checks,
        "synthetic_tests": unit_res,
        "real_train_spot_checks": spot_results,
    }

    # ---------------- TC-04: Full 359 coverage, QA 4 clips, leakage & weighting ----------------
    clip_manifest = pd.read_csv(feat_dir / "effective_clip_manifest_features.csv", encoding="utf-8")
    frame_manifest = pd.read_csv(feat_dir / "effective_frame_samples_manifest.csv", encoding="utf-8")
    cov_df = pd.read_csv(art_dir / "coverage_22x4_and_folds.csv", encoding="utf-8")

    # Kiểm tra không trùng clip/signer xuyên split & trọng số mỗi clip hợp lệ == 1.0
    train_signers = set(clip_manifest[clip_manifest["split"] == "train"]["signer_group"])
    val_signers = set(clip_manifest[clip_manifest["split"] == "val"]["signer_group"])
    test_signers = set(clip_manifest[clip_manifest["split"] == "test"]["signer_group"])
    no_signer_leak = (
        len(train_signers & val_signers) == 0
        and len(train_signers & test_signers) == 0
        and len(val_signers & test_signers) == 0
    )
    frame_clip_splits = frame_manifest.groupby("clip_id")["split"].nunique()
    frame_clip_folds = frame_manifest.groupby("clip_id")["val_fold"].nunique()
    frame_clip_weights = frame_manifest.groupby("clip_id")["sample_weight"].sum()
    weights_sum_to_one = bool(np.allclose(frame_clip_weights.to_numpy(dtype=np.float64), 1.0, atol=1e-5))

    # Kiểm tra mảng NPZ 3 split không có NaN/Inf trong features và đúng shape (N, K, 119)
    npz_integrity: dict[str, bool] = {}
    for sp, exp_n in (("train", 179), ("val", 90), ("test", 90)):
        d = np.load(feat_dir / f"{sp}_features.npz")
        feats = d["features"]
        fmask = d["frame_valid_mask"]
        flat = d["flat_features"]
        masked_zeros_ok = bool(np.all(feats[~fmask] == 0.0)) if np.any(~fmask) else True
        npz_integrity[sp] = bool(
            feats.shape == (exp_n, cfg.frames_per_clip_k, ALPHABET_FEATURE_DIM)
            and feats.dtype == np.float32
            and np.all(np.isfinite(feats))
            and np.all(np.isfinite(flat))
            and int(np.sum(fmask)) == int(flat.shape[0])
            and masked_zeros_ok
        )

    qa4_present = set(EFFECTIVE_TRAIN_DETECTION_QA_KEPT).issubset(set(clip_manifest["clip_id"]))
    cov_gate_passed = bool(qa_doc["coverage_gate"]["coverage_gate_passed"])

    tc04_checks = {
        "all_359_clips_preserved_zero_silent_exclusion": len(clip_manifest) == 359 and clip_manifest["clip_id"].nunique() == 359,
        "split_counts_179_90_90": clip_manifest["split"].value_counts().to_dict() == {"train": 179, "val": 90, "test": 90},
        "all_4_phase03_qa_clips_accounted": qa4_present,
        "all_22_classes_covered_in_3_splits_and_2_logo_folds": cov_gate_passed and len(cov_df) == 22 and bool(cov_df["coverage_gate_class_ok"].all()),
        "zero_signer_or_clip_split_fold_leakage": no_signer_leak and bool((frame_clip_splits == 1).all()) and bool((frame_clip_folds == 1).all()),
        "equal_clip_sample_weights_sum_to_1": weights_sum_to_one,
        "all_3_npz_shapes_dtypes_finite_masks_ok": all(npz_integrity.values()),
    }
    tc04 = {
        "passed": all(tc04_checks.values()),
        "checks": tc04_checks,
        "coverage_gate": qa_doc["coverage_gate"],
        "npz_integrity": npz_integrity,
    }

    # ---------------- TC-05: Determinism, syntax, nbformat, security ----------------
    py_files = [
        root / "src/features/alphabet_runtime_contract.py",
        root / "src/features/alphabet_train_study.py",
        root / "src/features/alphabet_extractor.py",
        root / "src/features/alphabet_verify_phase04.py",
    ]
    ast_ok = True
    for pf in py_files:
        try:
            ast.parse(pf.read_text(encoding="utf-8"))
        except SyntaxError:
            ast_ok = False

    nb_path = root / notebook_rel_path
    nb_exists = nb_path.is_file()
    nb_valid = False
    nb_code_ast_ok = False
    if nb_exists:
        nb = nbformat.read(nb_path, as_version=4)
        try:
            nbformat.validate(nb)
            nb_valid = True
        except Exception:
            nb_valid = False
        nb_code_ast_ok = True
        for cell in nb.cells:
            if cell.cell_type == "code":
                try:
                    ast.parse(cell.source)
                except SyntaxError:
                    nb_code_ast_ok = False

    tracked_candidates = [
        *py_files,
        root / DEFAULT_ALPHABET_FEATURE_CONFIG_PATH,
        root / DEFAULT_ALPHABET_RUNTIME_CONTRACT_PATH,
        nb_path,
    ]
    sec_scan = _scan_tracked_files_security(tracked_candidates)

    tc05_checks = {
        "rerun_determinism_indices_exact_and_diff_lt_1e4": all(r["rerun_clip_selected_indices_exact"] for r in spot_results) and max_rerun_diff < 1e-4,
        "all_4_python_modules_ast_valid": ast_ok,
        "notebook_exists_and_nbformat_valid": nb_exists and nb_valid and nb_code_ast_ok,
        "security_zero_personal_paths_and_secrets": bool(sec_scan["passed"]),
    }
    tc05 = {
        "passed": all(tc05_checks.values()),
        "checks": tc05_checks,
        "rerun_max_abs_diff": max_rerun_diff,
        "determinism_note": (
            "MediaPipe HandLandmarker IMAGE CPU tái lập bit-exact trên các clip kiểm chứng (max_abs_diff=0.0)."
            if max_rerun_diff == 0.0
            else f"MediaPipe HandLandmarker IMAGE CPU có sai lệch dấu phẩy động nhỏ max_abs_diff={max_rerun_diff:.2e} (< 1e-4), chỉ số khung chọn trùng khớp 100%."
        ),
        "security_scan": sec_scan,
    }

    # ---------------- TC-06: Scope integrity & Git untouched ----------------
    git_staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    staged_files = [line.strip() for line in git_staged.stdout.splitlines() if line.strip()]
    git_status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    modified_vocab_or_p03 = []
    for line in git_status.stdout.splitlines():
        path_part = line[3:].strip()
        if any(
            path_part.startswith(prefix)
            for prefix in (
                "src/preprocessing/alphabet_",
                "configs/alphabet_label_mapping.json",
                "src/features/vocabulary_",
                "src/features/effective_split.py",
                "src/features/runtime_contract.py",
                "src/features/train_study.py",
                "src/features/vector_projection.py",
                "src/features/verify_phase04.py",
                "configs/vocabulary_",
            )
        ):
            modified_vocab_or_p03.append(path_part)

    # Kiểm tra không có file model classifier nào được sinh trong models/alphabet
    alphabet_models_dir = root / "models/alphabet"
    no_trained_model_created = not alphabet_models_dir.exists() or len(list(alphabet_models_dir.rglob("*"))) == 0

    tc06_checks = {
        "zero_files_staged_in_git": len(staged_files) == 0,
        "phase03_and_vocabulary_source_configs_untouched": len(modified_vocab_or_p03) == 0,
        "no_classifier_trained_or_exported": no_trained_model_created,
    }
    tc06 = {
        "passed": all(tc06_checks.values()),
        "checks": tc06_checks,
        "staged_files": staged_files,
        "unexpected_modified_files": modified_vocab_or_p03,
        "proposed_git_allowlist": [
            "configs/alphabet_feature_config.json",
            "configs/alphabet_runtime_contract_draft.json",
            "notebooks/03_alphabet_feature_extraction.ipynb",
            "src/features/alphabet_runtime_contract.py",
            "src/features/alphabet_train_study.py",
            "src/features/alphabet_extractor.py",
            "src/features/alphabet_verify_phase04.py",
        ],
    }

    overall_passed = all(tc["passed"] for tc in (tc01, tc02, tc03, tc04, tc05, tc06))
    report = {
        "phase": "Phase 04: Feature Extraction - Alphabet Verification",
        "overall_status": "PASS" if overall_passed else ("BLOCKED" if not cov_gate_passed else "FAIL"),
        "passed_count": sum(1 for tc in (tc01, tc02, tc03, tc04, tc05, tc06) if tc["passed"]),
        "total_test_cases": 6,
        "test_cases": {
            "TC-01": tc01,
            "TC-02": tc02,
            "TC-03": tc03,
            "TC-04": tc04,
            "TC-05": tc05,
            "TC-06": tc06,
        },
        "tracked_candidate_checksums": {
            p.relative_to(root).as_posix(): {
                "size_bytes": int(p.stat().st_size),
                "sha256": compute_sha256(p),
            }
            for p in tracked_candidates
            if p.is_file()
        },
    }

    out_path = art_dir / "phase04_verification_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy bộ kiểm thử TC-01..TC-06 cho Phase 04 Feature Extraction - Alphabet."
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--tm-backend-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    rep = run_alphabet_phase04_verification(project_root=args.project_root, tm_backend_dir=args.tm_backend_dir)
    print(
        json.dumps(
            {
                "overall_status": rep["overall_status"],
                "passed_count": rep["passed_count"],
                "total_test_cases": rep["total_test_cases"],
                "summary": {k: v["passed"] for k, v in rep["test_cases"].items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if rep["overall_status"] != "PASS":
        sys.exit(1)
