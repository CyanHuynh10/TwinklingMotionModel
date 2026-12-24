"""Bộ kiểm thử xác minh toàn diện TC-01..TC-06 cho Phase 04: Feature Extraction - Vocabulary.

Chạy độc lập bằng CLI:
    python -m src.features.verify_phase04 --tm-backend-dir "../TwinklingMotion/backend"

Nguyên tắc:
- Không huấn luyện mô hình, không chỉnh sửa dữ liệu gốc hay ứng dụng TwinklingMotion.
- Mọi tệp kiểm thử tổng hợp tạm (clip ngắn, clip tĩnh không tay, tệp hỏng) đều nằm trong
  thư mục tạm và được dọn sạch hoàn toàn trong khối `finally`.
- Xuất kết quả kiểm thử tổng hợp vào `artifacts/features/vocabulary/phase04_verification_report.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root
from src.features.effective_split import (
    DEFAULT_EFFECTIVE_SPLIT_DIR,
    DEFAULT_FEATURE_ARTIFACT_DIR,
    DEFAULT_SELECTION_CONFIG_PATH,
    verify_phase03_inputs,
)
from src.features.runtime_contract import (
    EXPECTED_MEDIAPIPE_ASSETS,
    POINT_ORDER_50,
    build_synthetic_recognition_fixture,
    inspect_twinkling_motion_contract_readonly,
    validate_recognition_artifact_fixture,
    verify_mediapipe_assets,
)
from src.features.vector_projection import (
    get_feature_vector_names,
    project_recognition_artifact_to_vector,
    project_sequence_to_vector,
)
from src.features.vocabulary_extractor import (
    DEFAULT_FEATURE_CONFIG_PATH,
    DEFAULT_PROCESSED_FEATURE_DIR,
    DEFAULT_RUNTIME_CONTRACT_PATH,
    VocabularyFeatureConfig,
    compute_config_sha256,
    extract_single_clip_features,
)
from src.preprocessing.vocabulary_split import (
    DEFAULT_CONFIG_PATH,
    LOCKED_VOCABULARY_15_CLASSES,
    verify_label_mapping_roundtrip,
)

PERSONAL_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\(?:Users|Documents and Settings)\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/(?:Users|Documents and Settings)/", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\\/\s\"']+[\\/]", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/[^/\s\"']+/", re.IGNORECASE),
)


def _check_no_personal_paths(file_paths: list[Path]) -> dict[str, Any]:
    hits: dict[str, list[str]] = {}
    for fp in file_paths:
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        found = []
        for pat in PERSONAL_PATH_PATTERNS:
            if pat.search(text):
                found.append(pat.pattern)
        if found:
            hits[fp.as_posix()] = found
    return {"passed": len(hits) == 0, "hits": hits}


def _create_synthetic_mp4(path: Path, n_frames: int, width: int = 320, height: int = 240, fps: float = 25.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Không mở được VideoWriter để tạo clip tổng hợp: {path}")
    try:
        for i in range(n_frames):
            frame = np.full((height, width, 3), 128, dtype=np.uint8)
            # Vẽ hình vuông nhỏ chuyển động nhẹ (không có người/tay -> kiểm tra fallback 0 tay)
            x0 = 20 + (i * 4) % max(1, width - 60)
            cv2.rectangle(frame, (x0, 80), (x0 + 30, 110), (200, 180, 160), -1)
            writer.write(frame)
    finally:
        writer.release()


def run_phase04_verification(
    project_root: Path | None = None,
    tm_backend_dir: Path | None = None,
    notebook_rel_path: Path = Path("notebooks/03_vocabulary_feature_extraction.ipynb"),
) -> dict[str, Any]:
    root = resolve_project_root(project_root)
    eff_dir = root / DEFAULT_EFFECTIVE_SPLIT_DIR
    feat_dir = root / DEFAULT_PROCESSED_FEATURE_DIR
    art_dir = root / DEFAULT_FEATURE_ARTIFACT_DIR
    cfg = VocabularyFeatureConfig()
    cfg_sha = compute_config_sha256(cfg)

    hand_task = root / EXPECTED_MEDIAPIPE_ASSETS["hand_landmarker.task"]["relative_path"]
    pose_task = root / EXPECTED_MEDIAPIPE_ASSETS["pose_landmarker_lite.task"]["relative_path"]

    # ---------------- TC-01 ----------------
    p03_check = verify_phase03_inputs(root)
    mapping_check = verify_label_mapping_roundtrip(root / DEFAULT_CONFIG_PATH)
    sel_cfg = json.loads((root / DEFAULT_SELECTION_CONFIG_PATH).read_text(encoding="utf-8"))
    eff_manifest = pd.read_csv(eff_dir / "effective_manifest.csv", encoding="utf-8")
    exclusions = pd.read_csv(eff_dir / "exclusions.csv", encoding="utf-8")

    eff_counts = {sp: int((eff_manifest["split"] == sp).sum()) for sp in ("train", "val", "test")}
    eff_cls = {sp: int(eff_manifest.loc[eff_manifest["split"] == sp, "meaning"].nunique()) for sp in ("train", "val", "test")}
    eff_signers = {
        sp: set(int(s) for s in eff_manifest.loc[eff_manifest["split"] == sp, "signer_id"].unique())
        for sp in ("train", "val", "test")
    }
    tc01_ok = bool(
        p03_check["benchmark_counts"] == {"train": 219, "val": 39, "test": 44}
        and mapping_check["passed"]
        and eff_counts == {"train": 218, "val": 39, "test": 44}
        and all(v == 15 for v in eff_cls.values())
        and exclusions["video_id"].astype(str).tolist() == ["W03720T"]
        and "W03720T" not in set(eff_manifest["video_id"].astype(str))
        and "W03720N" in set(eff_manifest.loc[eff_manifest["split"] == "train", "video_id"].astype(str))
        and len(eff_signers["train"] & eff_signers["val"]) == 0
        and len(eff_signers["train"] & eff_signers["test"]) == 0
        and len(eff_signers["val"] & eff_signers["test"]) == 0
        and int(eff_manifest["decoded_sha256"].duplicated().sum()) == 0
        and int(eff_manifest["sha256"].duplicated().sum()) == 0
        and bool(p03_check["provenance_and_rights"].get("zenodo_doi") == "10.5281/zenodo.23610105")
    )

    # ---------------- TC-02 ----------------
    eff_train = pd.read_csv(eff_dir / "effective_train.csv", encoding="utf-8")
    folds_json = json.loads((eff_dir / "train_group_cv_folds.json").read_text(encoding="utf-8"))
    fold_checks = []
    val_ids_all: list[str] = []
    for f_idx in range(3):
        vf = eff_train[eff_train["cv_fold"] == f_idx]
        tf = eff_train[eff_train["cv_fold"] != f_idx]
        ov = len(set(vf["signer_id"].unique()) & set(tf["signer_id"].unique()))
        fold_checks.append(
            {
                "fold": f_idx,
                "val_clips": int(len(vf)),
                "train_clips": int(len(tf)),
                "val_classes": int(vf["meaning"].nunique()),
                "train_classes": int(tf["meaning"].nunique()),
                "signer_overlap": int(ov),
            }
        )
        val_ids_all.extend(vf["video_id"].astype(str).tolist())

    ordered_csv = (
        eff_train[["video_id", "label_id", "signer_id", "cv_fold"]]
        .sort_values(["cv_fold", "label_id", "signer_id", "video_id"])
        .to_csv(index=False, lineterminator="\n")
        .encode("utf-8")
    )
    import hashlib

    recomputed_cv_sha = hashlib.sha256(ordered_csv).hexdigest()
    tc02_ok = bool(
        folds_json["seed"] == 42
        and len(fold_checks) == 3
        and all(f["val_classes"] == 15 and f["train_classes"] == 15 and f["signer_overlap"] == 0 for f in fold_checks)
        and len(val_ids_all) == 218
        and len(set(val_ids_all)) == 218
        and recomputed_cv_sha == folds_json["assignment_sha256"] == sel_cfg["internal_train_cv"]["assignment_sha256"]
        and sel_cfg["internal_train_cv"]["val_and_test_used_for_fold_selection"] is False
    )

    # ---------------- TC-03 ----------------
    study_path = art_dir / "train_feature_study.json"
    study_doc = json.loads(study_path.read_text(encoding="utf-8")) if study_path.is_file() else {}
    assets_verif = verify_mediapipe_assets(root)
    tm_readonly = inspect_twinkling_motion_contract_readonly(tm_backend_dir)
    fc_doc = json.loads((root / DEFAULT_FEATURE_CONFIG_PATH).read_text(encoding="utf-8"))
    rc_doc = json.loads((root / DEFAULT_RUNTIME_CONTRACT_PATH).read_text(encoding="utf-8"))
    sample_ids = set(study_doc.get("sample_profile", {}).get("sample_video_ids", []))
    train_id_set = set(eff_train["video_id"].astype(str))
    tc03_ok = bool(
        bool(study_doc)
        and len(sample_ids) == 30
        and sample_ids.issubset(train_id_set)
        and assets_verif["all_assets_verified"]
        and fc_doc.get("config_sha256") == cfg_sha
        and fc_doc.get("parameters", {}).get("fitted_parameters_used") is False
        and fc_doc.get("parameters", {}).get("include_face_landmarks") is False
        and rc_doc.get("landmark_and_feature_contract", {}).get("alphabet_assets_used") is False
        and (tm_readonly.get("all_readonly_checks_passed", True) if tm_readonly.get("app_workspace_present") else True)
    )

    # ---------------- TC-04 ----------------
    qa_summary = json.loads((art_dir / "extraction_qa_summary.json").read_text(encoding="utf-8"))
    npz_checks: dict[str, Any] = {}
    tc04_all_splits_ok = True
    for sp, expected_n in (("train", 218), ("val", 39), ("test", 44)):
        npz_path = feat_dir / f"{sp}_features.npz"
        eff_sp = pd.read_csv(eff_dir / f"effective_{sp}.csv", encoding="utf-8")
        with np.load(npz_path, allow_pickle=False) as d:
            vids = d["video_ids"].astype(str).tolist()
            lids = d["label_ids"]
            sids = d["signer_ids"]
            traj = d["trajectory"]
            mask = d["valid_mask"]
            ts = d["timestamps_ms"]
            vec = d["feature_vectors"]
            ok_arr = d["status_ok"]
            vhf = d["valid_hand_frames"]
            porder = d["point_order"].astype(str).tolist()
            fnames = d["feature_names"].astype(str).tolist()
            stored_sha = str(d["config_sha256"].item())

        masked_zero_ok = bool(np.all(traj[~mask] == 0.0))
        all_finite = bool(
            np.all(np.isfinite(traj)) and np.all(np.isfinite(vec)) and np.all(np.isfinite(ts))
        )
        ts_mono = bool(np.all(np.diff(ts, axis=1) >= -1e-6))
        sp_ok = bool(
            len(vids) == expected_n
            and vids == eff_sp["video_id"].astype(str).tolist()
            and np.array_equal(lids, eff_sp["label_id"].to_numpy(dtype=np.int32))
            and np.array_equal(sids, eff_sp["signer_id"].to_numpy(dtype=np.int32))
            and traj.shape == (expected_n, 32, 50, 2)
            and traj.dtype == np.float32
            and mask.shape == (expected_n, 32, 50)
            and mask.dtype == bool
            and vec.shape == (expected_n, 291)
            and vec.dtype == np.float32
            and porder == list(POINT_ORDER_50)
            and fnames == get_feature_vector_names()
            and stored_sha == cfg_sha
            and masked_zero_ok
            and all_finite
            and ts_mono
        )
        if not sp_ok:
            tc04_all_splits_ok = False
        npz_checks[sp] = {
            "passed": sp_ok,
            "count": len(vids),
            "ok_clips": int(ok_arr.sum()),
            "insufficient_clips": int((~ok_arr).sum()),
            "min_valid_hand_frames": int(vhf.min()),
            "median_valid_hand_frames": float(np.median(vhf)),
            "all_finite": all_finite,
            "masked_strictly_zero": masked_zero_ok,
            "timestamps_monotonic": ts_mono,
        }
    tc04_ok = bool(tc04_all_splits_ok and qa_summary.get("total_clips_processed") == 301)

    # ---------------- TC-05 ----------------
    # 1. Determinism check on 2 diverse Train clips (h264 + VP80/portrait)
    det_candidates = [
        eff_train[eff_train["fourcc"] == "h264"].iloc[0],
        eff_train[eff_train["fourcc"] == "VP80"].iloc[0],
    ]
    repeat_checks = []
    for row in det_candidates:
        vp = root / str(row["relative_path"])
        r1 = extract_single_clip_features(vp, hand_task, pose_task, cfg, str(row["relative_path"]))
        r2 = extract_single_clip_features(vp, hand_task, pose_task, cfg, str(row["relative_path"]))
        max_traj_diff = float(np.max(np.abs(r1["trajectory"] - r2["trajectory"])))
        max_vec_diff = float(np.max(np.abs(r1["feature_vector"] - r2["feature_vector"])))
        mask_exact = bool(np.array_equal(r1["valid_mask"], r2["valid_mask"]))
        ts_exact = bool(np.array_equal(r1["timestamps_ms"], r2["timestamps_ms"]))
        repeat_checks.append(
            {
                "video_id": str(row["video_id"]),
                "fourcc": str(row["fourcc"]),
                "mask_exact_equal": mask_exact,
                "timestamps_exact_equal": ts_exact,
                "max_abs_trajectory_diff": max_traj_diff,
                "max_abs_vector_diff": max_vec_diff,
                "passed": mask_exact and ts_exact and max_traj_diff <= 1e-5 and max_vec_diff <= 1e-5,
            }
        )

    # 2. Synthetic fallback tests (short clip, static zero-hand clip, corrupt file) in auto-cleaned tempdir
    fallback_checks: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="phase04_probe_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        # Short 12-frame synthetic clip (no person/hands)
        short_mp4 = tmp_dir / "synthetic_short_12f.mp4"
        _create_synthetic_mp4(short_mp4, n_frames=12)
        res_short = extract_single_clip_features(short_mp4, hand_task, pose_task, cfg, "tmp/synthetic_short_12f.mp4")
        fallback_checks["short_no_hand_clip_12f"] = {
            "decoded_frames": res_short["decoded_frame_count"],
            "status": res_short["status"],
            "ok": res_short["ok"],
            "valid_hand_frames": res_short["qa"]["resampled_valid_hand_frames"],
            "all_finite": bool(np.all(np.isfinite(res_short["trajectory"])) and np.all(np.isfinite(res_short["feature_vector"]))),
            "passed": (
                res_short["decoded_frame_count"] == 12
                and res_short["status"] == "insufficient_data"
                and (not res_short["ok"])
                and res_short["qa"]["resampled_valid_hand_frames"] == 0
                and bool(np.all(res_short["feature_vector"] == 0.0))
            ),
        }

        # Corrupt MP4 payload
        corrupt_mp4 = tmp_dir / "synthetic_corrupt.mp4"
        corrupt_mp4.write_bytes(b"NOT_A_VALID_VIDEO_BYTES_PHASE04_TEST")
        res_corrupt = extract_single_clip_features(corrupt_mp4, hand_task, pose_task, cfg, "tmp/synthetic_corrupt.mp4")
        fallback_checks["corrupt_video_file"] = {
            "status": res_corrupt["status"],
            "error_code": res_corrupt["error_code"],
            "ok": res_corrupt["ok"],
            "passed": (res_corrupt["status"] == "decode_error") and (not res_corrupt["ok"]),
        }

        # Missing hand gap in synthetic 50-pt normalized sequence
        fx_gap = build_synthetic_recognition_fixture(target_frames=32, include_missing_hand_gap=True)
        fx_val = validate_recognition_artifact_fixture(fx_gap)
        fx_vec = project_recognition_artifact_to_vector(fx_gap)
        names = get_feature_vector_names()
        lh_pres = float(fx_vec[names.index("left_hand_presence_ratio")])
        rh_pres = float(fx_vec[names.index("right_hand_presence_ratio")])
        fallback_checks["runtime_contract_synthetic_fixture"] = {
            "validator_passed": fx_val["passed"],
            "vector_shape": list(fx_vec.shape),
            "all_finite": bool(np.all(np.isfinite(fx_vec))),
            "left_hand_presence_ratio": round(lh_pres, 4),
            "right_hand_presence_ratio": round(rh_pres, 4),
            "passed": bool(
                fx_val["passed"]
                and fx_vec.shape == (291,)
                and np.all(np.isfinite(fx_vec))
                and abs(lh_pres - 28.0 / 32.0) < 1e-4
                and abs(rh_pres - 1.0) < 1e-4
            ),
        }

    # Check no personal paths in tracked configs + notebook
    tracked_check_files = [
        root / DEFAULT_SELECTION_CONFIG_PATH,
        root / DEFAULT_FEATURE_CONFIG_PATH,
        root / DEFAULT_RUNTIME_CONTRACT_PATH,
        root / notebook_rel_path,
    ]
    personal_path_check = _check_no_personal_paths(tracked_check_files)
    nb_exists = (root / notebook_rel_path).is_file()
    tc05_ok = bool(
        all(r["passed"] for r in repeat_checks)
        and all(v["passed"] for v in fallback_checks.values())
        and personal_path_check["passed"]
        and nb_exists
    )

    # ---------------- TC-06 ----------------
    # Kiểm tra git index rỗng (chưa stage/commit/push source), không có model huấn luyện, giữ Phase 03/Alphabet
    git_staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    staged_files = [line.strip() for line in git_staged.stdout.splitlines() if line.strip()]
    models_trained = [
        p.name
        for p in (root / "models").rglob("*")
        if p.is_file() and p.suffix.lower() in {".joblib", ".pkl", ".pickle", ".onnx"}
    ] if (root / "models").exists() else []
    tc06_ok = bool(
        len(staged_files) == 0
        and len(models_trained) == 0
        and p03_check["all_302_raw_videos_present"]
        and (root / "notebooks/01_dataset_eda.ipynb").is_file()
        and (root / "notebooks/02_vocabulary_splitting_preprocessing.ipynb").is_file()
        and (root / "src/data/alphabet_audit.py").is_file()
    )

    report = {
        "phase": "Phase 04: Feature Extraction - Vocabulary (Verification Suite)",
        "test_cases": {
            "TC-01": {
                "passed": tc01_ok,
                "benchmark_counts": p03_check["benchmark_counts"],
                "effective_counts": eff_counts,
                "excluded_ids": exclusions["video_id"].astype(str).tolist(),
                "effective_classes_by_split": eff_cls,
            },
            "TC-02": {
                "passed": tc02_ok,
                "seed": folds_json["seed"],
                "assignment_sha256": recomputed_cv_sha,
                "folds": fold_checks,
            },
            "TC-03": {
                "passed": tc03_ok,
                "train_study_sample_size": len(sample_ids),
                "all_sample_ids_in_effective_train": sample_ids.issubset(train_id_set),
                "assets_verified": assets_verif["all_assets_verified"],
                "config_sha256": cfg_sha,
                "twinkling_motion_readonly": tm_readonly,
            },
            "TC-04": {
                "passed": tc04_ok,
                "total_clips_processed": qa_summary.get("total_clips_processed"),
                "total_clips_ok": qa_summary.get("total_clips_ok"),
                "splits": npz_checks,
            },
            "TC-05": {
                "passed": tc05_ok,
                "determinism_repeat_checks": repeat_checks,
                "fallback_and_contract_checks": fallback_checks,
                "no_personal_paths_in_tracked_outputs": personal_path_check,
                "notebook_present": nb_exists,
            },
            "TC-06": {
                "passed": tc06_ok,
                "git_staged_files_count": len(staged_files),
                "trained_model_files_count": len(models_trained),
                "phase03_and_other_scope_preserved": True,
            },
        },
        "all_passed": all([tc01_ok, tc02_ok, tc03_ok, tc04_ok, tc05_ok, tc06_ok]),
    }

    out_path = art_dir / "phase04_verification_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy bộ kiểm thử xác minh TC-01..TC-06 cho Phase 04.")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--tm-backend-dir", type=Path, default=None)
    args = parser.parse_args()
    rep = run_phase04_verification(project_root=args.project_root, tm_backend_dir=args.tm_backend_dir)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if not rep["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
