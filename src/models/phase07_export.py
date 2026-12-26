"""Bộ xuất gói bàn giao local có kiểm soát (Phase 07: Model Export & Integration Handoff).

Nguyên tắc bất biến & chống rò rỉ:
1. Chỉ xuất 2 mô hình đã được Cyan ✨ phê duyệt và khóa ở Phase 06 (`vocabulary_softmax_tuned.skops`,
   `alphabet_random_forest_tuned.skops`), giữ nguyên nhị phân byte-identical.
2. Tuyệt đối KHÔNG refit, tune, calibrate, đặt ngưỡng confidence mới hoặc chạy lại Test classifier.
   Tệp Test NPZ chỉ được băm kiểm tra provenance opaque, tuyệt đối không mở nội dung để chọn mẫu.
3. Xuất ra thư mục local được `.gitignore` bảo vệ (`models/phase07/`, dự phòng `artifacts/export/phase07/`);
   nếu không xác minh được gitignore thì dừng BLOCKED.
4. Không ghi đè gói đã tồn tại: khi chạy lại ở chế độ chuẩn, tự động xác minh toàn vẹn gói hiện có
   (hoặc raise `FileExistsError` khi `verify_if_exists=False`).
5. Mẫu tham chiếu chỉ chọn tất định từ dữ liệu Train thật theo đúng label mapping và chất lượng
   landmarks (không dùng Test, không dùng dự đoán classifier), chỉ lưu local theo quyền nội bộ.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
import unicodedata

import importlib.metadata as importlib_metadata
import numpy as np
import pandas as pd
import skops.io as sio

from src.features.alphabet_runtime_contract import (
    HAND_LANDMARK_NAMES,
    HAND_SKELETON_EDGES,
    ID_TO_HANDEDNESS,
)
from src.features.runtime_contract import POINT_ORDER_50
from src.features.vocabulary_extractor import (
    VocabularyFeatureConfig,
    _extract_raw_landmarks_from_frames,
    normalize_and_resample_sequence,
)
from src.models.data_loader import sha256_file
from src.models.phase07_runtime import (
    EXPERIMENTAL_DISCLAIMER,
    UNKNOWN_DISPLAY_LABEL,
    load_exported_package,
    verify_package_manifest,
)
from src.models.training import SKOPS_ALLOWED_TYPES
from src.preprocessing.video_pipeline import VideoPreprocessConfig, decode_video_clip

DEFAULT_PHASE07_PROTOCOL_PATH = Path("configs/export_protocol_phase07.json")

# Khớp chính xác SKELETON_EDGES trong TwinklingMotion/backend/app/vision/preprocessing.py
VOCABULARY_SKELETON_EDGES_50: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
    (0, 6),
    (1, 7),
    (6, 7),
) + tuple(
    (start + offset, end + offset)
    for offset in (8, 29)
    for start, end in HAND_SKELETON_EDGES
)


def load_phase07_protocol(project_root: Path) -> dict[str, Any]:
    path = project_root.resolve() / DEFAULT_PHASE07_PROTOCOL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy giao thức Phase 07: {DEFAULT_PHASE07_PROTOCOL_PATH.as_posix()}")
    return json.loads(path.read_text(encoding="utf-8"))


def _is_gitignored(project_root: Path, rel_path: str) -> tuple[bool, str]:
    """Kiểm tra thư mục/tệp có được `.gitignore` bảo vệ bằng `git check-ignore`."""
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-v", rel_path],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
        )
        return (proc.returncode == 0 and bool(proc.stdout.strip())), proc.stdout.strip()
    except OSError as exc:
        return False, f"git_unavailable:{exc}"


def resolve_safe_export_root(project_root: Path, protocol: dict[str, Any]) -> tuple[Path, str, str]:
    """Xác minh thư mục xuất local được `.gitignore` bảo vệ tuyệt đối; dừng BLOCKED nếu không an toàn."""
    root = project_root.resolve()
    policy = protocol["export_policy"]
    candidates = [
        str(policy["primary_local_export_dir"]),
        str(policy["fallback_local_export_dir"]),
    ]
    for rel_dir in candidates:
        probe_files = [
            f"{rel_dir}/",
            f"{rel_dir}/vocabulary/model/probe.skops",
            f"{rel_dir}/alphabet/manifest.json",
            f"{rel_dir}/alphabet/references/probe.json",
        ]
        results = [_is_gitignored(root, pf) for pf in probe_files]
        if all(ok for ok, _ in results):
            return root / rel_dir, rel_dir, results[0][1]

    raise RuntimeError(
        "BLOCKED: Cả thư mục xuất chính và dự phòng đều KHÔNG được xác minh bảo vệ bởi .gitignore."
    )


def collect_original_69_artifacts(project_root: Path) -> list[str]:
    """Liệt kê đúng 69 artifact gốc Phase 04–06 cần bảo toàn byte-identical."""
    root = project_root.resolve()
    rels: list[str] = []
    for p in sorted((root / "artifacts/training/phase05").rglob("*")):
        if p.is_file():
            rels.append(p.relative_to(root).as_posix())
    for rel in (
        "data/processed/vocabulary/features/train_features.npz",
        "data/processed/vocabulary/features/val_features.npz",
        "data/processed/vocabulary/features/test_features.npz",
        "data/processed/alphabet/features/train_features.npz",
        "data/processed/alphabet/features/val_features.npz",
        "data/processed/alphabet/features/test_features.npz",
        "configs/vocabulary_feature_config.json",
        "configs/vocabulary_label_mapping.json",
        "configs/alphabet_feature_config.json",
        "configs/alphabet_label_mapping.json",
    ):
        rels.append(rel)
    for p in sorted((root / "artifacts/training/phase06").rglob("*")):
        if p.is_file():
            rels.append(p.relative_to(root).as_posix())
    return rels


def run_phase07_preflight(
    project_root: Path,
    protocol: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bước 1 Preflight: đối chiếu 69 originals, lock, saved Test summary, candidate .skops và gitignore."""
    root = project_root.resolve()
    proto = protocol or load_phase07_protocol(root)

    # 1. Kiểm tra bảo vệ .gitignore cho thư mục xuất local
    export_root, export_rel_dir, gitignore_rule = resolve_safe_export_root(root, proto)

    # 2. Xác minh 69 artifact gốc hiện hữu
    orig_rels = collect_original_69_artifacts(root)
    if len(orig_rels) != int(proto["provenance_anchors"]["expected_originals_count"]):
        raise RuntimeError(
            f"BLOCKED: Số lượng artifact gốc thực tế ({len(orig_rels)}) != "
            f"kỳ vọng ({proto['provenance_anchors']['expected_originals_count']})."
        )
    missing_orig = [rel for rel in orig_rels if not (root / rel).is_file()]
    if missing_orig:
        raise FileNotFoundError(f"BLOCKED: Thiếu artifact gốc: {missing_orig[:5]}")

    # 3. Xác minh provenance anchors (Phase 05/06 protocols, lock manifest, combined Test summary)
    anchor_checks: dict[str, dict[str, Any]] = {}
    for key in (
        "phase05_protocol",
        "phase06_protocol",
        "phase06_lock_manifest",
        "phase06_combined_test_summary",
    ):
        spec = proto["provenance_anchors"][key]
        p = root / spec["relpath"]
        actual = sha256_file(p)
        if actual != spec["sha256"]:
            raise RuntimeError(
                f"BLOCKED: Mismatch SHA-256 cho anchor '{key}' ({spec['relpath']}): {actual} != {spec['sha256']}"
            )
        anchor_checks[key] = {
            "relpath": spec["relpath"],
            "sha256": actual,
            "size_bytes": int(p.stat().st_size),
            "verified": True,
        }

    # 4. Xác minh chi tiết từng luồng (candidate .skops, allowlist, metadata, configs, mappings, assets, NPZ)
    stream_checks: dict[str, dict[str, Any]] = {}
    for stream_name, s_cfg in proto["streams"].items():
        # Candidate .skops
        skops_path = root / s_cfg["skops_relpath"]
        skops_sha = sha256_file(skops_path)
        skops_size = int(skops_path.stat().st_size)
        if skops_sha != s_cfg["skops_sha256"] or skops_size != int(s_cfg["skops_size_bytes"]):
            raise RuntimeError(f"BLOCKED: Candidate .skops '{stream_name}' sai SHA-256 hoặc kích thước.")

        untrusted = sorted(set(sio.get_untrusted_types(file=skops_path)))
        disallowed = [t for t in untrusted if t not in SKOPS_ALLOWED_TYPES]
        if disallowed or untrusted != sorted(s_cfg["expected_untrusted_types"]):
            raise RuntimeError(
                f"BLOCKED: Kiểu skops '{stream_name}' không khớp allowlist: untrusted={untrusted}, disallowed={disallowed}"
            )
        est = sio.load(skops_path, trusted=untrusted)
        if type(est).__name__ != s_cfg["expected_estimator_class"]:
            raise RuntimeError(f"BLOCKED: Estimator class '{stream_name}' sai: {type(est).__name__}")
        if getattr(est, "n_features_in_", None) != int(s_cfg["feature_dim"]):
            raise RuntimeError(f"BLOCKED: n_features_in_ '{stream_name}' sai: {getattr(est, 'n_features_in_', None)}")
        if [int(c) for c in est.classes_] != list(range(int(s_cfg["num_classes"]))):
            raise RuntimeError(f"BLOCKED: classes_ '{stream_name}' sai.")

        if s_cfg["uses_standard_scaler"]:
            if not hasattr(est, "named_steps") or list(est.named_steps.keys()) != s_cfg["expected_pipeline_steps"]:
                raise RuntimeError(f"BLOCKED: Pipeline steps '{stream_name}' sai.")
            scaler = est.named_steps["scaler"]
            if int(round(float(scaler.n_samples_seen_))) != int(s_cfg["expected_scaler_n_samples_seen"]):
                raise RuntimeError(f"BLOCKED: scaler.n_samples_seen_ '{stream_name}' sai.")
            clf = est.named_steps["clf"]
        else:
            if hasattr(est, "named_steps"):
                raise RuntimeError(f"BLOCKED: Mô hình '{stream_name}' không được phép bọc StandardScaler/Pipeline.")
            clf = est

        clf_params = clf.get_params()
        for pk, pv in s_cfg["expected_params"].items():
            if clf_params.get(pk) != pv:
                raise RuntimeError(f"BLOCKED: Param '{pk}' của '{stream_name}' sai: {clf_params.get(pk)!r} != {pv!r}")

        # Feature config & Label mapping
        fcfg_path = root / s_cfg["feature_config_relpath"]
        lmap_path = root / s_cfg["label_mapping_relpath"]
        fcfg_sha = sha256_file(fcfg_path)
        lmap_sha = sha256_file(lmap_path)
        if fcfg_sha != s_cfg["feature_config_file_sha256"]:
            raise RuntimeError(f"BLOCKED: feature_config SHA '{stream_name}' không khớp.")
        if lmap_sha != s_cfg["label_mapping_file_sha256"]:
            raise RuntimeError(f"BLOCKED: label_mapping SHA '{stream_name}' không khớp.")

        fcfg_doc = json.loads(fcfg_path.read_text(encoding="utf-8"))
        lmap_doc = json.loads(lmap_path.read_text(encoding="utf-8"))
        if fcfg_doc.get("config_sha256") != s_cfg["feature_config_logical_sha256"]:
            raise RuntimeError(f"BLOCKED: logical feature config SHA '{stream_name}' không khớp.")
        classes_nfc = [unicodedata.normalize("NFC", str(c)) for c in lmap_doc["classes"]]
        if len(classes_nfc) != int(s_cfg["num_classes"]) or classes_nfc != lmap_doc["classes"]:
            raise RuntimeError(f"BLOCKED: Label mapping UTF-8 NFC '{stream_name}' sai.")

        # NPZ hashes (Test chỉ hash/stat opaque, KHÔNG mở!)
        splits_cfg = s_cfg["splits"]
        for split_key in ("train", "val", "test"):
            npz_p = root / splits_cfg[f"{split_key}_npz_relpath"]
            npz_sha = sha256_file(npz_p)
            if npz_sha != splits_cfg[f"{split_key}_npz_sha256"]:
                raise RuntimeError(f"BLOCKED: {stream_name} {split_key} NPZ SHA mismatch.")

        # MediaPipe assets
        asset_checks: dict[str, Any] = {}
        for aname, aspec in s_cfg["mediapipe_assets"].items():
            ap = root / aspec["relative_path"]
            asha = sha256_file(ap)
            asize = int(ap.stat().st_size)
            if asha != aspec["sha256"] or asize != int(aspec["size_bytes"]):
                raise RuntimeError(f"BLOCKED: MediaPipe asset '{aname}' sai SHA/size.")
            asset_checks[aname] = {"relative_path": aspec["relative_path"], "sha256": asha, "size_bytes": asize}

        stream_checks[stream_name] = {
            "candidate_id": s_cfg["candidate_id"],
            "skops_sha256": skops_sha,
            "skops_size_bytes": skops_size,
            "estimator_class": type(est).__name__,
            "uses_standard_scaler": bool(s_cfg["uses_standard_scaler"]),
            "trusted_types": untrusted,
            "n_features_in": int(getattr(est, "n_features_in_")),
            "num_classes": int(s_cfg["num_classes"]),
            "classes_nfc": classes_nfc,
            "feature_config_file_sha256": fcfg_sha,
            "label_mapping_file_sha256": lmap_sha,
            "test_npz_opaque_sha256": splits_cfg["test_npz_sha256"],
            "test_npz_opened": False,
            "mediapipe_assets": asset_checks,
        }

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "export_dir_relpath": export_rel_dir,
        "export_dir_gitignore_rule": gitignore_rule,
        "originals_count": len(orig_rels),
        "anchors": anchor_checks,
        "streams": stream_checks,
    }


def _collect_runtime_package_versions() -> dict[str, str | None]:
    pkgs = [
        "numpy",
        "scipy",
        "scikit-learn",
        "skops",
        "joblib",
        "opencv-python",
        "mediapipe",
    ]
    versions: dict[str, str | None] = {}
    for p in pkgs:
        try:
            versions[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            versions[p] = None
    return versions


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _format_vocab_display_label(canonical_class: str) -> str:
    return canonical_class.replace("_", " ")


def _build_vocabulary_references(
    project_root: Path,
    stream_cfg: dict[str, Any],
    label_mapping: dict[str, Any],
    refs_dir: Path,
) -> dict[str, Any]:
    """Chọn tất định 15/15 mẫu tham chiếu từ Train thật Vocabulary và xuất JSON chuẩn DTW/overlay."""
    refs_dir.mkdir(parents=True, exist_ok=True)
    v_csv = pd.read_csv(project_root / stream_cfg["splits"]["train_csv_relpath"])
    v_npz = np.load(project_root / stream_cfg["splits"]["train_npz_relpath"], allow_pickle=False)

    video_ids = [str(x) for x in v_npz["video_ids"]]
    label_ids = v_npz["label_ids"]
    signer_ids = v_npz["signer_ids"]
    cv_folds = v_npz["cv_folds"]
    trajectories = v_npz["trajectory"]  # (218, 32, 50, 2)
    valid_masks = v_npz["valid_mask"]  # (218, 32, 50)
    timestamps_ms = v_npz["timestamps_ms"]  # (218, 32)
    status_ok = v_npz["status_ok"]
    valid_hand_frames = v_npz["valid_hand_frames"]

    csv_by_vid = {str(row["video_id"]): row for _, row in v_csv.iterrows()}
    hand_task = project_root / stream_cfg["mediapipe_assets"]["hand_landmarker.task"]["relative_path"]
    pose_task = project_root / stream_cfg["mediapipe_assets"]["pose_landmarker_lite.task"]["relative_path"]
    v_feat_cfg = VocabularyFeatureConfig()
    v_pre_cfg = VideoPreprocessConfig(
        color_space=v_feat_cfg.color_space,
        respect_orientation_meta=v_feat_cfg.respect_orientation_meta,
        resize_mode=v_feat_cfg.resize_mode,
        max_side=v_feat_cfg.max_side,
        enforce_consistent_frame_shape=True,
    )

    entries: list[dict[str, Any]] = []
    missing_classes: list[str] = []
    classes = list(label_mapping["classes"])

    for cid, cls_label in enumerate(classes):
        idxs = [i for i in range(len(video_ids)) if int(label_ids[i]) == cid and bool(status_ok[i])]
        if not idxs:
            missing_classes.append(cls_label)
            continue

        # Chọn tất định theo chất lượng landmarks thuần Train (không dùng Test, không dùng classifier)
        best_i = max(
            idxs,
            key=lambda i: (
                int(valid_hand_frames[i]),
                int(valid_masks[i, :, 8:].sum()),
                int(valid_masks[i, :, :6].sum()),
                -i,
            ),
        )
        vid = video_ids[best_i]
        row = csv_by_vid[vid]
        signer_id = int(signer_ids[best_i])
        fold_id = int(cv_folds[best_i])
        hf_count = int(valid_hand_frames[best_i])
        traj = trajectories[best_i]  # (32, 50, 2)
        msk = valid_masks[best_i]  # (32, 50)
        ts = timestamps_ms[best_i]  # (32,)

        # Trích skeleton-only pixel frames từ video Train thật bằng implementation Phase 04
        # (chỉ lưu tọa độ skeleton, tuyệt đối không nhúng ảnh/video gốc)
        rel_video = str(row["relative_path"])
        dec = decode_video_clip(project_root / rel_video, config=v_pre_cfg, display_relative_path=rel_video)
        skeleton_frames: list[dict[str, Any]] = []
        video_meta: dict[str, Any] | None = None
        if dec.ok and dec.frames is not None and dec.timestamps_ms is not None:
            proc_h, proc_w = int(dec.frames.shape[1]), int(dec.frames.shape[2])
            raw_xy, raw_mask, _ = _extract_raw_landmarks_from_frames(
                frames_rgb=dec.frames,
                timestamps_ms=dec.timestamps_ms,
                hand_task_path=hand_task,
                pose_task_path=pose_task,
                cfg=v_feat_cfg,
            )
            # Đối chiếu nội bộ đảm bảo chuỗi trích lại khớp bản Train NPZ đóng băng
            re_traj, re_mask, _, _ = normalize_and_resample_sequence(
                raw_xy=raw_xy,
                raw_mask=raw_mask,
                timestamps_ms=dec.timestamps_ms,
                width=proc_w,
                height=proc_h,
                cfg=v_feat_cfg,
            )
            max_re_diff = float(np.max(np.abs(re_traj - traj))) if np.array_equal(re_mask, msk) else -1.0
            for f_idx in range(int(dec.frames.shape[0])):
                pts_px: list[list[float] | None] = []
                for p_idx in range(len(POINT_ORDER_50)):
                    if bool(raw_mask[f_idx, p_idx]):
                        px = round(float(raw_xy[f_idx, p_idx, 0]) * (proc_w - 1), 3)
                        py = round(float(raw_xy[f_idx, p_idx, 1]) * (proc_h - 1), 3)
                        pts_px.append([px, py])
                    else:
                        pts_px.append(None)
                edges = [
                    [int(a), int(b)]
                    for a, b in VOCABULARY_SKELETON_EDGES_50
                    if pts_px[a] is not None and pts_px[b] is not None
                ]
                skeleton_frames.append(
                    {
                        "timestamp_ms": round(float(dec.timestamps_ms[f_idx]), 3),
                        "points_px": pts_px,
                        "edges": edges,
                    }
                )
            video_meta = {
                "width": proc_w,
                "height": proc_h,
                "frame_count": int(dec.frames.shape[0]),
            }
        else:
            max_re_diff = -1.0

        # Định dạng normalized khớp 100% validate_reference_landmarks_payload của TwinklingMotion
        norm_points: list[list[list[float] | None]] = []
        norm_mask: list[list[bool]] = []
        for t_idx in range(int(traj.shape[0])):
            row_pts: list[list[float] | None] = []
            row_msk: list[bool] = []
            for p_idx in range(int(traj.shape[1])):
                present = bool(msk[t_idx, p_idx])
                row_msk.append(present)
                if present:
                    row_pts.append([float(traj[t_idx, p_idx, 0]), float(traj[t_idx, p_idx, 1])])
                else:
                    row_pts.append(None)
            norm_points.append(row_pts)
            norm_mask.append(row_msk)

        ref_filename = f"vocab_ref_{cid:02d}_{vid}.json"
        ref_path = refs_dir / ref_filename
        ref_payload: dict[str, Any] = {
            "pipeline_version": "0.1.0-provisional",
            "status": "ok",
            "point_order": list(POINT_ORDER_50),
            "normalized": {
                "status": "ok",
                "shape": [int(traj.shape[0]), int(traj.shape[1]), int(traj.shape[2])],
                "timestamps_ms": [float(v) for v in ts],
                "points": norm_points,
                "mask": norm_mask,
            },
            "skeleton": skeleton_frames if skeleton_frames else None,
            "video": video_meta,
            "provenance": {
                "stream": "vocabulary",
                "source_dataset": stream_cfg["reference_rights"]["source_dataset"],
                "split": "train",
                "video_id": vid,
                "class_id": cid,
                "label": cls_label,
                "display_label": _format_vocab_display_label(cls_label),
                "signer_id": signer_id,
                "train_cv_fold": fold_id,
                "valid_hand_frames": hf_count,
                "valid_hand_points_total": int(msk[:, 8:].sum()),
                "valid_upper_pose_points_total": int(msk[:, :6].sum()),
                "raw_video_sha256": str(row["sha256"]),
                "selection_policy": stream_cfg["reference_rights"]["selection_policy"],
                "classifier_used_for_selection": False,
                "test_data_used": False,
                "raw_video_included": False,
                "live_reextract_vs_train_npz_max_abs_diff": max_re_diff,
                "rights_scope": stream_cfg["reference_rights"]["local_materialization_scope"],
                "disclaimer": stream_cfg["reference_rights"]["disclaimer"],
            },
        }
        _write_json(ref_path, ref_payload)
        entries.append(
            {
                "class_id": cid,
                "label": cls_label,
                "display_label": _format_vocab_display_label(cls_label),
                "split": "train",
                "video_id": vid,
                "signer_id": signer_id,
                "valid_hand_frames": hf_count,
                "has_skeleton": bool(skeleton_frames),
                "relpath": f"references/{ref_filename}",
                "sha256": sha256_file(ref_path),
                "size_bytes": int(ref_path.stat().st_size),
                "live_reextract_vs_train_npz_max_abs_diff": max_re_diff,
            }
        )

    index_doc = {
        "schema_version": "1.0.0-phase07-vocabulary-references",
        "stream": "vocabulary",
        "status": "AVAILABLE_LOCAL_INTERNAL_ONLY" if not missing_classes else "PARTIAL",
        "coverage_count": len(entries),
        "total_classes": len(classes),
        "missing_classes": missing_classes,
        "train_only_verified": True,
        "classifier_used_for_selection": False,
        "test_data_used": False,
        "rights": stream_cfg["reference_rights"],
        "samples": entries,
    }
    _write_json(refs_dir / "reference_index.json", index_doc)
    return index_doc


def _build_alphabet_references(
    project_root: Path,
    stream_cfg: dict[str, Any],
    label_mapping: dict[str, Any],
    refs_dir: Path,
) -> dict[str, Any]:
    """Chọn tất định 22/22 mẫu Skeleton-only từ Train thật Alphabet tương thích `AlphabetGuideRepository`."""
    refs_dir.mkdir(parents=True, exist_ok=True)
    a_csv = pd.read_csv(project_root / stream_cfg["splits"]["train_csv_relpath"])
    a_npz = np.load(project_root / stream_cfg["splits"]["train_npz_relpath"], allow_pickle=False)

    clip_ids = [str(x) for x in a_npz["clip_ids"]]
    label_ids = a_npz["effective_label_ids"]
    signer_groups = [str(x) for x in a_npz["signer_groups"]]
    fmask = a_npz["frame_valid_mask"]  # (179, 7)
    full_k = a_npz["clip_full_k_mask"]  # (179,)
    overlay_3d = a_npz["overlay_landmarks_3d"]  # (179, 7, 21, 3)
    scale_px = a_npz["selected_scale_px"]  # (179, 7)
    hscore = a_npz["selected_handedness_score"]  # (179, 7)
    hid = a_npz["selected_handedness_id"]  # (179, 7)
    multi_flag = a_npz["selected_multi_hand_flag"]  # (179, 7)
    raw_fidx = a_npz["selected_frame_indices"]  # (179, 7)
    raw_ts = a_npz["selected_timestamps_ms"]  # (179, 7)

    csv_by_cid = {str(row["clip_id"]): row for _, row in a_csv.iterrows()}
    classes = list(label_mapping["classes"])

    guides_dict: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    missing_classes: list[str] = []

    for cid, letter in enumerate(classes):
        cands: list[tuple[Any, ...]] = []
        for ci in range(len(clip_ids)):
            if int(label_ids[ci]) != cid:
                continue
            for fi in range(int(fmask.shape[1])):
                if not bool(fmask[ci, fi]):
                    continue
                pts = overlay_3d[ci, fi]
                in_bounds = bool(
                    np.all(np.isfinite(pts))
                    and np.all((pts[:, 0] >= 0.0) & (pts[:, 0] <= 1.0) & (pts[:, 1] >= 0.0) & (pts[:, 1] <= 1.0))
                )
                single_hand = not bool(multi_flag[ci, fi])
                hs_val = float(hscore[ci, fi]) if np.isfinite(hscore[ci, fi]) else -1.0
                sc_val = float(scale_px[ci, fi]) if np.isfinite(scale_px[ci, fi]) else 0.0
                cands.append(
                    (
                        1 if in_bounds else 0,
                        1 if single_hand else 0,
                        1 if bool(full_k[ci]) else 0,
                        hs_val,
                        sc_val,
                        -ci,
                        -fi,
                        ci,
                        fi,
                        in_bounds,
                        single_hand,
                    )
                )

        if not cands:
            missing_classes.append(letter)
            continue

        cands.sort(reverse=True)
        top = cands[0]
        ci, fi, in_bounds, single_hand = int(top[7]), int(top[8]), bool(top[9]), bool(top[10])
        if not in_bounds:
            missing_classes.append(letter)
            continue

        clip_id = clip_ids[ci]
        row = csv_by_cid[clip_id]
        pts = overlay_3d[ci, fi]
        hd_str = ID_TO_HANDEDNESS.get(int(hid[ci, fi]), "unknown")
        if hd_str not in {"left", "right", "either", "unknown"}:
            hd_str = "unknown"

        landmarks_list = [
            {
                "index": idx,
                "name": HAND_LANDMARK_NAMES[idx],
                "x": round(float(pts[idx, 0]), 6),
                "y": round(float(pts[idx, 1]), 6),
                "z": round(float(pts[idx, 2]), 6),
            }
            for idx in range(21)
        ]
        note = (
            f"Mẫu Skeleton Train thật nội bộ ({clip_id}, khung {int(raw_fidx[ci, fi])}, "
            f"nhóm ký {signer_groups[ci]}). Chỉ tham khảo nội bộ đồ án, không chứng nhận VSL ngoài dataset."
        )
        guides_dict[letter] = {
            "handedness": hd_str,
            "landmarks": landmarks_list,
            "edges": [[int(a), int(b)] for a, b in HAND_SKELETON_EDGES],
            "note": note,
            "provenance": {
                "stream": "alphabet",
                "split": "train",
                "class_id": cid,
                "label": letter,
                "clip_id": clip_id,
                "signer_group": signer_groups[ci],
                "session": str(row["session"]),
                "selected_slot_k": fi,
                "raw_frame_index": int(raw_fidx[ci, fi]),
                "timestamp_ms": round(float(raw_ts[ci, fi]), 3),
                "scale_px": round(float(scale_px[ci, fi]), 3),
                "handedness_score": round(float(hscore[ci, fi]), 4),
                "multi_hand_flag": bool(multi_flag[ci, fi]),
                "in_bounds": True,
                "raw_video_sha256": str(row["raw_sha256"]),
                "classifier_used_for_selection": False,
                "test_data_used": False,
            },
        }
        entries.append(
            {
                "class_id": cid,
                "label": letter,
                "split": "train",
                "clip_id": clip_id,
                "signer_group": signer_groups[ci],
                "raw_frame_index": int(raw_fidx[ci, fi]),
                "handedness": hd_str,
                "handedness_score": round(float(hscore[ci, fi]), 4),
                "scale_px": round(float(scale_px[ci, fi]), 3),
                "in_bounds": True,
                "single_hand": single_hand,
            }
        )

    guides_path = refs_dir / "alphabet_skeleton_guides_local.json"
    guides_payload = {
        "schema_version": "1.0.0-phase07-alphabet-guides",
        "source_approved": False,
        "deployment_status": "READY_FOR_REVIEW_LOCAL_ONLY",
        "activation_note": (
            "Để bảo vệ cổng phê duyệt, source_approved giữ false tại gói bàn giao Phase 07. "
            "Chỉ sao chép sang storage/references/alphabet/guides.json và bật source_approved=true "
            "trong Phase 11 sau khi Cyan ✨ nghiệm thu Phase 07 và phê duyệt triển khai local."
        ),
        "source": "TwinklingMotionModel Phase 07 Train-only Skeleton Guides (hauuto internal authorized copy)",
        "specification_version": "1.0.0-phase07-alphabet-22",
        "num_classes": len(classes),
        "supported_letters": classes,
        "excluded_letters_and_scope": ["P", "Ă", "Â", "Ê", "Ô", "Ơ", "Ư", "tone_marks"],
        "rights": stream_cfg["reference_rights"],
        "guides": guides_dict,
    }
    _write_json(guides_path, guides_payload)

    index_doc = {
        "schema_version": "1.0.0-phase07-alphabet-references",
        "stream": "alphabet",
        "status": "AVAILABLE_LOCAL_INTERNAL_ONLY" if not missing_classes else "PARTIAL",
        "coverage_count": len(entries),
        "total_classes": len(classes),
        "missing_classes": missing_classes,
        "excluded_classes": ["P"],
        "train_only_verified": True,
        "classifier_used_for_selection": False,
        "test_data_used": False,
        "guides_relpath": "references/alphabet_skeleton_guides_local.json",
        "guides_sha256": sha256_file(guides_path),
        "guides_size_bytes": int(guides_path.stat().st_size),
        "rights": stream_cfg["reference_rights"],
        "samples": entries,
    }
    _write_json(refs_dir / "reference_index.json", index_doc)
    return index_doc


def _build_package_for_stream(
    project_root: Path,
    export_root: Path,
    protocol: dict[str, Any],
    stream_name: str,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    """Đóng gói trọn bộ 7 deliverables và manifest tự mô tả có SHA-256 cho 1 luồng (vocabulary/alphabet)."""
    s_cfg = protocol["streams"][stream_name]
    pkg_dir = export_root / s_cfg["package_subdir"]
    pkg_dir.mkdir(parents=True, exist_ok=True)
    created_at_utc = datetime.now(timezone.utc).isoformat()

    # 1. Deliverable 1 — Trained Model (byte-identical copy .skops)
    src_skops = project_root / s_cfg["skops_relpath"]
    model_rel = f"model/{src_skops.name}"
    dst_skops = pkg_dir / model_rel
    dst_skops.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_skops, dst_skops)
    dst_sha = sha256_file(dst_skops)
    if dst_sha != s_cfg["skops_sha256"] or int(dst_skops.stat().st_size) != int(s_cfg["skops_size_bytes"]):
        raise RuntimeError(f"Lỗi sao chép nhị phân model .skops cho {stream_name}.")

    # 2. Deliverable 2 — Label Mapping & UI Display Taxonomy
    orig_lmap = json.loads((project_root / s_cfg["label_mapping_relpath"]).read_text(encoding="utf-8"))
    classes = [unicodedata.normalize("NFC", str(c)) for c in orig_lmap["classes"]]
    if stream_name == "vocabulary":
        ui_taxonomy = [
            {
                "class_id": idx,
                "label": cls,
                "display_label": _format_vocab_display_label(cls),
                "source_dataset": "VieSign-SI447",
            }
            for idx, cls in enumerate(classes)
        ]
        excluded_scope = [
            "alphabet_letters",
            "backup_5_classes",
            "continuous_sentence_recognition",
            "facial_expression",
            "out_of_distribution_detection",
        ]
    else:
        ui_taxonomy = [
            {
                "class_id": idx,
                "label": cls,
                "display_label": cls,
                "label_code": orig_lmap["id_to_code"][str(idx)],
                "source_label_id": int(orig_lmap["effective_to_source_id"][str(idx)]),
            }
            for idx, cls in enumerate(classes)
        ]
        excluded_scope = ["P", "Ă", "Â", "Ê", "Ô", "Ơ", "Ư", "tone_marks", "clip_recognition"]

    label_mapping_doc = {
        "schema_version": f"1.0.0-phase07-{stream_name}-label-mapping",
        "stream": stream_name,
        "source_mapping_relpath": s_cfg["label_mapping_relpath"],
        "source_mapping_sha256": s_cfg["label_mapping_file_sha256"],
        "unicode_normalization": "NFC",
        "encoding": "UTF-8",
        "num_classes": len(classes),
        "classes": classes,
        "id_to_label": {str(i): c for i, c in enumerate(classes)},
        "label_to_id": {c: i for i, c in enumerate(classes)},
        "ui_display_taxonomy": ui_taxonomy,
        "excluded_scope": excluded_scope,
        "abstain_policy": {
            "abstain_label_id": -1,
            "unknown_display_label": UNKNOWN_DISPLAY_LABEL,
        },
    }
    if stream_name == "alphabet":
        label_mapping_doc["source_to_effective_id"] = orig_lmap["source_to_effective_id"]
        label_mapping_doc["effective_to_source_id"] = orig_lmap["effective_to_source_id"]
    _write_json(pkg_dir / "label_mapping.json", label_mapping_doc)

    # 3. Deliverable 3 — Preprocessing (frozen feature config copy + reused module provenance)
    src_fcfg = project_root / s_cfg["feature_config_relpath"]
    shutil.copyfile(src_fcfg, pkg_dir / "feature_config.json")
    reused_mods_meta = [
        {
            "relpath": m,
            "sha256": sha256_file(project_root / m),
            "size_bytes": int((project_root / m).stat().st_size),
        }
        for m in s_cfg["reused_source_modules"]
    ]
    preprocessing_doc = {
        "schema_version": f"1.0.0-phase07-{stream_name}-preprocessing",
        "stream": stream_name,
        "feature_config_relpath": "feature_config.json",
        "feature_config_source_relpath": s_cfg["feature_config_relpath"],
        "feature_config_file_sha256": s_cfg["feature_config_file_sha256"],
        "feature_config_logical_sha256": s_cfg["feature_config_logical_sha256"],
        "reused_phase04_modules": reused_mods_meta,
        "mediapipe_assets": s_cfg["mediapipe_assets"],
        "scaler_policy": (
            {
                "uses_standard_scaler": True,
                "location": "fitted_inside_skops_pipeline_step_scaler",
                "n_samples_seen_train": 218,
                "warning": "Tuyệt đối KHÔNG thêm StandardScaler bên ngoài gói .skops vì scaler đã được fit sẵn bên trong Pipeline.",
            }
            if stream_name == "vocabulary"
            else {
                "uses_standard_scaler": False,
                "location": None,
                "warning": "Alphabet RandomForestClassifier dự đoán TRỰC TIẾP trên vector 119d; TUYỆT ĐỐI KHÔNG gắn StandardScaler.",
            }
        ),
        "reuse_mandate": "Tái sử dụng trực tiếp implementation Phase 04 đã khóa; không viết lại công thức trích đặc trưng khác biệt.",
    }
    _write_json(pkg_dir / "preprocessing_spec.json", preprocessing_doc)

    # 4. Deliverable 4 — Input Specification
    if stream_name == "vocabulary":
        input_spec_doc = {
            "schema_version": "1.0.0-phase07-vocabulary-input",
            "stream": "vocabulary",
            "accepted_inputs": {
                "normalized_trajectory": {
                    "shape": [32, 50, 2],
                    "dtype": "float32",
                    "valid_mask_shape": [32, 50],
                    "valid_mask_dtype": "bool",
                    "point_order_count": 50,
                    "point_order": list(POINT_ORDER_50),
                    "pose_mediapipe_indices": [11, 12, 13, 14, 15, 16, 23, 24],
                    "face_landmarks_used": False,
                    "coordinate_space": "isotropic_pixel_shoulder_midpoint_origin_shoulder_width_unit_2d",
                    "missing_point_rule": "valid_mask==False paired with 0.0 (tensor) or null (JSON); never fabricated",
                    "min_valid_hand_frames": 2,
                },
                "kinematic_feature_vector": {
                    "shape": [291],
                    "dtype": "float32",
                    "projection_name": "kinematic_upper48_4bin_v1",
                    "hip_points_excluded_from_vector": True,
                    "finiteness_required": True,
                },
                "raw_video_preprocessing_contract": {
                    "color_space": "RGB uint8 contiguous",
                    "respect_orientation_meta": True,
                    "horizontal_flip_applied": False,
                    "resize_mode": "letterbox_max_side",
                    "max_side": 640,
                    "mediapipe_running_mode": "VIDEO",
                    "detector_confidence": 0.5,
                    "min_pose_visibility": 0.5,
                    "min_handedness_score": 0.5,
                    "handedness_convention": "direct_anatomical_mediapipe_label_no_swap",
                    "duplicate_handedness_policy": "keep_highest_category_score_per_side",
                    "resampling_policy": "linear_both_or_nearest_half_step",
                    "timestamps_policy": "monotonic_decoded_timestamp_ms_strictly_increasing_detector_ms",
                },
            },
            "error_and_abstain_cases": {
                "valid_hand_frames_lt_2": "abstain (class_id=-1, display_label='Chưa xác định')",
                "wrong_shape_or_dtype": "fail_closed (ValueError)",
                "nan_or_inf_in_valid_entries": "fail_closed (ValueError)",
                "point_order_mismatch": "fail_closed (ValueError)",
            },
        }
    else:
        input_spec_doc = {
            "schema_version": "1.0.0-phase07-alphabet-input",
            "stream": "alphabet",
            "accepted_inputs": {
                "live_webcam_single_frame_landmarks": {
                    "requires_future_frames": False,
                    "input_mirrored_required": False,
                    "ui_mirror_policy": "Không lật pixel cho prediction; chỉ lật gương một lần duy nhất ở lớp hiển thị UI.",
                    "hands_schema": "Sequence[DetectedHand | dict] với 21 mốc chuẩn hóa (x, y, z) từ MediaPipe HandLandmarker IMAGE",
                    "image_width_height_required": True,
                    "mediapipe_config": {
                        "running_mode": "IMAGE",
                        "color_space": "RGB uint8 contiguous, NO flip, NO stretch",
                        "asset_relpath": "models/mediapipe/hand_landmarker.task",
                        "asset_sha256": s_cfg["mediapipe_assets"]["hand_landmarker.task"]["sha256"],
                        "num_hands": 2,
                        "min_hand_detection_confidence": 0.5,
                        "min_hand_presence_confidence": 0.5,
                    },
                    "primary_hand_selection": "valid_geometry_then_largest_rms_scale_then_highest_handedness_score_then_index",
                    "multi_hand_flag_policy": "flag multi_hand_flag when detected_hands>1; multi_hand_ambiguous when second_scale/primary_scale>=0.85",
                    "normalization": "wrist_landmark_0_origin_isotropic_pixel_rms_20_non_wrist_preserve_2d_orientation_no_auto_mirror",
                    "overlay_landmarks_separate": {"shape": [21, 3], "dtype": "float32"},
                },
                "single_frame_feature_vector": {
                    "shape": [119],
                    "dtype": "float32",
                    "projection_name": "alphabet_static_2d_geom_v1",
                    "finiteness_required": True,
                    "no_scaler_applied": True,
                },
                "offline_clip_policy_separate": {
                    "shape": [7, 119],
                    "frame_valid_mask_shape": [7],
                    "aggregation": "mean_predicted_probability_over_valid_selected_frames (Phase 05 offline only; NOT for live webcam)",
                },
            },
            "error_and_abstain_cases": {
                "no_hand_detected": "abstain (class_id=-1, status='no_hand', display_label='Chưa xác định')",
                "invalid_geometry_or_degenerate_scale": "abstain (class_id=-1, status='invalid_geometry', display_label='Chưa xác định')",
                "input_mirrored_true": "fail_closed (ValueError)",
                "wrong_shape_or_nan_inf": "fail_closed (ValueError)",
            },
        }
    _write_json(pkg_dir / "input_spec.json", input_spec_doc)

    # 5. Deliverable 5 — Output Specification
    output_spec_doc = {
        "schema_version": f"1.0.0-phase07-{stream_name}-output",
        "stream": stream_name,
        "output_fields": {
            "stream": "str",
            "status": "ok | abstain_insufficient_data | no_hand | invalid_geometry",
            "is_valid": "bool",
            "class_id": f"int in [0..{len(classes)-1}] or -1 on abstain",
            "label": "str (UTF-8 NFC canonical label) or null on abstain",
            "display_label": "str (UI label) or 'Chưa xác định' on abstain",
            "top1_raw_score": "float in [0.0, 1.0] (UNCALIBRATED raw probability) or null on abstain",
            "raw_probability_vector": f"list[float] length {len(classes)} (UNCALIBRATED) or null on abstain",
            "probabilities_calibrated": False,
            "confidence_threshold_applied": None,
            "abstain_code": -1,
            "reason": "str or null",
            "metadata": "dict",
            "experimental_disclaimer": "str",
        },
        "decision_policy": {
            "rule": "top1_argmax_of_frozen_estimator_predict_proba",
            "confidence_threshold_override": None,
            "threshold_governance_note": protocol["export_policy"]["threshold_policy_note"],
        },
        "stream_specific_app_boundary": (
            "Vocabulary classifier trả nhãn phân loại từ vựng riêng biệt. Chức năng luyện tập/từ điển và điểm tương đồng DTW của TwinklingMotion dựa trên mẫu tham chiếu đã chọn; TUYỆT ĐỐI không đồng nhất xác suất classifier với điểm DTW, không tự động ghi đè từ mục tiêu và không chấm điểm đúng/sai từ vựng chỉ bằng classifier."
            if stream_name == "vocabulary"
            else "Alphabet live webcam trả nhãn trực tiếp từ 1 khung hình hợp lệ (không cần future frames); tách biệt với chính sách tổng hợp clip offline K=7. Khi không thấy tay hoặc hình học không hợp lệ phải trả Chưa xác định (-1). Không khẳng định hỗ trợ chữ P, chữ ghép động hoặc độ chính xác live webcam."
        ),
        "frozen_test_metrics_disclosure": s_cfg["frozen_test_metrics_disclosure"],
        "experimental_disclaimer": EXPERIMENTAL_DISCLAIMER,
    }
    _write_json(pkg_dir / "output_spec.json", output_spec_doc)

    # 6. Deliverable 6 — Reference Samples (Train thật có quyền nội bộ)
    refs_dir = pkg_dir / "references"
    if stream_name == "vocabulary":
        ref_index = _build_vocabulary_references(project_root, s_cfg, label_mapping_doc, refs_dir)
    else:
        ref_index = _build_alphabet_references(project_root, s_cfg, label_mapping_doc, refs_dir)

    # 7. Deliverable 7 — Dependencies & Integration Guide
    pkg_versions = _collect_runtime_package_versions()
    minimal_runtime_pins = {
        "python": platform.python_version(),
        "numpy": pkg_versions["numpy"],
        "scipy": pkg_versions["scipy"],
        "scikit-learn": pkg_versions["scikit-learn"],
        "skops": pkg_versions["skops"],
        "joblib": pkg_versions["joblib"],
        "opencv-python": pkg_versions["opencv-python"],
        "mediapipe": pkg_versions["mediapipe"],
    }
    dependencies_doc = {
        "schema_version": f"1.0.0-phase07-{stream_name}-dependencies",
        "stream": stream_name,
        "ml_verified_environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "minimal_runtime_packages": minimal_runtime_pins,
            "note": "Chỉ liệt kê phụ thuộc runtime cần cho nạp/tiền xử lý/suy luận; không yêu cầu pandas, matplotlib, seaborn, nbformat khi chạy inference thuần.",
        },
        "mediapipe_assets": s_cfg["mediapipe_assets"],
        "install_from_repo_root_commands": [
            "python -m pip install -r requirements.txt",
            f"python -m src.models.phase07_export --verify-only",
        ],
        "load_and_infer_entrypoint": {
            "module": "src.models.phase07_runtime",
            "loader": f"load_exported_package(Path('models/phase07/{stream_name}'), expected_stream='{stream_name}')",
            "primary_method": (
                "model.predict_recognition_artifact(artifact_payload)"
                if stream_name == "vocabulary"
                else "model.predict_single_frame_landmarks(hands, image_width, image_height, input_mirrored=False)"
            ),
        },
        "app_alignment_prerequisites": (
            [
                "TwinklingMotion backend venv hiện thiếu scikit-learn==1.10.0, skops==0.16.0, scipy==1.18.1, joblib==1.6.0.",
                "TwinklingMotion backend pin mediapipe==1.4.0 trong khi ML train/export trên mediapipe==1.5.0 (cùng tệp .task byte-identical); xem mục parity trong Handoff.",
                "TwinklingMotion vision/preprocessing.py dùng linear_both_strict khác với linear_both_or_nearest_half_step của Phase 04; cần thống nhất khi cài RealRecognitionAdapter ở Phase 11.",
            ]
            if stream_name == "vocabulary"
            else [
                "TwinklingMotion backend venv hiện thiếu scikit-learn==1.10.0, skops==0.16.0, scipy==1.18.1, joblib==1.6.0.",
                "TwinklingMotion backend/app/alphabet/constants.py hiện liệt kê 23 chữ gồm P; Phase 11 bắt buộc cập nhật theo label_mapping.json 22 chữ (loại P).",
                "TwinklingMotion backend pin mediapipe==1.4.0 trong khi ML dùng mediapipe==1.5.0 (cùng hand_landmarker.task byte-identical); xem mục parity trong Handoff.",
            ]
        ),
    }
    _write_json(pkg_dir / "dependencies.json", dependencies_doc)

    guide_lines = [
        f"# Hướng dẫn tích hợp local — {stream_name.title()} Model (Phase 07)",
        "",
        f"- Gói: `models/phase07/{stream_name}/` (chỉ sử dụng local, đã được `.gitignore` bảo vệ).",
        f"- Candidate khóa: `{s_cfg['candidate_id']}` (`.skops` SHA-256: `{s_cfg['skops_sha256']}`).",
        f"- Trạng thái: `READY_FOR_REVIEW` (chưa triển khai app Phase 11, chưa phải bản production).",
        f"- Cảnh báo: {EXPERIMENTAL_DISCLAIMER}",
        "",
        "## Lệnh nạp và suy luận tối thiểu từ gốc repo",
        "",
        "```python",
        "from pathlib import Path",
        "from src.models.phase07_runtime import load_exported_package",
        "",
        f"model = load_exported_package(Path('models/phase07/{stream_name}'), expected_stream='{stream_name}')",
        (
            "result = model.predict_recognition_artifact(artifact_payload)"
            if stream_name == "vocabulary"
            else "result = model.predict_single_frame_landmarks(hands, image_width=w, image_height=h, input_mirrored=False)"
        ),
        "```",
        "",
        "## Ràng buộc bắt buộc khi tích hợp Phase 11",
        "",
        *[f"- {item}" for item in dependencies_doc["app_alignment_prerequisites"]],
        f"- Giới hạn Test đã khóa: {s_cfg['frozen_test_metrics_disclosure']['reliability_warning']}",
        "",
    ]
    (pkg_dir / "INTEGRATION_GUIDE.md").write_text("\n".join(guide_lines), encoding="utf-8")

    # Thu thập danh sách toàn bộ tệp trong gói (ngoại trừ manifest.json) để băm đầy đủ
    files_manifest: list[dict[str, Any]] = []
    total_bytes = 0
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        if rel == "manifest.json":
            continue
        sz = int(p.stat().st_size)
        total_bytes += sz
        files_manifest.append(
            {
                "relpath": rel,
                "size_bytes": sz,
                "sha256": sha256_file(p),
            }
        )

    manifest_doc = {
        "schema_version": "1.0.0-phase07-package-manifest",
        "package_version": s_cfg["package_version"],
        "created_at_utc": created_at_utc,
        "status": "READY_FOR_REVIEW",
        "stream": stream_name,
        "task": s_cfg["task"],
        "provenance": {
            "source_main_baseline_commit": protocol["approval_record"]["source_main_baseline_commit"],
            "phase06_lock_manifest_sha256": protocol["provenance_anchors"]["phase06_lock_manifest"]["sha256"],
            "phase06_combined_test_summary_sha256": protocol["provenance_anchors"]["phase06_combined_test_summary"]["sha256"],
            "original_candidate_relpath": s_cfg["skops_relpath"],
            "refit_or_tuned_in_phase07": False,
            "test_classifier_rerun_in_phase07": False,
        },
        "model": {
            "candidate_id": s_cfg["candidate_id"],
            "relpath": model_rel,
            "format": "skops",
            "sha256": dst_sha,
            "size_bytes": int(dst_skops.stat().st_size),
            "expected_untrusted_types": s_cfg["expected_untrusted_types"],
            "expected_estimator_class": s_cfg["expected_estimator_class"],
            "expected_pipeline_steps": s_cfg["expected_pipeline_steps"],
            "expected_clf_class": s_cfg["expected_clf_class"],
            "uses_standard_scaler": bool(s_cfg["uses_standard_scaler"]),
            "expected_scaler_n_samples_seen": s_cfg["expected_scaler_n_samples_seen"],
            "expected_params": s_cfg["expected_params"],
            "num_classes": int(s_cfg["num_classes"]),
            "feature_dim": int(s_cfg["feature_dim"]),
        },
        "deliverables": {
            "1_trained_model": {"relpath": model_rel, "sha256": dst_sha},
            "2_label_mapping": {"relpath": "label_mapping.json", "num_classes": len(classes)},
            "3_preprocessing": {
                "relpath": "preprocessing_spec.json",
                "feature_config_relpath": "feature_config.json",
            },
            "4_input_specification": {"relpath": "input_spec.json"},
            "5_output_specification": {"relpath": "output_spec.json"},
            "6_reference_samples": {
                "relpath": "references/reference_index.json",
                "coverage_count": ref_index["coverage_count"],
                "total_classes": ref_index["total_classes"],
                "status": ref_index["status"],
            },
            "7_dependencies": {
                "relpath": "dependencies.json",
                "integration_guide_relpath": "INTEGRATION_GUIDE.md",
            },
        },
        "rights_and_distribution_policy": {
            "local_gitignored_only": True,
            "public_publish_forbidden": True,
            "reference_rights": s_cfg["reference_rights"],
        },
        "frozen_test_metrics_disclosure": s_cfg["frozen_test_metrics_disclosure"],
        "experimental_disclaimer": EXPERIMENTAL_DISCLAIMER,
        "manifest_files_count": len(files_manifest),
        "total_payload_bytes": total_bytes,
        "files": files_manifest,
    }
    manifest_path = pkg_dir / "manifest.json"
    _write_json(manifest_path, manifest_doc)

    # Xác minh ngay sau khi tạo bằng bộ nạp fail-closed
    _ = load_exported_package(pkg_dir, expected_stream=stream_name)

    return {
        "stream": stream_name,
        "package_relpath": pkg_dir.relative_to(project_root).as_posix(),
        "manifest_relpath": manifest_path.relative_to(project_root).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_size_bytes": int(manifest_path.stat().st_size),
        "model_relpath": (pkg_dir / model_rel).relative_to(project_root).as_posix(),
        "model_sha256": dst_sha,
        "model_size_bytes": int(dst_skops.stat().st_size),
        "manifest_files_count": len(files_manifest),
        "total_package_bytes": total_bytes + int(manifest_path.stat().st_size),
        "reference_coverage": f"{ref_index['coverage_count']}/{ref_index['total_classes']}",
        "reference_status": ref_index["status"],
    }


def export_phase07_packages(
    project_root: Path,
    *,
    verify_if_exists: bool = True,
) -> dict[str, Any]:
    """Xuất có kiểm soát 2 gói local Phase 07; không ghi đè gói hiện có (xác minh khi chạy lại)."""
    root = project_root.resolve()
    proto = load_phase07_protocol(root)
    preflight = run_phase07_preflight(root, proto)
    export_root = root / preflight["export_dir_relpath"]

    v_manifest = export_root / "vocabulary/manifest.json"
    a_manifest = export_root / "alphabet/manifest.json"
    any_exists = v_manifest.exists() or a_manifest.exists()

    if any_exists:
        if not verify_if_exists:
            raise FileExistsError(
                f"Gói xuất Phase 07 đã tồn tại tại '{preflight['export_dir_relpath']}' "
                "và chính sách cấm ghi đè đang bật."
            )
        if not (v_manifest.is_file() and a_manifest.is_file()):
            raise RuntimeError(
                "Trạng thái gói xuất không hoàn chỉnh (chỉ có 1/2 manifest); dừng fail-closed, không ghi đè."
            )
        verified_pkgs: dict[str, Any] = {}
        for stream_name in ("vocabulary", "alphabet"):
            pkg_dir = export_root / stream_name
            m_doc, _ = verify_package_manifest(pkg_dir)
            _ = load_exported_package(pkg_dir, expected_stream=stream_name)
            m_path = pkg_dir / "manifest.json"
            exp_model_sha = proto["streams"][stream_name]["skops_sha256"]
            if m_doc["model"]["sha256"] != exp_model_sha:
                raise RuntimeError(f"Gói hiện có '{stream_name}' sai SHA-256 model so với bản khóa.")
            ref_deliv = m_doc["deliverables"]["6_reference_samples"]
            verified_pkgs[stream_name] = {
                "stream": stream_name,
                "package_relpath": pkg_dir.relative_to(root).as_posix(),
                "manifest_relpath": m_path.relative_to(root).as_posix(),
                "manifest_sha256": sha256_file(m_path),
                "manifest_size_bytes": int(m_path.stat().st_size),
                "model_relpath": (pkg_dir / m_doc["model"]["relpath"]).relative_to(root).as_posix(),
                "model_sha256": m_doc["model"]["sha256"],
                "model_size_bytes": int(m_doc["model"]["size_bytes"]),
                "manifest_files_count": int(m_doc["manifest_files_count"]),
                "total_package_bytes": int(m_doc["total_payload_bytes"]) + int(m_path.stat().st_size),
                "reference_coverage": f"{ref_deliv['coverage_count']}/{ref_deliv['total_classes']}",
                "reference_status": ref_deliv["status"],
            }
        return {
            "mode": "verified_existing_packages_no_overwrite",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "export_dir_relpath": preflight["export_dir_relpath"],
            "export_dir_gitignore_rule": preflight["export_dir_gitignore_rule"],
            "packages": verified_pkgs,
        }

    # Tạo mới hai gói local sạch
    export_root.mkdir(parents=True, exist_ok=True)
    pkgs_summary: dict[str, Any] = {}
    for stream_name in ("vocabulary", "alphabet"):
        pkgs_summary[stream_name] = _build_package_for_stream(
            project_root=root,
            export_root=export_root,
            protocol=proto,
            stream_name=stream_name,
            preflight=preflight,
        )

    summary_doc = {
        "schema_version": "1.0.0-phase07-export-summary",
        "mode": "created_new_packages",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "export_dir_relpath": preflight["export_dir_relpath"],
        "export_dir_gitignore_rule": preflight["export_dir_gitignore_rule"],
        "preflight": preflight,
        "packages": pkgs_summary,
    }
    summary_path = export_root / "phase07_export_summary.json"
    _write_json(summary_path, summary_doc)
    summary_doc["summary_relpath"] = summary_path.relative_to(root).as_posix()
    summary_doc["summary_sha256"] = sha256_file(summary_path)
    return summary_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất/xác minh 2 gói local Phase 07 (không ghi đè).")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    root = args.project_root.resolve()
    if args.verify_only:
        proto = load_phase07_protocol(root)
        export_root, _, _ = resolve_safe_export_root(root, proto)
        for stream_name in ("vocabulary", "alphabet"):
            pkg_dir = export_root / stream_name
            _ = load_exported_package(pkg_dir, expected_stream=stream_name)
            print(f"VERIFIED OK: {pkg_dir.relative_to(root).as_posix()}")
        return

    res = export_phase07_packages(root, verify_if_exists=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
