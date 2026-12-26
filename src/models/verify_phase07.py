"""Bộ kiểm chứng tự động 6 Test Cases (TC-01..TC-06) cho Phase 07: Model Export & Integration Handoff.

Cách chạy:
    python -m src.models.verify_phase07
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
import unicodedata

import mediapipe as mp
import nbformat
import numpy as np
import pandas as pd
import skops.io as sio

from src.features.alphabet_runtime_contract import (
    HAND_LANDMARK_NAMES,
    HAND_SKELETON_EDGES,
    build_synthetic_hand_landmarks,
    extract_alphabet_features_from_rgb_frame,
)
from src.features.runtime_contract import POINT_ORDER_50
from src.features.vocabulary_extractor import (
    VocabularyFeatureConfig,
    extract_single_clip_features,
    normalize_and_resample_sequence,
)
from src.features.vector_projection import project_sequence_to_vector
from src.models.data_loader import (
    load_alphabet_train_val,
    load_vocabulary_train_val,
    sha256_file,
)
from src.models.metrics import ABSTAIN_LABEL_ID, align_predict_proba
from src.models.phase06_manual_demos import run_and_save_all_manual_demos
from src.models.phase07_export import (
    collect_original_69_artifacts,
    export_phase07_packages,
    load_phase07_protocol,
    resolve_safe_export_root,
    run_phase07_preflight,
)
from src.models.phase07_runtime import (
    PackageIntegrityError,
    UNKNOWN_DISPLAY_LABEL,
    load_exported_package,
    verify_package_manifest,
)
from src.models.training import SKOPS_ALLOWED_TYPES, benchmark_cpu_inference_single
from src.preprocessing.alphabet_video_pipeline import decode_alphabet_rgb_clip
from src.preprocessing.video_pipeline import VideoPreprocessConfig, decode_video_clip

PERSONAL_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9_.-]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/[A-Za-z0-9_.-]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\\\Cyan\\\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Cyan/", re.IGNORECASE),
    re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
]

# Ngoại lệ provenance duy nhất được Cyan phê duyệt ngày 26/12/2026 ICT (docs/info.md v1.27, Revision 71).
# KHÔNG cho phép ngoại lệ thứ hai, KHÔNG cho phép bypass tổng quát, KHÔNG tuyên bố đã khôi phục bản gốc.
APPROVED_PHASE06_MANUAL_EXCEPTION: dict[str, Any] = {
    "decision_status": "APPROVED_PROVENANCE_EXCEPTION",
    "approved_by": "Cyan",
    "approved_date_ict": "2026-12-26",
    "info_version": "1.27",
    "info_blob_sha": "395d426a36a616fd573f2cf99aea20abbe1f7c06",
    "project_status_revision": 71,
    "review_fix01_revision": 70,
    "phase07_build_report_blob_sha": "061651eb50ec567c2ca985e8d223b18f7727df49",
    "phase07_fix01_report_blob_sha": "2591ac555a6f2a31fb4926501a5cbfad2ae999ee",
    "canonical_relpath": "artifacts/training/phase06/manual/phase06b_manual_execution_verified.json",
    "expected_size_bytes": 71469,
    "original_sha256_historical": "7f63f1c9580b6640d18b1e5567ae505441a5831d8ffa028f466ce1274ec2f395",
    "accepted_sha256": "e2804988f46369a7b5df7106b65f16ca7f644bee098ec50ddf7e4931368be544",
    "original_restored": False,
    "purpose": "timestamp_only_provenance_exception_based_on_evidence",
    "fix01_backup_relpath": "artifacts/export/phase07_fix01_provenance/phase06b_manual_execution_verified.affected_e2804988.json",
    "fix01_backup_sha256": "e2804988f46369a7b5df7106b65f16ca7f644bee098ec50ddf7e4931368be544",
    "fix01_provenance_record_relpath": "artifacts/export/phase07_fix01_provenance/provenance_record.json",
    "fix01_provenance_record_sha256": "4bd46aed71246ebbeb3235aa2c42e9f5bb7d006e762109ecf398456296dddf80",
    "fix01_verification_report_relpath": "artifacts/export/phase07_fix01_provenance/phase07_fix01_verification_report.json",
    "fix01_verification_report_sha256": "f58ae3374157b3c0bb896db3b190fb1089711e192d973c5ca00d9e67822160e2",
    "fix02_decision_relpath": "artifacts/export/phase07_fix02_provenance/approved_provenance_exception.json",
}


def verify_originals_and_approved_exception(
    project_root: Path,
    orig_snapshot_before: dict[str, str],
    orig_snapshot_after: dict[str, str],
    *,
    vocab_ds: Any = None,
    alpha_ds: Any = None,
    check_semantic_parity: bool = True,
) -> dict[str, Any]:
    """Xác minh 68/69 originals byte-identical + đúng 1 ngoại lệ provenance đã duyệt (fail-closed mọi sai khác)."""
    root = project_root.resolve()
    exc = APPROVED_PHASE06_MANUAL_EXCEPTION
    exc_rel = str(exc["canonical_relpath"])

    originals_unchanged_during_run = bool(
        orig_snapshot_before == orig_snapshot_after and len(orig_snapshot_after) == 69
    )

    unexpected_mismatches: list[dict[str, Any]] = []
    p6_ver_path = root / "artifacts/training/phase06/verification/phase06b_verification_report.json"
    if not p6_ver_path.is_file():
        return {
            "originals_69_unchanged_during_run": originals_unchanged_during_run,
            "original_byte_identical_count": 0,
            "approved_exception_count": 0,
            "effective_integrity_satisfied": False,
            "original_restored": False,
            "originals_69_preserved_byte_identical": False,
            "integrity_status": "FAIL",
            "unexpected_mismatches": [{"relpath": "artifacts/training/phase06/verification/phase06b_verification_report.json", "reason": "missing_phase06b_verification_report"}],
        }

    p6_ver_doc = json.loads(p6_ver_path.read_text(encoding="utf-8"))
    p6_inv = p6_ver_doc.get("phase06_artifacts_inventory", [])
    p6_inv_map = {str(it["relpath"]): it for it in p6_inv}

    # 1) Kiểm tra 14/14 tệp Phase 06 không thuộc ngoại lệ và đúng 1 tệp ngoại lệ
    p6_non_exc_matched = 0
    exc_file_ok = False
    exc_historical_ok = False
    for rel_p6, item in sorted(p6_inv_map.items()):
        p6_f = root / rel_p6
        is_reg = p6_f.is_file() and not p6_f.is_symlink()
        act_sha = sha256_file(p6_f) if is_reg else None
        act_sz = int(p6_f.stat().st_size) if is_reg else -1
        if rel_p6 == exc_rel:
            exc_historical_ok = bool(
                item["sha256"] == exc["original_sha256_historical"]
                and int(item["size_bytes"]) == int(exc["expected_size_bytes"])
            )
            exc_file_ok = bool(
                is_reg
                and act_sha == exc["accepted_sha256"]
                and act_sz == int(exc["expected_size_bytes"])
            )
            if not (exc_historical_ok and exc_file_ok):
                unexpected_mismatches.append(
                    {
                        "relpath": rel_p6,
                        "expected_historical_sha256": exc["original_sha256_historical"],
                        "expected_accepted_sha256": exc["accepted_sha256"],
                        "actual_sha256": act_sha,
                        "expected_size_bytes": int(exc["expected_size_bytes"]),
                        "actual_size_bytes": act_sz,
                        "reason": "approved_exception_hash_or_history_mismatch",
                    }
                )
        else:
            if is_reg and act_sha == item["sha256"] and act_sz == int(item["size_bytes"]):
                p6_non_exc_matched += 1
            else:
                unexpected_mismatches.append(
                    {
                        "relpath": rel_p6,
                        "expected_original_sha256": item["sha256"],
                        "actual_sha256": act_sha,
                        "expected_size_bytes": int(item["size_bytes"]),
                        "actual_size_bytes": act_sz,
                        "reason": "non_exception_phase06_mismatch",
                    }
                )

    # 2) Kiểm tra các tệp chứng cứ bất biến Fix 01 + quyết định chính thức Fix 02
    evidence_checks: dict[str, bool] = {}
    for key, rel_k, sha_k in (
        ("fix01_backup_immutable", "fix01_backup_relpath", "fix01_backup_sha256"),
        ("fix01_provenance_record_immutable", "fix01_provenance_record_relpath", "fix01_provenance_record_sha256"),
        ("fix01_verification_report_immutable", "fix01_verification_report_relpath", "fix01_verification_report_sha256"),
    ):
        ep = root / str(exc[rel_k])
        evidence_checks[key] = bool(ep.is_file() and not ep.is_symlink() and sha256_file(ep) == exc[sha_k])

    # Đối chiếu phần còn lại trong 68 originals (54 tệp ngoài 14 p6_inv + 1 exc) dựa trên Fix 01 provenance_record
    other_originals_matched = 0
    other_originals_expected = 0
    fix01_prov_path = root / str(exc["fix01_provenance_record_relpath"])
    if evidence_checks["fix01_provenance_record_immutable"]:
        fix01_prov_doc = json.loads(fix01_prov_path.read_text(encoding="utf-8"))
        snap_69_ref = fix01_prov_doc.get("preflight_snapshots", {}).get("originals_69", {})
        for rel_o, spec_o in sorted(snap_69_ref.items()):
            if rel_o in p6_inv_map:
                continue
            other_originals_expected += 1
            of = root / rel_o
            is_reg = of.is_file() and not of.is_symlink()
            act_sha = sha256_file(of) if is_reg else None
            act_sz = int(of.stat().st_size) if is_reg else -1
            if is_reg and act_sha == spec_o["sha256"] and act_sz == int(spec_o["size_bytes"]):
                other_originals_matched += 1
            else:
                unexpected_mismatches.append(
                    {
                        "relpath": rel_o,
                        "expected_original_sha256": spec_o["sha256"],
                        "actual_sha256": act_sha,
                        "expected_size_bytes": int(spec_o["size_bytes"]),
                        "actual_size_bytes": act_sz,
                        "reason": "non_exception_original_mismatch",
                    }
                )
    else:
        unexpected_mismatches.append(
            {"relpath": str(exc["fix01_provenance_record_relpath"]), "reason": "fix01_provenance_record_missing_or_modified"}
        )

    # Kiểm tra tệp quyết định provenance chính thức Fix 02
    dec_path = root / str(exc["fix02_decision_relpath"])
    dec_ok = False
    dec_sha: str | None = None
    if dec_path.is_file() and not dec_path.is_symlink():
        try:
            dec_doc = json.loads(dec_path.read_text(encoding="utf-8"))
            dec_exc = dec_doc.get("exception", {})
            dec_app = dec_doc.get("approval_record", {})
            dec_ok = bool(
                dec_doc.get("decision_status") == "APPROVED_PROVENANCE_EXCEPTION"
                and dec_app.get("approved_by") == exc["approved_by"]
                and dec_app.get("approved_date_ict") == exc["approved_date_ict"]
                and dec_app.get("info_version") == exc["info_version"]
                and dec_app.get("info_blob_sha") == exc["info_blob_sha"]
                and int(dec_app.get("project_status_revision", -1)) == int(exc["project_status_revision"])
                and dec_exc.get("single_file_only") is True
                and dec_exc.get("generic_bypass_allowed") is False
                and dec_exc.get("canonical_relpath") == exc_rel
                and int(dec_exc.get("expected_size_bytes", -1)) == int(exc["expected_size_bytes"])
                and dec_exc.get("original_sha256_historical") == exc["original_sha256_historical"]
                and dec_exc.get("accepted_sha256") == exc["accepted_sha256"]
                and dec_exc.get("original_restored") is False
                and dec_exc.get("originals_69_preserved_byte_identical") is False
                and int(dec_exc.get("original_byte_identical_count", -1)) == 68
                and int(dec_exc.get("approved_exception_count", -1)) == 1
            )
            dec_sha = sha256_file(dec_path)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            dec_ok = False
    evidence_checks["fix02_decision_record_valid"] = dec_ok

    # 3) Kiểm chứng semantic parity trực tiếp trên dữ liệu Train thật (ZERO Test) vào scratch cô lập
    semantic_parity_ok = False
    semantic_parity_detail: dict[str, Any] = {"checked": check_semantic_parity}
    if check_semantic_parity and exc_file_ok:
        try:
            canon_doc = json.loads((root / exc_rel).read_text(encoding="utf-8"))
            if vocab_ds is None or alpha_ds is None:
                p5_proto = json.loads((root / "configs/training_protocol_phase05.json").read_text(encoding="utf-8"))
                vocab_ds = vocab_ds if vocab_ds is not None else load_vocabulary_train_val(root, p5_proto)
                alpha_ds = alpha_ds if alpha_ds is not None else load_alphabet_train_val(root, p5_proto)
            with tempfile.TemporaryDirectory(prefix="p07_fix02_manual_sem_") as td:
                tdp = Path(td)
                scratch_rel = "manual_verify_scratch.json"
                recomp_ret = run_and_save_all_manual_demos(tdp, vocab_ds, alpha_ds, output_relpath=scratch_rel)
                recomp_doc = json.loads((tdp / scratch_rel).read_text(encoding="utf-8"))
            recomp_ret_clean = {k: v for k, v in recomp_ret.items() if k not in {"saved_relpath", "saved_sha256"}}
            keys_match = set(canon_doc.keys()) == set(recomp_doc.keys()) and "generated_at_utc" in canon_doc
            canon_no_ts = {k: v for k, v in canon_doc.items() if k != "generated_at_utc"}
            recomp_no_ts = {k: v for k, v in recomp_doc.items() if k != "generated_at_utc"}
            sm_chk = canon_doc["vocabulary_softmax_manual_demo"]["code_parity_checks"]
            rf_chk = canon_doc["alphabet_random_forest_manual_demo"]["code_parity_checks"]
            semantic_parity_ok = bool(
                recomp_ret_clean == recomp_doc
                and keys_match
                and canon_no_ts == recomp_no_ts
                and canon_doc.get("train_only_policy_verified") is True
                and canon_doc.get("val_or_test_used") is False
                and sm_chk.get("passed") is True
                and float(sm_chk["scalar_loop_vs_numpy_max_abs_diff"]) < 1e-12
                and float(sm_chk["analytic_vs_finite_diff_grad_max_abs_diff"]) < 1e-7
                and rf_chk.get("passed") is True
                and float(rf_chk["sklearn_root_entropy_and_ig_max_abs_diff"]) < 1e-12
            )
            semantic_parity_detail = {
                "checked": True,
                "passed": semantic_parity_ok,
                "exact_equal_excluding_generated_at_utc": bool(keys_match and canon_no_ts == recomp_no_ts),
                "train_only_policy_verified": bool(canon_doc.get("train_only_policy_verified") is True and canon_doc.get("val_or_test_used") is False),
                "softmax_scalar_vs_numpy_diff": float(sm_chk["scalar_loop_vs_numpy_max_abs_diff"]),
                "softmax_fd_grad_diff": float(sm_chk["analytic_vs_finite_diff_grad_max_abs_diff"]),
                "rf_sklearn_root_diff": float(rf_chk["sklearn_root_entropy_and_ig_max_abs_diff"]),
                "test_data_used": False,
            }
        except Exception as exc_err:
            semantic_parity_ok = False
            semantic_parity_detail = {"checked": True, "passed": False, "error": type(exc_err).__name__}
    elif not check_semantic_parity:
        semantic_parity_ok = True

    original_byte_identical_count = p6_non_exc_matched + other_originals_matched
    all_evidence_ok = all(evidence_checks.values())
    approved_exception_verified = bool(exc_historical_ok and exc_file_ok and all_evidence_ok and semantic_parity_ok)
    approved_exception_count = 1 if approved_exception_verified else 0

    effective_integrity_satisfied = bool(
        originals_unchanged_during_run
        and original_byte_identical_count == 68
        and other_originals_expected == 54
        and approved_exception_count == 1
        and len(unexpected_mismatches) == 0
    )

    return {
        "originals_69_unchanged_during_run": originals_unchanged_during_run,
        "original_byte_identical_count": original_byte_identical_count,
        "approved_exception_count": approved_exception_count,
        "effective_integrity_satisfied": effective_integrity_satisfied,
        "original_restored": False,
        "originals_69_preserved_byte_identical": False,
        "integrity_status": "PASS_WITH_APPROVED_EXCEPTION" if effective_integrity_satisfied else "FAIL",
        "approved_exception_record": {
            "decision_status": exc["decision_status"],
            "approved_by": exc["approved_by"],
            "approved_date_ict": exc["approved_date_ict"],
            "info_version": exc["info_version"],
            "info_blob_sha": exc["info_blob_sha"],
            "project_status_revision": exc["project_status_revision"],
            "canonical_relpath": exc_rel,
            "original_sha256_historical": exc["original_sha256_historical"],
            "accepted_sha256": exc["accepted_sha256"],
            "original_restored": False,
            "fix02_decision_relpath": exc["fix02_decision_relpath"],
            "fix02_decision_sha256": dec_sha,
        },
        "evidence_checks": evidence_checks,
        "manual_semantic_parity": semantic_parity_detail,
        "phase06_inventory_original_matched_count": p6_non_exc_matched,
        "phase06_inventory_total": len(p6_inv_map),
        "unexpected_mismatches": unexpected_mismatches,
    }


def _scan_text_for_personal_paths(text: str) -> list[str]:
    return [pat.pattern for pat in PERSONAL_PATH_PATTERNS if pat.search(text)]


def _git_cmd(project_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=str(project_root), text=True, stderr=subprocess.DEVNULL
    ).strip()


def _validate_vocab_reference_payload_schema(payload: dict[str, Any]) -> tuple[bool, str | None]:
    """Xác thực schema JSON tham chiếu Vocabulary tương đương `validate_reference_landmarks_payload` của app."""
    if payload.get("pipeline_version") != "0.1.0-provisional":
        return False, "pipeline_version_mismatch"
    if payload.get("status") != "ok":
        return False, "status_not_ok"
    if tuple(payload.get("point_order") or []) != POINT_ORDER_50:
        return False, "point_order_mismatch"
    norm = payload.get("normalized")
    if not isinstance(norm, dict) or norm.get("status") != "ok" or norm.get("shape") != [32, 50, 2]:
        return False, "normalized_header_invalid"
    ts = norm.get("timestamps_ms")
    pts = norm.get("points")
    msk = norm.get("mask")
    if not (isinstance(ts, list) and len(ts) == 32 and isinstance(pts, list) and len(pts) == 32 and isinstance(msk, list) and len(msk) == 32):
        return False, "normalized_length_invalid"
    prev_ts = -1.0
    for t_val in ts:
        if not isinstance(t_val, (int, float)) or not math.isfinite(float(t_val)) or float(t_val) < prev_ts:
            return False, "timestamps_not_monotonic"
        prev_ts = float(t_val)
    for t_idx in range(32):
        if len(pts[t_idx]) != 50 or len(msk[t_idx]) != 50:
            return False, "row_shape_invalid"
        for p_idx in range(50):
            present = msk[t_idx][p_idx]
            coord = pts[t_idx][p_idx]
            if not isinstance(present, bool):
                return False, "mask_not_bool"
            if present:
                if not (isinstance(coord, list) and len(coord) == 2 and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in coord)):
                    return False, "coord_invalid"
            elif coord is not None:
                return False, "nullability_mismatch"
    skel = payload.get("skeleton")
    if not isinstance(skel, list) or not skel:
        return False, "skeleton_missing"
    prev_st = -1.0
    for fr in skel:
        ft = fr.get("timestamp_ms")
        if not isinstance(ft, (int, float)) or not math.isfinite(float(ft)) or float(ft) < prev_st:
            return False, "skeleton_ts_not_monotonic"
        prev_st = float(ft)
        if len(fr.get("points_px", [])) != 50:
            return False, "skeleton_points_len_invalid"
    return True, None


def _run_readonly_app_compatibility_audit(
    project_root: Path,
    app_root: Path | None,
    proto: dict[str, Any],
    v_model: Any,
    a_model: Any,
    alpha_probe_items: list[dict[str, Any]],
    vocab_probe_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Đối chiếu read-only môi trường ứng dụng TwinklingMotion và đo parity MediaPipe 1.4.0 vs 1.5.0."""
    if app_root is None:
        candidate = project_root.parent / "TwinklingMotion"
        app_root = candidate if candidate.is_dir() else None

    if app_root is None or not app_root.is_dir():
        return {
            "app_workspace_detected": False,
            "readonly_only": True,
            "reason": "app_workspace_not_found_adjacent",
        }

    app_backend = app_root / "backend"
    app_req_path = app_backend / "requirements.txt"
    app_req_lines = [
        ln.strip()
        for ln in app_req_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ] if app_req_path.is_file() else []

    # Kiểm tra các tệp .task của app (read-only)
    app_assets: dict[str, Any] = {}
    for aname, exp_sha in (
        ("hand_landmarker.task", proto["streams"]["alphabet"]["mediapipe_assets"]["hand_landmarker.task"]["sha256"]),
        ("pose_landmarker_lite.task", proto["streams"]["vocabulary"]["mediapipe_assets"]["pose_landmarker_lite.task"]["sha256"]),
    ):
        p = app_root / "storage/models" / aname
        actual_sha = sha256_file(p) if p.is_file() else None
        app_assets[aname] = {
            "exists": p.is_file(),
            "size_bytes": int(p.stat().st_size) if p.is_file() else 0,
            "sha256": actual_sha,
            "sha256_match_ml": bool(actual_sha == exp_sha),
        }

    # Kiểm tra hợp đồng mã nguồn app (read-only)
    alpha_const_txt = (app_backend / "app/alphabet/constants.py").read_text(encoding="utf-8")
    alpha_adp_txt = (app_backend / "app/alphabet/adapter.py").read_text(encoding="utf-8")
    rec_adp_txt = (app_backend / "app/recognition/adapter.py").read_text(encoding="utf-8")
    vis_pre_txt = (app_backend / "app/vision/preprocessing.py").read_text(encoding="utf-8")
    prac_const_txt = (app_backend / "app/practice/constants.py").read_text(encoding="utf-8")

    # Đếm chữ cái trong TARGET_ALPHABET_LETTERS của app
    app_has_p_in_alphabet = '"P",' in alpha_const_txt
    app_has_unconfigured_alpha = "class UnconfiguredAlphabetAdapter" in alpha_adp_txt
    app_has_unconfigured_real_vocab = "real-model-unconfigured" in rec_adp_txt
    app_uses_linear_both_strict = "if a is not None and b is not None else None" in vis_pre_txt
    app_has_15_vocab = all(f'"{c}"' in prac_const_txt for c in v_model.classes)

    # Kiểm tra phiên bản gói cài đặt trong app venv (read-only)
    app_py = app_root / ".venv/Scripts/python.exe"
    if not app_py.is_file():
        app_py = app_backend / ".venv/Scripts/python.exe"

    app_venv_info: dict[str, Any] = {"detected": app_py.is_file()}
    mp_cross_parity: dict[str, Any] = {"executed": False}

    if app_py.is_file():
        probe_code = (
            "import json, sys, importlib.metadata as md\n"
            "pkgs = ['fastapi','uvicorn','numpy','pandas','scipy','scikit-learn','skops','joblib','opencv-python','opencv-contrib-python','mediapipe']\n"
            "out = {'python_version': sys.version.split()[0], 'packages': {}}\n"
            "for p in pkgs:\n"
            "    try: out['packages'][p] = md.version(p)\n"
            "    except Exception: out['packages'][p] = None\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run([str(app_py), "-c", probe_code], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout.strip())
        app_venv_info["python_version"] = parsed["python_version"]
        app_venv_info["packages"] = parsed["packages"]
        missing_ml_runtime = [
            p for p in ("scipy", "scikit-learn", "skops", "joblib") if not parsed["packages"].get(p)
        ]
        app_venv_info["missing_ml_runtime_packages"] = missing_ml_runtime

        # Đo parity thực tế giữa MediaPipe 1.4.0 (App venv read-only) và MediaPipe 1.5.0 (ML venv)
        # trên đúng các mẫu Train hợp lệ (không chỉnh sửa bất kỳ tệp nào trong App!).
        mp_helper = r'''
import json, math, sys
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
hand_task = spec["hand_task"]
pose_task = spec["pose_task"]
vision = mp.tasks.vision

# 1. Alphabet IMAGE mode
h_opts = vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=hand_task),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
)
alpha_res = {}
with vision.HandLandmarker.create_from_options(h_opts) as lm:
    for item in spec["alpha_items"]:
        cap = cv2.VideoCapture(item["video_path"])
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
        except Exception:
            pass
        fidx = int(item["raw_frame_index"])
        frame_rgb = None
        cur = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if cur == fidx:
                frame_rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                break
            cur += 1
        cap.release()
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        det = lm.detect(mp_img)
        hands_out = []
        raw_hands = list(getattr(det, "hand_landmarks", None) or ())
        raw_hd = list(getattr(det, "handedness", None) or ())
        for idx, hl in enumerate(raw_hands):
            cats = raw_hd[idx] if idx < len(raw_hd) else ()
            hd_name = (getattr(cats[0], "category_name", "") or "").lower() if cats else "unknown"
            hd_score = float(getattr(cats[0], "score", 0.0)) if cats else None
            hands_out.append({
                "hand_index": idx,
                "handedness": hd_name if hd_name in ("left", "right") else "unknown",
                "handedness_score": hd_score,
                "landmarks": [{"x": float(p.x), "y": float(p.y), "z": float(p.z)} for p in hl],
            })
        alpha_res[item["clip_id"]] = {
            "width": int(frame_rgb.shape[1]),
            "height": int(frame_rgb.shape[0]),
            "hands": hands_out,
        }

# 2. Vocabulary VIDEO mode (exact letterbox_max_side=640 + Pose/Hand VIDEO conf=0.5)
vocab_res = {}
pose_indices = [11, 12, 13, 14, 15, 16, 23, 24]
for item in spec["vocab_items"]:
    cap = cv2.VideoCapture(item["video_path"])
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
    except Exception:
        pass
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    frames = []
    ts_list = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        if idx > 0 and (not math.isfinite(ts) or ts <= ts_list[-1]):
            ts = ts_list[-1] + 1000.0 / fps
        elif idx == 0 and (not math.isfinite(ts) or ts < 0):
            ts = 0.0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / float(max(h, w))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        frames.append(np.ascontiguousarray(rgb))
        ts_list.append(ts)
        idx += 1
    cap.release()
    arr_frames = np.stack(frames, axis=0)
    arr_ts = np.asarray(ts_list, dtype=np.float64)
    n_f, ph, pw, _ = arr_frames.shape
    raw_xy = np.full((n_f, 50, 2), np.nan, dtype=np.float32)
    raw_mask = np.zeros((n_f, 50), dtype=bool)

    vh_opts = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=hand_task),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    vp_opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=pose_task),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with vision.HandLandmarker.create_from_options(vh_opts) as hlm, vision.PoseLandmarker.create_from_options(vp_opts) as plm:
        prev_ms = -1
        for fi in range(n_f):
            ts_int = max(int(round(float(arr_ts[fi]))), prev_ms + 1)
            prev_ms = ts_int
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr_frames[fi])
            pres = plm.detect_for_video(mp_img, ts_int)
            hres = hlm.detect_for_video(mp_img, ts_int)
            if pres.pose_landmarks:
                plm0 = pres.pose_landmarks[0]
                for slot, mp_idx in enumerate(pose_indices):
                    pt = plm0[mp_idx]
                    vis, prs = pt.visibility, pt.presence
                    if vis is None or not math.isfinite(vis) or vis < 0.5:
                        continue
                    if prs is not None and (not math.isfinite(prs) or prs < 0.5):
                        continue
                    if not (0.0 <= pt.x <= 1.0 and 0.0 <= pt.y <= 1.0):
                        continue
                    raw_xy[fi, slot, 0] = float(pt.x)
                    raw_xy[fi, slot, 1] = float(pt.y)
                    raw_mask[fi, slot] = True
            if hres.hand_landmarks:
                best_s = {}
                for cats, lms in zip(hres.handedness, hres.hand_landmarks):
                    if not cats: continue
                    side = (cats[0].category_name or "").lower()
                    sc = cats[0].score
                    if side not in ("left", "right") or sc is None or not math.isfinite(sc) or sc < 0.5:
                        continue
                    if side in best_s and sc <= best_s[side]:
                        continue
                    best_s[side] = float(sc)
                    off = 8 if side == "left" else 29
                    raw_xy[fi, off:off+21, :] = np.nan
                    raw_mask[fi, off:off+21] = False
                    for ji, pt in enumerate(lms):
                        if not (0.0 <= pt.x <= 1.0 and 0.0 <= pt.y <= 1.0):
                            continue
                        raw_xy[fi, off+ji, 0] = float(pt.x)
                        raw_xy[fi, off+ji, 1] = float(pt.y)
                        raw_mask[fi, off+ji] = True
    vocab_res[item["video_id"]] = {
        "width": pw,
        "height": ph,
        "timestamps_ms": arr_ts.tolist(),
        "raw_xy": np.where(np.isnan(raw_xy), 0.0, raw_xy).tolist(),
        "raw_mask": raw_mask.tolist(),
    }

out_path.write_text(json.dumps({
    "mediapipe_version": getattr(mp, "__version__", None),
    "alphabet": alpha_res,
    "vocabulary": vocab_res,
}), encoding="utf-8")
'''
        with tempfile.TemporaryDirectory(prefix="p07_mp_parity_") as td:
            td_path = Path(td)
            spec_p = td_path / "spec.json"
            out_p = td_path / "out.json"
            script_p = td_path / "probe.py"
            script_p.write_text(mp_helper, encoding="utf-8")
            spec_p.write_text(
                json.dumps(
                    {
                        "hand_task": str(project_root / "models/mediapipe/hand_landmarker.task"),
                        "pose_task": str(project_root / "models/mediapipe/pose_landmarker_lite.task"),
                        "alpha_items": [
                            {
                                "clip_id": it["clip_id"],
                                "video_path": str(project_root / it["relative_path"]),
                                "raw_frame_index": int(it["raw_frame_index"]),
                            }
                            for it in alpha_probe_items
                        ],
                        "vocab_items": [
                            {
                                "video_id": it["video_id"],
                                "video_path": str(project_root / it["relative_path"]),
                            }
                            for it in vocab_probe_items
                        ],
                    }
                ),
                encoding="utf-8",
            )
            subprocess.run([str(app_py), str(script_p), str(spec_p), str(out_p)], check=True, capture_output=True, text=True)
            app_mp_out = json.loads(out_p.read_text(encoding="utf-8"))

        # So sánh kết quả trích từ MediaPipe 1.4.0 (App venv) với frozen Train NPZ (MediaPipe 1.5.0)
        alpha_cmp = []
        for it in alpha_probe_items:
            cid = it["clip_id"]
            app_entry = app_mp_out["alphabet"][cid]
            pred_app_mp = a_model.predict_single_frame_landmarks(
                hands=app_entry["hands"],
                image_width=app_entry["width"],
                image_height=app_entry["height"],
                input_mirrored=False,
            )
            pred_ml_npz = a_model.predict_feature_vector(it["frozen_feature_vector"], valid=True)
            from src.features.alphabet_runtime_contract import extract_alphabet_features_from_landmarks

            feat_app_mp = extract_alphabet_features_from_landmarks(
                hands=app_entry["hands"],
                image_width=app_entry["width"],
                image_height=app_entry["height"],
            )
            feat_diff = (
                float(np.max(np.abs(feat_app_mp.feature_vector - it["frozen_feature_vector"])))
                if feat_app_mp.valid
                else None
            )
            prob_diff = (
                float(
                    np.max(
                        np.abs(
                            np.asarray(pred_app_mp.raw_probability_vector)
                            - np.asarray(pred_ml_npz.raw_probability_vector)
                        )
                    )
                )
                if (pred_app_mp.is_valid and pred_ml_npz.is_valid)
                else None
            )
            alpha_cmp.append(
                {
                    "clip_id": cid,
                    "true_label": it["true_label"],
                    "app_mp_valid": bool(feat_app_mp.valid),
                    "feature_max_abs_diff_mp14_vs_mp15": feat_diff,
                    "pred_label_mp14": pred_app_mp.label,
                    "pred_label_mp15": pred_ml_npz.label,
                    "pred_label_match": bool(pred_app_mp.class_id == pred_ml_npz.class_id),
                    "proba_max_abs_diff_mp14_vs_mp15": prob_diff,
                }
            )

        vocab_cmp = []
        vcfg = VocabularyFeatureConfig()
        for it in vocab_probe_items:
            vid = it["video_id"]
            ve = app_mp_out["vocabulary"][vid]
            r_xy = np.asarray(ve["raw_xy"], dtype=np.float32)
            r_msk = np.asarray(ve["raw_mask"], dtype=bool)
            r_ts = np.asarray(ve["timestamps_ms"], dtype=np.float64)
            traj_14, mask_14, _, _ = normalize_and_resample_sequence(
                raw_xy=r_xy,
                raw_mask=r_msk,
                timestamps_ms=r_ts,
                width=int(ve["width"]),
                height=int(ve["height"]),
                cfg=vcfg,
            )
            vec_14 = project_sequence_to_vector(traj_14, mask_14)
            pred_14 = v_model.predict_feature_vector(vec_14, valid=True)
            pred_15 = v_model.predict_feature_vector(it["frozen_feature_vector"], valid=True)
            mask_exact = bool(np.array_equal(mask_14, it["frozen_valid_mask"]))
            feat_diff = float(np.max(np.abs(vec_14 - it["frozen_feature_vector"])))
            prob_diff = float(
                np.max(
                    np.abs(
                        np.asarray(pred_14.raw_probability_vector)
                        - np.asarray(pred_15.raw_probability_vector)
                    )
                )
            )
            vocab_cmp.append(
                {
                    "video_id": vid,
                    "true_label": it["true_label"],
                    "mask_exact_match_mp14_vs_mp15": mask_exact,
                    "feature_max_abs_diff_mp14_vs_mp15": feat_diff,
                    "pred_label_mp14": pred_14.label,
                    "pred_label_mp15": pred_15.label,
                    "pred_label_match": bool(pred_14.class_id == pred_15.class_id),
                    "proba_max_abs_diff_mp14_vs_mp15": prob_diff,
                }
            )

        mp_cross_parity = {
            "executed": True,
            "app_mediapipe_version": app_mp_out["mediapipe_version"],
            "ml_mediapipe_version": importlib_metadata.version("mediapipe"),
            "alphabet_samples": alpha_cmp,
            "vocabulary_samples": vocab_cmp,
        }

    blockers = []
    if app_venv_info.get("missing_ml_runtime_packages"):
        blockers.append(
            f"BLOCKER-DEP-01: App venv thiếu các gói ML runtime bắt buộc để nạp .skops: {app_venv_info['missing_ml_runtime_packages']}."
        )
    if app_venv_info.get("packages", {}).get("mediapipe") != importlib_metadata.version("mediapipe"):
        blockers.append(
            f"ALIGNMENT-MP-02: Chênh phiên bản MediaPipe (App={app_venv_info.get('packages', {}).get('mediapipe')} vs ML={importlib_metadata.version('mediapipe')}) dù 2 tệp .task byte-identical."
        )
    if app_has_p_in_alphabet:
        blockers.append(
            "BLOCKER-LABEL-03: App backend/app/alphabet/constants.py đang khai báo 23 chữ cái (có P), lệch với gói Alphabet khóa 22 chữ cái (không có P)."
        )
    if app_uses_linear_both_strict:
        blockers.append(
            "ALIGNMENT-RESAMPLE-04: App vision/preprocessing.py dùng linear_both_strict trong khi Phase 04 Vocabulary dùng linear_both_or_nearest_half_step."
        )
    if app_has_unconfigured_alpha or app_has_unconfigured_real_vocab:
        blockers.append(
            "PREREQUISITE-ADAPTER-05: App vẫn đang ở trạng thái adapter chưa cấu hình (UnconfiguredAlphabetAdapter & RealRecognitionAdapter unconfigured) chờ Phase 11."
        )

    return {
        "app_workspace_detected": True,
        "readonly_only": True,
        "app_modified": False,
        "app_requirements_lines": app_req_lines,
        "app_venv": app_venv_info,
        "app_mediapipe_assets": app_assets,
        "app_code_contract_checks": {
            "alphabet_has_legacy_23_with_P": app_has_p_in_alphabet,
            "alphabet_adapter_unconfigured": app_has_unconfigured_alpha,
            "vocabulary_real_adapter_unconfigured": app_has_unconfigured_real_vocab,
            "vocabulary_15_classes_in_practice_constants": app_has_15_vocab,
            "vision_uses_linear_both_strict": app_uses_linear_both_strict,
        },
        "mediapipe_cross_version_parity_mp14_vs_mp15": mp_cross_parity,
        "phase11_blockers_and_alignment_items": blockers,
    }


def run_phase07_verification(
    project_root: Path,
    *,
    app_root: Path | None = None,
    handoff_path: Path | None = None,
    check_notebook: bool = True,
    write_report: bool = True,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ 6 Test Cases (TC-01..TC-06) cho Phase 07 mà không đụng Test classifier hay sửa app."""
    root = project_root.resolve()
    proto = load_phase07_protocol(root)
    results: dict[str, Any] = {}

    # ==================================================================
    # TC-01: Preflight, 69 Originals, Fixed Anchors, Zero Test Reuse
    # ==================================================================
    preflight = run_phase07_preflight(root, proto)
    orig_rels = collect_original_69_artifacts(root)
    orig_snapshot_before = {rel: sha256_file(root / rel) for rel in orig_rels}
    export_root, export_rel, gitignore_rule = resolve_safe_export_root(root, proto)

    results["TC-01"] = {
        "passed": bool(
            preflight["originals_count"] == 69
            and preflight["streams"]["vocabulary"]["test_npz_opened"] is False
            and preflight["streams"]["alphabet"]["test_npz_opened"] is False
            and bool(gitignore_rule)
        ),
        "export_dir_relpath": export_rel,
        "export_dir_gitignore_rule": gitignore_rule,
        "originals_count": preflight["originals_count"],
        "lock_manifest_sha256": preflight["anchors"]["phase06_lock_manifest"]["sha256"],
        "combined_test_summary_sha256": preflight["anchors"]["phase06_combined_test_summary"]["sha256"],
        "vocabulary_skops_sha256": preflight["streams"]["vocabulary"]["skops_sha256"],
        "alphabet_skops_sha256": preflight["streams"]["alphabet"]["skops_sha256"],
        "test_classifier_reused": False,
    }

    # ==================================================================
    # TC-02: Two Local Packages, 7 Deliverables, Exact SHAs, Safe Loader
    # ==================================================================
    v_pkg_dir = export_root / "vocabulary"
    a_pkg_dir = export_root / "alphabet"
    v_manifest, _ = verify_package_manifest(v_pkg_dir)
    a_manifest, _ = verify_package_manifest(a_pkg_dir)
    v_model = load_exported_package(v_pkg_dir, expected_stream="vocabulary")
    a_model = load_exported_package(a_pkg_dir, expected_stream="alphabet")

    # Kiểm tra cơ chế chống ghi đè gói hiện có
    overwrite_guard_raised = False
    try:
        export_phase07_packages(root, verify_if_exists=False)
    except FileExistsError:
        overwrite_guard_raised = True

    v_manifest_sha_before = sha256_file(v_pkg_dir / "manifest.json")
    a_manifest_sha_before = sha256_file(a_pkg_dir / "manifest.json")
    recheck = export_phase07_packages(root, verify_if_exists=True)
    no_overwrite_verified = bool(
        recheck["mode"] == "verified_existing_packages_no_overwrite"
        and sha256_file(v_pkg_dir / "manifest.json") == v_manifest_sha_before
        and sha256_file(a_pkg_dir / "manifest.json") == a_manifest_sha_before
    )

    req_delivs = set(proto["required_deliverables"])
    tc02_ok = bool(
        req_delivs.issubset(set(v_manifest["deliverables"].keys()))
        and req_delivs.issubset(set(a_manifest["deliverables"].keys()))
        and v_manifest["model"]["sha256"] == proto["streams"]["vocabulary"]["skops_sha256"]
        and a_manifest["model"]["sha256"] == proto["streams"]["alphabet"]["skops_sha256"]
        and v_model.num_classes == 15
        and a_model.num_classes == 22
        and v_model.feature_dim == 291
        and a_model.feature_dim == 119
        and overwrite_guard_raised
        and no_overwrite_verified
    )
    results["TC-02"] = {
        "passed": tc02_ok,
        "vocabulary_package": {
            "relpath": v_pkg_dir.relative_to(root).as_posix(),
            "manifest_sha256": v_manifest_sha_before,
            "model_sha256": v_manifest["model"]["sha256"],
            "model_size_bytes": v_manifest["model"]["size_bytes"],
            "manifest_files_count": v_manifest["manifest_files_count"],
            "total_package_bytes": int(v_manifest["total_payload_bytes"]) + int((v_pkg_dir / "manifest.json").stat().st_size),
            "deliverables_present": sorted(v_manifest["deliverables"].keys()),
        },
        "alphabet_package": {
            "relpath": a_pkg_dir.relative_to(root).as_posix(),
            "manifest_sha256": a_manifest_sha_before,
            "model_sha256": a_manifest["model"]["sha256"],
            "model_size_bytes": a_manifest["model"]["size_bytes"],
            "manifest_files_count": a_manifest["manifest_files_count"],
            "total_package_bytes": int(a_manifest["total_payload_bytes"]) + int((a_pkg_dir / "manifest.json").stat().st_size),
            "deliverables_present": sorted(a_manifest["deliverables"].keys()),
        },
        "overwrite_guard_verified": overwrite_guard_raised,
        "rerun_verify_no_overwrite": no_overwrite_verified,
    }

    # ==================================================================
    # TC-03: Train/Val Reload Parity, Fail-Closed Corrupt/Invalid, Raw-to-Feature Parity
    # ==================================================================
    # 3A. Vocabulary Train (218) + Val (39: 38 valid + 1 abstain) reload parity
    orig_v_path = root / proto["streams"]["vocabulary"]["skops_relpath"]
    orig_v_est = sio.load(orig_v_path, trusted=sorted(set(sio.get_untrusted_types(file=orig_v_path))))
    v_tr_npz = np.load(root / proto["streams"]["vocabulary"]["splits"]["train_npz_relpath"], allow_pickle=False)
    v_va_npz = np.load(root / proto["streams"]["vocabulary"]["splits"]["val_npz_relpath"], allow_pickle=False)

    v_parity: dict[str, Any] = {}
    for split_name, npz in (("train", v_tr_npz), ("val", v_va_npz)):
        X = np.asarray(npz["feature_vectors"], dtype=np.float32)
        ok_m = np.asarray(npz["status_ok"], dtype=bool)
        orig_p = np.zeros((len(X), 15), dtype=np.float64)
        orig_y = np.full(len(X), ABSTAIN_LABEL_ID, dtype=np.int32)
        if np.any(ok_m):
            orig_p[ok_m] = align_predict_proba(orig_v_est, X[ok_m], 15)
            orig_y[ok_m] = np.argmax(orig_p[ok_m], axis=1).astype(np.int32)
        pkg_y, pkg_p = v_model.predict_feature_batch(X, ok_m)
        v_parity[split_name] = {
            "n_total": int(len(X)),
            "n_valid": int(np.sum(ok_m)),
            "n_abstain": int(np.sum(~ok_m)),
            "exact_predictions_match": bool(np.array_equal(orig_y, pkg_y)),
            "max_abs_proba_diff": float(np.max(np.abs(orig_p - pkg_p))),
        }

    # Xác minh abstain cho VTV1309 trong Val qua predict_trajectory
    abstain_val_idxs = np.flatnonzero(~np.asarray(v_va_npz["status_ok"], dtype=bool))
    v_abstain_res = v_model.predict_trajectory(
        v_va_npz["trajectory"][int(abstain_val_idxs[0])],
        v_va_npz["valid_mask"][int(abstain_val_idxs[0])],
    )
    v_traj_sample_res = v_model.predict_trajectory(
        v_tr_npz["trajectory"][0],
        v_tr_npz["valid_mask"][0],
    )
    v_vec_sample_res = v_model.predict_feature_vector(v_tr_npz["feature_vectors"][0], valid=True)
    v_traj_parity_diff = float(
        np.max(
            np.abs(
                np.asarray(v_traj_sample_res.raw_probability_vector)
                - np.asarray(v_vec_sample_res.raw_probability_vector)
            )
        )
    )

    # 3B. Alphabet Train (179 clips / 1221 frames) + Val (90 clips / 629 frames) reload parity
    orig_a_path = root / proto["streams"]["alphabet"]["skops_relpath"]
    orig_a_est = sio.load(orig_a_path, trusted=sorted(set(sio.get_untrusted_types(file=orig_a_path))))
    a_tr_npz = np.load(root / proto["streams"]["alphabet"]["splits"]["train_npz_relpath"], allow_pickle=False)
    a_va_npz = np.load(root / proto["streams"]["alphabet"]["splits"]["val_npz_relpath"], allow_pickle=False)

    a_parity: dict[str, Any] = {}
    for split_name, npz in (("train", a_tr_npz), ("val", a_va_npz)):
        Xf = np.asarray(npz["flat_features"], dtype=np.float32)
        orig_fp = align_predict_proba(orig_a_est, Xf, 22)
        orig_fy = np.argmax(orig_fp, axis=1).astype(np.int32)
        pkg_fy, pkg_fp = a_model.predict_feature_batch(Xf)

        # Kiểm tra cả chính sách offline clip K=7 mean-prob (bao gồm 3 clip abstain trong Train)
        feats_k = np.asarray(npz["features"], dtype=np.float32)
        fmask_k = np.asarray(npz["frame_valid_mask"], dtype=bool)
        clip_match = True
        clip_max_diff = 0.0
        n_clip_abstain = 0
        for ci in range(len(feats_k)):
            res_c = a_model.predict_offline_clip_features(feats_k[ci], fmask_k[ci])
            if not np.any(fmask_k[ci]):
                n_clip_abstain += 1
                if res_c.class_id != ABSTAIN_LABEL_ID or res_c.display_label != UNKNOWN_DISPLAY_LABEL:
                    clip_match = False
            else:
                op = np.mean(align_predict_proba(orig_a_est, feats_k[ci][fmask_k[ci]], 22), axis=0)
                oy = int(np.argmax(op))
                if res_c.class_id != oy:
                    clip_match = False
                clip_max_diff = max(
                    clip_max_diff,
                    float(np.max(np.abs(op - np.asarray(res_c.raw_probability_vector, dtype=np.float64)))),
                )

        a_parity[split_name] = {
            "n_valid_frames": int(len(Xf)),
            "frame_exact_predictions_match": bool(np.array_equal(orig_fy, pkg_fy)),
            "frame_max_abs_proba_diff": float(np.max(np.abs(orig_fp - pkg_fp))),
            "n_clips": int(len(feats_k)),
            "n_clip_abstain": int(n_clip_abstain),
            "offline_clip_exact_predictions_match": bool(clip_match),
            "offline_clip_max_abs_proba_diff": float(clip_max_diff),
        }

    # 3C. Fail-closed corrupt manifest / hash mismatch / path traversal / untrusted type / invalid synthetic inputs
    fail_closed_checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="p07_failclosed_") as td:
        td_p = Path(td)
        # 1) Corrupted manifest JSON
        c1 = td_p / "corrupt_json"
        shutil.copytree(v_pkg_dir, c1)
        (c1 / "manifest.json").write_text("{bad json", encoding="utf-8")
        try:
            load_exported_package(c1)
            fail_closed_checks["corrupt_manifest_json_rejected"] = False
        except PackageIntegrityError:
            fail_closed_checks["corrupt_manifest_json_rejected"] = True

        # 2) Tampered model bytes (hash mismatch)
        c2 = td_p / "tampered_model"
        shutil.copytree(v_pkg_dir, c2)
        mp_file = c2 / v_manifest["model"]["relpath"]
        mp_file.write_bytes(mp_file.read_bytes() + b"\x00")
        try:
            load_exported_package(c2)
            fail_closed_checks["tampered_model_hash_rejected"] = False
        except PackageIntegrityError:
            fail_closed_checks["tampered_model_hash_rejected"] = True

        # 3) Path traversal in manifest
        c3 = td_p / "path_traversal"
        shutil.copytree(v_pkg_dir, c3)
        m3 = json.loads((c3 / "manifest.json").read_text(encoding="utf-8"))
        m3["files"][0]["relpath"] = "../escape.json"
        (c3 / "manifest.json").write_text(json.dumps(m3), encoding="utf-8")
        try:
            load_exported_package(c3)
            fail_closed_checks["path_traversal_rejected"] = False
        except PackageIntegrityError:
            fail_closed_checks["path_traversal_rejected"] = True

        # 4) Fake non-skops pickle extension in manifest
        c4 = td_p / "fake_pkl"
        shutil.copytree(v_pkg_dir, c4)
        fake_pkl = c4 / "model/fake.pkl"
        fake_pkl.write_bytes(b"not a skops file")
        m4 = json.loads((c4 / "manifest.json").read_text(encoding="utf-8"))
        m4["model"]["relpath"] = "model/fake.pkl"
        m4["model"]["sha256"] = sha256_file(fake_pkl)
        m4["files"].append({"relpath": "model/fake.pkl", "size_bytes": fake_pkl.stat().st_size, "sha256": sha256_file(fake_pkl)})
        (c4 / "manifest.json").write_text(json.dumps(m4), encoding="utf-8")
        try:
            load_exported_package(c4)
            fail_closed_checks["non_skops_pickle_rejected"] = False
        except PackageIntegrityError:
            fail_closed_checks["non_skops_pickle_rejected"] = True

    # Synthetic invalid input validation checks (rõ nhãn synthetic validation fixtures, không phải dữ liệu thật)
    for key, fn in (
        ("vocab_wrong_dim_rejected", lambda: v_model.predict_feature_vector(np.zeros(290, dtype=np.float32))),
        ("vocab_nan_vector_rejected", lambda: v_model.predict_feature_vector(np.full(291, np.nan, dtype=np.float32))),
        ("alpha_wrong_dim_rejected", lambda: a_model.predict_feature_vector(np.zeros(118, dtype=np.float32))),
        ("alpha_inf_vector_rejected", lambda: a_model.predict_feature_vector(np.full(119, np.inf, dtype=np.float32))),
        ("alpha_mirrored_input_rejected", lambda: a_model.predict_single_frame_landmarks([], 640, 480, input_mirrored=True)),
    ):
        try:
            fn()
            fail_closed_checks[key] = False
        except ValueError:
            fail_closed_checks[key] = True

    no_hand_res = a_model.predict_single_frame_landmarks([], 640, 480, input_mirrored=False)
    tiny_hand = [{"hand_index": 0, "handedness": "right", "handedness_score": 0.99, "landmarks": build_synthetic_hand_landmarks(640, 480, scale_px=0.5)}]
    bad_geom_res = a_model.predict_single_frame_landmarks(tiny_hand, 640, 480, input_mirrored=False)
    fail_closed_checks["alpha_no_hand_abstains_neg1"] = bool(
        no_hand_res.class_id == ABSTAIN_LABEL_ID and no_hand_res.status == "no_hand" and no_hand_res.display_label == UNKNOWN_DISPLAY_LABEL
    )
    fail_closed_checks["alpha_degenerate_scale_abstains_neg1"] = bool(
        bad_geom_res.class_id == ABSTAIN_LABEL_ID and bad_geom_res.status == "invalid_geometry" and bad_geom_res.display_label == UNKNOWN_DISPLAY_LABEL
    )
    fail_closed_checks["vocab_val_vtv1309_abstains_neg1"] = bool(
        v_abstain_res.class_id == ABSTAIN_LABEL_ID and v_abstain_res.display_label == UNKNOWN_DISPLAY_LABEL
    )

    # 3D. Raw-to-feature parity trên các mẫu Train thật có quyền (cả 2 luồng)
    v_tr_csv = pd.read_csv(root / proto["streams"]["vocabulary"]["splits"]["train_csv_relpath"])
    a_tr_csv = pd.read_csv(root / proto["streams"]["alphabet"]["splits"]["train_csv_relpath"])
    v_vid_to_idx = {str(v): i for i, v in enumerate(v_tr_npz["video_ids"])}
    a_cid_to_idx = {str(c): i for i, c in enumerate(a_tr_npz["clip_ids"])}

    vocab_raw_probes = []
    vocab_probe_specs_for_app = []
    vcfg = VocabularyFeatureConfig()
    for target_vid in ("A0053", "VTV2083"):
        row = v_tr_csv.loc[v_tr_csv["video_id"].astype(str) == target_vid].iloc[0]
        idx_npz = v_vid_to_idx[target_vid]
        ext = extract_single_clip_features(
            video_path=root / str(row["relative_path"]),
            hand_task_path=root / "models/mediapipe/hand_landmarker.task",
            pose_task_path=root / "models/mediapipe/pose_landmarker_lite.task",
            cfg=vcfg,
            display_relative_path=str(row["relative_path"]),
        )
        f_traj = np.asarray(v_tr_npz["trajectory"][idx_npz], dtype=np.float32)
        f_mask = np.asarray(v_tr_npz["valid_mask"][idx_npz], dtype=bool)
        f_ts = np.asarray(v_tr_npz["timestamps_ms"][idx_npz], dtype=np.float64)
        f_vec = np.asarray(v_tr_npz["feature_vectors"][idx_npz], dtype=np.float32)
        p_raw = v_model.predict_trajectory(ext["trajectory"], ext["valid_mask"])
        p_npz = v_model.predict_feature_vector(f_vec, valid=True)
        vocab_raw_probes.append(
            {
                "video_id": target_vid,
                "true_label": str(row["meaning"]),
                "mask_exact_match": bool(np.array_equal(ext["valid_mask"], f_mask)),
                "timestamps_max_abs_diff": float(np.max(np.abs(ext["timestamps_ms"] - f_ts))),
                "trajectory_max_abs_diff": float(np.max(np.abs(ext["trajectory"] - f_traj))),
                "feature_vector_max_abs_diff": float(np.max(np.abs(ext["feature_vector"] - f_vec))),
                "pred_label_match": bool(p_raw.class_id == p_npz.class_id),
                "proba_max_abs_diff": float(
                    np.max(np.abs(np.asarray(p_raw.raw_probability_vector) - np.asarray(p_npz.raw_probability_vector)))
                ),
            }
        )
        vocab_probe_specs_for_app.append(
            {
                "video_id": target_vid,
                "relative_path": str(row["relative_path"]),
                "true_label": str(row["meaning"]),
                "frozen_feature_vector": f_vec,
                "frozen_valid_mask": f_mask,
            }
        )

    alpha_raw_probes = []
    alpha_probe_specs_for_app = []
    hand_opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(root / "models/mediapipe/hand_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(hand_opts) as hlm:
        for target_cid in ("a_tai_A_001", "d_tai_A_002", "dd_khoi_A_002"):
            row = a_tr_csv.loc[a_tr_csv["clip_id"].astype(str) == target_cid].iloc[0]
            idx_npz = a_cid_to_idx[target_cid]
            slot = int(np.flatnonzero(a_tr_npz["frame_valid_mask"][idx_npz])[0])
            raw_fidx = int(a_tr_npz["selected_frame_indices"][idx_npz, slot])
            f_vec = np.asarray(a_tr_npz["features"][idx_npz, slot], dtype=np.float32)
            f_ovl = np.asarray(a_tr_npz["overlay_landmarks_3d"][idx_npz, slot], dtype=np.float32)

            dec = decode_alphabet_rgb_clip(root / str(row["relative_path"]))
            rgb = dec.frames[raw_fidx]
            feat_res = extract_alphabet_features_from_rgb_frame(rgb, hlm)
            p_raw = a_model.predict_single_rgb_frame(rgb, hlm, input_mirrored=False)
            p_npz = a_model.predict_feature_vector(f_vec, valid=True)
            alpha_raw_probes.append(
                {
                    "clip_id": target_cid,
                    "true_label": str(row["label_utf8"]),
                    "raw_frame_index": raw_fidx,
                    "valid": bool(feat_res.valid),
                    "feature_vector_max_abs_diff": float(np.max(np.abs(feat_res.feature_vector - f_vec))),
                    "overlay_landmarks_max_abs_diff": float(np.max(np.abs(feat_res.raw_landmarks_norm_3d - f_ovl))),
                    "pred_label_match": bool(p_raw.class_id == p_npz.class_id),
                    "proba_max_abs_diff": float(
                        np.max(np.abs(np.asarray(p_raw.raw_probability_vector) - np.asarray(p_npz.raw_probability_vector)))
                    ),
                }
            )
            alpha_probe_specs_for_app.append(
                {
                    "clip_id": target_cid,
                    "relative_path": str(row["relative_path"]),
                    "true_label": str(row["label_utf8"]),
                    "raw_frame_index": raw_fidx,
                    "frozen_feature_vector": f_vec,
                }
            )

    # Classifier-only CPU latency (chỉ trên Train/Val vector đã trích, KHÔNG đại diện live webcam FPS)
    v_lat = benchmark_cpu_inference_single(v_model.estimator, v_va_npz["feature_vectors"][v_va_npz["status_ok"]], 15)
    a_lat = benchmark_cpu_inference_single(a_model.estimator, a_va_npz["flat_features"], 22)

    tc03_ok = bool(
        v_parity["train"]["exact_predictions_match"]
        and v_parity["val"]["exact_predictions_match"]
        and v_parity["train"]["max_abs_proba_diff"] <= 1e-12
        and v_parity["val"]["max_abs_proba_diff"] <= 1e-12
        and v_traj_parity_diff <= 1e-12
        and a_parity["train"]["frame_exact_predictions_match"]
        and a_parity["val"]["frame_exact_predictions_match"]
        and a_parity["train"]["frame_max_abs_proba_diff"] <= 1e-12
        and a_parity["val"]["frame_max_abs_proba_diff"] <= 1e-12
        and a_parity["train"]["offline_clip_exact_predictions_match"]
        and a_parity["val"]["offline_clip_exact_predictions_match"]
        and all(fail_closed_checks.values())
        and all(p["mask_exact_match"] and p["feature_vector_max_abs_diff"] <= 1e-5 and p["pred_label_match"] for p in vocab_raw_probes)
        and all(p["valid"] and p["feature_vector_max_abs_diff"] <= 1e-5 and p["pred_label_match"] for p in alpha_raw_probes)
    )
    results["TC-03"] = {
        "passed": tc03_ok,
        "vocabulary_reload_parity": v_parity,
        "vocabulary_trajectory_vs_vector_max_abs_diff": v_traj_parity_diff,
        "alphabet_reload_parity": a_parity,
        "fail_closed_and_synthetic_invalid_checks": fail_closed_checks,
        "raw_to_feature_parity_ml_env": {
            "vocabulary": vocab_raw_probes,
            "alphabet": alpha_raw_probes,
        },
        "classifier_only_cpu_latency_ms": {
            "disclaimer": "Đo trên CPU chỉ cho classifier trên vector Val có sẵn; KHÔNG gồm MediaPipe/OpenCV/FastAPI và KHÔNG phải FPS webcam.",
            "vocabulary_val_clip": v_lat,
            "alphabet_val_1frame": a_lat,
        },
        "test_classifier_executed": False,
        "refit_or_tune_executed": False,
    }

    # ==================================================================
    # TC-04: Real Train Reference Samples, Coverage, Schema, Rights
    # ==================================================================
    v_ref_idx = json.loads((v_pkg_dir / "references/reference_index.json").read_text(encoding="utf-8"))
    a_ref_idx = json.loads((a_pkg_dir / "references/reference_index.json").read_text(encoding="utf-8"))
    v_tr_vid_set = set(v_tr_csv["video_id"].astype(str))
    a_tr_cid_set = set(a_tr_csv["clip_id"].astype(str))

    v_ref_schema_ok = True
    v_ref_train_only = True
    for s in v_ref_idx["samples"]:
        if s["video_id"] not in v_tr_vid_set or s["split"] != "train":
            v_ref_train_only = False
        payload = json.loads((v_pkg_dir / s["relpath"]).read_text(encoding="utf-8"))
        ok_s, _ = _validate_vocab_reference_payload_schema(payload)
        if not ok_s or payload["provenance"]["classifier_used_for_selection"] or payload["provenance"]["test_data_used"]:
            v_ref_schema_ok = False

    a_guides_doc = json.loads((a_pkg_dir / a_ref_idx["guides_relpath"]).read_text(encoding="utf-8"))
    a_ref_schema_ok = bool(
        a_guides_doc.get("source_approved") is False
        and a_guides_doc.get("deployment_status") == "READY_FOR_REVIEW_LOCAL_ONLY"
        and len(a_guides_doc.get("guides", {})) == 22
    )
    a_ref_train_only = True
    for letter, g in a_guides_doc.get("guides", {}).items():
        prov = g.get("provenance", {})
        if prov.get("clip_id") not in a_tr_cid_set or prov.get("split") != "train":
            a_ref_train_only = False
        lms = g.get("landmarks", [])
        if len(lms) != 21 or len(g.get("edges", [])) != 21:
            a_ref_schema_ok = False
        for lm in lms:
            if not (0.0 <= float(lm["x"]) <= 1.0 and 0.0 <= float(lm["y"]) <= 1.0):
                a_ref_schema_ok = False
        if prov.get("classifier_used_for_selection") or prov.get("test_data_used"):
            a_ref_schema_ok = False

    tc04_ok = bool(
        v_ref_idx["coverage_count"] == 15
        and a_ref_idx["coverage_count"] == 22
        and v_ref_train_only
        and a_ref_train_only
        and v_ref_schema_ok
        and a_ref_schema_ok
        and v_ref_idx["classifier_used_for_selection"] is False
        and a_ref_idx["classifier_used_for_selection"] is False
        and v_ref_idx["test_data_used"] is False
        and a_ref_idx["test_data_used"] is False
    )
    results["TC-04"] = {
        "passed": tc04_ok,
        "vocabulary_references": {
            "coverage": f"{v_ref_idx['coverage_count']}/{v_ref_idx['total_classes']}",
            "status": v_ref_idx["status"],
            "train_only_verified": v_ref_train_only,
            "app_schema_compatible": v_ref_schema_ok,
            "raw_video_redistributed": False,
        },
        "alphabet_references": {
            "coverage": f"{a_ref_idx['coverage_count']}/{a_ref_idx['total_classes']}",
            "excluded_classes": a_ref_idx["excluded_classes"],
            "status": a_ref_idx["status"],
            "train_only_verified": a_ref_train_only,
            "app_guide_schema_compatible": a_ref_schema_ok,
            "source_approved_flag": a_guides_doc.get("source_approved"),
            "raw_video_redistributed": False,
        },
    }

    # ==================================================================
    # TC-05: Read-Only App Compatibility Audit & Unified Notebook Check
    # ==================================================================
    app_audit = _run_readonly_app_compatibility_audit(
        project_root=root,
        app_root=app_root,
        proto=proto,
        v_model=v_model,
        a_model=a_model,
        alpha_probe_items=alpha_probe_specs_for_app,
        vocab_probe_items=vocab_probe_specs_for_app,
    )

    nb_info: dict[str, Any] = {"checked": check_notebook}
    nb_ok = True
    if check_notebook:
        nb_path = root / "notebooks/TwinklingMotion_Training.ipynb"
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c["cell_type"] == "code"]
        md_cells = [c for c in nb.cells if c["cell_type"] == "markdown"]
        exec_counts = [c.get("execution_count") for c in code_cells]
        total_outputs = sum(len(c.get("outputs", [])) for c in code_cells)
        error_outputs = [
            (i, o.get("ename"), o.get("evalue"))
            for i, c in enumerate(code_cells)
            for o in c.get("outputs", [])
            if o.get("output_type") == "error"
        ]
        for i, c in enumerate(code_cells):
            ast.parse(c["source"], filename=f"nb_code_{i}")
        nb_src_text = "\n".join(c["source"] for c in nb.cells)
        nb_personal_hits = _scan_text_for_personal_paths(nb_src_text)
        has_p07_export_code = "export_phase07_packages" in nb_src_text and "load_exported_package" in nb_src_text
        manual_sm_cells = [c for c in code_cells if c.get("id") == "p06_manual_sm_code"]
        manual_sm_src = manual_sm_cells[0]["source"] if manual_sm_cells else ""
        has_manual_non_overwrite_guard = bool(
            manual_sm_cells
            and "run_and_save_all_manual_demos(PROJECT_ROOT, vocab_ds, alpha_ds)" not in manual_sm_src
            and "_load_or_verify_manual_demos_non_overwrite" in manual_sm_src
            and "APPROVED_PROVENANCE_EXCEPTION" in manual_sm_src
            and "7f63f1c9580b6640d18b1e5567ae505441a5831d8ffa028f466ce1274ec2f395" in manual_sm_src
            and "e2804988f46369a7b5df7106b65f16ca7f644bee098ec50ddf7e4931368be544" in manual_sm_src
            and "explicit_unapproved_sha256" not in manual_sm_src
            and "generated_at_utc" in manual_sm_src
            and "output_relpath=" in manual_sm_src
        )

        nb_stripped = nbformat.read(nb_path, as_version=4)
        for c in nb_stripped.cells:
            if c["cell_type"] == "code":
                c["outputs"] = []
                c["execution_count"] = None
        nb_stripped_sha = hashlib.sha256(nbformat.writes(nb_stripped).encode("utf-8")).hexdigest()

        nb_ok = bool(
            len(error_outputs) == 0
            and exec_counts == list(range(1, len(code_cells) + 1))
            and total_outputs > 0
            and len(nb_personal_hits) == 0
            and has_p07_export_code
            and has_manual_non_overwrite_guard
        )
        nb_info = {
            "checked": True,
            "passed": nb_ok,
            "total_cells": len(nb.cells),
            "code_cells": len(code_cells),
            "markdown_cells": len(md_cells),
            "total_outputs": total_outputs,
            "execution_counts": exec_counts,
            "error_outputs_count": len(error_outputs),
            "has_phase07_export_section": has_p07_export_code,
            "has_manual_non_overwrite_guard": has_manual_non_overwrite_guard,
            "personal_path_hits": nb_personal_hits,
            "notebook_local_full_sha256": sha256_file(nb_path),
            "notebook_stripped_source_sha256": nb_stripped_sha,
        }

    tc05_ok = bool(app_audit.get("readonly_only") is True and app_audit.get("app_modified", False) is False and nb_ok)
    results["TC-05"] = {
        "passed": tc05_ok,
        "app_compatibility_audit": app_audit,
        "notebook_check": nb_info,
    }

    # ==================================================================
    # TC-06: 68 Originals Exact + 1 Approved Provenance Exception, Scope, Security, Handoff
    # ==================================================================
    orig_snapshot_after = {rel: sha256_file(root / rel) for rel in orig_rels}
    integrity_res = verify_originals_and_approved_exception(
        root,
        orig_snapshot_before,
        orig_snapshot_after,
        check_semantic_parity=True,
    )

    p07_source_files = [
        "configs/export_protocol_phase07.json",
        "src/models/phase07_runtime.py",
        "src/models/phase07_export.py",
        "src/models/verify_phase07.py",
    ]
    source_hashes: dict[str, str] = {}
    personal_hits: dict[str, list[str]] = {}
    for rel in p07_source_files:
        p = root / rel
        txt = p.read_text(encoding="utf-8")
        if p.suffix == ".py":
            ast.parse(txt, filename=p.name)
        source_hashes[rel] = sha256_file(p)
        hits = _scan_text_for_personal_paths(txt)
        if hits:
            personal_hits[rel] = hits

    # Quét personal paths trong các tệp text/JSON của hai gói xuất
    for pkg_dir in (v_pkg_dir, a_pkg_dir):
        for p in sorted(pkg_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".json", ".md"}:
                hits = _scan_text_for_personal_paths(p.read_text(encoding="utf-8"))
                if hits:
                    personal_hits[p.relative_to(root).as_posix()] = hits

    git_head = _git_cmd(root, "rev-parse", "HEAD")
    git_origin_main = _git_cmd(root, "rev-parse", "origin/main")
    staged_files = [x for x in _git_cmd(root, "diff", "--cached", "--name-only").splitlines() if x.strip()]

    handoff_info: dict[str, Any] = {"checked": False}
    handoff_ok = True
    if handoff_path is not None:
        hp = Path(handoff_path)
        exists_h = hp.is_file()
        txt_h = hp.read_text(encoding="utf-8") if exists_h else ""
        has_header = (
            "# codex-to-antigravity | Phase 07: Model Export & Integration Handoff" in txt_h
            and "Executor: Antigravity (Support Mode)" in txt_h
        )
        has_metrics = "38.64%" in txt_h and "85.56%" in txt_h and "83.81%" in txt_h
        handoff_ok = bool(exists_h and has_header and has_metrics)
        handoff_info = {
            "checked": True,
            "exists": exists_h,
            "has_required_headers": has_header,
            "has_frozen_test_disclosure": has_metrics,
            "sha256": sha256_file(hp) if exists_h else None,
            "size_bytes": int(hp.stat().st_size) if exists_h else 0,
        }

    tc06_ok = bool(
        integrity_res["effective_integrity_satisfied"]
        and len(personal_hits) == 0
        and git_head == proto["approval_record"]["source_main_baseline_commit"]
        and git_origin_main == git_head
        and len(staged_files) == 0
        and handoff_ok
    )
    tc06_status = "PASS_WITH_APPROVED_EXCEPTION" if tc06_ok else "FAIL"
    results["TC-06"] = {
        "passed": tc06_ok,
        "status": tc06_status,
        "originals_69_unchanged_during_run": integrity_res["originals_69_unchanged_during_run"],
        "original_byte_identical_count": integrity_res["original_byte_identical_count"],
        "approved_exception_count": integrity_res["approved_exception_count"],
        "effective_integrity_satisfied": integrity_res["effective_integrity_satisfied"],
        "original_restored": integrity_res["original_restored"],
        "originals_69_preserved_byte_identical": integrity_res["originals_69_preserved_byte_identical"],
        "approved_exception_record": integrity_res["approved_exception_record"],
        "evidence_checks": integrity_res["evidence_checks"],
        "manual_semantic_parity": integrity_res["manual_semantic_parity"],
        "phase06_inventory_original_matched_count": integrity_res["phase06_inventory_original_matched_count"],
        "phase06_inventory_total": integrity_res["phase06_inventory_total"],
        "unexpected_mismatches": integrity_res["unexpected_mismatches"],
        "phase07_source_files_sha256": source_hashes,
        "personal_path_hits": personal_hits,
        "git_head": git_head,
        "git_origin_main": git_origin_main,
        "git_staged_count": len(staged_files),
        "handoff_check": handoff_info,
    }

    overall = all(v["passed"] for v in results.values())
    overall_status = "PASS_WITH_APPROVED_EXCEPTION" if overall else "FAIL"
    report = {
        "schema_version": "1.0.0-phase07-verification",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": overall,
        "overall_status": overall_status,
        "original_byte_identical_count": integrity_res["original_byte_identical_count"],
        "approved_exception_count": integrity_res["approved_exception_count"],
        "effective_integrity_satisfied": integrity_res["effective_integrity_satisfied"],
        "original_restored": False,
        "originals_69_preserved_byte_identical": False,
        "test_cases": results,
    }

    if write_report:
        rep_path = report_path.resolve() if report_path is not None else (export_root / "phase07_verification_report.json")
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            report["verification_report_relpath"] = rep_path.relative_to(root).as_posix()
        except ValueError:
            report["verification_report_relpath"] = rep_path.name
        report["verification_report_sha256"] = sha256_file(rep_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy bộ kiểm chứng Phase 07 (TC-01..TC-06).")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--app-root", type=Path, default=None)
    parser.add_argument("--handoff-path", type=Path, default=None)
    parser.add_argument("--skip-notebook", action="store_true")
    parser.add_argument("--no-write-report", action="store_true")
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    rep = run_phase07_verification(
        project_root=args.project_root.resolve(),
        app_root=args.app_root,
        handoff_path=args.handoff_path,
        check_notebook=not args.skip_notebook,
        write_report=not args.no_write_report,
        report_path=args.report_path,
    )
    print(f"OVERALL STATUS: {rep['overall_status']} (overall_passed={rep['overall_passed']})")
    for tc, info in rep["test_cases"].items():
        st = info.get("status", "PASS" if info["passed"] else "FAIL")
        print(f"  {tc}: {st}")
    if rep.get("verification_report_relpath"):
        print(f"Report: {rep['verification_report_relpath']} (SHA-256: {rep['verification_report_sha256']})")
    if not rep["overall_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
