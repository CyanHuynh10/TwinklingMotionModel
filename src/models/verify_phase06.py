"""Bộ kiểm chứng hậu kiểm tự động toàn bộ 6 Test Cases (TC-01..TC-06) cho Phase 06B.

Cách chạy:
    python -m src.models.verify_phase06
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import nbformat
import pandas as pd

from src.models.data_loader import sha256_file
from src.models.phase06_evaluation import (
    evaluate_locked_candidates_once,
    load_and_verify_saved_test_results,
    load_phase06_protocol,
    run_preflight_and_create_lock,
    verify_pre_test_lock,
)

PERSONAL_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9_.-]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/[A-Za-z0-9_.-]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\\\Cyan\\\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Cyan/", re.IGNORECASE),
    re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
]


def _scan_text_for_personal_paths(text: str) -> list[str]:
    hits = []
    for pat in PERSONAL_PATH_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def _git_cmd(project_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=str(project_root), text=True, stderr=subprocess.DEVNULL
    ).strip()


def run_phase06b_verification(
    project_root: Path,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    root = project_root.resolve()
    proto = load_phase06_protocol(root)
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # TC-01: Preflight & Immutable Pre-Test Lock (fail-closed)
    # ------------------------------------------------------------------
    lock_doc, lock_sha = verify_pre_test_lock(root, proto)
    lock_guard_raised = False
    try:
        run_preflight_and_create_lock(root, proto)
    except FileExistsError:
        lock_guard_raised = True

    eval_once_guard_raised = False
    try:
        evaluate_locked_candidates_once(root, proto)
    except FileExistsError:
        eval_once_guard_raised = True

    results["TC-01"] = {
        "passed": bool(
            lock_doc["status"] == "APPROVED_LOCKED_PRE_TEST"
            and lock_doc["test_content_opened_before_lock"] is False
            and lock_guard_raised
            and eval_once_guard_raised
        ),
        "lock_manifest_sha256": lock_sha,
        "locked_at_utc": lock_doc["locked_at_utc"],
        "locked_at_ict": lock_doc["locked_at_ict"],
        "lock_immutability_guard_verified": lock_guard_raised,
        "evaluate_once_guard_verified": eval_once_guard_raised,
    }

    # ------------------------------------------------------------------
    # TC-02 & TC-03: Independent Test (2 locked models) & Recompute
    # ------------------------------------------------------------------
    replay = load_and_verify_saved_test_results(root, proto)
    summary = replay["combined_summary"]
    v_eval = replay["vocabulary_eval"]
    a_eval = replay["alphabet_eval"]

    tc02_ok = bool(
        summary["models_evaluated_on_test_count"] == 2
        and summary["reselection_or_refit_after_test"] is False
        and summary["production_exported"] is False
        and summary["colab_verified"] is False
        and v_eval["test_data_provenance"]["clips_total"] == 44
        and v_eval["test_data_provenance"]["clips_valid"] == 44
        and a_eval["test_data_provenance"]["clips_total"] == 90
        and a_eval["test_data_provenance"]["clips_valid"] == 90
        and a_eval["test_data_provenance"]["valid_frames_total"] == 630
        and v_eval["reload_parity_vs_phase05_val"]["val_pred_exact_match"] is True
        and a_eval["reload_parity_vs_phase05_val"]["val_pred_exact_match"] is True
    )
    results["TC-02"] = {
        "passed": tc02_ok,
        "models_evaluated_count": summary["models_evaluated_on_test_count"],
        "models_evaluated_sha256": summary["models_evaluated_on_test_sha256"],
        "vocabulary_denominator_valid_abstain": [
            v_eval["metrics"]["n_total"],
            v_eval["metrics"]["n_valid"],
            v_eval["metrics"]["n_abstain"],
        ],
        "alphabet_denominator_valid_abstain_frames": [
            a_eval["clip_metrics"]["n_total"],
            a_eval["clip_metrics"]["n_valid"],
            a_eval["clip_metrics"]["n_abstain"],
            a_eval["single_frame_reference_metrics"]["n_total"],
        ],
        "lock_order_events_count": len(replay["lock_order_events"]),
    }

    tc03_ok = bool(
        max(replay["replay_recompute_max_abs_diff"].values()) <= 1e-12
        and (root / "artifacts/training/phase06/evaluation/fig_phase06b_cv_val_test_comparison.png").is_file()
        and (root / "artifacts/training/phase06/evaluation/fig_phase06b_test_confusion_matrices.png").is_file()
    )
    results["TC-03"] = {
        "passed": tc03_ok,
        "replay_recompute_max_abs_diff": replay["replay_recompute_max_abs_diff"],
        "vocabulary_test_e2e_macro_f1": v_eval["metrics"]["e2e_macro_f1"],
        "vocabulary_test_e2e_accuracy": v_eval["metrics"]["e2e_accuracy"],
        "alphabet_test_clip_e2e_macro_f1": a_eval["clip_metrics"]["e2e_macro_f1"],
        "alphabet_test_clip_e2e_accuracy": a_eval["clip_metrics"]["e2e_accuracy"],
        "alphabet_test_1frame_ref_macro_f1": a_eval["single_frame_reference_metrics"]["e2e_macro_f1"],
        "alphabet_test_1frame_ref_accuracy": a_eval["single_frame_reference_metrics"]["e2e_accuracy"],
    }

    # ------------------------------------------------------------------
    # TC-04: Manual Execution Demos (Real Train Only & Code Parity)
    # ------------------------------------------------------------------
    manual_path = root / proto["output_paths"]["manual_execution_json"]
    manual_doc = json.loads(manual_path.read_text(encoding="utf-8"))
    v_tr_ids = set(pd.read_csv(root / "data/splits/vocabulary/effective/effective_train.csv")["video_id"].astype(str))
    a_tr_ids = set(pd.read_csv(root / "data/splits/alphabet/effective_train.csv")["clip_id"].astype(str))

    sm = manual_doc["vocabulary_softmax_manual_demo"]
    rf = manual_doc["alphabet_random_forest_manual_demo"]

    sm_ids = [s["video_id"] for s in sm["samples"]] + [sm["query_sample"]["video_id"]]
    rf_ids = [s["clip_id"] for s in rf["samples"]] + [rf["query_sample"]["clip_id"]]
    all_train_only = all(x in v_tr_ids for x in sm_ids) and all(x in a_tr_ids for x in rf_ids)

    tc04_ok = bool(
        manual_doc["train_only_policy_verified"] is True
        and manual_doc["val_or_test_used"] is False
        and manual_doc["local_pdf_present"] is False
        and all_train_only
        and sm["code_parity_checks"]["passed"] is True
        and rf["code_parity_checks"]["passed"] is True
    )
    results["TC-04"] = {
        "passed": tc04_ok,
        "manual_json_sha256": sha256_file(manual_path),
        "all_demo_samples_verified_in_frozen_train": all_train_only,
        "softmax_sample_ids": sm_ids,
        "rf_sample_ids": rf_ids,
        "softmax_parity": sm["code_parity_checks"],
        "rf_parity": rf["code_parity_checks"],
    }

    # ------------------------------------------------------------------
    # TC-05: Unified Notebook Validation, AST, Outputs, Zero Personal Paths
    # ------------------------------------------------------------------
    nb_path = root / "notebooks" / "TwinklingMotion_Training.ipynb"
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

    # Kiểm tra nguồn mới không chứa đường dẫn cá nhân và hợp lệ AST
    source_files_to_check = [
        root / "configs" / "evaluation_protocol_phase06.json",
        root / "src" / "models" / "phase06_evaluation.py",
        root / "src" / "models" / "phase06_manual_demos.py",
        root / "src" / "models" / "verify_phase06.py",
    ]
    personal_path_hits: dict[str, list[str]] = {}
    for sf in source_files_to_check:
        txt = sf.read_text(encoding="utf-8")
        if sf.suffix == ".py":
            ast.parse(txt, filename=sf.name)
        hits = _scan_text_for_personal_paths(txt)
        if hits:
            personal_path_hits[sf.relative_to(root).as_posix()] = hits

    nb_source_text = "\n".join(c["source"] for c in nb.cells)
    nb_hits = _scan_text_for_personal_paths(nb_source_text)
    if nb_hits:
        personal_path_hits["notebooks/TwinklingMotion_Training.ipynb(source)"] = nb_hits

    # Tính hash nguồn Notebook (đã bỏ outputs & execution_count để đối chiếu bản source sạch)
    nb_stripped = nbformat.read(nb_path, as_version=4)
    for c in nb_stripped.cells:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None
    nb_stripped_sha = hashlib.sha256(nbformat.writes(nb_stripped).encode("utf-8")).hexdigest()

    tc05_ok = bool(
        len(error_outputs) == 0
        and exec_counts == list(range(1, len(code_cells) + 1))
        and total_outputs > 0
        and len(personal_path_hits) == 0
    )
    results["TC-05"] = {
        "passed": tc05_ok,
        "total_cells": len(nb.cells),
        "code_cells": len(code_cells),
        "markdown_cells": len(md_cells),
        "total_outputs": total_outputs,
        "execution_counts": exec_counts,
        "error_outputs_count": len(error_outputs),
        "notebook_local_full_sha256": sha256_file(nb_path),
        "notebook_stripped_source_sha256": nb_stripped_sha,
        "personal_path_hits": personal_path_hits,
    }

    # ------------------------------------------------------------------
    # TC-06: Artifact Preservation (12 .skops, 3 Phase06A), Git Unchanged
    # ------------------------------------------------------------------
    detailed_doc = json.loads(
        (root / proto["phase06a_artifacts"]["detailed_json"]["relpath"]).read_text(encoding="utf-8")
    )
    all12_ok = True
    for stream in ("vocabulary", "alphabet"):
        for _, item in detailed_doc["streams"][stream]["candidates"].items():
            p = root / item["skops_relpath"]
            if not p.is_file() or sha256_file(p) != item["skops_sha256"]:
                all12_ok = False

    p6a_ok = all(
        sha256_file(root / spec["relpath"]) == spec["sha256"]
        for spec in proto["phase06a_artifacts"].values()
    )
    p5_proto_ok = sha256_file(root / proto["phase05_protocol"]["relpath"]) == proto["phase05_protocol"]["sha256"]

    git_head = _git_cmd(root, "rev-parse", "HEAD")
    git_origin_main = _git_cmd(root, "rev-parse", "origin/main")
    staged_files = [x for x in _git_cmd(root, "diff", "--cached", "--name-only").splitlines() if x.strip()]

    tc06_ok = bool(
        all12_ok
        and p6a_ok
        and p5_proto_ok
        and git_head == proto["approval_record"]["source_main_baseline_commit"]
        and git_origin_main == git_head
        and len(staged_files) == 0
    )
    results["TC-06"] = {
        "passed": tc06_ok,
        "all12_skops_byte_identical": all12_ok,
        "phase06a_3_artifacts_byte_identical": p6a_ok,
        "phase05_protocol_byte_identical": p5_proto_ok,
        "git_head": git_head,
        "git_origin_main": git_origin_main,
        "git_staged_count": len(staged_files),
    }

    # Thu thập danh sách & hash toàn bộ artifact Phase 06 hiện có
    p6_inventory = []
    for p in sorted((root / "artifacts" / "training" / "phase06").rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel == proto["output_paths"]["verification_report_json"]:
                continue
            p6_inventory.append(
                {
                    "relpath": rel,
                    "size_bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )

    all_passed = all(v["passed"] for v in results.values())
    report = {
        "schema_version": "1.0.0-phase06b-verification",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": all_passed,
        "test_cases": results,
        "phase06_artifacts_inventory": p6_inventory,
    }

    if write_report:
        rep_path = root / proto["output_paths"]["verification_report_json"]
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["verification_report_sha256"] = sha256_file(rep_path)

    return report


if __name__ == "__main__":
    rep = run_phase06b_verification(Path(".").resolve(), write_report=True)
    print(f"OVERALL PASSED: {rep['overall_passed']}")
    for tc, info in rep["test_cases"].items():
        print(f"  {tc}: {'PASS' if info['passed'] else 'FAIL'}")
    print(f"Verification report SHA-256: {rep.get('verification_report_sha256')}")
    if not rep["overall_passed"]:
        raise SystemExit(1)
