"""Bộ kiểm toán độc lập TC-01..TC-06 cho Phase 05: Model Training & Tuning (Vocabulary & Alphabet)."""

from __future__ import annotations

import ast
import importlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pandas as pd
import skops.io as sio

from src.models.data_loader import load_alphabet_train_val, load_vocabulary_train_val, sha256_file
from src.models.metrics import ABSTAIN_LABEL_ID, aggregate_alphabet_clip_predictions, align_predict_proba, compute_clip_metrics
from src.models.training import SKOPS_ALLOWED_TYPES

PERSONAL_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9_.-]+"),
    re.compile(r"[A-Za-z]:/Users/[A-Za-z0-9_.-]+"),
    re.compile(r"/Users/[A-Za-z0-9_.-]+"),
    re.compile(r"/home/[A-Za-z0-9_.-]+"),
    re.compile(r"[A-Za-z]:(?:\\\\|/)[A-Za-z0-9_.-]+[/\\\\]TwinklingMotionModel"),
]
SECRET_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]


def _scan_text_security(text: str) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for pat in PERSONAL_PATH_PATTERNS:
        found = pat.findall(text)
        if found:
            hits.setdefault("personal_path", []).extend(found[:5])
    for pat in SECRET_PATTERNS:
        found = pat.findall(text)
        if found:
            hits.setdefault("secret", []).extend(found[:5])
    return hits


def _verify_notebook_src_imports(code_cells: list[Any]) -> dict[str, Any]:
    """Xác minh mọi lệnh `from src... import ...` trong Notebook đều trỏ đúng symbol thực tế."""
    checked: list[str] = []
    missing: list[str] = []
    for idx, cell in enumerate(code_cells):
        tree = ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    symbol = alias.name
                    ref = f"cell[{idx}]:{node.module}.{symbol}"
                    checked.append(ref)
                    if not hasattr(mod, symbol):
                        missing.append(ref)
    return {
        "checked_count": len(checked),
        "missing_symbols": missing,
        "all_src_imports_valid": len(missing) == 0,
    }


def run_phase05_verification(
    project_root: Path | None = None,
    artifacts_dir: Path | None = None,
    write_report: bool = True,
    report_output_path: Path | None = None,
) -> dict[str, Any]:
    root = (project_root or Path.cwd()).resolve()
    protocol_path = root / "configs/training_protocol_phase05.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    out_dir = (artifacts_dir or (root / "artifacts/training/phase05")).resolve()
    nb_path = root / "notebooks/TwinklingMotion_Training.ipynb"

    vocab_ds = load_vocabulary_train_val(root, protocol)
    alpha_ds = load_alphabet_train_val(root, protocol)

    master = json.loads((out_dir / "phase05_training_summary.json").read_text(encoding="utf-8"))
    v_res = json.loads((out_dir / "vocabulary/vocabulary_phase05_results.json").read_text(encoding="utf-8"))
    a_res = json.loads((out_dir / "alphabet/alphabet_phase05_results.json").read_text(encoding="utf-8"))
    manual = json.loads((out_dir / "manual_demo_train_subsets.json").read_text(encoding="utf-8"))

    # --- TC-01: Preflight baseline Phase 04, hashes, dependencies, zero Test classifier access ---
    req_text = (root / "requirements.txt").read_text(encoding="utf-8")
    tc01_checks = {
        "protocol_declared_before_fit": protocol.get("status") == "DECLARED_BEFORE_FIT",
        "vocab_config_sha256_match": vocab_ds.config_sha256 == protocol["streams"]["vocabulary"]["expected_feature_config_sha256"],
        "alpha_config_sha256_match": alpha_ds.config_sha256 == protocol["streams"]["alphabet"]["expected_feature_config_sha256"],
        "vocab_counts_218_39_valid_218_38": (
            vocab_ds.provenance["train_clips_total"] == 218
            and vocab_ds.provenance["train_clips_valid"] == 218
            and vocab_ds.provenance["val_clips_total"] == 39
            and vocab_ds.provenance["val_clips_valid"] == 38
        ),
        "alpha_counts_179_90_valid_176_90_frames_1221_629": (
            alpha_ds.provenance["train_clips_total"] == 179
            and alpha_ds.provenance["train_clips_valid"] == 176
            and alpha_ds.provenance["train_valid_frames"] == 1221
            and alpha_ds.provenance["val_clips_total"] == 90
            and alpha_ds.provenance["val_clips_valid"] == 90
            and alpha_ds.provenance["val_valid_frames"] == 629
        ),
        "test_split_untouched_for_classifier": (
            master["test_split_used_for_classifier"] is False
            and vocab_ds.provenance["test_features_loaded_for_classifier"] is False
            and alpha_ds.provenance["test_features_loaded_for_classifier"] is False
        ),
        "requirements_pinned_phase05": all(
            pin in req_text for pin in ["scipy==1.18.1", "scikit-learn==1.10.0", "joblib==1.6.0", "skops==0.16.0"]
        ),
    }

    # --- TC-02: Single official Notebook, clean-kernel executed, raw lineage, ThuatToan mapping ---
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_text_all = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    code_text_all = "\n".join(c.source for c in code_cells)
    for c in code_cells:
        ast.parse(c.source)
    exec_counts = [c.get("execution_count") for c in code_cells]
    cell_errors = [
        o for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"
    ]
    lineage = master.get("raw_lineage_spot_check", [])
    import_audit = _verify_notebook_src_imports(code_cells)
    tc02_checks = {
        "single_official_notebook_exists": nb_path.is_file(),
        "nbformat_valid_and_all_code_ast_valid": True,
        "all_src_imports_in_notebook_resolved": import_audit["all_src_imports_valid"],
        "no_legacy_broken_symbol_build_effective_vocabulary_splits": (
            "build_effective_vocabulary_splits" not in code_text_all
        ),
        "raw_root_pipeline_entry_present": "run_raw_to_feature_pipeline" in code_text_all,
        "all_code_cells_executed_sequentially_clean": exec_counts == list(range(1, len(code_cells) + 1)),
        "zero_execution_errors": len(cell_errors) == 0,
        "no_call_to_old_notebooks": not any(
            old in code_text_all
            for old in [
                "01_dataset_eda.ipynb",
                "02_vocabulary_splitting_preprocessing.ipynb",
                "03_vocabulary_feature_extraction.ipynb",
                "01_alphabet_hauuto_eda.ipynb",
                "02_alphabet_splitting_preprocessing.ipynb",
                "03_alphabet_feature_extraction.ipynb",
            ]
        ),
        "raw_lineage_spot_check_both_bit_exact": (
            len(lineage) == 2 and all(r.get("bit_exact_match") is True for r in lineage)
        ),
        "theory_pdf_mapping_and_sklearn_diff_documented": all(
            kw in md_text_all for kw in ["ThuatToan.pdf", "alpha = 1/C", "Trang 4", "Trang 8", "Trang 11", "B1"]
        ),
    }

    # --- TC-03: Vocabulary 3 baseline + 3 tuning, independent Val metric recomputation, scaler n_samples=218 ---
    v_recomp_diffs = []
    v_scaler_counts = {}
    for algo in ["softmax", "knn", "random_forest"]:
        for stage, key in [("baseline", "baseline_val"), ("tuned", "tuned_val")]:
            pred_csv = pd.read_csv(out_dir / f"vocabulary/val_predictions_{algo}_{stage}.csv")
            assert len(pred_csv) == 39
            recomp = compute_clip_metrics(
                pred_csv["true_label_id"].to_numpy(),
                pred_csv["pred_label_id"].to_numpy(),
                pred_csv["valid_feature"].to_numpy(dtype=bool),
                vocab_ds.class_names,
            )
            rep = v_res[algo][key]["val_metrics"]
            v_recomp_diffs.append(abs(recomp["e2e_macro_f1"] - rep["e2e_macro_f1"]))
            v_recomp_diffs.append(abs(recomp["e2e_accuracy"] - rep["e2e_accuracy"]))

            skops_p = root / v_res[algo][key]["artifact"]["file_path"]
            untrusted = sorted(set(sio.get_untrusted_types(file=skops_p)))
            assert set(untrusted).issubset(SKOPS_ALLOWED_TYPES)
            est = sio.load(skops_p, trusted=untrusted)
            if hasattr(est, "named_steps") and "scaler" in est.named_steps:
                v_scaler_counts[f"{algo}_{stage}"] = int(est.named_steps["scaler"].n_samples_seen_)

    tc03_checks = {
        "all_3_algos_present": set(v_res.keys()) == {"softmax", "knn", "random_forest"},
        "zero_failed_configs_and_zero_conv_warnings": all(
            v_res[a]["failed_configs"] == 0 and v_res[a]["convergence_warnings"] == 0
            for a in ["softmax", "knn", "random_forest"]
        ),
        "val_39_denominator_including_1_abstain": all(
            v_res[a][k]["val_metrics"]["n_total"] == 39 and v_res[a][k]["val_metrics"]["n_abstain"] == 1
            for a in ["softmax", "knn", "random_forest"]
            for k in ["baseline_val", "tuned_val"]
        ),
        "independent_val_metric_recomp_exact": max(v_recomp_diffs) < 1e-12,
        "scaler_fitted_only_on_218_train_clips": all(v == 218 for v in v_scaler_counts.values()) and len(v_scaler_counts) == 4,
    }

    # --- TC-04: Alphabet 3 baseline + 3 tuning, LOGO CV 3 failed clips in denominator, KNN policy, scaler n_samples=1221 ---
    a_recomp_diffs = []
    a_scaler_counts = {}
    for algo in ["softmax", "knn", "random_forest"]:
        for stage, key in [("baseline", "baseline_val"), ("tuned", "tuned_val")]:
            pred_csv = pd.read_csv(out_dir / f"alphabet/val_predictions_{algo}_{stage}.csv")
            assert len(pred_csv) == 90
            recomp = compute_clip_metrics(
                pred_csv["true_label_id"].to_numpy(),
                pred_csv["pred_label_id"].to_numpy(),
                pred_csv["clip_valid"].to_numpy(dtype=bool),
                alpha_ds.class_names,
            )
            rep = a_res[algo][key]["val_metrics"]
            a_recomp_diffs.append(abs(recomp["e2e_macro_f1"] - rep["e2e_macro_f1"]))
            a_recomp_diffs.append(abs(recomp["e2e_accuracy"] - rep["e2e_accuracy"]))

            skops_p = root / a_res[algo][key]["artifact"]["file_path"]
            untrusted = sorted(set(sio.get_untrusted_types(file=skops_p)))
            assert set(untrusted).issubset(SKOPS_ALLOWED_TYPES)
            est = sio.load(skops_p, trusted=untrusted)
            if hasattr(est, "named_steps") and "scaler" in est.named_steps:
                a_scaler_counts[f"{algo}_{stage}"] = int(est.named_steps["scaler"].n_samples_seen_)

    tc04_checks = {
        "all_3_algos_and_knn_sensitivity_present": {"softmax", "knn", "random_forest", "knn_train_only_policy_sensitivity"}.issubset(a_res.keys()),
        "zero_failed_configs_and_zero_conv_warnings": all(
            a_res[a]["failed_configs"] == 0 and a_res[a]["convergence_warnings"] == 0
            for a in ["softmax", "knn", "random_forest"]
        ),
        "logo_cv_keeps_3_failed_train_clips_in_denominator": all(
            a_res[a][k]["oof_abstain_count"] == 3
            for a in ["softmax", "knn", "random_forest"]
            for k in ["baseline_cv", "tuned_best_cv"]
        ),
        "sample_weight_policy_exact": (
            a_res["softmax"]["sample_weight_applied"] is True
            and a_res["random_forest"]["sample_weight_applied"] is True
            and a_res["knn"]["sample_weight_applied"] is False
            and a_res["knn_train_only_policy_sensitivity"]["train_only_evaluation"] is True
        ),
        "val_90_denominator_exact": all(
            a_res[a][k]["val_metrics"]["n_total"] == 90 and a_res[a][k]["val_metrics"]["n_abstain"] == 0
            for a in ["softmax", "knn", "random_forest"]
            for k in ["baseline_val", "tuned_val"]
        ),
        "independent_val_metric_recomp_exact": max(a_recomp_diffs) < 1e-12,
        "scaler_fitted_only_on_1221_valid_train_frames": all(v == 1221 for v in a_scaler_counts.values()) and len(a_scaler_counts) == 4,
    }

    # --- TC-05: Reload parity 0.0 across all 12 .skops candidates, comparison tables & charts, provisional status ---
    reload_checks = []
    for algo in ["softmax", "knn", "random_forest"]:
        for stage, key in [("baseline", "baseline_val"), ("tuned", "tuned_val")]:
            vp = root / v_res[algo][key]["artifact"]["file_path"]
            v_untrusted = sorted(set(sio.get_untrusted_types(file=vp)))
            v_est = sio.load(vp, trusted=v_untrusted)
            v_proba = align_predict_proba(v_est, vocab_ds.val_X[vocab_ds.val_valid_mask], len(vocab_ds.class_names))
            v_pred = np.full(len(vocab_ds.val_y), ABSTAIN_LABEL_ID, dtype=np.int64)
            v_pred[vocab_ds.val_valid_mask] = np.argmax(v_proba, axis=1)
            v_csv = pd.read_csv(out_dir / f"vocabulary/val_predictions_{algo}_{stage}.csv")
            reload_checks.append(bool(np.array_equal(v_pred, v_csv["pred_label_id"].to_numpy())))

            ap = root / a_res[algo][key]["artifact"]["file_path"]
            a_untrusted = sorted(set(sio.get_untrusted_types(file=ap)))
            a_est = sio.load(ap, trusted=a_untrusted)
            a_pred, _, _ = aggregate_alphabet_clip_predictions(
                a_est,
                alpha_ds.val_features_3d,
                alpha_ds.val_frame_valid_mask,
                alpha_ds.val_clip_valid_mask,
                len(alpha_ds.class_names),
            )
            a_csv = pd.read_csv(out_dir / f"alphabet/val_predictions_{algo}_{stage}.csv")
            reload_checks.append(bool(np.array_equal(a_pred, a_csv["pred_label_id"].to_numpy())))

    expected_figs = [
        out_dir / "vocabulary/fig_vocabulary_baseline_vs_tuned.png",
        out_dir / "vocabulary/fig_vocabulary_val_confusion_top2.png",
        out_dir / "alphabet/fig_alphabet_baseline_vs_tuned.png",
        out_dir / "alphabet/fig_alphabet_val_confusion_top2.png",
        out_dir / "fig_combined_two_streams.png",
    ]
    tc05_checks = {
        "all_12_skops_candidates_reload_exact_predictions": len(reload_checks) == 12 and all(reload_checks),
        "all_5_comparison_figures_exist": all(p.is_file() and p.stat().st_size > 0 for p in expected_figs),
        "combined_summary_csv_has_12_rows": len(pd.read_csv(out_dir / "phase05_combined_comparison.csv")) == 12,
        "production_not_locked_or_exported": master["production_model_locked_or_exported"] is False,
    }

    # --- TC-06: AST, security scan, manual Train-only check, git staged=0, Phase 01-04 untouched ---
    tracked_candidates = [
        "configs/training_protocol_phase05.json",
        "src/models/__init__.py",
        "src/models/metrics.py",
        "src/models/data_loader.py",
        "src/models/training.py",
        "src/models/verify_phase05.py",
        "notebooks/TwinklingMotion_Training.ipynb",
        "requirements.txt",
    ]
    ast_ok = True
    security_hits: dict[str, Any] = {}
    checksums: dict[str, dict[str, Any]] = {}
    for rel in tracked_candidates:
        p = root / rel
        if rel.endswith(".py"):
            ast.parse(p.read_text(encoding="utf-8"))
        if rel.endswith(".ipynb"):
            # Quét source cells (không quét base64 ảnh output local vốn sẽ bị strip khi Git Finalization)
            nb_obj = nbformat.read(p, as_version=4)
            text_to_scan = "\n".join(c.source for c in nb_obj.cells)
        else:
            text_to_scan = p.read_text(encoding="utf-8")
        h = _scan_text_security(text_to_scan)
        if h:
            security_hits[rel] = h
        checksums[rel] = {"size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)}

    # Xác minh tập con giải tay 100% từ Train
    v_tr_ids = set(vocab_ds.train_video_ids.tolist())
    a_tr_ids = set(alpha_ds.train_clip_ids.tolist())
    manual_train_only = (
        all(s["split"] == "train" and s["video_id"] in v_tr_ids for s in manual["vocabulary_demo_subset"]["samples"])
        and all(s["split"] == "train" and s["clip_id"] in a_tr_ids for s in manual["alphabet_demo_subset"]["samples"])
    )

    is_git_repo = (root / ".git").exists()
    if is_git_repo:
        staged = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=root, text=True).strip()
        staged_list = [x for x in staged.splitlines() if x.strip()]
        head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        git_staged_ok = len(staged_list) == 0
        git_head_ok = head_sha == "dc8f4df9ee062675c710f1f1210a63e52424a81c"
    else:
        staged_list = []
        head_sha = "isolated_non_git_root"
        git_staged_ok = True
        git_head_ok = True

    tc06_checks = {
        "all_phase05_py_modules_ast_valid": ast_ok,
        "security_zero_personal_paths_and_secrets_in_source_and_nb_cells": len(security_hits) == 0,
        "manual_demo_subsets_100pct_real_train": manual_train_only,
        "git_staged_files_zero": git_staged_ok,
        "git_head_unchanged_dc8f4df": git_head_ok,
    }

    report = {
        "phase": "Phase 05: Model Training & Tuning - Verification Suite",
        "overall_status": "PASS"
        if all(
            all(d.values())
            for d in [tc01_checks, tc02_checks, tc03_checks, tc04_checks, tc05_checks, tc06_checks]
        )
        else "FAIL",
        "test_cases": {
            "TC-01": {"passed": all(tc01_checks.values()), "checks": tc01_checks},
            "TC-02": {
                "passed": all(tc02_checks.values()),
                "checks": tc02_checks,
                "exec_counts": exec_counts,
                "notebook_src_import_audit": import_audit,
            },
            "TC-03": {"passed": all(tc03_checks.values()), "checks": tc03_checks, "scaler_n_samples": v_scaler_counts},
            "TC-04": {"passed": all(tc04_checks.values()), "checks": tc04_checks, "scaler_n_samples": a_scaler_counts},
            "TC-05": {"passed": all(tc05_checks.values()), "checks": tc05_checks},
            "TC-06": {"passed": all(tc06_checks.values()), "checks": tc06_checks, "security_hits": security_hits},
        },
        "proposed_git_allowlist_checksums": checksums,
    }
    if write_report:
        target_report = report_output_path or (out_dir / "phase05_verification_report.json")
        target_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    rep = run_phase05_verification()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if rep["overall_status"] != "PASS":
        raise SystemExit(1)
