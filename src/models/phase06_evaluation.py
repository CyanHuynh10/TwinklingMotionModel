"""Module đánh giá Test độc lập, khóa tiền-Test và tái kiểm chứng cache Phase 06B.

Nguyên tắc thiết kế (Gate 06B):
- Không sửa đổi các hàm nạp Phase 05 (`src/models/data_loader.py`) vốn khóa tập Test.
- Chỉ mở khóa nạp `test_features.npz` sau khi tồn tại và xác minh hợp lệ tệp khóa bất biến
  `phase06b_pre_test_lock_manifest.json` (`APPROVED_LOCKED_PRE_TEST`) với dấu thời gian trước
  mọi lượt đọc nội dung Test.
- Chỉ cho phép chạy suy luận Test đúng một lần (`evaluate_once`) trên đúng 2 tệp `.skops`
  khớp tuyệt đối SHA-256 đã được Cyan Approved; không fit, tune, calibrate hay chọn lại mô hình.
- Cung cấp chế độ tái sử dụng & đối chiếu độc lập (`load_and_verify_saved_test_results`,
  `load_verified_phase05_cache`) cho Notebook duy nhất `TwinklingMotion_Training.ipynb` để chạy
  từ kernel sạch mà không refit/ghi đè artifact gốc hay âm thầm dự đoán lại trên Test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import skops
import skops.io as sio
from sklearn.pipeline import Pipeline

from src.models.data_loader import sha256_file
from src.models.metrics import (
    ABSTAIN_LABEL_ID,
    aggregate_alphabet_clip_predictions,
    align_predict_proba,
    compute_clip_metrics,
)
from src.models.training import SKOPS_ALLOWED_TYPES, benchmark_cpu_inference_single

ICT_TZ = timezone(timedelta(hours=7))


def _now_timestamps() -> dict[str, str]:
    now_utc = datetime.now(timezone.utc)
    return {
        "utc": now_utc.isoformat(),
        "ict": now_utc.astimezone(ICT_TZ).isoformat(),
    }


def _append_order_log(log_path: Path, event: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Ghi nối sự kiện kiểm chứng thứ tự lock -> test load -> completion (JSONL)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event": event,
        "timestamps": _now_timestamps(),
        **payload,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_phase06_protocol(project_root: Path) -> dict[str, Any]:
    """Đọc và xác minh sơ bộ tệp giao thức đánh giá Phase 06B."""
    proto_path = project_root / "configs" / "evaluation_protocol_phase06.json"
    if not proto_path.is_file():
        raise FileNotFoundError(f"Thiếu giao thức Phase 06B: {proto_path.as_posix()}")
    doc = json.loads(proto_path.read_text(encoding="utf-8"))
    if doc.get("status") != "APPROVED_CANDIDATES_LOCKED_BEFORE_TEST":
        raise ValueError(f"Trạng thái giao thức Phase 06B không hợp lệ: {doc.get('status')}")
    return doc


def _get_git_head_commit(project_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def load_verified_skops_model(
    project_root: Path,
    cand_spec: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Nạp tệp `.skops` đã khóa sau khi xác minh SHA-256, kích thước, allowlist và hợp đồng tham số.

    Tuyệt đối không gọi `fit()` hay `predict()` trong hàm này.
    """
    skops_path = project_root / cand_spec["skops_relpath"]
    if not skops_path.is_file():
        raise FileNotFoundError(f"Thiếu tệp mô hình khóa: {cand_spec['skops_relpath']}")

    actual_size = int(skops_path.stat().st_size)
    actual_sha = sha256_file(skops_path)
    if actual_size != int(cand_spec["skops_size_bytes"]):
        raise ValueError(
            f"Sai kích thước {cand_spec['candidate_id']}: actual={actual_size}, expected={cand_spec['skops_size_bytes']}"
        )
    if actual_sha != cand_spec["skops_sha256"]:
        raise ValueError(
            f"Sai SHA-256 {cand_spec['candidate_id']}: actual={actual_sha}, expected={cand_spec['skops_sha256']}"
        )

    untrusted = sorted(set(sio.get_untrusted_types(file=skops_path)))
    disallowed = [t for t in untrusted if t not in SKOPS_ALLOWED_TYPES]
    if disallowed:
        raise RuntimeError(f"Phát hiện kiểu ngoài allowlist skops trong {skops_path.name}: {disallowed}")

    est = sio.load(skops_path, trusted=untrusted)
    est_cls_name = type(est).__name__
    if est_cls_name != cand_spec["expected_estimator_class"]:
        raise ValueError(
            f"Sai lớp estimator cho {cand_spec['candidate_id']}: actual={est_cls_name}, expected={cand_spec['expected_estimator_class']}"
        )

    scaler_seen = None
    if isinstance(est, Pipeline):
        step_names = [name for name, _ in est.steps]
        if step_names != list(cand_spec["expected_pipeline_steps"]):
            raise ValueError(f"Sai bước Pipeline cho {cand_spec['candidate_id']}: {step_names}")
        scaler = est.named_steps["scaler"]
        clf = est.named_steps["clf"]
        scaler_seen = int(scaler.n_samples_seen_)
        if scaler_seen != int(cand_spec["expected_scaler_n_samples_seen"]):
            raise ValueError(
                f"Sai scaler.n_samples_seen_ cho {cand_spec['candidate_id']}: {scaler_seen}"
            )
    else:
        clf = est

    clf_cls_name = type(clf).__name__
    if clf_cls_name != cand_spec["expected_clf_class"]:
        raise ValueError(
            f"Sai lớp classifier cho {cand_spec['candidate_id']}: actual={clf_cls_name}, expected={cand_spec['expected_clf_class']}"
        )

    n_features = int(est.n_features_in_)
    if n_features != int(cand_spec["feature_dim"]):
        raise ValueError(f"Sai n_features_in_ cho {cand_spec['candidate_id']}: {n_features}")

    classes = [int(c) for c in np.asarray(est.classes_).tolist()]
    expected_classes = list(range(int(cand_spec["num_classes"])))
    if classes != expected_classes:
        raise ValueError(f"Sai classes_ cho {cand_spec['candidate_id']}: {classes}")

    clf_params = clf.get_params()
    verified_params: dict[str, Any] = {}
    for k, exp_v in cand_spec["expected_params"].items():
        if k not in clf_params:
            raise ValueError(f"Thiếu tham số {k} trong get_params() của {cand_spec['candidate_id']}")
        act_v = clf_params[k]
        if isinstance(exp_v, float):
            ok = abs(float(act_v) - exp_v) <= 1e-12
        else:
            ok = act_v == exp_v
        if not ok:
            raise ValueError(
                f"Sai tham số {k} cho {cand_spec['candidate_id']}: actual={act_v!r}, expected={exp_v!r}"
            )
        verified_params[k] = act_v

    meta = {
        "candidate_id": cand_spec["candidate_id"],
        "skops_relpath": cand_spec["skops_relpath"],
        "skops_sha256": actual_sha,
        "skops_size_bytes": actual_size,
        "trusted_types_used": untrusted,
        "estimator_class": est_cls_name,
        "pipeline_steps": [name for name, _ in est.steps] if isinstance(est, Pipeline) else None,
        "clf_class": clf_cls_name,
        "n_features_in": n_features,
        "classes": classes,
        "scaler_n_samples_seen": scaler_seen,
        "verified_params": verified_params,
        "all_clf_params": {
            k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
            for k, v in clf_params.items()
        },
    }
    return est, meta


def _verify_all12_phase05_candidates(
    project_root: Path,
    detailed_doc: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Xác minh byte SHA-256 và kích thước của toàn bộ 12 ứng viên `.skops` gốc Phase 05."""
    summary: dict[str, list[dict[str, Any]]] = {}
    for stream in ("vocabulary", "alphabet"):
        rows = []
        cands = detailed_doc["streams"][stream]["candidates"]
        if len(cands) != 6:
            raise ValueError(f"Số ứng viên {stream} trong Phase 06A detailed JSON != 6: {len(cands)}")
        for key, item in cands.items():
            p = project_root / item["skops_relpath"]
            if not p.is_file():
                raise FileNotFoundError(f"Thiếu ứng viên gốc Phase 05: {item['skops_relpath']}")
            act_sha = sha256_file(p)
            act_size = int(p.stat().st_size)
            if act_sha != item["skops_sha256"] or act_size != int(item["skops_size_bytes"]):
                raise ValueError(
                    f"Ứng viên gốc Phase 05 bị biến đổi ({item['skops_relpath']}): "
                    f"sha={act_sha}, size={act_size}"
                )
            rows.append(
                {
                    "candidate_key": key,
                    "skops_relpath": item["skops_relpath"],
                    "skops_sha256": act_sha,
                    "skops_size_bytes": act_size,
                    "verified": True,
                }
            )
        summary[stream] = rows
    return summary


def _verify_split_manifests_disjoint(
    project_root: Path,
    stream: str,
    cand_spec: dict[str, Any],
) -> dict[str, Any]:
    """Xác minh policy phân hoạch signer-disjoint và thành viên từ CSV manifest (không mở Test NPZ)."""
    splits = cand_spec["splits"]
    tr_df = pd.read_csv(project_root / splits["train_csv_relpath"])
    va_df = pd.read_csv(project_root / splits["val_csv_relpath"])
    te_df = pd.read_csv(project_root / splits["test_csv_relpath"])

    if stream == "vocabulary":
        id_col, signer_col, label_col = "video_id", "signer_id", "label_id"
        expected_counts = {"train": 218, "val": 39, "test": 44}
    else:
        id_col, signer_col, label_col = "clip_id", "signer_group", "effective_label_id"
        expected_counts = {"train": 179, "val": 90, "test": 90}

    if len(tr_df) != expected_counts["train"] or len(va_df) != expected_counts["val"] or len(te_df) != expected_counts["test"]:
        raise ValueError(f"Sai số dòng manifest {stream}: {len(tr_df)}/{len(va_df)}/{len(te_df)}")

    tr_ids = set(tr_df[id_col].astype(str).tolist())
    va_ids = set(va_df[id_col].astype(str).tolist())
    te_ids = set(te_df[id_col].astype(str).tolist())
    if (tr_ids & va_ids) or (tr_ids & te_ids) or (va_ids & te_ids):
        raise ValueError(f"Phát hiện trùng ID xuyên split ở {stream}!")

    tr_s = set(tr_df[signer_col].astype(str).tolist())
    va_s = set(va_df[signer_col].astype(str).tolist())
    te_s = set(te_df[signer_col].astype(str).tolist())
    if (tr_s & va_s) or (tr_s & te_s) or (va_s & te_s):
        raise ValueError(f"Phát hiện trùng signer xuyên split ở {stream}!")

    expected_labels = set(range(int(cand_spec["num_classes"])))
    for sp_name, df in (("train", tr_df), ("val", va_df), ("test", te_df)):
        if set(df[label_col].astype(int).tolist()) != expected_labels:
            raise ValueError(f"Split {sp_name} của {stream} không đủ {len(expected_labels)} lớp!")

    return {
        "train_csv_sha256": sha256_file(project_root / splits["train_csv_relpath"]),
        "val_csv_sha256": sha256_file(project_root / splits["val_csv_relpath"]),
        "test_csv_sha256": sha256_file(project_root / splits["test_csv_relpath"]),
        "counts": {"train": len(tr_df), "val": len(va_df), "test": len(te_df)},
        "signers": {
            "train": sorted(tr_s),
            "val": sorted(va_s),
            "test": sorted(te_s),
        },
        "signer_disjoint_verified": True,
        "member_disjoint_verified": True,
        "all_classes_present_each_split": True,
    }


def run_preflight_and_create_lock(
    project_root: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Bước 1 Gate 06B: Preflight toàn diện & tạo lock manifest bất biến APPROVED_LOCKED_PRE_TEST.

    Tuyệt đối KHÔNG mở/parse nội dung `test_features.npz` ở bước này (chỉ kiểm tra SHA-256 & byte size).
    Fail-closed nếu có bất kỳ sai lệch provenance nào hoặc đã tồn tại Test artifact không rõ nguồn gốc.
    """
    lock_path = project_root / protocol["output_paths"]["lock_manifest"]
    log_path = project_root / protocol["output_paths"]["lock_order_log"]

    # Fail-closed nếu đã có lock manifest hoặc bất kỳ artifact Test nào trước khi khóa
    if lock_path.exists():
        raise FileExistsError(
            f"Lock manifest đã tồn tại ({protocol['output_paths']['lock_manifest']}); "
            "không được ghi đè lock bất biến sau khi đã tạo."
        )
    eval_dir = (project_root / protocol["output_paths"]["combined_test_summary_json"]).parent
    if eval_dir.exists():
        existing_eval_files = [p.relative_to(project_root).as_posix() for p in sorted(eval_dir.rglob("*")) if p.is_file()]
        if existing_eval_files:
            raise RuntimeError(
                "BLOCKED: Đã tồn tại tệp trong thư mục evaluation trước khi tạo pre-test lock: "
                + ", ".join(existing_eval_files)
            )

    # 1. Xác minh source git HEAD (nếu có .git)
    git_head = _get_git_head_commit(project_root)
    expected_commit = protocol["approval_record"]["source_main_baseline_commit"]
    if git_head is not None and git_head != expected_commit:
        raise ValueError(f"Git HEAD ({git_head}) != baseline ({expected_commit}).")

    # 2. Xác minh Phase 05 protocol & 3 tệp Phase 06A gốc
    p5_proto_path = project_root / protocol["phase05_protocol"]["relpath"]
    p5_proto_sha = sha256_file(p5_proto_path)
    if p5_proto_sha != protocol["phase05_protocol"]["sha256"]:
        raise ValueError(f"Phase 05 protocol SHA mismatch: {p5_proto_sha}")

    p6a_verified: dict[str, dict[str, Any]] = {}
    for k, spec in protocol["phase06a_artifacts"].items():
        p = project_root / spec["relpath"]
        if not p.is_file():
            raise FileNotFoundError(f"Thiếu artifact Phase 06A: {spec['relpath']}")
        act_sha = sha256_file(p)
        if act_sha != spec["sha256"]:
            raise ValueError(f"Phase 06A artifact SHA mismatch ({spec['relpath']}): {act_sha}")
        p6a_verified[k] = {
            "relpath": spec["relpath"],
            "sha256": act_sha,
            "size_bytes": int(p.stat().st_size),
        }

    proposal_doc = json.loads(
        (project_root / protocol["phase06a_artifacts"]["selection_proposal"]["relpath"]).read_text(encoding="utf-8")
    )
    detailed_doc = json.loads(
        (project_root / protocol["phase06a_artifacts"]["detailed_json"]["relpath"]).read_text(encoding="utf-8")
    )

    # 3. Xác minh toàn bộ 12 ứng viên .skops gốc Phase 05
    all12_verified = _verify_all12_phase05_candidates(project_root, detailed_doc)

    # 4. Xác minh 2 ứng viên được Cyan Approved + đối chiếu Phase 06A proposal + opaque Test hash/size
    locked_streams: dict[str, Any] = {}
    for stream in ("vocabulary", "alphabet"):
        cand_spec = protocol["approved_candidates"][stream]
        prop_s = proposal_doc["proposals"][stream]

        # Đối chiếu khớp tuyệt đối giữa Proposal 06A và Cyan Approved spec
        if prop_s["candidate_id"] != cand_spec["candidate_id"]:
            raise ValueError(f"Proposal candidate_id mismatch ({stream}): {prop_s['candidate_id']}")
        if prop_s["skops_sha256"] != cand_spec["skops_sha256"]:
            raise ValueError(f"Proposal skops_sha256 mismatch ({stream})")
        if int(prop_s["skops_size_bytes"]) != int(cand_spec["skops_size_bytes"]):
            raise ValueError(f"Proposal skops_size_bytes mismatch ({stream})")

        # Kiểm tra config, mapping, Train/Val NPZ, và OPAQUE Test NPZ (KHÔNG np.load!)
        cfg_path = project_root / cand_spec["feature_config_relpath"]
        cfg_file_sha = sha256_file(cfg_path)
        cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg_doc.get("status") != "FROZEN_BEFORE_VAL_TEST_EXTRACTION":
            raise ValueError(f"{stream} feature config không ở trạng thái khóa.")
        if cfg_file_sha != cand_spec["feature_config_file_sha256"]:
            raise ValueError(f"{stream} feature config file SHA mismatch: {cfg_file_sha}")
        if cfg_doc.get("config_sha256") != cand_spec["feature_config_logical_sha256"]:
            raise ValueError(f"{stream} feature config logical SHA mismatch.")

        map_path = project_root / cand_spec["label_mapping_relpath"]
        map_sha = sha256_file(map_path)
        if map_sha != cand_spec["label_mapping_file_sha256"]:
            raise ValueError(f"{stream} label mapping SHA mismatch: {map_sha}")

        sp = cand_spec["splits"]
        tr_npz_sha = sha256_file(project_root / sp["train_npz_relpath"])
        va_npz_sha = sha256_file(project_root / sp["val_npz_relpath"])
        te_npz_path = project_root / sp["test_npz_relpath"]
        te_npz_sha = sha256_file(te_npz_path)
        te_npz_size = int(te_npz_path.stat().st_size)

        if tr_npz_sha != sp["train_npz_sha256"]:
            raise ValueError(f"{stream} train_features.npz SHA mismatch.")
        if va_npz_sha != sp["val_npz_sha256"]:
            raise ValueError(f"{stream} val_features.npz SHA mismatch.")
        if te_npz_sha != sp["test_npz_sha256"] or te_npz_size != int(sp["test_npz_size_bytes"]):
            raise ValueError(f"{stream} test_features.npz opaque SHA/size mismatch.")

        # Xác minh split manifests (signer disjoint, membership disjoint, class coverage)
        split_policy = _verify_split_manifests_disjoint(project_root, stream, cand_spec)

        # Nạp metadata-only từ .skops an toàn (KHÔNG gọi fit/predict)
        _, model_meta = load_verified_skops_model(project_root, cand_spec)

        locked_streams[stream] = {
            "candidate_id": cand_spec["candidate_id"],
            "algorithm": cand_spec["algorithm"],
            "stage": cand_spec["stage"],
            "model_metadata": model_meta,
            "feature_config": {
                "relpath": cand_spec["feature_config_relpath"],
                "status": cfg_doc.get("status"),
                "file_sha256": cfg_file_sha,
                "logical_sha256": cfg_doc.get("config_sha256"),
            },
            "label_mapping": {
                "relpath": cand_spec["label_mapping_relpath"],
                "file_sha256": map_sha,
            },
            "npz_fingerprints": {
                "train_npz_relpath": sp["train_npz_relpath"],
                "train_npz_sha256": tr_npz_sha,
                "val_npz_relpath": sp["val_npz_relpath"],
                "val_npz_sha256": va_npz_sha,
                "test_npz_relpath": sp["test_npz_relpath"],
                "test_npz_sha256_opaque_unopened": te_npz_sha,
                "test_npz_size_bytes": te_npz_size,
                "test_content_loaded_at_lock_time": False,
            },
            "split_policy": split_policy,
            "expected_test_counts": cand_spec["expected_test_counts"],
            "prediction_policy": cand_spec["prediction_policy"],
            "selection_rationale": prop_s["rationale"],
            "pre_test_val_cv_reference": {
                "cv_mean_e2e_macro_f1": prop_s["metrics"]["cv_mean_e2e_macro_f1"],
                "cv_std_e2e_macro_f1": prop_s["metrics"]["cv_std_e2e_macro_f1"],
                "oof_e2e_macro_f1": prop_s["metrics"]["oof_e2e_macro_f1"],
                "val_e2e_macro_f1": prop_s["metrics"]["val_e2e_macro_f1"],
                "val_e2e_accuracy": prop_s["metrics"]["val_e2e_accuracy"],
                "val_cond_macro_f1": prop_s["metrics"]["val_cond_macro_f1"],
                "val_coverage": prop_s["metrics"]["val_coverage"],
            },
        }

    ts = _now_timestamps()
    proto_file_sha = sha256_file(project_root / "configs" / "evaluation_protocol_phase06.json")
    lock_manifest = {
        "schema_version": "1.0.0-phase06b-lock",
        "status": "APPROVED_LOCKED_PRE_TEST",
        "immutable_policy": "KHÔNG sửa tệp lock này sau khi đã mở và đánh giá tập Test.",
        "locked_at_utc": ts["utc"],
        "locked_at_ict": ts["ict"],
        "test_content_opened_before_lock": False,
        "approval_record": protocol["approval_record"],
        "source_git_head_verified": git_head,
        "phase06_protocol_relpath": "configs/evaluation_protocol_phase06.json",
        "phase06_protocol_sha256": proto_file_sha,
        "phase05_protocol_relpath": protocol["phase05_protocol"]["relpath"],
        "phase05_protocol_sha256": p5_proto_sha,
        "phase06a_artifacts_verified": p6a_verified,
        "all12_phase05_candidates_verified": all12_verified,
        "expected_evaluation_policy": protocol["evaluation_policy"],
        "environment_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "skops": skops.__version__,
        },
        "locked_candidates": locked_streams,
    }

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    lock_sha = sha256_file(lock_path)

    _append_order_log(
        log_path,
        "LOCK_MANIFEST_CREATED",
        {
            "lock_manifest_relpath": protocol["output_paths"]["lock_manifest"],
            "lock_manifest_sha256": lock_sha,
            "status": "APPROVED_LOCKED_PRE_TEST",
            "test_content_opened": False,
            "vocabulary_candidate_sha256": protocol["approved_candidates"]["vocabulary"]["skops_sha256"],
            "alphabet_candidate_sha256": protocol["approved_candidates"]["alphabet"]["skops_sha256"],
        },
    )

    return {
        "lock_manifest": lock_manifest,
        "lock_manifest_sha256": lock_sha,
        "lock_manifest_relpath": protocol["output_paths"]["lock_manifest"],
        "lock_order_log_relpath": protocol["output_paths"]["lock_order_log"],
    }


def verify_pre_test_lock(
    project_root: Path,
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Xác minh tệp lock tiền-Test hợp lệ trước khi cho phép mở Test hoặc tái kiểm chứng kết quả."""
    lock_path = project_root / protocol["output_paths"]["lock_manifest"]
    if not lock_path.is_file():
        raise FileNotFoundError("Thiếu pre-test lock manifest; từ chối truy cập Test (fail-closed).")
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock_doc.get("status") != "APPROVED_LOCKED_PRE_TEST":
        raise ValueError(f"Lock status không hợp lệ: {lock_doc.get('status')}")
    if lock_doc.get("test_content_opened_before_lock") is not False:
        raise ValueError("Lock ghi nhận test_content_opened_before_lock != False.")

    for stream in ("vocabulary", "alphabet"):
        spec = protocol["approved_candidates"][stream]
        lk = lock_doc["locked_candidates"][stream]
        if lk["candidate_id"] != spec["candidate_id"]:
            raise ValueError(f"Lock candidate_id mismatch ({stream}).")
        if lk["model_metadata"]["skops_sha256"] != spec["skops_sha256"]:
            raise ValueError(f"Lock skops_sha256 mismatch ({stream}).")
        if lk["npz_fingerprints"]["test_npz_sha256_opaque_unopened"] != spec["splits"]["test_npz_sha256"]:
            raise ValueError(f"Lock test_npz_sha256 mismatch ({stream}).")
        # Xác minh byte hash trên đĩa của 2 model & 2 tệp Test NPZ vẫn khớp lock
        if sha256_file(project_root / spec["skops_relpath"]) != spec["skops_sha256"]:
            raise ValueError(f"Tệp .skops trên đĩa lệch lock ({stream}).")
        if sha256_file(project_root / spec["splits"]["test_npz_relpath"]) != spec["splits"]["test_npz_sha256"]:
            raise ValueError(f"Tệp test_features.npz trên đĩa lệch lock ({stream}).")

    return lock_doc, sha256_file(lock_path)


@dataclass
class LockedVocabularyTestData:
    class_names: list[str]
    video_ids: np.ndarray
    X: np.ndarray
    y: np.ndarray
    valid_mask: np.ndarray
    signer_ids: np.ndarray
    test_npz_sha256: str


@dataclass
class LockedAlphabetTestData:
    class_names: list[str]
    clip_ids: np.ndarray
    features_3d: np.ndarray
    frame_valid_mask: np.ndarray
    clip_valid_mask: np.ndarray
    y_clip: np.ndarray
    signer_groups: np.ndarray
    sessions: np.ndarray
    selected_frame_indices: np.ndarray
    test_npz_sha256: str


def _load_locked_vocabulary_test(
    project_root: Path,
    protocol: dict[str, Any],
    lock_doc: dict[str, Any],
    lock_sha: str,
) -> LockedVocabularyTestData:
    """Nạp dữ liệu Test Vocabulary CHỈ sau khi đã xác minh lock manifest."""
    spec = protocol["approved_candidates"]["vocabulary"]
    log_path = project_root / protocol["output_paths"]["lock_order_log"]
    te_npz_path = project_root / spec["splits"]["test_npz_relpath"]

    actual_sha = sha256_file(te_npz_path)
    if actual_sha != spec["splits"]["test_npz_sha256"]:
        raise ValueError("Vocabulary test_features.npz SHA-256 thay đổi trước lúc nạp.")

    _append_order_log(
        log_path,
        "VOCABULARY_TEST_NPZ_LOAD_START",
        {
            "lock_manifest_sha256": lock_sha,
            "lock_timestamp_utc": lock_doc["locked_at_utc"],
            "test_npz_relpath": spec["splits"]["test_npz_relpath"],
            "test_npz_sha256": actual_sha,
        },
    )

    te_npz = np.load(te_npz_path, allow_pickle=False)
    if str(te_npz["config_sha256"]) != spec["feature_config_logical_sha256"]:
        raise ValueError("Vocabulary test_features.npz config_sha256 không khớp bản khóa.")

    mapping = json.loads((project_root / spec["label_mapping_relpath"]).read_text(encoding="utf-8"))
    class_names = list(mapping["classes"])

    video_ids = np.asarray(te_npz["video_ids"], dtype=str)
    X = np.asarray(te_npz["feature_vectors"], dtype=np.float32)
    y = np.asarray(te_npz["label_ids"], dtype=np.int64)
    valid_mask = np.asarray(te_npz["status_ok"], dtype=bool)
    signer_ids = np.asarray(te_npz["signer_ids"], dtype=np.int64)

    te_csv = pd.read_csv(project_root / spec["splits"]["test_csv_relpath"])
    tr_csv = pd.read_csv(project_root / spec["splits"]["train_csv_relpath"])
    va_csv = pd.read_csv(project_root / spec["splits"]["val_csv_relpath"])

    exp_tot = int(spec["expected_test_counts"]["clips_total"])
    exp_val = int(spec["expected_test_counts"]["clips_valid"])
    if X.shape != (exp_tot, int(spec["feature_dim"])):
        raise ValueError(f"Vocabulary Test shape sai: {X.shape}")
    if int(valid_mask.sum()) != exp_val:
        raise ValueError(f"BLOCKED: Vocabulary Test coverage sai ({int(valid_mask.sum())}/{exp_tot} != {exp_val}).")
    if not np.array_equal(video_ids, te_csv["video_id"].astype(str).to_numpy()):
        raise ValueError("Thứ tự video_ids trong Vocabulary test_features.npz không khớp effective_test.csv.")
    if not np.array_equal(y, te_csv["label_id"].astype(np.int64).to_numpy()):
        raise ValueError("Nhãn trong Vocabulary test_features.npz không khớp effective_test.csv.")
    if not np.array_equal(signer_ids, te_csv["signer_id"].astype(np.int64).to_numpy()):
        raise ValueError("Signer IDs trong Vocabulary test_features.npz không khớp effective_test.csv.")

    te_signers = set(signer_ids.tolist())
    if te_signers & set(tr_csv["signer_id"].astype(int).tolist()):
        raise ValueError("Rò rỉ signer giữa Vocabulary Train và Test!")
    if te_signers & set(va_csv["signer_id"].astype(int).tolist()):
        raise ValueError("Rò rỉ signer giữa Vocabulary Val và Test!")
    if not np.isfinite(X[valid_mask]).all():
        raise ValueError("Phát hiện NaN/Inf trong Vocabulary Test valid features!")

    return LockedVocabularyTestData(
        class_names=class_names,
        video_ids=video_ids,
        X=X,
        y=y,
        valid_mask=valid_mask,
        signer_ids=signer_ids,
        test_npz_sha256=actual_sha,
    )


def _load_locked_alphabet_test(
    project_root: Path,
    protocol: dict[str, Any],
    lock_doc: dict[str, Any],
    lock_sha: str,
) -> LockedAlphabetTestData:
    """Nạp dữ liệu Test Alphabet CHỈ sau khi đã xác minh lock manifest."""
    spec = protocol["approved_candidates"]["alphabet"]
    log_path = project_root / protocol["output_paths"]["lock_order_log"]
    te_npz_path = project_root / spec["splits"]["test_npz_relpath"]

    actual_sha = sha256_file(te_npz_path)
    if actual_sha != spec["splits"]["test_npz_sha256"]:
        raise ValueError("Alphabet test_features.npz SHA-256 thay đổi trước lúc nạp.")

    _append_order_log(
        log_path,
        "ALPHABET_TEST_NPZ_LOAD_START",
        {
            "lock_manifest_sha256": lock_sha,
            "lock_timestamp_utc": lock_doc["locked_at_utc"],
            "test_npz_relpath": spec["splits"]["test_npz_relpath"],
            "test_npz_sha256": actual_sha,
        },
    )

    te_npz = np.load(te_npz_path, allow_pickle=False)
    if str(te_npz["config_sha256"][0]) != spec["feature_config_logical_sha256"]:
        raise ValueError("Alphabet test_features.npz config_sha256 không khớp bản khóa.")

    cfg = json.loads((project_root / spec["feature_config_relpath"]).read_text(encoding="utf-8"))
    class_names = list(cfg["classes"])

    clip_ids = np.asarray(te_npz["clip_ids"], dtype=str)
    feat_3d = np.asarray(te_npz["features"], dtype=np.float32)
    fmask = np.asarray(te_npz["frame_valid_mask"], dtype=bool)
    cmask = np.asarray(te_npz["clip_valid_mask"], dtype=bool)
    y_clip = np.asarray(te_npz["effective_label_ids"], dtype=np.int64)
    signers = np.asarray(te_npz["signer_groups"], dtype=str)
    sel_idx = np.asarray(te_npz["selected_frame_indices"], dtype=np.int64)

    te_csv = pd.read_csv(project_root / spec["splits"]["test_csv_relpath"])
    tr_csv = pd.read_csv(project_root / spec["splits"]["train_csv_relpath"])
    va_csv = pd.read_csv(project_root / spec["splits"]["val_csv_relpath"])

    exp_tot = int(spec["expected_test_counts"]["clips_total"])
    exp_val = int(spec["expected_test_counts"]["clips_valid"])
    exp_fr = int(spec["expected_test_counts"]["valid_frames"])
    if feat_3d.shape != (exp_tot, int(spec["frames_per_clip_k"]), int(spec["feature_dim"])):
        raise ValueError(f"Alphabet Test tensor shape sai: {feat_3d.shape}")
    if int(cmask.sum()) != exp_val or int(fmask.sum()) != exp_fr:
        raise ValueError(
            f"BLOCKED: Alphabet Test coverage sai: clips={int(cmask.sum())}/{exp_tot}, frames={int(fmask.sum())}/{exp_fr}"
        )
    if not np.array_equal(clip_ids, te_csv["clip_id"].astype(str).to_numpy()):
        raise ValueError("Thứ tự clip_ids trong Alphabet test_features.npz không khớp effective_test.csv.")
    if not np.array_equal(y_clip, te_csv["effective_label_id"].astype(np.int64).to_numpy()):
        raise ValueError("Nhãn trong Alphabet test_features.npz không khớp effective_test.csv.")
    if not np.array_equal(signers, te_csv["signer_group"].astype(str).to_numpy()):
        raise ValueError("Signer groups trong Alphabet test_features.npz không khớp effective_test.csv.")

    te_signers = set(signers.tolist())
    if te_signers & set(tr_csv["signer_group"].astype(str).tolist()):
        raise ValueError("Rò rỉ signer giữa Alphabet Train và Test!")
    if te_signers & set(va_csv["signer_group"].astype(str).tolist()):
        raise ValueError("Rò rỉ signer giữa Alphabet Val và Test!")
    if not np.isfinite(feat_3d).all():
        raise ValueError("Phát hiện NaN/Inf trong Alphabet Test features!")
    if not np.all(feat_3d[~fmask] == 0.0):
        raise ValueError("Vi phạm bất biến zero-padding tại slot không hợp lệ trong Alphabet Test!")

    return LockedAlphabetTestData(
        class_names=class_names,
        clip_ids=clip_ids,
        features_3d=feat_3d,
        frame_valid_mask=fmask,
        clip_valid_mask=cmask,
        y_clip=y_clip,
        signer_groups=signers,
        sessions=te_csv["session"].astype(str).to_numpy(),
        selected_frame_indices=sel_idx,
        test_npz_sha256=actual_sha,
    )


def _check_reload_parity_against_saved_val(
    project_root: Path,
    stream: str,
    estimator: Any,
    num_classes: int,
) -> dict[str, Any]:
    """Xác minh mô hình nạp lại từ .skops khớp tuyệt đối với dự đoán Val Phase 05 đã lưu."""
    if stream == "vocabulary":
        val_npz = np.load(project_root / "data/processed/vocabulary/features/val_features.npz", allow_pickle=False)
        val_X = np.asarray(val_npz["feature_vectors"], dtype=np.float32)
        val_ok = np.asarray(val_npz["status_ok"], dtype=bool)
        val_csv = pd.read_csv(project_root / "artifacts/training/phase05/vocabulary/val_predictions_softmax_tuned.csv")

        y_pred = np.full(len(val_ok), ABSTAIN_LABEL_ID, dtype=np.int64)
        max_conf = np.full(len(val_ok), np.nan, dtype=np.float64)
        probs = align_predict_proba(estimator, val_X[val_ok], num_classes)
        y_pred[val_ok] = np.argmax(probs, axis=1)
        max_conf[val_ok] = np.max(probs, axis=1)

        pred_match = bool(np.array_equal(y_pred, val_csv["pred_label_id"].to_numpy(dtype=np.int64)))
        csv_conf = val_csv["uncalibrated_max_proba"].to_numpy(dtype=np.float64)
        valid_diff = float(np.max(np.abs(max_conf[val_ok] - csv_conf[val_ok])))
        if not pred_match or valid_diff > 1e-12:
            raise RuntimeError(f"Vocabulary reload parity vs Val Phase 05 thất bại: match={pred_match}, diff={valid_diff}")
        return {"val_pred_exact_match": pred_match, "val_max_proba_abs_diff": valid_diff}
    else:
        val_npz = np.load(project_root / "data/processed/alphabet/features/val_features.npz", allow_pickle=False)
        val_feat = np.asarray(val_npz["features"], dtype=np.float32)
        val_fmask = np.asarray(val_npz["frame_valid_mask"], dtype=bool)
        val_cmask = np.asarray(val_npz["clip_valid_mask"], dtype=bool)
        val_csv = pd.read_csv(project_root / "artifacts/training/phase05/alphabet/val_predictions_random_forest_tuned.csv")

        y_pred, _, max_conf = aggregate_alphabet_clip_predictions(
            estimator, val_feat, val_fmask, val_cmask, num_classes
        )
        pred_match = bool(np.array_equal(y_pred, val_csv["pred_label_id"].to_numpy(dtype=np.int64)))
        csv_conf = val_csv["uncalibrated_max_proba"].to_numpy(dtype=np.float64)
        valid_diff = float(np.max(np.abs(max_conf[val_cmask] - csv_conf[val_cmask])))
        if not pred_match or valid_diff > 1e-12:
            raise RuntimeError(f"Alphabet reload parity vs Val Phase 05 thất bại: match={pred_match}, diff={valid_diff}")
        return {"val_pred_exact_match": pred_match, "val_max_proba_abs_diff": valid_diff}


def _recompute_metrics_from_saved_csv(
    csv_path: Path,
    class_names: list[str],
    *,
    is_frame_level: bool = False,
) -> dict[str, Any]:
    """Tái tính hoàn toàn độc lập toàn bộ metrics từ tệp CSV dự đoán đã lưu trên đĩa."""
    df = pd.read_csv(csv_path)
    y_true = df["true_label_id"].to_numpy(dtype=np.int64)
    y_pred = df["pred_label_id"].to_numpy(dtype=np.int64)
    valid_mask = np.ones(len(df), dtype=bool) if is_frame_level else df["clip_valid"].to_numpy(dtype=bool)
    return compute_clip_metrics(y_true, y_pred, valid_mask, class_names)


def _max_metric_diff(m1: dict[str, Any], m2: dict[str, Any]) -> float:
    keys = [
        "e2e_macro_f1",
        "e2e_weighted_f1",
        "e2e_macro_precision",
        "e2e_macro_recall",
        "e2e_accuracy",
        "cond_macro_f1",
        "cond_weighted_f1",
        "cond_macro_precision",
        "cond_macro_recall",
        "cond_accuracy",
        "detection_coverage",
        "abstain_rate",
    ]
    diffs = [abs(float(m1[k]) - float(m2[k])) for k in keys]
    if m1["confusion_matrix_with_abstain"] != m2["confusion_matrix_with_abstain"]:
        diffs.append(1.0)
    return float(max(diffs))


def evaluate_locked_candidates_once(
    project_root: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Bước 4 Gate 06B: Đánh giá Test độc lập đúng 1 lần duy nhất cho đúng 2 model đã khóa."""
    lock_doc, lock_sha = verify_pre_test_lock(project_root, protocol)
    log_path = project_root / protocol["output_paths"]["lock_order_log"]

    # Guard evaluate-once: không bao giờ âm thầm ghi đè kết quả Test chính thức
    out_paths = protocol["output_paths"]
    protected_outputs = [
        out_paths["vocab_test_predictions_csv"],
        out_paths["alpha_test_clip_predictions_csv"],
        out_paths["alpha_test_frame_predictions_csv"],
        out_paths["vocab_test_evaluation_json"],
        out_paths["alpha_test_evaluation_json"],
        out_paths["combined_test_summary_json"],
        out_paths["test_vs_val_cv_csv"],
    ]
    already_present = [rel for rel in protected_outputs if (project_root / rel).exists()]
    if already_present:
        raise FileExistsError(
            "Evaluate-once guard: Đã tồn tại kết quả Test chính thức; dùng chế độ replay/verify thay vì chạy lại: "
            + ", ".join(already_present)
        )

    # ==========================================================================
    # STREAM 1: VOCABULARY — vocabulary_softmax_tuned
    # ==========================================================================
    v_spec = protocol["approved_candidates"]["vocabulary"]
    v_est, v_meta = load_verified_skops_model(project_root, v_spec)
    v_val_parity = _check_reload_parity_against_saved_val(project_root, "vocabulary", v_est, v_spec["num_classes"])
    v_test = _load_locked_vocabulary_test(project_root, protocol, lock_doc, lock_sha)

    v_y_pred = np.full(len(v_test.y), ABSTAIN_LABEL_ID, dtype=np.int64)
    v_proba = np.zeros((len(v_test.y), v_spec["num_classes"]), dtype=np.float64)
    v_max_conf = np.full(len(v_test.y), np.nan, dtype=np.float64)

    if np.any(v_test.valid_mask):
        v_valid_proba = align_predict_proba(v_est, v_test.X[v_test.valid_mask], v_spec["num_classes"])
        v_proba[v_test.valid_mask] = v_valid_proba
        v_y_pred[v_test.valid_mask] = np.argmax(v_valid_proba, axis=1)
        v_max_conf[v_test.valid_mask] = np.max(v_valid_proba, axis=1)

    v_metrics = compute_clip_metrics(v_test.y, v_y_pred, v_test.valid_mask, v_test.class_names)
    v_timing = benchmark_cpu_inference_single(v_est, v_test.X[v_test.valid_mask], v_spec["num_classes"])

    v_pred_rows = []
    for i in range(len(v_test.y)):
        t_id = int(v_test.y[i])
        p_id = int(v_y_pred[i])
        is_abstain = bool(p_id == ABSTAIN_LABEL_ID)
        if is_abstain:
            top2_name, top2_prob, true_prob = None, None, None
        else:
            order = np.argsort(-v_proba[i])
            top2_id = int(order[1]) if len(order) > 1 else int(order[0])
            top2_name = v_test.class_names[top2_id]
            top2_prob = float(v_proba[i, top2_id])
            true_prob = float(v_proba[i, t_id])
        v_pred_rows.append(
            {
                "video_id": str(v_test.video_ids[i]),
                "signer_id": int(v_test.signer_ids[i]),
                "clip_valid": bool(v_test.valid_mask[i]),
                "true_label_id": t_id,
                "true_label_name": v_test.class_names[t_id],
                "pred_label_id": p_id,
                "pred_label_name": "ABSTAIN" if is_abstain else v_test.class_names[p_id],
                "abstain": is_abstain,
                "correct": bool(p_id == t_id),
                "uncalibrated_max_proba": None if is_abstain else float(v_max_conf[i]),
                "uncalibrated_true_class_proba": true_prob,
                "top2_label_name": top2_name,
                "top2_uncalibrated_proba": top2_prob,
            }
        )

    v_csv_path = project_root / out_paths["vocab_test_predictions_csv"]
    v_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(v_pred_rows).to_csv(v_csv_path, index=False, encoding="utf-8")
    v_csv_sha = sha256_file(v_csv_path)

    # Tái tính độc lập từ CSV vừa lưu
    v_recomputed = _recompute_metrics_from_saved_csv(v_csv_path, v_test.class_names, is_frame_level=False)
    v_recomp_diff = _max_metric_diff(v_metrics, v_recomputed)
    if v_recomp_diff > 1e-12:
        raise RuntimeError(f"Vocabulary Test recompute mismatch: {v_recomp_diff}")

    # Phân rã theo signer Test (chỉ quan sát chẩn đoán)
    v_df_pred = pd.DataFrame(v_pred_rows)
    v_signer_breakdown = []
    for sid, grp in v_df_pred.groupby("signer_id", sort=True):
        v_signer_breakdown.append(
            {
                "signer_id": int(sid),
                "n_clips": int(len(grp)),
                "n_valid": int(grp["clip_valid"].sum()),
                "n_correct": int(grp["correct"].sum()),
                "accuracy": float(grp["correct"].mean()),
            }
        )

    v_eval_doc = {
        "schema_version": "1.0.0-phase06b-test-eval",
        "stream": "vocabulary",
        "evaluated_at": _now_timestamps(),
        "lock_manifest_relpath": out_paths["lock_manifest"],
        "lock_manifest_sha256": lock_sha,
        "candidate": v_meta,
        "reload_parity_vs_phase05_val": v_val_parity,
        "test_data_provenance": {
            "test_npz_relpath": v_spec["splits"]["test_npz_relpath"],
            "test_npz_sha256": v_test.test_npz_sha256,
            "test_signers": sorted(int(x) for x in np.unique(v_test.signer_ids).tolist()),
            "clips_total": int(len(v_test.y)),
            "clips_valid": int(v_test.valid_mask.sum()),
            "clips_abstain": int(np.sum(v_y_pred == ABSTAIN_LABEL_ID)),
        },
        "predictions_csv_relpath": out_paths["vocab_test_predictions_csv"],
        "predictions_csv_sha256": v_csv_sha,
        "recomputation_from_saved_csv_max_abs_diff": v_recomp_diff,
        "metrics": v_metrics,
        "per_signer_breakdown": v_signer_breakdown,
        "cpu_classifier_timing_test": v_timing,
        "timing_disclaimer": protocol["evaluation_policy"]["timing_disclaimer"],
        "probability_disclaimer": protocol["evaluation_policy"]["uncalibrated_probability_disclaimer"],
    }
    v_json_path = project_root / out_paths["vocab_test_evaluation_json"]
    v_json_path.write_text(json.dumps(v_eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    v_json_sha = sha256_file(v_json_path)

    _append_order_log(
        log_path,
        "VOCABULARY_TEST_EVALUATION_COMPLETED",
        {
            "lock_manifest_sha256": lock_sha,
            "candidate_sha256": v_spec["skops_sha256"],
            "predictions_csv_sha256": v_csv_sha,
            "evaluation_json_sha256": v_json_sha,
            "e2e_macro_f1": v_metrics["e2e_macro_f1"],
            "e2e_accuracy": v_metrics["e2e_accuracy"],
        },
    )

    # ==========================================================================
    # STREAM 2: ALPHABET — alphabet_random_forest_tuned
    # ==========================================================================
    a_spec = protocol["approved_candidates"]["alphabet"]
    a_est, a_meta = load_verified_skops_model(project_root, a_spec)
    a_val_parity = _check_reload_parity_against_saved_val(project_root, "alphabet", a_est, a_spec["num_classes"])
    a_test = _load_locked_alphabet_test(project_root, protocol, lock_doc, lock_sha)

    # Clip-level (trung bình xác suất trên mọi valid frame trong clip)
    a_y_pred_clip, a_clip_proba, a_clip_max_conf = aggregate_alphabet_clip_predictions(
        a_est,
        a_test.features_3d,
        a_test.frame_valid_mask,
        a_test.clip_valid_mask,
        a_spec["num_classes"],
    )
    a_clip_metrics = compute_clip_metrics(
        a_test.y_clip, a_y_pred_clip, a_test.clip_valid_mask, a_test.class_names
    )

    # Single-frame reference metrics (630 valid Test frames, tách biệt rõ khỏi clip-level)
    clip_idx_flat, slot_idx_flat = np.where(a_test.frame_valid_mask)
    a_X_flat = a_test.features_3d[a_test.frame_valid_mask]
    a_y_flat = a_test.y_clip[clip_idx_flat]
    a_frame_proba = align_predict_proba(a_est, a_X_flat, a_spec["num_classes"])
    a_frame_pred = np.argmax(a_frame_proba, axis=1)
    a_frame_max_conf = np.max(a_frame_proba, axis=1)
    a_frame_metrics = compute_clip_metrics(
        a_y_flat, a_frame_pred, np.ones(len(a_y_flat), dtype=bool), a_test.class_names
    )
    a_timing_1f = benchmark_cpu_inference_single(a_est, a_X_flat, a_spec["num_classes"])

    a_clip_rows = []
    for i in range(len(a_test.y_clip)):
        t_id = int(a_test.y_clip[i])
        p_id = int(a_y_pred_clip[i])
        is_abstain = bool(p_id == ABSTAIN_LABEL_ID)
        if is_abstain:
            top2_name, top2_prob, true_prob = None, None, None
        else:
            order = np.argsort(-a_clip_proba[i])
            top2_id = int(order[1]) if len(order) > 1 else int(order[0])
            top2_name = a_test.class_names[top2_id]
            top2_prob = float(a_clip_proba[i, top2_id])
            true_prob = float(a_clip_proba[i, t_id])
        a_clip_rows.append(
            {
                "clip_id": str(a_test.clip_ids[i]),
                "signer_group": str(a_test.signer_groups[i]),
                "session": str(a_test.sessions[i]),
                "valid_frames_count": int(a_test.frame_valid_mask[i].sum()),
                "clip_valid": bool(a_test.clip_valid_mask[i]),
                "true_label_id": t_id,
                "true_label_name": a_test.class_names[t_id],
                "pred_label_id": p_id,
                "pred_label_name": "ABSTAIN" if is_abstain else a_test.class_names[p_id],
                "abstain": is_abstain,
                "correct": bool(p_id == t_id),
                "uncalibrated_max_proba": None if is_abstain else float(a_clip_max_conf[i]),
                "uncalibrated_true_class_proba": true_prob,
                "top2_label_name": top2_name,
                "top2_uncalibrated_proba": top2_prob,
            }
        )

    a_frame_rows = []
    for k_idx in range(len(a_y_flat)):
        ci = int(clip_idx_flat[k_idx])
        si = int(slot_idx_flat[k_idx])
        t_id = int(a_y_flat[k_idx])
        p_id = int(a_frame_pred[k_idx])
        a_frame_rows.append(
            {
                "clip_id": str(a_test.clip_ids[ci]),
                "signer_group": str(a_test.signer_groups[ci]),
                "session": str(a_test.sessions[ci]),
                "slot_index": si,
                "selected_video_frame_index": int(a_test.selected_frame_indices[ci, si]),
                "true_label_id": t_id,
                "true_label_name": a_test.class_names[t_id],
                "pred_label_id": p_id,
                "pred_label_name": a_test.class_names[p_id],
                "correct": bool(p_id == t_id),
                "uncalibrated_max_proba": float(a_frame_max_conf[k_idx]),
            }
        )

    a_clip_csv_path = project_root / out_paths["alpha_test_clip_predictions_csv"]
    a_frame_csv_path = project_root / out_paths["alpha_test_frame_predictions_csv"]
    pd.DataFrame(a_clip_rows).to_csv(a_clip_csv_path, index=False, encoding="utf-8")
    pd.DataFrame(a_frame_rows).to_csv(a_frame_csv_path, index=False, encoding="utf-8")
    a_clip_csv_sha = sha256_file(a_clip_csv_path)
    a_frame_csv_sha = sha256_file(a_frame_csv_path)

    a_clip_recomp = _recompute_metrics_from_saved_csv(a_clip_csv_path, a_test.class_names, is_frame_level=False)
    a_frame_recomp = _recompute_metrics_from_saved_csv(a_frame_csv_path, a_test.class_names, is_frame_level=True)
    a_clip_recomp_diff = _max_metric_diff(a_clip_metrics, a_clip_recomp)
    a_frame_recomp_diff = _max_metric_diff(a_frame_metrics, a_frame_recomp)
    if a_clip_recomp_diff > 1e-12 or a_frame_recomp_diff > 1e-12:
        raise RuntimeError(f"Alphabet Test recompute mismatch: clip={a_clip_recomp_diff}, frame={a_frame_recomp_diff}")

    a_df_clip = pd.DataFrame(a_clip_rows)
    a_session_breakdown = []
    for sess, grp in a_df_clip.groupby("session", sort=True):
        a_session_breakdown.append(
            {
                "session": str(sess),
                "n_clips": int(len(grp)),
                "n_correct": int(grp["correct"].sum()),
                "accuracy": float(grp["correct"].mean()),
            }
        )

    a_eval_doc = {
        "schema_version": "1.0.0-phase06b-test-eval",
        "stream": "alphabet",
        "evaluated_at": _now_timestamps(),
        "lock_manifest_relpath": out_paths["lock_manifest"],
        "lock_manifest_sha256": lock_sha,
        "candidate": a_meta,
        "reload_parity_vs_phase05_val": a_val_parity,
        "test_data_provenance": {
            "test_npz_relpath": a_spec["splits"]["test_npz_relpath"],
            "test_npz_sha256": a_test.test_npz_sha256,
            "test_signers": sorted(str(x) for x in np.unique(a_test.signer_groups).tolist()),
            "clips_total": int(len(a_test.y_clip)),
            "clips_valid": int(a_test.clip_valid_mask.sum()),
            "clips_abstain": int(np.sum(a_y_pred_clip == ABSTAIN_LABEL_ID)),
            "valid_frames_total": int(len(a_y_flat)),
        },
        "clip_predictions_csv_relpath": out_paths["alpha_test_clip_predictions_csv"],
        "clip_predictions_csv_sha256": a_clip_csv_sha,
        "frame_predictions_csv_relpath": out_paths["alpha_test_frame_predictions_csv"],
        "frame_predictions_csv_sha256": a_frame_csv_sha,
        "recomputation_clip_max_abs_diff": a_clip_recomp_diff,
        "recomputation_frame_max_abs_diff": a_frame_recomp_diff,
        "clip_metrics": a_clip_metrics,
        "single_frame_reference_metrics": a_frame_metrics,
        "single_frame_note": (
            "630 khung hình hợp lệ thuộc 90 clip của duy nhất 1 signer Test (hau); "
            "các khung cùng clip tương quan mạnh, không độc lập. Chỉ dùng làm chỉ số tham khảo phụ."
        ),
        "per_session_breakdown": a_session_breakdown,
        "cpu_classifier_timing_1frame_test": a_timing_1f,
        "timing_disclaimer": protocol["evaluation_policy"]["timing_disclaimer"],
        "probability_disclaimer": protocol["evaluation_policy"]["uncalibrated_probability_disclaimer"],
    }
    a_json_path = project_root / out_paths["alpha_test_evaluation_json"]
    a_json_path.write_text(json.dumps(a_eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    a_json_sha = sha256_file(a_json_path)

    _append_order_log(
        log_path,
        "ALPHABET_TEST_EVALUATION_COMPLETED",
        {
            "lock_manifest_sha256": lock_sha,
            "candidate_sha256": a_spec["skops_sha256"],
            "clip_predictions_csv_sha256": a_clip_csv_sha,
            "frame_predictions_csv_sha256": a_frame_csv_sha,
            "evaluation_json_sha256": a_json_sha,
            "clip_e2e_macro_f1": a_clip_metrics["e2e_macro_f1"],
            "clip_e2e_accuracy": a_clip_metrics["e2e_accuracy"],
            "single_frame_ref_macro_f1": a_frame_metrics["e2e_macro_f1"],
            "single_frame_ref_accuracy": a_frame_metrics["e2e_accuracy"],
        },
    )

    # ==========================================================================
    # COMBINED SUMMARY & CV / VAL / TEST COMPARISON TABLE
    # ==========================================================================
    v_ref = lock_doc["locked_candidates"]["vocabulary"]["pre_test_val_cv_reference"]
    a_ref = lock_doc["locked_candidates"]["alphabet"]["pre_test_val_cv_reference"]
    proposal_doc = json.loads(
        (project_root / protocol["phase06a_artifacts"]["selection_proposal"]["relpath"]).read_text(encoding="utf-8")
    )
    a_val_1f_f1 = proposal_doc["proposals"]["alphabet"]["metrics"]["val_single_frame_ref_macro_f1"]
    a_val_1f_acc = proposal_doc["proposals"]["alphabet"]["metrics"]["val_single_frame_ref_accuracy"]

    comp_rows = [
        {
            "stream": "vocabulary",
            "candidate_id": v_spec["candidate_id"],
            "skops_sha256": v_spec["skops_sha256"],
            "cv_mean_e2e_macro_f1": v_ref["cv_mean_e2e_macro_f1"],
            "cv_std_e2e_macro_f1": v_ref["cv_std_e2e_macro_f1"],
            "oof_e2e_macro_f1": v_ref["oof_e2e_macro_f1"],
            "val_e2e_macro_f1": v_ref["val_e2e_macro_f1"],
            "val_e2e_accuracy": v_ref["val_e2e_accuracy"],
            "val_cond_macro_f1": v_ref["val_cond_macro_f1"],
            "val_coverage": v_ref["val_coverage"],
            "test_denominator_clips": v_metrics["n_total"],
            "test_valid_clips": v_metrics["n_valid"],
            "test_abstain_clips": v_metrics["n_abstain"],
            "test_coverage": v_metrics["detection_coverage"],
            "test_e2e_macro_f1": v_metrics["e2e_macro_f1"],
            "test_e2e_accuracy": v_metrics["e2e_accuracy"],
            "test_e2e_weighted_f1": v_metrics["e2e_weighted_f1"],
            "test_e2e_macro_precision": v_metrics["e2e_macro_precision"],
            "test_e2e_macro_recall": v_metrics["e2e_macro_recall"],
            "test_cond_macro_f1": v_metrics["cond_macro_f1"],
            "test_cond_accuracy": v_metrics["cond_accuracy"],
            "val_1frame_ref_macro_f1": None,
            "test_1frame_ref_macro_f1": None,
            "test_1frame_ref_accuracy": None,
            "delta_test_minus_val_macro_f1": float(v_metrics["e2e_macro_f1"] - v_ref["val_e2e_macro_f1"]),
            "delta_test_minus_cv_macro_f1": float(v_metrics["e2e_macro_f1"] - v_ref["cv_mean_e2e_macro_f1"]),
        },
        {
            "stream": "alphabet",
            "candidate_id": a_spec["candidate_id"],
            "skops_sha256": a_spec["skops_sha256"],
            "cv_mean_e2e_macro_f1": a_ref["cv_mean_e2e_macro_f1"],
            "cv_std_e2e_macro_f1": a_ref["cv_std_e2e_macro_f1"],
            "oof_e2e_macro_f1": a_ref["oof_e2e_macro_f1"],
            "val_e2e_macro_f1": a_ref["val_e2e_macro_f1"],
            "val_e2e_accuracy": a_ref["val_e2e_accuracy"],
            "val_cond_macro_f1": a_ref["val_cond_macro_f1"],
            "val_coverage": a_ref["val_coverage"],
            "test_denominator_clips": a_clip_metrics["n_total"],
            "test_valid_clips": a_clip_metrics["n_valid"],
            "test_abstain_clips": a_clip_metrics["n_abstain"],
            "test_coverage": a_clip_metrics["detection_coverage"],
            "test_e2e_macro_f1": a_clip_metrics["e2e_macro_f1"],
            "test_e2e_accuracy": a_clip_metrics["e2e_accuracy"],
            "test_e2e_weighted_f1": a_clip_metrics["e2e_weighted_f1"],
            "test_e2e_macro_precision": a_clip_metrics["e2e_macro_precision"],
            "test_e2e_macro_recall": a_clip_metrics["e2e_macro_recall"],
            "test_cond_macro_f1": a_clip_metrics["cond_macro_f1"],
            "test_cond_accuracy": a_clip_metrics["cond_accuracy"],
            "val_1frame_ref_macro_f1": a_val_1f_f1,
            "test_1frame_ref_macro_f1": a_frame_metrics["e2e_macro_f1"],
            "test_1frame_ref_accuracy": a_frame_metrics["e2e_accuracy"],
            "delta_test_minus_val_macro_f1": float(a_clip_metrics["e2e_macro_f1"] - a_ref["val_e2e_macro_f1"]),
            "delta_test_minus_cv_macro_f1": float(a_clip_metrics["e2e_macro_f1"] - a_ref["cv_mean_e2e_macro_f1"]),
        },
    ]
    comp_csv_path = project_root / out_paths["test_vs_val_cv_csv"]
    pd.DataFrame(comp_rows).to_csv(comp_csv_path, index=False, encoding="utf-8")
    comp_csv_sha = sha256_file(comp_csv_path)

    combined_doc = {
        "schema_version": "1.0.0-phase06b-summary",
        "phase": protocol["phase"],
        "status": "INDEPENDENT_TEST_COMPLETED_TWO_LOCKED_MODELS_ONLY",
        "generated_at": _now_timestamps(),
        "lock_manifest_relpath": out_paths["lock_manifest"],
        "lock_manifest_sha256": lock_sha,
        "lock_created_at_utc": lock_doc["locked_at_utc"],
        "models_evaluated_on_test_count": 2,
        "models_evaluated_on_test_sha256": {
            "vocabulary": v_spec["skops_sha256"],
            "alphabet": a_spec["skops_sha256"],
        },
        "reselection_or_refit_after_test": False,
        "production_exported": False,
        "colab_verified": False,
        "artifact_hashes": {
            out_paths["lock_manifest"]: lock_sha,
            out_paths["vocab_test_predictions_csv"]: v_csv_sha,
            out_paths["vocab_test_evaluation_json"]: v_json_sha,
            out_paths["alpha_test_clip_predictions_csv"]: a_clip_csv_sha,
            out_paths["alpha_test_frame_predictions_csv"]: a_frame_csv_sha,
            out_paths["alpha_test_evaluation_json"]: a_json_sha,
            out_paths["test_vs_val_cv_csv"]: comp_csv_sha,
        },
        "comparison_rows": comp_rows,
        "vocabulary_test_summary": {
            "e2e_macro_f1": v_metrics["e2e_macro_f1"],
            "e2e_accuracy": v_metrics["e2e_accuracy"],
            "e2e_weighted_f1": v_metrics["e2e_weighted_f1"],
            "cond_macro_f1": v_metrics["cond_macro_f1"],
            "coverage": v_metrics["detection_coverage"],
            "n_total": v_metrics["n_total"],
            "n_valid": v_metrics["n_valid"],
            "n_abstain": v_metrics["n_abstain"],
            "recompute_max_abs_diff": v_recomp_diff,
        },
        "alphabet_test_summary": {
            "clip_e2e_macro_f1": a_clip_metrics["e2e_macro_f1"],
            "clip_e2e_accuracy": a_clip_metrics["e2e_accuracy"],
            "clip_e2e_weighted_f1": a_clip_metrics["e2e_weighted_f1"],
            "clip_cond_macro_f1": a_clip_metrics["cond_macro_f1"],
            "coverage": a_clip_metrics["detection_coverage"],
            "n_total": a_clip_metrics["n_total"],
            "n_valid": a_clip_metrics["n_valid"],
            "n_abstain": a_clip_metrics["n_abstain"],
            "single_frame_ref_macro_f1": a_frame_metrics["e2e_macro_f1"],
            "single_frame_ref_accuracy": a_frame_metrics["e2e_accuracy"],
            "val_single_frame_ref_accuracy": a_val_1f_acc,
            "valid_frames_total": a_frame_metrics["n_total"],
            "recompute_clip_max_abs_diff": a_clip_recomp_diff,
            "recompute_frame_max_abs_diff": a_frame_recomp_diff,
        },
    }
    summary_path = project_root / out_paths["combined_test_summary_json"]
    summary_path.write_text(json.dumps(combined_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "combined_summary": combined_doc,
        "vocabulary_eval": v_eval_doc,
        "alphabet_eval": a_eval_doc,
    }


def load_and_verify_saved_test_results(
    project_root: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Chế độ replay/verify cho Notebook: kiểm tra hash, thứ tự lock và tái tính độc lập từ CSV đã lưu.

    Tuyệt đối KHÔNG chạy lại suy luận classifier trên Test NPZ.
    """
    lock_doc, lock_sha = verify_pre_test_lock(project_root, protocol)
    out_paths = protocol["output_paths"]

    summary_path = project_root / out_paths["combined_test_summary_json"]
    if not summary_path.is_file():
        raise FileNotFoundError(
            "Chưa có kết quả Test chính thức để replay. Cần chạy evaluate_locked_candidates_once trước."
        )
    summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary_doc.get("lock_manifest_sha256") != lock_sha:
        raise ValueError("Combined Test summary lock_manifest_sha256 không khớp pre-test lock hiện tại!")

    # Xác minh SHA-256 mọi tệp kết quả Test đã lưu
    for rel, exp_sha in summary_doc["artifact_hashes"].items():
        p = project_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Thiếu artifact Test đã lưu: {rel}")
        if sha256_file(p) != exp_sha:
            raise ValueError(f"Artifact Test bị thay đổi ({rel}): hash không khớp summary.")

    # Xác minh thứ tự thời gian trong lock_order_log.jsonl: LOCK_MANIFEST_CREATED < mọi TEST_NPZ_LOAD_START
    log_path = project_root / out_paths["lock_order_log"]
    log_events = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    lock_events = [e for e in log_events if e["event"] == "LOCK_MANIFEST_CREATED"]
    load_events = [e for e in log_events if e["event"].endswith("_TEST_NPZ_LOAD_START")]
    if len(lock_events) != 1 or len(load_events) != 2:
        raise ValueError(f"Số sự kiện lock/load không hợp lệ: lock={len(lock_events)}, load={len(load_events)}")
    lock_ts = datetime.fromisoformat(lock_events[0]["timestamps"]["utc"])
    for le in load_events:
        if datetime.fromisoformat(le["timestamps"]["utc"]) <= lock_ts:
            raise ValueError("Vi phạm thứ tự thời gian: Test load không xảy ra sau Lock!")

    v_eval = json.loads((project_root / out_paths["vocab_test_evaluation_json"]).read_text(encoding="utf-8"))
    a_eval = json.loads((project_root / out_paths["alpha_test_evaluation_json"]).read_text(encoding="utf-8"))

    # Tái tính độc lập từ CSV đã lưu
    v_map = json.loads((project_root / protocol["approved_candidates"]["vocabulary"]["label_mapping_relpath"]).read_text(encoding="utf-8"))
    a_cfg = json.loads((project_root / protocol["approved_candidates"]["alphabet"]["feature_config_relpath"]).read_text(encoding="utf-8"))

    v_recomp = _recompute_metrics_from_saved_csv(
        project_root / out_paths["vocab_test_predictions_csv"], list(v_map["classes"]), is_frame_level=False
    )
    a_clip_recomp = _recompute_metrics_from_saved_csv(
        project_root / out_paths["alpha_test_clip_predictions_csv"], list(a_cfg["classes"]), is_frame_level=False
    )
    a_frame_recomp = _recompute_metrics_from_saved_csv(
        project_root / out_paths["alpha_test_frame_predictions_csv"], list(a_cfg["classes"]), is_frame_level=True
    )

    v_diff = _max_metric_diff(v_eval["metrics"], v_recomp)
    a_clip_diff = _max_metric_diff(a_eval["clip_metrics"], a_clip_recomp)
    a_frame_diff = _max_metric_diff(a_eval["single_frame_reference_metrics"], a_frame_recomp)
    if max(v_diff, a_clip_diff, a_frame_diff) > 1e-12:
        raise RuntimeError(f"Replay recompute mismatch: v={v_diff}, a_clip={a_clip_diff}, a_frame={a_frame_diff}")

    return {
        "mode": "verified_saved_test_replay_no_repredict",
        "lock_manifest": lock_doc,
        "lock_manifest_sha256": lock_sha,
        "lock_order_events": log_events,
        "combined_summary": summary_doc,
        "vocabulary_eval": v_eval,
        "alphabet_eval": a_eval,
        "vocab_predictions_df": pd.read_csv(project_root / out_paths["vocab_test_predictions_csv"]),
        "alpha_clip_predictions_df": pd.read_csv(project_root / out_paths["alpha_test_clip_predictions_csv"]),
        "alpha_frame_predictions_df": pd.read_csv(project_root / out_paths["alpha_test_frame_predictions_csv"]),
        "comparison_df": pd.read_csv(project_root / out_paths["test_vs_val_cv_csv"]),
        "replay_recompute_max_abs_diff": {
            "vocabulary_clip": v_diff,
            "alphabet_clip": a_clip_diff,
            "alphabet_single_frame": a_frame_diff,
        },
    }


def load_verified_phase05_cache(
    project_root: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Nạp cache kết quả Phase 05 đã xác minh cho Notebook mà không refit/ghi đè 53 artifact gốc."""
    p5_dir = project_root / "artifacts" / "training" / "phase05"
    detailed_path = project_root / protocol["phase06a_artifacts"]["detailed_json"]["relpath"]
    if sha256_file(detailed_path) != protocol["phase06a_artifacts"]["detailed_json"]["sha256"]:
        raise ValueError("Phase 06A detailed JSON SHA mismatch khi nạp cache Phase 05.")
    detailed_doc = json.loads(detailed_path.read_text(encoding="utf-8"))
    all12 = _verify_all12_phase05_candidates(project_root, detailed_doc)

    vocab_results = json.loads((p5_dir / "vocabulary" / "vocabulary_phase05_results.json").read_text(encoding="utf-8"))
    alpha_results = json.loads((p5_dir / "alphabet" / "alphabet_phase05_results.json").read_text(encoding="utf-8"))
    vocab_summary_df = pd.read_csv(p5_dir / "vocabulary" / "vocabulary_comparison_summary.csv")
    alpha_summary_df = pd.read_csv(p5_dir / "alphabet" / "alphabet_comparison_summary.csv")
    combined_df = pd.read_csv(p5_dir / "phase05_combined_comparison.csv")
    p6a_all12_df = pd.read_csv(project_root / protocol["phase06a_artifacts"]["comparison_csv"]["relpath"])
    p6a_proposal = json.loads(
        (project_root / protocol["phase06a_artifacts"]["selection_proposal"]["relpath"]).read_text(encoding="utf-8")
    )

    return {
        "mode": "verified_phase05_cache_no_canonical_refit",
        "all12_skops_verified": all12,
        "vocab_results": vocab_results,
        "alpha_results": alpha_results,
        "vocab_summary_df": vocab_summary_df,
        "alpha_summary_df": alpha_summary_df,
        "combined_df": combined_df,
        "phase06a_all12_df": p6a_all12_df,
        "phase06a_detailed": detailed_doc,
        "phase06a_proposal": p6a_proposal,
    }
