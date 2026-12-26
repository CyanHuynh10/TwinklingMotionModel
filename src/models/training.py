"""Bộ thực thi huấn luyện baseline, tuning CV signer-disjoint, đánh giá Validation và lưu ứng viên an toàn (skops).

Quy tắc tuân thủ:
- Không đọc hay dự đoán trên tập Test ở Phase 05.
- Mọi bước học (StandardScaler, classifier) chỉ fit bên trong training-fold hoặc full Train.
- Ghi nhận đầy đủ cảnh báo hội tụ/lỗi, thời gian fit/inference, chỉ số clip-level end-to-end và conditional.
- Lưu trữ ứng viên local bằng định dạng .skops với allowlist kiểu rõ ràng (không tải untrusted pickle).
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn
import skops
import skops.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.data_loader import AlphabetDataset, VocabularyDataset, sha256_file
from src.models.metrics import (
    ABSTAIN_LABEL_ID,
    aggregate_alphabet_clip_predictions,
    align_predict_proba,
    compute_clip_metrics,
)

# Danh sách kiểu nội bộ scikit-learn được phép khi nạp lại tệp .skops (tuyệt đối không mở rộng tùy tiện)
SKOPS_ALLOWED_TYPES: frozenset[str] = frozenset(
    {
        "sklearn.metrics._dist_metrics.EuclideanDistance64",
        "sklearn.metrics._dist_metrics.EuclideanDistance32",
        "sklearn.metrics._dist_metrics.ManhattanDistance64",
        "sklearn.metrics._dist_metrics.ManhattanDistance32",
        "sklearn.metrics._dist_metrics.MinkowskiDistance64",
        "sklearn.metrics._dist_metrics.MinkowskiDistance32",
        "sklearn.neighbors._kd_tree.KDTree",
        "sklearn.neighbors._kd_tree.KDTree64",
        "sklearn.neighbors._kd_tree.KDTree32",
        "sklearn.neighbors._ball_tree.BallTree",
        "sklearn.neighbors._ball_tree.BallTree64",
        "sklearn.neighbors._ball_tree.BallTree32",
        "sklearn.tree._tree.Tree",
    }
)


def build_estimator(algo_name: str, params: dict[str, Any], rf_n_jobs: int = 1) -> Any:
    """Khởi tạo estimator/Pipeline mới (chưa fit) tương thích scikit-learn==1.10.0."""
    if algo_name == "softmax":
        clf = LogisticRegression(
            alpha=float(params["alpha"]),
            l1_ratio=float(params.get("l1_ratio", 0.0)),
            solver=str(params["solver"]),
            class_weight=params.get("class_weight", None),
            max_iter=int(params.get("max_iter", 1000)),
            random_state=int(params.get("random_state", 42)),
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if algo_name == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=int(params["n_neighbors"]),
            metric=str(params["metric"]),
            weights=str(params["weights"]),
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if algo_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            criterion=str(params["criterion"]),
            max_features=params["max_features"],
            max_depth=params.get("max_depth", None),
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            class_weight=params.get("class_weight", None),
            bootstrap=bool(params.get("bootstrap", True)),
            random_state=int(params.get("random_state", 42)),
            n_jobs=int(rf_n_jobs),
        )
    raise ValueError(f"Thuật toán không được hỗ trợ: {algo_name}")


def expand_grid_configs(grid_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Mở rộng đặc tả grid thành danh sách cấu hình tường minh theo ParameterGrid."""
    fixed = dict(grid_spec.get("fixed", {}))
    param_axes = {k: v for k, v in grid_spec.items() if k not in {"fixed", "budget_configs"}}
    configs: list[dict[str, Any]] = []
    for item in ParameterGrid(param_axes):
        merged = dict(fixed)
        merged.update(item)
        configs.append(merged)
    expected_budget = grid_spec.get("budget_configs")
    if expected_budget is not None and len(configs) != int(expected_budget):
        raise ValueError(f"Số cấu hình grid thực tế ({len(configs)}) != budget khai báo ({expected_budget}).")
    return configs


def _simplicity_sort_key(algo_name: str, params: dict[str, Any]) -> tuple[Any, ...]:
    """Khóa sắp xếp ưu tiên cấu hình đơn giản / chính quy hóa mạnh hơn khi hòa điểm (nhỏ hơn = tốt hơn)."""
    if algo_name == "softmax":
        return (
            -float(params["alpha"]),  # alpha lớn hơn = chính quy hóa L2 mạnh hơn
            0 if params.get("class_weight") is None else 1,
            0 if params["solver"] == "lbfgs" else 1,
        )
    if algo_name == "knn":
        return (
            -int(params["n_neighbors"]),  # k lớn hơn = biên quyết định mượt hơn
            0 if params["weights"] == "uniform" else 1,
            0 if params["metric"] == "euclidean" else 1,
        )
    if algo_name == "random_forest":
        depth = params.get("max_depth")
        depth_rank = (0, int(depth)) if depth is not None else (1, 10**6)
        return (
            depth_rank,
            -int(params.get("min_samples_leaf", 1)),
            int(params["n_estimators"]),
            0 if params["criterion"] == "gini" else 1,
            0 if params.get("class_weight") is None else 1,
            0 if params["max_features"] == "sqrt" else 1,
        )
    return ()


def select_best_cv_row(algo_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Chọn cấu hình tốt nhất theo thứ tự tie-break đã khóa trước khi fit."""
    valid_rows = [r for r in rows if r["status"] == "ok"]
    if not valid_rows:
        raise RuntimeError(f"Không có cấu hình hợp lệ nào cho thuật toán {algo_name}.")

    def rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -round(float(row["cv_mean_e2e_macro_f1"]), 9),
            -round(float(row["oof_e2e_macro_f1"]), 9),
            -round(float(row["cv_mean_e2e_accuracy"]), 9),
            round(float(row["cv_std_e2e_macro_f1"]), 9),
            _simplicity_sort_key(algo_name, row["params"]),
            int(row["config_index"]),
        )

    return min(valid_rows, key=rank_key)


def _fit_with_warnings(
    estimator: Any,
    algo_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, list[str], int]:
    """Fit estimator và ghi nhận toàn bộ cảnh báo hội tụ / API."""
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if sample_weight is not None:
            if algo_name == "softmax":
                estimator.fit(X_train, y_train, clf__sample_weight=sample_weight)
            elif algo_name == "random_forest":
                estimator.fit(X_train, y_train, sample_weight=sample_weight)
            else:
                estimator.fit(X_train, y_train)
        else:
            estimator.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    msgs = [f"{w.category.__name__}: {w.message}" for w in caught]
    conv_warns = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))
    return float(elapsed), msgs, int(conv_warns)


def save_and_verify_skops_candidate(
    estimator: Any,
    out_path: Path,
    X_verify: np.ndarray,
    num_classes: int,
) -> dict[str, Any]:
    """Lưu ứng viên bằng .skops (không untrusted pickle), nạp lại bằng allowlist và xác minh parity 0.0."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    orig_proba = align_predict_proba(estimator, X_verify, num_classes)
    orig_pred = np.argmax(orig_proba, axis=1)

    sio.dump(estimator, out_path)
    untrusted = sorted(set(sio.get_untrusted_types(file=out_path)))
    disallowed = [t for t in untrusted if t not in SKOPS_ALLOWED_TYPES]
    if disallowed:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"Phát hiện kiểu ngoài allowlist skops: {disallowed}")

    reloaded = sio.load(out_path, trusted=untrusted)
    reload_proba = align_predict_proba(reloaded, X_verify, num_classes)
    reload_pred = np.argmax(reload_proba, axis=1)

    max_abs_diff = float(np.max(np.abs(orig_proba - reload_proba)))
    pred_exact = bool(np.array_equal(orig_pred, reload_pred))
    if max_abs_diff > 1e-12 or not pred_exact:
        raise RuntimeError(
            f"Reload parity thất bại cho {out_path.name}: max_abs_diff={max_abs_diff}, pred_exact={pred_exact}"
        )

    return {
        "file_path": str(out_path.as_posix()),
        "file_size_bytes": int(out_path.stat().st_size),
        "file_sha256": sha256_file(out_path),
        "format": "skops",
        "skops_version": skops.__version__,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "trusted_types_used": untrusted,
        "reload_parity_max_abs_proba_diff": max_abs_diff,
        "reload_parity_exact_predictions": pred_exact,
    }


def benchmark_cpu_inference_single(
    estimator: Any,
    X_samples: np.ndarray,
    num_classes: int,
    n_warmup: int = 20,
    n_runs: int = 200,
) -> dict[str, Any]:
    """Đo thời gian suy luận tham khảo trên CPU (chỉ classifier trên vector đã trích, có warmup)."""
    n_avail = len(X_samples)
    if n_avail == 0:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None}
    for i in range(n_warmup):
        _ = align_predict_proba(estimator, X_samples[i % n_avail : (i % n_avail) + 1], num_classes)

    times_ms = []
    for i in range(n_runs):
        x_one = X_samples[i % n_avail : (i % n_avail) + 1]
        t0 = time.perf_counter()
        _ = align_predict_proba(estimator, x_one, num_classes)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    t0_batch = time.perf_counter()
    _ = align_predict_proba(estimator, X_samples, num_classes)
    batch_ms = (time.perf_counter() - t0_batch) * 1000.0

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n_warmup": int(n_warmup),
        "n_single_runs": int(n_runs),
        "single_mean_ms": float(np.mean(arr)),
        "single_median_ms": float(np.median(arr)),
        "single_p95_ms": float(np.percentile(arr, 95)),
        "batch_n_samples": int(n_avail),
        "batch_total_ms": float(batch_ms),
        "batch_per_sample_ms": float(batch_ms / n_avail),
        "cpu_platform": platform.processor() or platform.machine(),
        "disclaimer": "Chỉ đo thời gian suy luận classifier trên CPU từ vector đặc trưng sẵn có (không gồm MediaPipe/OpenCV/I/O webcam; không tuyên bố realtime app).",
    }


# ==============================================================================
# 1. LUỒNG VOCABULARY (15 lớp, 291d clip-level, 3-fold signer-disjoint CV)
# ==============================================================================


def evaluate_vocabulary_cv_config(
    ds: VocabularyDataset,
    algo_name: str,
    params: dict[str, Any],
    config_index: int,
    rf_n_jobs: int = -1,
) -> dict[str, Any]:
    """Đánh giá một cấu hình Vocabulary trên đúng 3-fold signer-disjoint CV (scaler chỉ fit trong training-fold)."""
    num_classes = len(ds.class_names)
    folds = sorted(int(f) for f in np.unique(ds.train_cv_folds).tolist())
    oof_pred = np.full(len(ds.train_y), ABSTAIN_LABEL_ID, dtype=np.int64)
    fold_details: list[dict[str, Any]] = []
    warnings_all: list[str] = []
    conv_warn_total = 0
    total_fit_s = 0.0

    try:
        for fold_id in folds:
            val_mask = ds.train_cv_folds == fold_id
            tr_mask = ~val_mask

            tr_ok = tr_mask & ds.train_valid_mask
            X_tr = ds.train_X[tr_ok]
            y_tr = ds.train_y[tr_ok]

            est = build_estimator(algo_name, params, rf_n_jobs=rf_n_jobs)
            fit_s, msgs, conv_w = _fit_with_warnings(est, algo_name, X_tr, y_tr, sample_weight=None)
            total_fit_s += fit_s
            conv_warn_total += conv_w
            warnings_all.extend(msgs)

            # Đánh giá trên training-fold (kiểm tra overfit)
            tr_pred = np.full(int(tr_mask.sum()), ABSTAIN_LABEL_ID, dtype=np.int64)
            tr_valid_local = ds.train_valid_mask[tr_mask]
            if np.any(tr_valid_local):
                tr_proba = align_predict_proba(est, ds.train_X[tr_mask][tr_valid_local], num_classes)
                tr_pred[tr_valid_local] = np.argmax(tr_proba, axis=1)
            tr_metrics = compute_clip_metrics(ds.train_y[tr_mask], tr_pred, tr_valid_local, ds.class_names)

            # Đánh giá trên validation-fold (end-to-end)
            va_pred = np.full(int(val_mask.sum()), ABSTAIN_LABEL_ID, dtype=np.int64)
            va_valid_local = ds.train_valid_mask[val_mask]
            if np.any(va_valid_local):
                va_proba = align_predict_proba(est, ds.train_X[val_mask][va_valid_local], num_classes)
                va_pred[va_valid_local] = np.argmax(va_proba, axis=1)
            va_metrics = compute_clip_metrics(ds.train_y[val_mask], va_pred, va_valid_local, ds.class_names)

            oof_pred[val_mask] = va_pred
            fold_details.append(
                {
                    "fold": int(fold_id),
                    "n_train": int(tr_mask.sum()),
                    "n_val": int(val_mask.sum()),
                    "fit_time_s": fit_s,
                    "train_e2e_macro_f1": tr_metrics["e2e_macro_f1"],
                    "val_e2e_macro_f1": va_metrics["e2e_macro_f1"],
                    "val_e2e_accuracy": va_metrics["e2e_accuracy"],
                    "val_e2e_weighted_f1": va_metrics["e2e_weighted_f1"],
                    "val_cond_macro_f1": va_metrics["cond_macro_f1"],
                }
            )

        oof_metrics = compute_clip_metrics(ds.train_y, oof_pred, ds.train_valid_mask, ds.class_names)
        val_f1s = [d["val_e2e_macro_f1"] for d in fold_details]
        val_accs = [d["val_e2e_accuracy"] for d in fold_details]
        tr_f1s = [d["train_e2e_macro_f1"] for d in fold_details]

        return {
            "config_index": int(config_index),
            "algo": algo_name,
            "status": "ok",
            "error": None,
            "params": dict(params),
            "cv_mean_e2e_macro_f1": float(np.mean(val_f1s)),
            "cv_std_e2e_macro_f1": float(np.std(val_f1s, ddof=0)),
            "cv_min_e2e_macro_f1": float(np.min(val_f1s)),
            "cv_max_e2e_macro_f1": float(np.max(val_f1s)),
            "cv_range_e2e_macro_f1": float(np.max(val_f1s) - np.min(val_f1s)),
            "cv_mean_e2e_accuracy": float(np.mean(val_accs)),
            "cv_std_e2e_accuracy": float(np.std(val_accs, ddof=0)),
            "cv_mean_train_e2e_macro_f1": float(np.mean(tr_f1s)),
            "cv_overfit_gap_macro_f1": float(np.mean(tr_f1s) - np.mean(val_f1s)),
            "oof_e2e_macro_f1": oof_metrics["e2e_macro_f1"],
            "oof_e2e_accuracy": oof_metrics["e2e_accuracy"],
            "oof_e2e_weighted_f1": oof_metrics["e2e_weighted_f1"],
            "oof_cond_macro_f1": oof_metrics["cond_macro_f1"],
            "total_fit_time_s": float(total_fit_s),
            "convergence_warnings": int(conv_warn_total),
            "warnings_count": int(len(warnings_all)),
            "warnings_sample": warnings_all[:3],
            "fold_details": fold_details,
        }
    except Exception as exc:
        return {
            "config_index": int(config_index),
            "algo": algo_name,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "params": dict(params),
            "cv_mean_e2e_macro_f1": float("nan"),
            "cv_std_e2e_macro_f1": float("nan"),
            "cv_min_e2e_macro_f1": float("nan"),
            "cv_max_e2e_macro_f1": float("nan"),
            "cv_range_e2e_macro_f1": float("nan"),
            "cv_mean_e2e_accuracy": float("nan"),
            "cv_std_e2e_accuracy": float("nan"),
            "cv_mean_train_e2e_macro_f1": float("nan"),
            "cv_overfit_gap_macro_f1": float("nan"),
            "oof_e2e_macro_f1": float("nan"),
            "oof_e2e_accuracy": float("nan"),
            "oof_e2e_weighted_f1": float("nan"),
            "oof_cond_macro_f1": float("nan"),
            "total_fit_time_s": float(total_fit_s),
            "convergence_warnings": int(conv_warn_total),
            "warnings_count": int(len(warnings_all)),
            "warnings_sample": warnings_all[:3],
            "fold_details": fold_details,
        }


def refit_and_validate_vocabulary(
    ds: VocabularyDataset,
    algo_name: str,
    stage_label: str,
    params: dict[str, Any],
    candidate_dir: Path,
) -> dict[str, Any]:
    """Refit đúng trên full Train Vocabulary, đánh giá 1 lần trên Val (39 clip gồm 1 abstain) và lưu .skops."""
    num_classes = len(ds.class_names)
    X_tr = ds.train_X[ds.train_valid_mask]
    y_tr = ds.train_y[ds.train_valid_mask]

    est = build_estimator(algo_name, params)
    refit_s, msgs, conv_w = _fit_with_warnings(est, algo_name, X_tr, y_tr, sample_weight=None)

    # Train full metrics (chỉ dùng quan sát overfit gap)
    tr_pred = np.full(len(ds.train_y), ABSTAIN_LABEL_ID, dtype=np.int64)
    tr_proba = align_predict_proba(est, X_tr, num_classes)
    tr_pred[ds.train_valid_mask] = np.argmax(tr_proba, axis=1)
    train_metrics = compute_clip_metrics(ds.train_y, tr_pred, ds.train_valid_mask, ds.class_names)

    # Official Val metrics (39 clip: 38 valid + 1 abstain VTV1309)
    val_pred = np.full(len(ds.val_y), ABSTAIN_LABEL_ID, dtype=np.int64)
    val_proba = np.zeros((len(ds.val_y), num_classes), dtype=np.float64)
    val_conf = np.full(len(ds.val_y), np.nan, dtype=np.float64)
    if np.any(ds.val_valid_mask):
        vp = align_predict_proba(est, ds.val_X[ds.val_valid_mask], num_classes)
        val_proba[ds.val_valid_mask] = vp
        val_pred[ds.val_valid_mask] = np.argmax(vp, axis=1)
        val_conf[ds.val_valid_mask] = np.max(vp, axis=1)
    val_metrics = compute_clip_metrics(ds.val_y, val_pred, ds.val_valid_mask, ds.class_names)

    # Benchmark CPU timing trên các clip Val hợp lệ
    timing = benchmark_cpu_inference_single(est, ds.val_X[ds.val_valid_mask], num_classes)

    # Lưu candidate local bằng .skops và xác minh reload parity
    skops_path = candidate_dir / f"vocabulary_{algo_name}_{stage_label}.skops"
    artifact_info = save_and_verify_skops_candidate(est, skops_path, ds.val_X[ds.val_valid_mask], num_classes)

    # Bảng dự đoán từng clip Val
    pred_rows = []
    for i in range(len(ds.val_y)):
        pred_id = int(val_pred[i])
        true_id = int(ds.val_y[i])
        pred_rows.append(
            {
                "video_id": str(ds.val_video_ids[i]),
                "signer_id": int(ds.val_signer_ids[i]),
                "valid_feature": bool(ds.val_valid_mask[i]),
                "true_label_id": true_id,
                "true_label_name": ds.class_names[true_id],
                "pred_label_id": pred_id,
                "pred_label_name": "ABSTAIN" if pred_id == ABSTAIN_LABEL_ID else ds.class_names[pred_id],
                "correct": bool(pred_id == true_id),
                "uncalibrated_max_proba": None if np.isnan(val_conf[i]) else float(val_conf[i]),
            }
        )

    return {
        "stream": "vocabulary",
        "algo": algo_name,
        "stage": stage_label,
        "params": dict(params),
        "refit_time_s": float(refit_s),
        "convergence_warnings": int(conv_w),
        "warnings": msgs,
        "train_full_e2e_macro_f1": train_metrics["e2e_macro_f1"],
        "train_full_e2e_accuracy": train_metrics["e2e_accuracy"],
        "val_metrics": val_metrics,
        "overfit_gap_train_minus_val_macro_f1": float(train_metrics["e2e_macro_f1"] - val_metrics["e2e_macro_f1"]),
        "cpu_timing": timing,
        "artifact": artifact_info,
        "val_predictions": pred_rows,
        "fitted_estimator": est,
    }


# ==============================================================================
# 2. LUỒNG ALPHABET (22 lớp, 119d single-frame -> clip mean proba, 2-fold LOGO)
# ==============================================================================


def _select_alphabet_train_frames(
    ds: AlphabetDataset,
    train_clip_mask: np.ndarray,
    frame_policy: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Lấy ma trận khung huấn luyện từ các clip training-fold theo chính sách đã khai báo."""
    if frame_policy == "all_valid_frames":
        # Mọi frame hợp lệ của các clip trong training-fold (giữ nguyên sample_weight từ Phase 04)
        clip_indices_in_train = set(int(i) for i in np.where(train_clip_mask)[0])
        flat_mask = np.array([int(c) in clip_indices_in_train for c in ds.train_flat_clip_index], dtype=bool)
        return (
            ds.train_flat_X[flat_mask],
            ds.train_flat_y[flat_mask],
            ds.train_flat_sample_weights[flat_mask],
        )
    if frame_policy == "medoid_slot0_1frame_per_clip":
        # Đúng 1 khung đại diện (slot 0 medoid từ Phase 04) cho mỗi valid clip -> trọng số 1:1 giữa các clip
        valid_tr = train_clip_mask & ds.train_clip_valid_mask
        idxs = np.where(valid_tr)[0]
        X_rows = []
        y_rows = []
        for i in idxs:
            # Slot 0 luôn là medoid ưu tiên nhất khi clip valid; nếu slot 0 False thì lấy slot True đầu tiên
            valid_slots = np.where(ds.train_frame_valid_mask[i])[0]
            slot = int(valid_slots[0])
            X_rows.append(ds.train_features_3d[i, slot])
            y_rows.append(int(ds.train_y_clip[i]))
        return (
            np.asarray(X_rows, dtype=np.float32),
            np.asarray(y_rows, dtype=np.int64),
            np.ones(len(X_rows), dtype=np.float64),
        )
    raise ValueError(f"Chính sách frame Alphabet không hợp lệ: {frame_policy}")


def evaluate_alphabet_cv_config(
    ds: AlphabetDataset,
    algo_name: str,
    params: dict[str, Any],
    config_index: int,
    frame_policy: str = "all_valid_frames",
    rf_n_jobs: int = -1,
) -> dict[str, Any]:
    """Đánh giá một cấu hình Alphabet trên đúng 2-fold LOGO CV (gom cấp clip, giữ 3 clip failed vào mẫu số)."""
    num_classes = len(ds.class_names)
    folds = sorted(int(f) for f in np.unique(ds.train_val_folds).tolist())
    oof_pred = np.full(len(ds.train_y_clip), ABSTAIN_LABEL_ID, dtype=np.int64)
    fold_details: list[dict[str, Any]] = []
    warnings_all: list[str] = []
    conv_warn_total = 0
    total_fit_s = 0.0

    use_sample_weight = algo_name in {"softmax", "random_forest"}

    try:
        for fold_id in folds:
            val_clip_mask = ds.train_val_folds == fold_id
            tr_clip_mask = ~val_clip_mask

            X_tr_frames, y_tr_frames, w_tr_frames = _select_alphabet_train_frames(ds, tr_clip_mask, frame_policy)
            est = build_estimator(algo_name, params, rf_n_jobs=rf_n_jobs)
            fit_s, msgs, conv_w = _fit_with_warnings(
                est,
                algo_name,
                X_tr_frames,
                y_tr_frames,
                sample_weight=w_tr_frames if use_sample_weight else None,
            )
            total_fit_s += fit_s
            conv_warn_total += conv_w
            warnings_all.extend(msgs)

            # Đánh giá cấp clip trên training-fold (giữ cả clip failed trong mẫu số end-to-end)
            tr_pred_clip, _, _ = aggregate_alphabet_clip_predictions(
                est,
                ds.train_features_3d[tr_clip_mask],
                ds.train_frame_valid_mask[tr_clip_mask],
                ds.train_clip_valid_mask[tr_clip_mask],
                num_classes,
            )
            tr_metrics = compute_clip_metrics(
                ds.train_y_clip[tr_clip_mask],
                tr_pred_clip,
                ds.train_clip_valid_mask[tr_clip_mask],
                ds.class_names,
            )

            # Đánh giá cấp clip trên held-out LOGO fold (giữ cả 3 clip failed ở tai vào mẫu số!)
            va_pred_clip, _, _ = aggregate_alphabet_clip_predictions(
                est,
                ds.train_features_3d[val_clip_mask],
                ds.train_frame_valid_mask[val_clip_mask],
                ds.train_clip_valid_mask[val_clip_mask],
                num_classes,
            )
            va_metrics = compute_clip_metrics(
                ds.train_y_clip[val_clip_mask],
                va_pred_clip,
                ds.train_clip_valid_mask[val_clip_mask],
                ds.class_names,
            )

            oof_pred[val_clip_mask] = va_pred_clip
            val_signer = sorted(set(ds.train_signer_groups[val_clip_mask].tolist()))
            fold_details.append(
                {
                    "fold": int(fold_id),
                    "val_signer": ",".join(val_signer),
                    "n_train_clips": int(tr_clip_mask.sum()),
                    "n_train_frames_fitted": int(len(X_tr_frames)),
                    "n_val_clips": int(val_clip_mask.sum()),
                    "n_val_valid_clips": int(ds.train_clip_valid_mask[val_clip_mask].sum()),
                    "n_val_abstain_clips": int(va_metrics["n_abstain"]),
                    "fit_time_s": fit_s,
                    "train_e2e_macro_f1": tr_metrics["e2e_macro_f1"],
                    "val_e2e_macro_f1": va_metrics["e2e_macro_f1"],
                    "val_e2e_accuracy": va_metrics["e2e_accuracy"],
                    "val_e2e_weighted_f1": va_metrics["e2e_weighted_f1"],
                    "val_cond_macro_f1": va_metrics["cond_macro_f1"],
                    "val_cond_accuracy": va_metrics["cond_accuracy"],
                }
            )

        oof_metrics = compute_clip_metrics(ds.train_y_clip, oof_pred, ds.train_clip_valid_mask, ds.class_names)
        val_f1s = [d["val_e2e_macro_f1"] for d in fold_details]
        val_accs = [d["val_e2e_accuracy"] for d in fold_details]
        tr_f1s = [d["train_e2e_macro_f1"] for d in fold_details]

        return {
            "config_index": int(config_index),
            "algo": algo_name,
            "frame_policy": frame_policy,
            "sample_weight_applied": bool(use_sample_weight),
            "status": "ok",
            "error": None,
            "params": dict(params),
            "cv_mean_e2e_macro_f1": float(np.mean(val_f1s)),
            "cv_std_e2e_macro_f1": float(np.std(val_f1s, ddof=0)),
            "cv_min_e2e_macro_f1": float(np.min(val_f1s)),
            "cv_max_e2e_macro_f1": float(np.max(val_f1s)),
            "cv_range_e2e_macro_f1": float(np.max(val_f1s) - np.min(val_f1s)),
            "cv_mean_e2e_accuracy": float(np.mean(val_accs)),
            "cv_std_e2e_accuracy": float(np.std(val_accs, ddof=0)),
            "cv_mean_train_e2e_macro_f1": float(np.mean(tr_f1s)),
            "cv_overfit_gap_macro_f1": float(np.mean(tr_f1s) - np.mean(val_f1s)),
            "oof_e2e_macro_f1": oof_metrics["e2e_macro_f1"],
            "oof_e2e_accuracy": oof_metrics["e2e_accuracy"],
            "oof_e2e_weighted_f1": oof_metrics["e2e_weighted_f1"],
            "oof_cond_macro_f1": oof_metrics["cond_macro_f1"],
            "oof_abstain_count": oof_metrics["n_abstain"],
            "total_fit_time_s": float(total_fit_s),
            "convergence_warnings": int(conv_warn_total),
            "warnings_count": int(len(warnings_all)),
            "warnings_sample": warnings_all[:3],
            "fold_details": fold_details,
        }
    except Exception as exc:
        return {
            "config_index": int(config_index),
            "algo": algo_name,
            "frame_policy": frame_policy,
            "sample_weight_applied": bool(use_sample_weight),
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "params": dict(params),
            "cv_mean_e2e_macro_f1": float("nan"),
            "cv_std_e2e_macro_f1": float("nan"),
            "cv_min_e2e_macro_f1": float("nan"),
            "cv_max_e2e_macro_f1": float("nan"),
            "cv_range_e2e_macro_f1": float("nan"),
            "cv_mean_e2e_accuracy": float("nan"),
            "cv_std_e2e_accuracy": float("nan"),
            "cv_mean_train_e2e_macro_f1": float("nan"),
            "cv_overfit_gap_macro_f1": float("nan"),
            "oof_e2e_macro_f1": float("nan"),
            "oof_e2e_accuracy": float("nan"),
            "oof_e2e_weighted_f1": float("nan"),
            "oof_cond_macro_f1": float("nan"),
            "oof_abstain_count": None,
            "total_fit_time_s": float(total_fit_s),
            "convergence_warnings": int(conv_warn_total),
            "warnings_count": int(len(warnings_all)),
            "warnings_sample": warnings_all[:3],
            "fold_details": fold_details,
        }


def refit_and_validate_alphabet(
    ds: AlphabetDataset,
    algo_name: str,
    stage_label: str,
    params: dict[str, Any],
    candidate_dir: Path,
    frame_policy: str = "all_valid_frames",
) -> dict[str, Any]:
    """Refit đúng trên full Train Alphabet, đánh giá 1 lần trên Val (90 clip vy) và lưu .skops."""
    num_classes = len(ds.class_names)
    use_sample_weight = algo_name in {"softmax", "random_forest"}
    all_tr_mask = np.ones(len(ds.train_y_clip), dtype=bool)
    X_tr_frames, y_tr_frames, w_tr_frames = _select_alphabet_train_frames(ds, all_tr_mask, frame_policy)

    est = build_estimator(algo_name, params)
    refit_s, msgs, conv_w = _fit_with_warnings(
        est,
        algo_name,
        X_tr_frames,
        y_tr_frames,
        sample_weight=w_tr_frames if use_sample_weight else None,
    )

    # Full Train clip-level metrics (giữ 3 failed clip trong mẫu số)
    tr_pred_clip, _, _ = aggregate_alphabet_clip_predictions(
        est,
        ds.train_features_3d,
        ds.train_frame_valid_mask,
        ds.train_clip_valid_mask,
        num_classes,
    )
    train_metrics = compute_clip_metrics(ds.train_y_clip, tr_pred_clip, ds.train_clip_valid_mask, ds.class_names)

    # Official Val clip-level metrics (90 clip vy, 629 valid frames)
    val_pred_clip, val_clip_proba, val_clip_conf = aggregate_alphabet_clip_predictions(
        est,
        ds.val_features_3d,
        ds.val_frame_valid_mask,
        ds.val_clip_valid_mask,
        num_classes,
    )
    val_metrics = compute_clip_metrics(ds.val_y_clip, val_pred_clip, ds.val_clip_valid_mask, ds.class_names)

    # Cũng tính single-frame Val accuracy/macro-F1 tham khảo (phân biệt rõ với clip-level!)
    X_val_flat = ds.val_features_3d[ds.val_frame_valid_mask]
    clip_idx_val, _ = np.where(ds.val_frame_valid_mask)
    y_val_flat = ds.val_y_clip[clip_idx_val]
    frame_proba = align_predict_proba(est, X_val_flat, num_classes)
    frame_pred = np.argmax(frame_proba, axis=1)
    frame_metrics_ref = compute_clip_metrics(
        y_val_flat,
        frame_pred,
        np.ones(len(y_val_flat), dtype=bool),
        ds.class_names,
    )

    # Benchmark CPU inference timing trên 1 frame đơn (tương ứng 1 frame webcam) và 1 clip 7 frames
    timing_single_frame = benchmark_cpu_inference_single(est, X_val_flat, num_classes)

    # Lưu candidate local bằng .skops và xác minh reload parity
    skops_path = candidate_dir / f"alphabet_{algo_name}_{stage_label}.skops"
    artifact_info = save_and_verify_skops_candidate(est, skops_path, X_val_flat, num_classes)

    pred_rows = []
    for i in range(len(ds.val_y_clip)):
        pred_id = int(val_pred_clip[i])
        true_id = int(ds.val_y_clip[i])
        pred_rows.append(
            {
                "clip_id": str(ds.val_clip_ids[i]),
                "signer_group": str(ds.val_signer_groups[i]),
                "valid_frames_count": int(ds.val_frame_valid_mask[i].sum()),
                "clip_valid": bool(ds.val_clip_valid_mask[i]),
                "true_label_id": true_id,
                "true_label_name": ds.class_names[true_id],
                "pred_label_id": pred_id,
                "pred_label_name": "ABSTAIN" if pred_id == ABSTAIN_LABEL_ID else ds.class_names[pred_id],
                "correct": bool(pred_id == true_id),
                "uncalibrated_max_proba": None if np.isnan(val_clip_conf[i]) else float(val_clip_conf[i]),
            }
        )

    return {
        "stream": "alphabet",
        "algo": algo_name,
        "stage": stage_label,
        "frame_policy": frame_policy,
        "sample_weight_applied": bool(use_sample_weight),
        "n_train_frames_fitted": int(len(X_tr_frames)),
        "params": dict(params),
        "refit_time_s": float(refit_s),
        "convergence_warnings": int(conv_w),
        "warnings": msgs,
        "train_full_e2e_macro_f1": train_metrics["e2e_macro_f1"],
        "train_full_e2e_accuracy": train_metrics["e2e_accuracy"],
        "val_metrics": val_metrics,
        "val_single_frame_ref_macro_f1": frame_metrics_ref["e2e_macro_f1"],
        "val_single_frame_ref_accuracy": frame_metrics_ref["e2e_accuracy"],
        "overfit_gap_train_minus_val_macro_f1": float(train_metrics["e2e_macro_f1"] - val_metrics["e2e_macro_f1"]),
        "cpu_timing_single_frame": timing_single_frame,
        "artifact": artifact_info,
        "val_predictions": pred_rows,
        "fitted_estimator": est,
    }


# ==============================================================================
# 3. TRÍCH XUẤT MẪU TRAIN THẬT THU GỌN CHO PHẦN CHUẨN BỊ GIẢI TAY (KHÔNG VAL/TEST)
# ==============================================================================


def build_real_train_manual_subsets(
    vocab_ds: VocabularyDataset,
    alpha_ds: AlphabetDataset,
) -> dict[str, Any]:
    """Trích tập con thu gọn từ dữ liệu Train thật của cả hai luồng cho kế hoạch giải tay Phase 06.

    - Tuyệt đối chỉ lấy từ Train (không Val/Test, không dữ liệu giả).
    - Chọn 3 lớp, 2 mẫu Train thật/lớp (6 mẫu huấn luyện) + 1 mẫu Train thật riêng làm điểm truy vấn minh họa.
    - Ghi rõ nguồn clip ID, signer, frame index (Alphabet), tên/chỉ số 3 đặc trưng thực và scaler thu gọn minh họa.
    """
    # --- Vocabulary: chọn 3 lớp đầu (id 0, 1, 2) và 3 đặc trưng động học có phương sai rõ trên tập con ---
    v_class_ids = [0, 1, 2]
    v_train_rows = []
    v_query_row = None
    for cid in v_class_ids:
        idxs = np.where((vocab_ds.train_y == cid) & vocab_ds.train_valid_mask)[0]
        # Lấy 2 mẫu đầu làm tập học minh họa; lớp 0 lấy thêm mẫu thứ 3 làm mẫu truy vấn minh họa
        for idx in idxs[:2]:
            v_train_rows.append(int(idx))
        if cid == 0 and len(idxs) >= 3:
            v_query_row = int(idxs[2])

    # Chọn 3 chỉ số đặc trưng có tên dễ hiểu và phương sai dương trên tập con
    v_all_idx = v_train_rows + ([v_query_row] if v_query_row is not None else [])
    v_sub_full = vocab_ds.train_X[v_train_rows]
    v_stds = np.std(v_sub_full, axis=0)
    # Ưu tiên 3 đặc trưng không bằng 0 và đa dạng (tọa độ / vận tốc / tỷ lệ hiện diện)
    v_nonzero = [int(i) for i in np.argsort(-v_stds) if v_stds[i] > 1e-4]
    v_feat_indices = v_nonzero[:3]
    v_feat_names = [vocab_ds.feature_names[i] for i in v_feat_indices]

    v_X_raw = vocab_ds.train_X[v_train_rows][:, v_feat_indices].astype(np.float64)
    v_mean = np.mean(v_X_raw, axis=0)
    v_std = np.std(v_X_raw, axis=0)
    v_X_z = (v_X_raw - v_mean) / v_std

    vocab_samples = []
    for pos, idx in enumerate(v_train_rows):
        cid = int(vocab_ds.train_y[idx])
        vocab_samples.append(
            {
                "role": "manual_train_sample",
                "split": "train",
                "video_id": str(vocab_ds.train_video_ids[idx]),
                "signer_id": int(vocab_ds.train_signer_ids[idx]),
                "label_id": cid,
                "label_name": vocab_ds.class_names[cid],
                "raw_features_rounded_4dp": [round(float(x), 4) for x in v_X_raw[pos]],
                "subset_zscore_rounded_4dp": [round(float(x), 4) for x in v_X_z[pos]],
            }
        )
    if v_query_row is not None:
        q_raw = vocab_ds.train_X[v_query_row, v_feat_indices].astype(np.float64)
        q_z = (q_raw - v_mean) / v_std
        vocab_samples.append(
            {
                "role": "manual_query_demo_from_train",
                "split": "train",
                "video_id": str(vocab_ds.train_video_ids[v_query_row]),
                "signer_id": int(vocab_ds.train_signer_ids[v_query_row]),
                "label_id": int(vocab_ds.train_y[v_query_row]),
                "label_name": vocab_ds.class_names[int(vocab_ds.train_y[v_query_row])],
                "raw_features_rounded_4dp": [round(float(x), 4) for x in q_raw],
                "subset_zscore_rounded_4dp": [round(float(x), 4) for x in q_z],
            }
        )

    # --- Alphabet: chọn 3 lớp đầu (A=0, B=1, C=2), slot-0 medoid frame thật của 2 clip Train/lớp ---
    a_class_ids = [0, 1, 2]
    a_train_rows = []
    a_query_row = None
    for cid in a_class_ids:
        idxs = np.where((alpha_ds.train_y_clip == cid) & alpha_ds.train_clip_valid_mask)[0]
        for idx in idxs[:2]:
            a_train_rows.append(int(idx))
        if cid == 0 and len(idxs) >= 3:
            a_query_row = int(idxs[2])

    # Lấy slot 0 hợp lệ của từng clip
    def _first_valid_slot(clip_i: int) -> int:
        return int(np.where(alpha_ds.train_frame_valid_mask[clip_i])[0][0])

    a_slots = {idx: _first_valid_slot(idx) for idx in a_train_rows + ([a_query_row] if a_query_row is not None else [])}
    a_sub_full = np.asarray([alpha_ds.train_features_3d[i, a_slots[i]] for i in a_train_rows], dtype=np.float64)
    a_stds = np.std(a_sub_full, axis=0)
    a_nonzero = [int(i) for i in np.argsort(-a_stds) if a_stds[i] > 1e-4]
    a_feat_indices = a_nonzero[:3]
    a_feat_names = [alpha_ds.feature_names[i] for i in a_feat_indices]

    a_X_raw = a_sub_full[:, a_feat_indices]
    a_mean = np.mean(a_X_raw, axis=0)
    a_std = np.std(a_X_raw, axis=0)
    a_X_z = (a_X_raw - a_mean) / a_std

    alpha_samples = []
    for pos, idx in enumerate(a_train_rows):
        cid = int(alpha_ds.train_y_clip[idx])
        slot = a_slots[idx]
        alpha_samples.append(
            {
                "role": "manual_train_sample",
                "split": "train",
                "clip_id": str(alpha_ds.train_clip_ids[idx]),
                "signer_group": str(alpha_ds.train_signer_groups[idx]),
                "slot_index": int(slot),
                "selected_video_frame_index": int(alpha_ds.train_selected_frame_indices[idx, slot]),
                "label_id": cid,
                "label_name": alpha_ds.class_names[cid],
                "raw_features_rounded_4dp": [round(float(x), 4) for x in a_X_raw[pos]],
                "subset_zscore_rounded_4dp": [round(float(x), 4) for x in a_X_z[pos]],
            }
        )
    if a_query_row is not None:
        q_slot = a_slots[a_query_row]
        q_raw = alpha_ds.train_features_3d[a_query_row, q_slot, a_feat_indices].astype(np.float64)
        q_z = (q_raw - a_mean) / a_std
        alpha_samples.append(
            {
                "role": "manual_query_demo_from_train",
                "split": "train",
                "clip_id": str(alpha_ds.train_clip_ids[a_query_row]),
                "signer_group": str(alpha_ds.train_signer_groups[a_query_row]),
                "slot_index": int(q_slot),
                "selected_video_frame_index": int(alpha_ds.train_selected_frame_indices[a_query_row, q_slot]),
                "label_id": int(alpha_ds.train_y_clip[a_query_row]),
                "label_name": alpha_ds.class_names[int(alpha_ds.train_y_clip[a_query_row])],
                "raw_features_rounded_4dp": [round(float(x), 4) for x in q_raw],
                "subset_zscore_rounded_4dp": [round(float(x), 4) for x in q_z],
            }
        )

    return {
        "policy": "Dữ liệu Train thật thu gọn (tuyệt đối không dùng Val/Test, không dựng dữ liệu giả). Phép chuẩn hóa z-score dưới đây chỉ là scaler minh họa trên tập con 6 mẫu, KHÔNG phải scaler huấn luyện đầy đủ hay production. Ví dụ giải tay chính thức sẽ hoàn thiện ở Phase 06 đúng theo thuật toán cuối được chốt cho từng luồng.",
        "vocabulary_demo_subset": {
            "source_split": "effective_train",
            "selected_classes": [vocab_ds.class_names[c] for c in v_class_ids],
            "feature_indices": v_feat_indices,
            "feature_names": v_feat_names,
            "subset_demo_scaler_mean_4dp": [round(float(x), 4) for x in v_mean],
            "subset_demo_scaler_std_4dp": [round(float(x), 4) for x in v_std],
            "samples": vocab_samples,
        },
        "alphabet_demo_subset": {
            "source_split": "effective_train",
            "selected_classes": [alpha_ds.class_names[c] for c in a_class_ids],
            "feature_indices": a_feat_indices,
            "feature_names": a_feat_names,
            "subset_demo_scaler_mean_4dp": [round(float(x), 4) for x in a_mean],
            "subset_demo_scaler_std_4dp": [round(float(x), 4) for x in a_std],
            "samples": alpha_samples,
        },
    }
