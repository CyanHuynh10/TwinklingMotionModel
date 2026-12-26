"""Các hàm tính chỉ số đánh giá clip-level (end-to-end & conditional) cho Phase 05.

Đảm bảo:
- Mọi clip đủ điều kiện đều nằm trong mẫu số end-to-end (không âm thầm loại bỏ).
- Clip abstain/fail (nhãn dự đoán = -1) không bao giờ được tính là dự đoán đúng,
  làm giảm Recall/F1 của lớp thật tương ứng (không thêm lớp -1 vào trung bình Macro K lớp).
- Tách bạch rõ giữa chỉ số end-to-end, chỉ số conditional (trên clip valid) và độ phủ phát hiện.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ABSTAIN_LABEL_ID = -1


def compute_clip_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Tính đầy đủ chỉ số end-to-end, conditional, per-class và ma trận nhầm lẫn kèm cột ABSTAIN."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    valid_arr = np.asarray(valid_mask, dtype=bool)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    if not (len(y_true_arr) == len(y_pred_arr) == len(valid_arr)):
        raise ValueError("y_true, y_pred và valid_mask phải có cùng số phần tử.")

    n_total = int(len(y_true_arr))
    n_valid = int(np.sum(valid_arr))
    n_abstain = int(np.sum(y_pred_arr == ABSTAIN_LABEL_ID))
    if np.any((~valid_arr) & (y_pred_arr != ABSTAIN_LABEL_ID)):
        raise ValueError("Mọi clip có valid_mask=False bắt buộc phải dự đoán ABSTAIN (-1).")

    # Tự tính độc lập TP/FP/FN cho từng lớp k trong 0..K-1 (abstain chỉ tạo FN, không tạo TP)
    per_class: list[dict[str, Any]] = []
    cm_with_abstain = np.zeros((num_classes, num_classes + 1), dtype=np.int64)

    for yt, yp in zip(y_true_arr, y_pred_arr):
        if yp == ABSTAIN_LABEL_ID:
            cm_with_abstain[int(yt), num_classes] += 1
        else:
            cm_with_abstain[int(yt), int(yp)] += 1

    f1_list = []
    prec_list = []
    rec_list = []
    supports = []

    for k in labels:
        tp = int(np.sum((y_true_arr == k) & (y_pred_arr == k)))
        fp = int(np.sum((y_true_arr != k) & (y_pred_arr == k)))
        fn = int(np.sum((y_true_arr == k) & (y_pred_arr != k)))
        support = int(np.sum(y_true_arr == k))
        valid_support = int(np.sum((y_true_arr == k) & valid_arr))
        abstain_k = int(np.sum((y_true_arr == k) & (y_pred_arr == ABSTAIN_LABEL_ID)))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)
        supports.append(support)

        per_class.append(
            {
                "label_id": int(k),
                "label_name": str(class_names[k]),
                "support_total": support,
                "support_valid": valid_support,
                "abstain_count": abstain_k,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )

    e2e_macro_f1 = float(np.mean(f1_list))
    e2e_macro_precision = float(np.mean(prec_list))
    e2e_macro_recall = float(np.mean(rec_list))
    e2e_weighted_f1 = (
        float(np.sum(np.asarray(f1_list) * np.asarray(supports)) / np.sum(supports))
        if np.sum(supports) > 0
        else 0.0
    )
    e2e_accuracy = float(np.mean(y_true_arr == y_pred_arr)) if n_total > 0 else 0.0

    # Đối chiếu chéo với scikit-learn để đảm bảo công thức khớp tuyệt đối
    sk_e2e_macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0))
    sk_e2e_weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0))
    sk_e2e_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    if abs(e2e_macro_f1 - sk_e2e_macro_f1) > 1e-9 or abs(e2e_accuracy - sk_e2e_acc) > 1e-9:
        raise RuntimeError(
            f"Sai lệch đối chiếu công thức e2e metrics: manual={e2e_macro_f1:.12f}, sklearn={sk_e2e_macro_f1:.12f}"
        )

    # Chỉ số conditional chỉ tính trên tập clip hợp lệ và trên các lớp có mặt trong tập hợp lệ
    if n_valid > 0:
        yt_v = y_true_arr[valid_arr]
        yp_v = y_pred_arr[valid_arr]
        present_labels = sorted(int(x) for x in np.unique(yt_v))
        cond_macro_f1 = float(f1_score(yt_v, yp_v, labels=present_labels, average="macro", zero_division=0))
        cond_weighted_f1 = float(f1_score(yt_v, yp_v, labels=present_labels, average="weighted", zero_division=0))
        cond_macro_precision = float(
            precision_score(yt_v, yp_v, labels=present_labels, average="macro", zero_division=0)
        )
        cond_macro_recall = float(recall_score(yt_v, yp_v, labels=present_labels, average="macro", zero_division=0))
        cond_accuracy = float(accuracy_score(yt_v, yp_v))
    else:
        present_labels = []
        cond_macro_f1 = 0.0
        cond_weighted_f1 = 0.0
        cond_macro_precision = 0.0
        cond_macro_recall = 0.0
        cond_accuracy = 0.0

    missing_valid_classes = [str(class_names[k]) for k in labels if k not in set(present_labels)]

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_abstain": n_abstain,
        "detection_coverage": float(n_valid / n_total) if n_total > 0 else 0.0,
        "abstain_rate": float(n_abstain / n_total) if n_total > 0 else 0.0,
        "num_classes_total": num_classes,
        "e2e_macro_f1": e2e_macro_f1,
        "e2e_weighted_f1": e2e_weighted_f1,
        "e2e_macro_precision": e2e_macro_precision,
        "e2e_macro_recall": e2e_macro_recall,
        "e2e_accuracy": e2e_accuracy,
        "sklearn_parity_max_diff": float(
            max(
                abs(e2e_macro_f1 - sk_e2e_macro_f1),
                abs(e2e_weighted_f1 - sk_e2e_weighted_f1),
                abs(e2e_accuracy - sk_e2e_acc),
            )
        ),
        "cond_n_clips": n_valid,
        "cond_n_present_classes": len(present_labels),
        "cond_missing_classes": missing_valid_classes,
        "cond_macro_f1": cond_macro_f1,
        "cond_weighted_f1": cond_weighted_f1,
        "cond_macro_precision": cond_macro_precision,
        "cond_macro_recall": cond_macro_recall,
        "cond_accuracy": cond_accuracy,
        "per_class": per_class,
        "confusion_matrix_with_abstain": cm_with_abstain.tolist(),
    }


def align_predict_proba(
    estimator: Any,
    X: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Căn chỉnh ma trận xác suất predict_proba theo đúng thứ tự nhãn cố định 0..K-1."""
    raw_proba = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    est_classes = np.asarray(estimator.classes_, dtype=np.int64)
    if raw_proba.shape[1] == num_classes and np.array_equal(est_classes, np.arange(num_classes)):
        return raw_proba
    aligned = np.zeros((raw_proba.shape[0], num_classes), dtype=np.float64)
    for col_idx, cls_id in enumerate(est_classes):
        if 0 <= int(cls_id) < num_classes:
            aligned[:, int(cls_id)] = raw_proba[:, col_idx]
    return aligned


def aggregate_alphabet_clip_predictions(
    estimator: Any,
    features_tensor: np.ndarray,
    frame_valid_mask: np.ndarray,
    clip_valid_mask: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dự đoán từng khung 119d hợp lệ và gom về cấp clip bằng trung bình xác suất.

    Trả về:
    - y_pred_clip: shape (N,), giá trị 0..K-1 hoặc ABSTAIN_LABEL_ID (-1) nếu clip có 0 frame hợp lệ.
    - clip_proba: shape (N, K), trung bình xác suất qua các frame hợp lệ (0.0 nếu abstain).
    - clip_max_conf: shape (N,), xác suất cực đại chưa hiệu chỉnh (NaN nếu abstain).
    """
    n_clips = int(features_tensor.shape[0])
    y_pred_clip = np.full(n_clips, ABSTAIN_LABEL_ID, dtype=np.int64)
    clip_proba = np.zeros((n_clips, num_classes), dtype=np.float64)
    clip_max_conf = np.full(n_clips, np.nan, dtype=np.float64)

    mask_2d = np.asarray(frame_valid_mask, dtype=bool)
    clip_idx_flat, _ = np.where(mask_2d)
    if len(clip_idx_flat) > 0:
        X_flat = features_tensor[mask_2d]
        frame_proba = align_predict_proba(estimator, X_flat, num_classes)
        # Cộng dồn và chia đúng số frame hợp lệ của từng clip
        counts = np.zeros(n_clips, dtype=np.int64)
        np.add.at(clip_proba, clip_idx_flat, frame_proba)
        np.add.at(counts, clip_idx_flat, 1)

        for i in range(n_clips):
            if counts[i] > 0:
                if not bool(clip_valid_mask[i]):
                    raise ValueError(f"Mâu thuẫn mask ở clip index {i}: có frame hợp lệ nhưng clip_valid_mask=False.")
                clip_proba[i] /= float(counts[i])
                y_pred_clip[i] = int(np.argmax(clip_proba[i]))
                clip_max_conf[i] = float(np.max(clip_proba[i]))
            else:
                if bool(clip_valid_mask[i]):
                    raise ValueError(f"Mâu thuẫn mask ở clip index {i}: 0 frame hợp lệ nhưng clip_valid_mask=True.")

    return y_pred_clip, clip_proba, clip_max_conf
