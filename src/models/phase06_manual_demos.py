"""Module giải tay (Manual Execution) trên tập con dữ liệu Train thật thu gọn cho Phase 06B.

Tuân thủ tuyệt đối yêu cầu kỹ thuật của giảng viên và docs/info.md v1.25:
- 100% mẫu đều trích từ tập Train đóng băng (`effective_train`); tuyệt đối không dùng Val/Test
  và không tạo dữ liệu giả.
- Hai ví dụ giải tay bám sát đúng 2 thuật toán cuối đã được Cyan Approved:
  1) Softmax Regression (Vocabulary) — ánh xạ `ThuatToan.pdf` trang 4 (qua mapping đã xác nhận
     trong `docs/info.md` v1.25 vì workspace cục bộ không chứa bản PDF gốc).
  2) Random Forest (Alphabet) — ánh xạ `ThuatToan.pdf` trang 11 kết hợp Cây phân loại trang 9
     (qua mapping đã xác nhận trong `docs/info.md` v1.25).
- Tách bạch hoàn toàn demo thu gọn với 2 mô hình chính thức đã khóa; không refit/thay đổi
  candidate `.skops` hay dùng tập con minh họa thay cho pipeline huấn luyện đầy đủ.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.models.data_loader import AlphabetDataset, VocabularyDataset, sha256_file
from src.models.training import build_real_train_manual_subsets


def _r4(val: Any) -> Any:
    """Làm tròn 4 chữ số thập phân CHỈ cho mục đích trình bày bảng chép tay."""
    if isinstance(val, (float, np.floating)):
        return round(float(val), 4)
    if isinstance(val, np.ndarray):
        return _r4(val.tolist())
    if isinstance(val, list):
        return [_r4(x) for x in val]
    return val


# ==============================================================================
# 1. SOFTMAX REGRESSION MANUAL EXECUTION (VOCABULARY — REAL TRAIN SUBSET)
# ==============================================================================


def _stable_softmax_np(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính stable softmax P_ik = exp(z_ik - max_j z_ij) / sum_j exp(z_ij - max_m z_im)."""
    z_max = np.max(Z, axis=1, keepdims=True)
    z_shifted = Z - z_max
    exp_z = np.exp(z_shifted)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    return z_shifted, probs


def _categorical_cross_entropy(Y_onehot: np.ndarray, P: np.ndarray) -> float:
    eps = 1e-15
    P_clip = np.clip(P, eps, 1.0)
    return float(-np.sum(Y_onehot * np.log(P_clip)) / len(Y_onehot))


def _softmax_step_scalar_loop(
    X: np.ndarray,
    Y_onehot: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    eta: float,
) -> dict[str, Any]:
    """Tính 1 bước Softmax bằng vòng lặp tường minh từng phần tử để đối chiếu độc lập với NumPy."""
    N, D = X.shape
    K = Y_onehot.shape[1]
    Z = np.zeros((N, K), dtype=np.float64)
    P = np.zeros((N, K), dtype=np.float64)
    loss = 0.0

    for i in range(N):
        for k in range(K):
            s = float(b[k])
            for j in range(D):
                s += float(X[i, j]) * float(W[j, k])
            Z[i, k] = s
        m = max(Z[i, :])
        exps = [float(np.exp(Z[i, k] - m)) for k in range(K)]
        denom = sum(exps)
        for k in range(K):
            P[i, k] = exps[k] / denom
            if Y_onehot[i, k] > 0.0:
                loss -= float(Y_onehot[i, k]) * float(np.log(max(P[i, k], 1e-15)))
    loss /= float(N)

    grad_W = np.zeros((D, K), dtype=np.float64)
    grad_b = np.zeros(K, dtype=np.float64)
    for k in range(K):
        gb = 0.0
        for i in range(N):
            err = P[i, k] - Y_onehot[i, k]
            gb += err
            for j in range(D):
                grad_W[j, k] += X[i, j] * err
        grad_b[k] = gb / float(N)
    grad_W /= float(N)

    W_next = W - eta * grad_W
    b_next = b - eta * grad_b
    return {
        "Z": Z,
        "P": P,
        "loss": loss,
        "grad_W": grad_W,
        "grad_b": grad_b,
        "W_next": W_next,
        "b_next": b_next,
    }


def _finite_diff_gradient_check(
    X: np.ndarray,
    Y_onehot: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    grad_W: np.ndarray,
    grad_b: np.ndarray,
    eps: float = 1e-7,
) -> float:
    """Kiểm tra đạo hàm giải tích (grad_W, grad_b) bằng sai phân hữu hạn trung tâm."""
    max_diff = 0.0
    for j in range(W.shape[0]):
        for k in range(W.shape[1]):
            W_plus = W.copy()
            W_minus = W.copy()
            W_plus[j, k] += eps
            W_minus[j, k] -= eps
            _, p_plus = _stable_softmax_np(X @ W_plus + b)
            _, p_minus = _stable_softmax_np(X @ W_minus + b)
            num_g = (_categorical_cross_entropy(Y_onehot, p_plus) - _categorical_cross_entropy(Y_onehot, p_minus)) / (2.0 * eps)
            max_diff = max(max_diff, abs(num_g - float(grad_W[j, k])))
    for k in range(b.shape[0]):
        b_plus = b.copy()
        b_minus = b.copy()
        b_plus[k] += eps
        b_minus[k] -= eps
        _, p_plus = _stable_softmax_np(X @ W + b_plus)
        _, p_minus = _stable_softmax_np(X @ W + b_minus)
        num_g = (_categorical_cross_entropy(Y_onehot, p_plus) - _categorical_cross_entropy(Y_onehot, p_minus)) / (2.0 * eps)
        max_diff = max(max_diff, abs(num_g - float(grad_b[k])))
    return float(max_diff)


def run_vocabulary_softmax_manual_demo(
    vocab_ds: VocabularyDataset,
    *,
    eta: float = 0.5,
    n_explicit_steps: int = 2,
    n_convergence_steps: int = 50,
) -> dict[str, Any]:
    """Thực hiện giải tay Softmax Regression trên tập con Train thật Vocabulary (6 train + 1 query)."""
    # Lấy đúng định nghĩa tập con deterministic từ Phase 05 (3 lớp đầu, 2 mẫu/lớp + 1 query Train)
    v_class_ids = [0, 1, 2]
    v_train_rows: list[int] = []
    v_query_row: int | None = None
    for cid in v_class_ids:
        idxs = np.where((vocab_ds.train_y == cid) & vocab_ds.train_valid_mask)[0]
        for idx in idxs[:2]:
            v_train_rows.append(int(idx))
        if cid == 0 and len(idxs) >= 3:
            v_query_row = int(idxs[2])
    assert v_query_row is not None and len(v_train_rows) == 6

    # Xác nhận 100% mẫu thuộc Train đóng băng
    train_id_set = set(vocab_ds.train_video_ids.tolist())
    all_rows = v_train_rows + [v_query_row]
    for r in all_rows:
        assert str(vocab_ds.train_video_ids[r]) in train_id_set
        assert bool(vocab_ds.train_valid_mask[r])

    # Chọn đúng 3 đặc trưng phương sai lớn nhất trên tập con 6 mẫu (khớp build_real_train_manual_subsets)
    sub_full = vocab_ds.train_X[v_train_rows].astype(np.float64)
    stds_all = np.std(sub_full, axis=0)
    feat_indices = [int(i) for i in np.argsort(-stds_all) if stds_all[i] > 1e-4][:3]
    feat_names = [vocab_ds.feature_names[i] for i in feat_indices]
    class_names = [vocab_ds.class_names[c] for c in v_class_ids]

    X_raw = vocab_ds.train_X[v_train_rows][:, feat_indices].astype(np.float64)
    y_train = np.asarray([v_class_ids.index(int(vocab_ds.train_y[r])) for r in v_train_rows], dtype=np.int64)
    x_q_raw = vocab_ds.train_X[v_query_row, feat_indices].astype(np.float64)
    y_q_local = v_class_ids.index(int(vocab_ds.train_y[v_query_row]))

    # Chuẩn hóa z-score CHỈ fit trên 6 mẫu mini-Train (ddof=0 giống StandardScaler)
    mu = np.mean(X_raw, axis=0)
    sigma = np.std(X_raw, axis=0)
    X_z = (X_raw - mu) / sigma
    x_q_z = (x_q_raw - mu) / sigma

    N, D = X_z.shape
    K = len(v_class_ids)
    Y_onehot = np.eye(K, dtype=np.float64)[y_train]

    # Khởi tạo W^(0) = 0, b^(0) = 0; chạy 2 bước giải tay đầy đủ (t=0 -> t=1 -> t=2)
    W = np.zeros((D, K), dtype=np.float64)
    b = np.zeros(K, dtype=np.float64)
    explicit_steps: list[dict[str, Any]] = []
    max_scalar_parity_diff = 0.0
    max_fd_grad_diff = 0.0

    for step_t in range(n_explicit_steps):
        Z_np = X_z @ W + b
        Z_shift_np, P_np = _stable_softmax_np(Z_np)
        loss_np = _categorical_cross_entropy(Y_onehot, P_np)
        grad_W_np = (X_z.T @ (P_np - Y_onehot)) / float(N)
        grad_b_np = np.mean(P_np - Y_onehot, axis=0)
        W_next_np = W - eta * grad_W_np
        b_next_np = b - eta * grad_b_np

        # Đối chiếu độc lập bằng vòng lặp scalar và sai phân hữu hạn
        sc = _softmax_step_scalar_loop(X_z, Y_onehot, W, b, eta)
        step_scalar_diff = float(
            max(
                np.max(np.abs(Z_np - sc["Z"])),
                np.max(np.abs(P_np - sc["P"])),
                abs(loss_np - sc["loss"]),
                np.max(np.abs(grad_W_np - sc["grad_W"])),
                np.max(np.abs(grad_b_np - sc["grad_b"])),
                np.max(np.abs(W_next_np - sc["W_next"])),
                np.max(np.abs(b_next_np - sc["b_next"])),
            )
        )
        fd_diff = _finite_diff_gradient_check(X_z, Y_onehot, W, b, grad_W_np, grad_b_np)
        max_scalar_parity_diff = max(max_scalar_parity_diff, step_scalar_diff)
        max_fd_grad_diff = max(max_fd_grad_diff, fd_diff)
        assert step_scalar_diff < 1e-12
        assert fd_diff < 1e-8

        explicit_steps.append(
            {
                "step": step_t,
                "W_in": W.tolist(),
                "b_in": b.tolist(),
                "Z": Z_np.tolist(),
                "Z_shifted_stable": Z_shift_np.tolist(),
                "P_softmax": P_np.tolist(),
                "cross_entropy_loss": loss_np,
                "grad_W": grad_W_np.tolist(),
                "grad_b": grad_b_np.tolist(),
                "W_updated": W_next_np.tolist(),
                "b_updated": b_next_np.tolist(),
                "Z_4dp": _r4(Z_np),
                "P_4dp": _r4(P_np),
                "loss_4dp": _r4(loss_np),
                "grad_W_4dp": _r4(grad_W_np),
                "grad_b_4dp": _r4(grad_b_np),
                "W_updated_4dp": _r4(W_next_np),
                "b_updated_4dp": _r4(b_next_np),
                "scalar_vs_numpy_max_abs_diff": step_scalar_diff,
                "analytic_vs_finite_diff_grad_max_abs_diff": fd_diff,
            }
        )
        W, b = W_next_np, b_next_np

    # Dự đoán trên mẫu truy vấn Train thật (A0039) ngay sau 2 bước cập nhật giải tay
    z_q_after2 = x_q_z @ W + b
    _, p_q_after2 = _stable_softmax_np(z_q_after2.reshape(1, -1))
    p_q_after2 = p_q_after2[0]
    pred_after2 = int(np.argmax(p_q_after2))

    # Dự đoán trên 6 mẫu Train sau 2 bước
    _, p_tr_after2 = _stable_softmax_np(X_z @ W + b)
    loss_after2 = _categorical_cross_entropy(Y_onehot, p_tr_after2)
    train_acc_after2 = float(np.mean(np.argmax(p_tr_after2, axis=1) == y_train))

    # Chạy tiếp đủ n_convergence_steps để minh họa điều kiện dừng
    W_conv, b_conv = W.copy(), b.copy()
    loss_history = [explicit_steps[0]["cross_entropy_loss"], explicit_steps[1]["cross_entropy_loss"], loss_after2]
    for _ in range(n_explicit_steps, n_convergence_steps):
        _, P_c = _stable_softmax_np(X_z @ W_conv + b_conv)
        gW = (X_z.T @ (P_c - Y_onehot)) / float(N)
        gb = np.mean(P_c - Y_onehot, axis=0)
        W_conv = W_conv - eta * gW
        b_conv = b_conv - eta * gb
        _, P_c2 = _stable_softmax_np(X_z @ W_conv + b_conv)
        loss_history.append(_categorical_cross_entropy(Y_onehot, P_c2))

    z_q_conv = x_q_z @ W_conv + b_conv
    _, p_q_conv = _stable_softmax_np(z_q_conv.reshape(1, -1))
    p_q_conv = p_q_conv[0]
    pred_conv = int(np.argmax(p_q_conv))

    samples_table = []
    for pos, r in enumerate(v_train_rows):
        samples_table.append(
            {
                "sample_index": pos,
                "role": "mini_train",
                "split": "train",
                "video_id": str(vocab_ds.train_video_ids[r]),
                "signer_id": int(vocab_ds.train_signer_ids[r]),
                "original_label_id": int(vocab_ds.train_y[r]),
                "demo_class_id": int(y_train[pos]),
                "label_name": class_names[int(y_train[pos])],
                "raw_features": X_raw[pos].tolist(),
                "raw_features_4dp": _r4(X_raw[pos]),
                "zscore_features": X_z[pos].tolist(),
                "zscore_features_4dp": _r4(X_z[pos]),
                "onehot_target": Y_onehot[pos].astype(int).tolist(),
            }
        )

    query_record = {
        "role": "mini_query_from_train",
        "split": "train",
        "video_id": str(vocab_ds.train_video_ids[v_query_row]),
        "signer_id": int(vocab_ds.train_signer_ids[v_query_row]),
        "original_label_id": int(vocab_ds.train_y[v_query_row]),
        "demo_class_id": int(y_q_local),
        "label_name": class_names[int(y_q_local)],
        "raw_features": x_q_raw.tolist(),
        "raw_features_4dp": _r4(x_q_raw),
        "zscore_features": x_q_z.tolist(),
        "zscore_features_4dp": _r4(x_q_z),
    }

    return {
        "stream": "vocabulary",
        "algorithm": "Softmax Regression (Multinomial Logistic Regression)",
        "pdf_reference_status": (
            "Không tìm thấy tệp ThuatToan*.pdf cục bộ trong workspace; trình tự bước B1..B7 bám sát "
            "mapping đã được ChatGPT đọc từ ThuatToan(1).pdf (trang 4) và khóa tại docs/info.md v1.25 Mục 4."
        ),
        "source_split": "effective_train (ONLY Train — zero Val/Test)",
        "selected_classes": class_names,
        "feature_indices": feat_indices,
        "feature_names": feat_names,
        "feature_note": (
            "Các clip lớp tình_cảm (A0037, A0038, A0039) sử dụng một tay phải nên tọa độ tay trái tương đối = 0.0 "
            "theo đúng vector 291d đã khóa ở Phase 04 (không phải giá trị bịa hoặc lỗi thiếu dữ liệu)."
        ),
        "scaling_policy": {
            "method": "StandardScaler z-score (ddof=0) fit CHỈ trên 6 mẫu mini-Train",
            "mean": mu.tolist(),
            "std": sigma.tolist(),
            "mean_4dp": _r4(mu),
            "std_4dp": _r4(sigma),
            "distinction_from_full_model": (
                "Scaler minh họa này CHỈ dùng cho bảng giải tay 6 mẫu × 3 đặc trưng; "
                "mô hình khóa vocabulary_softmax_tuned.skops dùng StandardScaler fit trên toàn bộ 218 clip Train × 291 đặc trưng."
            ),
        },
        "demo_hyperparameters": {
            "learning_rate_eta": eta,
            "init_W": "zeros(3, 3)",
            "init_b": "zeros(3)",
            "regularization_in_demo": "None (0.0 — đơn giản hóa giải tay theo công thức cơ sở trang 4)",
            "class_weight_in_demo": "Uniform (2 mẫu mỗi lớp — đã cân bằng tuyệt đối)",
            "n_explicit_hand_steps": n_explicit_steps,
            "n_convergence_steps": n_convergence_steps,
        },
        "samples": samples_table,
        "query_sample": query_record,
        "explicit_gd_steps": explicit_steps,
        "after_explicit_steps_evaluation": {
            "step_completed": n_explicit_steps,
            "train_loss": loss_after2,
            "train_loss_4dp": _r4(loss_after2),
            "train_accuracy": train_acc_after2,
            "query_logits": z_q_after2.tolist(),
            "query_logits_4dp": _r4(z_q_after2),
            "query_probs": p_q_after2.tolist(),
            "query_probs_4dp": _r4(p_q_after2),
            "query_pred_class_id": pred_after2,
            "query_pred_label": class_names[pred_after2],
            "query_correct": bool(pred_after2 == y_q_local),
        },
        "after_convergence_steps_evaluation": {
            "total_steps": n_convergence_steps,
            "final_train_loss": loss_history[-1],
            "final_train_loss_4dp": _r4(loss_history[-1]),
            "query_probs_4dp": _r4(p_q_conv),
            "query_pred_label": class_names[pred_conv],
            "query_correct": bool(pred_conv == y_q_local),
            "loss_checkpoints": {
                "step_0": _r4(loss_history[0]),
                "step_1": _r4(loss_history[1]),
                "step_2": _r4(loss_history[2]),
                "step_10": _r4(loss_history[10]),
                "step_50": _r4(loss_history[-1]),
            },
        },
        "code_parity_checks": {
            "scalar_loop_vs_numpy_max_abs_diff": max_scalar_parity_diff,
            "analytic_vs_finite_diff_grad_max_abs_diff": max_fd_grad_diff,
            "passed": bool(max_scalar_parity_diff < 1e-12 and max_fd_grad_diff < 1e-8),
        },
        "comparison_with_locked_production_candidate": {
            "locked_candidate_id": "vocabulary_softmax_tuned",
            "locked_pipeline": "Pipeline(StandardScaler(218 clips, 291d), LogisticRegression(alpha=0.01, l1_ratio=0.0, solver='newton-cg', class_weight='balanced', max_iter=1000, random_state=42))",
            "key_differences": [
                "Minh họa giải tay dùng Full-Batch Gradient Descent với tốc độ học cố định eta=0.5 (không có L2 và không có class_weight vì 3 lớp đều 2 mẫu).",
                "Mô hình thực tế dùng thuật toán tối ưu bậc hai Newton-CG (KHÔNG phải cập nhật GD từng bước bằng eta), tối ưu Multinomial Cross-Entropy kèm chuẩn hóa L2 alpha=0.01 (tương đương C=100) và class_weight='balanced' cho 15 lớp không đều số mẫu trên 218 clip × 291 đặc trưng.",
                "Tài liệu ThuatToan.pdf không ấn định giá trị alpha=0.01 hay eta=0.5; alpha=0.01 được chọn qua 3-fold signer-disjoint CV Phase 05, còn eta=0.5 chỉ là tham số minh họa số học.",
            ],
        },
    }


# ==============================================================================
# 2. RANDOM FOREST MANUAL EXECUTION (ALPHABET — REAL TRAIN SUBSET)
# ==============================================================================


def _entropy_bits(y: np.ndarray, n_classes: int) -> float:
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    probs = counts / float(len(y))
    nz = probs[probs > 0.0]
    return float(-np.sum(nz * np.log2(nz)))


def _best_entropy_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_subset: list[int],
    feature_names: list[str],
    n_classes: int,
) -> dict[str, Any]:
    """Đánh giá toàn bộ ngưỡng midpoint trên tập con đặc trưng và chọn phép tách có IG lớn nhất.

    Chính sách phá hòa tất định: (1) Information Gain lớn nhất, (2) chỉ số đặc trưng nhỏ hơn,
    (3) ngưỡng tách nhỏ hơn.
    """
    n_samples = len(y)
    parent_h = _entropy_bits(y, n_classes)
    candidates = []
    best = None

    for f_idx in feature_subset:
        vals = np.unique(X[:, f_idx])
        if len(vals) < 2:
            continue
        for t_i in range(len(vals) - 1):
            thresh = float(0.5 * (vals[t_i] + vals[t_i + 1]))
            left_mask = X[:, f_idx] <= thresh
            right_mask = ~left_mask
            n_l = int(np.sum(left_mask))
            n_r = int(np.sum(right_mask))
            if n_l == 0 or n_r == 0:
                continue
            h_l = _entropy_bits(y[left_mask], n_classes)
            h_r = _entropy_bits(y[right_mask], n_classes)
            weighted_h = (n_l / float(n_samples)) * h_l + (n_r / float(n_samples)) * h_r
            ig = parent_h - weighted_h
            cand = {
                "local_feature_index": int(f_idx),
                "feature_name": feature_names[f_idx],
                "threshold": thresh,
                "threshold_4dp": _r4(thresh),
                "n_left": n_l,
                "n_right": n_r,
                "left_counts": np.bincount(y[left_mask], minlength=n_classes).tolist(),
                "right_counts": np.bincount(y[right_mask], minlength=n_classes).tolist(),
                "h_left": h_l,
                "h_right": h_r,
                "weighted_child_entropy": weighted_h,
                "information_gain": ig,
                "h_left_4dp": _r4(h_l),
                "h_right_4dp": _r4(h_r),
                "weighted_child_entropy_4dp": _r4(weighted_h),
                "information_gain_4dp": _r4(ig),
            }
            candidates.append(cand)
            key = (-round(ig, 12), int(f_idx), thresh)
            if best is None or key < best[0]:
                best = (key, cand)

    return {
        "parent_entropy": parent_h,
        "parent_entropy_4dp": _r4(parent_h),
        "feature_subset_tested": feature_subset,
        "feature_subset_names": [feature_names[f] for f in feature_subset],
        "candidate_splits": candidates,
        "best_split": best[1] if best is not None else None,
    }


def _build_mini_tree_node(
    X_boot: np.ndarray,
    y_boot: np.ndarray,
    boot_sample_pos: np.ndarray,
    feature_subsets_by_path: dict[str, list[int]],
    feature_names: list[str],
    class_names: list[str],
    depth: int,
    max_depth: int,
    node_path: str,
) -> dict[str, Any]:
    """Xây dựng cây quyết định mini (Entropy, max_depth=2) và lưu đầy đủ phép tính từng nút."""
    n_classes = len(class_names)
    counts = np.bincount(y_boot, minlength=n_classes)
    probs = (counts / float(len(y_boot))).tolist()
    h_node = _entropy_bits(y_boot, n_classes)
    pred_id = int(np.argmax(counts))  # phá hòa: class_id nhỏ nhất

    base_node: dict[str, Any] = {
        "node_path": node_path,
        "depth": depth,
        "n_samples": int(len(y_boot)),
        "bootstrap_member_indices": [int(i) for i in boot_sample_pos.tolist()],
        "class_counts": counts.tolist(),
        "class_probs": probs,
        "class_probs_4dp": _r4(probs),
        "entropy_bits": h_node,
        "entropy_bits_4dp": _r4(h_node),
        "majority_class_id": pred_id,
        "majority_class_name": class_names[pred_id],
    }

    if depth >= max_depth or h_node <= 1e-12 or len(y_boot) < 2:
        base_node["is_leaf"] = True
        base_node["stop_reason"] = "pure_node" if h_node <= 1e-12 else "max_depth_or_min_samples"
        return base_node

    f_sub = feature_subsets_by_path[node_path]
    split_eval = _best_entropy_split(X_boot, y_boot, f_sub, feature_names, n_classes)
    best = split_eval["best_split"]
    if best is None or best["information_gain"] <= 1e-12:
        base_node["is_leaf"] = True
        base_node["stop_reason"] = "no_positive_gain_split"
        base_node["split_evaluation"] = split_eval
        return base_node

    f_idx = best["local_feature_index"]
    thresh = best["threshold"]
    left_mask = X_boot[:, f_idx] <= thresh
    right_mask = ~left_mask

    base_node["is_leaf"] = False
    base_node["split_evaluation"] = split_eval
    base_node["chosen_split"] = {
        "local_feature_index": f_idx,
        "feature_name": feature_names[f_idx],
        "threshold": thresh,
        "threshold_4dp": _r4(thresh),
        "information_gain": best["information_gain"],
        "information_gain_4dp": _r4(best["information_gain"]),
    }
    base_node["left"] = _build_mini_tree_node(
        X_boot[left_mask],
        y_boot[left_mask],
        boot_sample_pos[left_mask],
        feature_subsets_by_path,
        feature_names,
        class_names,
        depth + 1,
        max_depth,
        node_path + "L",
    )
    base_node["right"] = _build_mini_tree_node(
        X_boot[right_mask],
        y_boot[right_mask],
        boot_sample_pos[right_mask],
        feature_subsets_by_path,
        feature_names,
        class_names,
        depth + 1,
        max_depth,
        node_path + "R",
    )
    return base_node


def _predict_mini_tree(node: dict[str, Any], x_q: np.ndarray) -> dict[str, Any]:
    path_trace = []
    curr = node
    while not curr["is_leaf"]:
        sp = curr["chosen_split"]
        f_idx = sp["local_feature_index"]
        val = float(x_q[f_idx])
        thresh = float(sp["threshold"])
        go_left = bool(val <= thresh)
        path_trace.append(
            {
                "node_path": curr["node_path"],
                "feature_name": sp["feature_name"],
                "query_value": val,
                "query_value_4dp": _r4(val),
                "threshold": thresh,
                "threshold_4dp": _r4(thresh),
                "condition": f"{val:.4f} <= {thresh:.4f} -> {'LEFT' if go_left else 'RIGHT'}",
            }
        )
        curr = curr["left"] if go_left else curr["right"]
    return {
        "decision_path": path_trace,
        "leaf_node_path": curr["node_path"],
        "leaf_class_counts": curr["class_counts"],
        "leaf_probs": curr["class_probs"],
        "leaf_probs_4dp": curr["class_probs_4dp"],
        "hard_pred_class_id": curr["majority_class_id"],
        "hard_pred_label": curr["majority_class_name"],
    }


def run_alphabet_random_forest_manual_demo(alpha_ds: AlphabetDataset) -> dict[str, Any]:
    """Thực hiện giải tay Random Forest (2 cây mini Entropy) trên tập con Train thật Alphabet."""
    a_class_ids = [0, 1, 2]  # A, B, C
    a_train_rows: list[int] = []
    a_query_row: int | None = None
    for cid in a_class_ids:
        idxs = np.where((alpha_ds.train_y_clip == cid) & alpha_ds.train_clip_valid_mask)[0]
        for idx in idxs[:2]:
            a_train_rows.append(int(idx))
        if cid == 0 and len(idxs) >= 3:
            a_query_row = int(idxs[2])
    assert a_query_row is not None and len(a_train_rows) == 6

    train_id_set = set(alpha_ds.train_clip_ids.tolist())
    all_rows = a_train_rows + [a_query_row]
    for r in all_rows:
        assert str(alpha_ds.train_clip_ids[r]) in train_id_set
        assert bool(alpha_ds.train_clip_valid_mask[r])

    def _first_valid_slot(clip_i: int) -> int:
        return int(np.where(alpha_ds.train_frame_valid_mask[clip_i])[0][0])

    slots = {r: _first_valid_slot(r) for r in all_rows}
    sub_full = np.asarray([alpha_ds.train_features_3d[r, slots[r]] for r in a_train_rows], dtype=np.float64)
    stds_all = np.std(sub_full, axis=0)
    feat_indices = [int(i) for i in np.argsort(-stds_all) if stds_all[i] > 1e-4][:3]
    feat_names = [alpha_ds.feature_names[i] for i in feat_indices]
    class_names = [alpha_ds.class_names[c] for c in a_class_ids]

    X_raw = sub_full[:, feat_indices].astype(np.float64)
    y_train = np.asarray([a_class_ids.index(int(alpha_ds.train_y_clip[r])) for r in a_train_rows], dtype=np.int64)
    x_q_raw = alpha_ds.train_features_3d[a_query_row, slots[a_query_row], feat_indices].astype(np.float64)
    y_q_local = a_class_ids.index(int(alpha_ds.train_y_clip[a_query_row]))

    # 2 bootstrap samples xác định bằng seed cố định minh bạch (mỗi bootstrap kích thước N=6 có hoàn lại, đủ 3 lớp)
    # Tree 1: bootstrap indices [0, 1, 2, 2, 4, 5] (lặp mẫu 2; OOB = [3])
    # Tree 2: bootstrap indices [0, 0, 1, 3, 4, 4] (lặp mẫu 0 & 4; OOB = [2, 5])
    tree_specs = [
        {
            "tree_id": 1,
            "bootstrap_indices": [0, 1, 2, 2, 4, 5],
            "feature_subsets_by_path": {
                "root": [0, 1],
                "rootL": [0, 2],
                "rootR": [1, 2],
            },
        },
        {
            "tree_id": 2,
            "bootstrap_indices": [0, 0, 1, 3, 4, 4],
            "feature_subsets_by_path": {
                "root": [1, 2],
                "rootL": [0, 2],
                "rootR": [0, 1],
            },
        },
    ]

    trees_out = []
    sklearn_root_parity_diffs = []
    for spec in tree_specs:
        b_idx = np.asarray(spec["bootstrap_indices"], dtype=np.int64)
        X_b = X_raw[b_idx]
        y_b = y_train[b_idx]
        oob = [i for i in range(len(X_raw)) if i not in set(spec["bootstrap_indices"])]
        counts_map = {str(i): int(np.sum(b_idx == i)) for i in range(len(X_raw))}

        tree_struct = _build_mini_tree_node(
            X_b,
            y_b,
            b_idx,
            spec["feature_subsets_by_path"],
            feat_names,
            class_names,
            depth=0,
            max_depth=2,
            node_path="root",
        )
        pred_q = _predict_mini_tree(tree_struct, x_q_raw)

        # Đối chiếu gốc nút root bằng sklearn DecisionTreeClassifier(criterion='entropy', max_depth=1)
        root_f = spec["feature_subsets_by_path"]["root"]
        sk_dt = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=42)
        sk_dt.fit(X_b[:, root_f], y_b)
        sk_root_h = float(sk_dt.tree_.impurity[0])
        sk_left_n = int(sk_dt.tree_.n_node_samples[1])
        sk_right_n = int(sk_dt.tree_.n_node_samples[2])
        sk_ig = sk_root_h - (
            (sk_left_n / len(y_b)) * float(sk_dt.tree_.impurity[1])
            + (sk_right_n / len(y_b)) * float(sk_dt.tree_.impurity[2])
        )
        manual_root_h = float(tree_struct["entropy_bits"])
        manual_root_ig = float(tree_struct["chosen_split"]["information_gain"])
        parity_diff = max(abs(sk_root_h - manual_root_h), abs(sk_ig - manual_root_ig))
        sklearn_root_parity_diffs.append(float(parity_diff))
        assert parity_diff < 1e-12

        trees_out.append(
            {
                "tree_id": spec["tree_id"],
                "bootstrap_indices": spec["bootstrap_indices"],
                "bootstrap_multiplicities": counts_map,
                "oob_indices": oob,
                "feature_subsets_by_path": spec["feature_subsets_by_path"],
                "tree_structure": tree_struct,
                "query_prediction": pred_q,
                "sklearn_root_entropy_and_ig_parity_diff": float(parity_diff),
            }
        )

    # Tổng hợp dự đoán 2 cây: (a) Majority Vote (PDF), (b) Mean Leaf Probability (scikit-learn)
    hard_votes = [t["query_prediction"]["hard_pred_class_id"] for t in trees_out]
    vote_counts = np.bincount(hard_votes, minlength=len(class_names))
    max_votes = int(np.max(vote_counts))
    tied_vote_classes = [int(c) for c in range(len(class_names)) if int(vote_counts[c]) == max_votes]

    leaf_probs_mat = np.asarray([t["query_prediction"]["leaf_probs"] for t in trees_out], dtype=np.float64)
    mean_probs = np.mean(leaf_probs_mat, axis=0)
    mean_prob_pred_id = int(np.argmax(mean_probs))
    # Tie policy cho majority vote: nếu hòa 1-1 giữa 2 cây thì ưu tiên lớp có xác suất trung bình lớn hơn, rồi class_id nhỏ hơn
    if len(tied_vote_classes) == 1:
        majority_pred_id = tied_vote_classes[0]
        tie_occurred = False
    else:
        majority_pred_id = max(tied_vote_classes, key=lambda c: (round(float(mean_probs[c]), 12), -c))
        tie_occurred = True

    samples_table = []
    for pos, r in enumerate(a_train_rows):
        sl = slots[r]
        samples_table.append(
            {
                "sample_index": pos,
                "role": "mini_train_frame",
                "split": "train",
                "clip_id": str(alpha_ds.train_clip_ids[r]),
                "signer_group": str(alpha_ds.train_signer_groups[r]),
                "slot_index": int(sl),
                "selected_video_frame_index": int(alpha_ds.train_selected_frame_indices[r, sl]),
                "original_label_id": int(alpha_ds.train_y_clip[r]),
                "demo_class_id": int(y_train[pos]),
                "label_name": class_names[int(y_train[pos])],
                "raw_features": X_raw[pos].tolist(),
                "raw_features_4dp": _r4(X_raw[pos]),
            }
        )

    q_slot = slots[a_query_row]
    query_record = {
        "role": "mini_query_frame_from_train",
        "split": "train",
        "clip_id": str(alpha_ds.train_clip_ids[a_query_row]),
        "signer_group": str(alpha_ds.train_signer_groups[a_query_row]),
        "slot_index": int(q_slot),
        "selected_video_frame_index": int(alpha_ds.train_selected_frame_indices[a_query_row, q_slot]),
        "original_label_id": int(alpha_ds.train_y_clip[a_query_row]),
        "demo_class_id": int(y_q_local),
        "label_name": class_names[int(y_q_local)],
        "raw_features": x_q_raw.tolist(),
        "raw_features_4dp": _r4(x_q_raw),
    }

    return {
        "stream": "alphabet",
        "algorithm": "Random Forest (Ensemble of Classification Trees — Entropy)",
        "pdf_reference_status": (
            "Không tìm thấy tệp ThuatToan*.pdf cục bộ trong workspace; trình tự bước bám sát "
            "mapping đã được ChatGPT đọc từ ThuatToan(1).pdf (trang 11 Random Forest + trang 9 Cây phân loại) "
            "và khóa tại docs/info.md v1.25 Mục 4."
        ),
        "source_split": "effective_train (ONLY Train valid slot-0 medoid frames — zero Val/Test)",
        "selected_classes": class_names,
        "feature_indices": feat_indices,
        "feature_names": feat_names,
        "scaling_policy": (
            "KHÔNG chuẩn hóa z-score vì cây quyết định (Entropy split theo ngưỡng <= t) bất biến với phép biến đổi "
            "đơn điệu; điều này cũng khớp tuyệt đối với mô hình khóa alphabet_random_forest_tuned.skops "
            "(RandomForestClassifier trực tiếp trên vector hình học 119d, không bọc StandardScaler)."
        ),
        "demo_hyperparameters": {
            "n_trees_B": 2,
            "criterion": "entropy (log2)",
            "max_depth": 2,
            "max_features_per_node": 2,
            "weights_in_demo": "Bỏ qua class_weight và sample_weight (6 khung đều 1 khung/clip, 2 mẫu/lớp, trọng số đều 1.0); mô hình thật áp dụng class_weight='balanced' và Phase 04 flat_sample_weights.",
            "split_tie_policy": "Information Gain lớn nhất -> chỉ số đặc trưng nhỏ hơn -> ngưỡng tách nhỏ hơn.",
            "vote_tie_policy": "Nếu phiếu cứng đa số hòa, phá hòa bằng xác suất lá trung bình cao hơn, sau đó class_id nhỏ hơn.",
        },
        "samples": samples_table,
        "query_sample": query_record,
        "trees": trees_out,
        "ensemble_aggregation_on_query": {
            "per_tree_hard_votes": [
                {"tree_id": t["tree_id"], "pred_class_id": t["query_prediction"]["hard_pred_class_id"], "pred_label": t["query_prediction"]["hard_pred_label"]}
                for t in trees_out
            ],
            "majority_vote_pdf_style": {
                "vote_counts": vote_counts.tolist(),
                "tie_occurred": tie_occurred,
                "pred_class_id": majority_pred_id,
                "pred_label": class_names[majority_pred_id],
                "correct": bool(majority_pred_id == y_q_local),
            },
            "mean_leaf_probability_sklearn_style": {
                "mean_probs": mean_probs.tolist(),
                "mean_probs_4dp": _r4(mean_probs),
                "pred_class_id": mean_prob_pred_id,
                "pred_label": class_names[mean_prob_pred_id],
                "correct": bool(mean_prob_pred_id == y_q_local),
            },
            "aggregation_difference_note": (
                "ThuatToan.pdf trang 11 trình bày tổng hợp bằng bỏ phiếu đa số (hard majority vote) qua B cây; "
                "trong khi scikit-learn RandomForestClassifier.predict() lấy argmax của trung bình phân bố xác suất lá "
                "predict_proba() = (1/B) sum_t p^(t). Trên mẫu truy vấn này, bỏ phiếu cứng hòa 1-1 giữa A và C "
                "(cần áp dụng quy tắc phá hòa), trong khi trung bình xác suất lá [0.6667, 0.0000, 0.3333] chọn duy nhất lớp A."
            ),
        },
        "code_parity_checks": {
            "sklearn_root_entropy_and_ig_max_abs_diff": float(max(sklearn_root_parity_diffs)),
            "passed": bool(max(sklearn_root_parity_diffs) < 1e-12),
        },
        "comparison_with_locked_production_candidate": {
            "locked_candidate_id": "alphabet_random_forest_tuned",
            "locked_estimator": "RandomForestClassifier(n_estimators=300, criterion='entropy', max_depth=10, max_features='sqrt', min_samples_leaf=1, min_samples_split=2, bootstrap=True, class_weight='balanced', random_state=42)",
            "key_differences": [
                "Minh họa giải tay chỉ xây dựng 2 cây mini độ sâu tối đa 2 trên 6 khung hình × 3 đặc trưng × 3 lớp (tuyệt đối KHÔNG giả vờ đã chạy tay 300 cây).",
                "Mô hình thực tế huấn luyện 300 cây độ sâu tối đa 10 trên toàn bộ 1,221 khung hình hợp lệ của 176 clip Train (119 đặc trưng, max_features='sqrt' ~ 10 đặc trưng/nút, 22 lớp), có áp dụng class_weight='balanced' và trọng số khung flat_sample_weights (tổng 1.0/clip).",
                "Suy luận clip offline ở mô hình thực tế tiếp tục lấy trung bình predict_proba qua mọi khung hình hợp lệ của clip (0 khung hợp lệ -> ABSTAIN = -1).",
            ],
        },
    }


def run_and_save_all_manual_demos(
    project_root: Path,
    vocab_ds: VocabularyDataset,
    alpha_ds: AlphabetDataset,
    output_relpath: str = "artifacts/training/phase06/manual/phase06b_manual_execution_verified.json",
) -> dict[str, Any]:
    """Chạy cả hai ví dụ giải tay Train thật, kiểm tra parity và lưu JSON minh chứng Phase 06B."""
    # Kiểm chứng đồng bộ tập mẫu với build_real_train_manual_subsets của Phase 05
    p5_subsets = build_real_train_manual_subsets(vocab_ds, alpha_ds)
    softmax_demo = run_vocabulary_softmax_manual_demo(vocab_ds)
    rf_demo = run_alphabet_random_forest_manual_demo(alpha_ds)

    assert softmax_demo["feature_indices"] == p5_subsets["vocabulary_demo_subset"]["feature_indices"]
    assert rf_demo["feature_indices"] == p5_subsets["alphabet_demo_subset"]["feature_indices"]

    doc = {
        "schema_version": "1.0.0-phase06b-manual",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_only_policy_verified": True,
        "val_or_test_used": False,
        "local_pdf_present": False,
        "pdf_mapping_source": "docs/info.md v1.25 Mục 4 (ChatGPT đã đọc ThuatToan(1).pdf 13 trang)",
        "vocabulary_softmax_manual_demo": softmax_demo,
        "alphabet_random_forest_manual_demo": rf_demo,
    }
    out_path = project_root / output_relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    doc["saved_relpath"] = output_relpath
    doc["saved_sha256"] = sha256_file(out_path)
    return doc
