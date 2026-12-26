"""Bộ nạp an toàn (fail-closed) và hàm suy luận hợp đồng cho 2 gói xuất local Phase 07.

Nguyên tắc an toàn & toàn vẹn:
1. Kiểm tra path-safety (chỉ cho phép tệp tương đối nằm trong thư mục gói, chặn `..` và symlink escape).
2. Xác minh đầy đủ SHA-256 mọi tệp khai báo trong `manifest.json` trước khi nạp mô hình.
3. Nạp `.skops` tuyệt đối chỉ bằng allowlist kiểu (`SKOPS_ALLOWED_TYPES`), chặn hoàn toàn pickle/joblib
   tùy ý hoặc kiểu lạ; đối chiếu đúng kiến trúc (`Pipeline(StandardScaler, LogisticRegression)` cho
   Vocabulary và `RandomForestClassifier` trực tiếp KHÔNG StandardScaler cho Alphabet), số chiều
   `n_features_in_`, danh sách `classes_` và siêu tham số khóa.
4. Tái sử dụng trực tiếp implementation trích đặc trưng đóng băng Phase 04 (`vector_projection`,
   `alphabet_runtime_contract`), không viết lại pipeline lệch chuẩn và không thêm scaler/threshold mới.
5. Trả đầu ra an toàn với mã từ chối chuẩn `-1` / `"Chưa xác định"` cho mọi ca thiếu dữ liệu/không thấy tay,
   và fail-closed (`ValueError` / `PackageIntegrityError`) với đầu vào hỏng, sai chiều, NaN/Inf hoặc sai hướng lật.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np
import skops.io as sio

from src.features.alphabet_runtime_contract import (
    ALPHABET_FEATURE_DIM,
    extract_alphabet_features_from_landmarks,
    extract_alphabet_features_from_rgb_frame,
)
from src.features.runtime_contract import IDX_LEFT_HAND_START, IDX_RIGHT_HAND_END, POINT_ORDER_50
from src.features.vector_projection import (
    project_recognition_artifact_to_vector,
    project_sequence_to_vector,
)
from src.models.metrics import ABSTAIN_LABEL_ID
from src.models.training import SKOPS_ALLOWED_TYPES

UNKNOWN_DISPLAY_LABEL = "Chưa xác định"
EXPERIMENTAL_DISCLAIMER = (
    "Mô hình ở mức thử nghiệm đồ án học máy; xác suất predict_proba chưa được hiệu chỉnh "
    "(uncalibrated), không chứng nhận độ chính xác VSL chuyên gia và chưa phải bản sản xuất."
)


class PackageIntegrityError(RuntimeError):
    """Lỗi fail-closed khi manifest, checksum, đường dẫn hoặc cấu trúc mô hình trong gói xuất không hợp lệ."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_resolve_inside_package(package_dir: Path, relpath: str) -> Path:
    """Xác thực đường dẫn tương đối nằm chặt bên trong `package_dir`, chặn traversal và symlink escape."""
    if not isinstance(relpath, str) or not relpath.strip():
        raise PackageIntegrityError("Đường dẫn tương đối trong manifest trống hoặc không hợp lệ.")
    if "\\" in relpath:
        raise PackageIntegrityError(f"Đường dẫn manifest phải dùng chuẩn POSIX '/': {relpath}")
    posix = PurePosixPath(relpath)
    if posix.is_absolute() or ".." in posix.parts or any(part in ("", ".") for part in posix.parts):
        raise PackageIntegrityError(f"Phát hiện path traversal hoặc đường dẫn không hợp lệ: {relpath}")

    root_resolved = package_dir.resolve()
    candidate = root_resolved.joinpath(*posix.parts)
    # Kiểm tra từng thành phần không phải symlink dẫn ra ngoài gói
    cur = root_resolved
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            raise PackageIntegrityError(f"Không cho phép symlink trong gói xuất: {relpath}")

    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PackageIntegrityError(f"Đường dẫn thoát ra ngoài thư mục gói: {relpath}") from exc
    if not resolved.is_file():
        raise PackageIntegrityError(f"Thiếu tệp khai báo trong manifest: {relpath}")
    return resolved


def verify_package_manifest(package_dir: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    """Đọc và xác minh toàn bộ checksum + path-safety của `manifest.json` trong một gói xuất."""
    pkg_root = Path(package_dir).resolve()
    manifest_path = pkg_root / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise PackageIntegrityError(f"Không tìm thấy manifest.json hợp lệ tại: {pkg_root.name}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackageIntegrityError(f"manifest.json bị hỏng hoặc không phải UTF-8 JSON: {exc}") from exc

    if not isinstance(manifest, dict):
        raise PackageIntegrityError("manifest.json phải là JSON object.")

    for req_key in (
        "schema_version",
        "stream",
        "package_version",
        "model",
        "deliverables",
        "files",
    ):
        if req_key not in manifest:
            raise PackageIntegrityError(f"manifest.json thiếu khóa bắt buộc: {req_key}")

    files_list = manifest["files"]
    if not isinstance(files_list, list) or not files_list:
        raise PackageIntegrityError("manifest.json.files phải là danh sách không rỗng.")

    verified_paths: dict[str, Path] = {}
    seen_rels: set[str] = set()
    for entry in files_list:
        if not isinstance(entry, dict):
            raise PackageIntegrityError("Mỗi phần tử trong manifest.files phải là object.")
        rel = entry.get("relpath")
        exp_sha = entry.get("sha256")
        exp_size = entry.get("size_bytes")
        if not isinstance(rel, str) or not isinstance(exp_sha, str) or not isinstance(exp_size, int):
            raise PackageIntegrityError(f"Bản ghi tệp trong manifest thiếu metadata chuẩn: {entry}")
        if rel in seen_rels:
            raise PackageIntegrityError(f"Trùng đường dẫn trong manifest.files: {rel}")
        seen_rels.add(rel)

        resolved = _safe_resolve_inside_package(pkg_root, rel)
        actual_size = int(resolved.stat().st_size)
        if actual_size != exp_size:
            raise PackageIntegrityError(
                f"Sai kích thước tệp '{rel}': thực tế={actual_size} B != manifest={exp_size} B"
            )
        actual_sha = _sha256_file(resolved)
        if actual_sha != exp_sha:
            raise PackageIntegrityError(
                f"Sai SHA-256 tệp '{rel}': thực tế={actual_sha} != manifest={exp_sha}"
            )
        verified_paths[rel] = resolved

    # Xác minh model chính nằm trong danh sách tệp đã kiểm tra checksum
    model_meta = manifest["model"]
    model_rel = model_meta.get("relpath")
    if model_rel not in verified_paths:
        raise PackageIntegrityError(f"Tệp model '{model_rel}' không có trong danh sách files đã băm.")
    model_entry = next(f for f in files_list if f["relpath"] == model_rel)
    if model_entry["sha256"] != model_meta.get("sha256"):
        raise PackageIntegrityError("SHA-256 trong manifest.model không khớp với manifest.files.")

    return manifest, verified_paths


def _safe_load_skops_model(model_path: Path, model_meta: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Nạp tệp `.skops` với kiểm tra untrusted types nghiêm ngặt theo allowlist Phase 05."""
    if model_path.suffix.lower() != ".skops":
        raise PackageIntegrityError(f"Chỉ chấp nhận định dạng .skops an toàn, nhận: {model_path.name}")

    try:
        untrusted = sorted(set(sio.get_untrusted_types(file=model_path)))
    except Exception as exc:
        raise PackageIntegrityError(f"Tệp .skops bị hỏng hoặc không hợp lệ: {exc}") from exc

    disallowed = [t for t in untrusted if t not in SKOPS_ALLOWED_TYPES]
    if disallowed:
        raise PackageIntegrityError(f"Từ chối nạp .skops chứa kiểu ngoài allowlist: {disallowed}")

    expected_untrusted = model_meta.get("expected_untrusted_types")
    if expected_untrusted is not None and sorted(expected_untrusted) != untrusted:
        raise PackageIntegrityError(
            f"Danh sách kiểu skops thực tế {untrusted} không khớp manifest {sorted(expected_untrusted)}."
        )

    estimator = sio.load(model_path, trusted=untrusted)
    return estimator, untrusted


def _validate_estimator_contract(
    estimator: Any,
    model_meta: Mapping[str, Any],
    expected_num_classes: int,
    expected_feature_dim: int,
) -> None:
    """Đối chiếu kiến trúc, số chiều, lớp đầu ra và siêu tham số của estimator đã nạp."""
    est_class = type(estimator).__name__
    if est_class != model_meta.get("expected_estimator_class"):
        raise PackageIntegrityError(
            f"Kiểu estimator thực tế '{est_class}' != kỳ vọng '{model_meta.get('expected_estimator_class')}'."
        )

    n_feat = getattr(estimator, "n_features_in_", None)
    if n_feat != expected_feature_dim:
        raise PackageIntegrityError(f"n_features_in_={n_feat} != kỳ vọng {expected_feature_dim}.")

    classes = getattr(estimator, "classes_", None)
    expected_classes = list(range(expected_num_classes))
    if classes is None or [int(c) for c in classes] != expected_classes:
        raise PackageIntegrityError(f"estimator.classes_ không khớp 0..{expected_num_classes - 1}.")

    uses_scaler = bool(model_meta.get("uses_standard_scaler"))
    if uses_scaler:
        if not hasattr(estimator, "named_steps"):
            raise PackageIntegrityError("Mô hình yêu cầu Pipeline chứa StandardScaler nhưng không có named_steps.")
        steps = list(estimator.named_steps.keys())
        if steps != model_meta.get("expected_pipeline_steps"):
            raise PackageIntegrityError(f"Pipeline steps {steps} != {model_meta.get('expected_pipeline_steps')}.")
        scaler = estimator.named_steps["scaler"]
        clf = estimator.named_steps["clf"]
        if type(scaler).__name__ != "StandardScaler":
            raise PackageIntegrityError(f"Bước scaler phải là StandardScaler, nhận {type(scaler).__name__}.")
        exp_seen = model_meta.get("expected_scaler_n_samples_seen")
        if exp_seen is not None and int(round(float(scaler.n_samples_seen_))) != int(exp_seen):
            raise PackageIntegrityError(
                f"scaler.n_samples_seen_={scaler.n_samples_seen_} != kỳ vọng {exp_seen}."
            )
    else:
        if hasattr(estimator, "named_steps"):
            raise PackageIntegrityError("Mô hình Alphabet không được phép bọc StandardScaler/Pipeline.")
        clf = estimator

    if type(clf).__name__ != model_meta.get("expected_clf_class"):
        raise PackageIntegrityError(
            f"Classifier '{type(clf).__name__}' != kỳ vọng '{model_meta.get('expected_clf_class')}'."
        )

    actual_params = clf.get_params()
    for k, exp_v in dict(model_meta.get("expected_params", {})).items():
        if actual_params.get(k) != exp_v:
            raise PackageIntegrityError(
                f"Siêu tham số '{k}' sai lệch: thực tế={actual_params.get(k)!r} != kỳ vọng={exp_v!r}."
            )


def _align_proba_single(estimator: Any, vec_2d: np.ndarray, num_classes: int) -> np.ndarray:
    raw = np.asarray(estimator.predict_proba(vec_2d), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] != vec_2d.shape[0]:
        raise PackageIntegrityError(f"predict_proba trả shape bất thường: {raw.shape}")
    out = np.zeros((vec_2d.shape[0], num_classes), dtype=np.float64)
    for col_idx, cls_id in enumerate(estimator.classes_):
        out[:, int(cls_id)] = raw[:, col_idx]
    if not np.all(np.isfinite(out)):
        raise PackageIntegrityError("predict_proba sinh giá trị không hữu hạn (NaN/Inf).")
    return out


@dataclass(frozen=True)
class SafePredictionResult:
    """Kết quả suy luận an toàn theo hợp đồng Phase 07 (không hiệu chỉnh xác suất, không tự đặt ngưỡng mới)."""

    stream: str
    status: str  # "ok" | "abstain_insufficient_data" | "no_hand" | "invalid_geometry"
    is_valid: bool
    class_id: int  # 0..C-1 hoặc -1 khi abstain
    label: str | None  # Nhãn chuẩn UTF-8 NFC hoặc None khi abstain
    display_label: str  # Nhãn hiển thị UI hoặc "Chưa xác định"
    top1_raw_score: float | None  # Max raw probability (chưa hiệu chỉnh) hoặc None khi abstain
    raw_probability_vector: list[float] | None  # Vector độ dài C (chưa hiệu chỉnh) hoặc None khi abstain
    probabilities_calibrated: bool
    confidence_threshold_applied: float | None
    abstain_code: int
    reason: str | None
    metadata: dict[str, Any]
    experimental_disclaimer: str


class VocabularyExportedModel:
    """Trình nạp & suy luận an toàn cho gói xuất local Vocabulary (15 lớp, 291d, StandardScaler+Softmax)."""

    def __init__(
        self,
        package_dir: Path,
        manifest: dict[str, Any],
        estimator: Any,
        label_mapping: dict[str, Any],
        feature_config: dict[str, Any],
        trusted_types: list[str],
    ) -> None:
        self.package_dir = Path(package_dir).resolve()
        self.manifest = manifest
        self.estimator = estimator
        self.label_mapping = label_mapping
        self.feature_config = feature_config
        self.trusted_types = list(trusted_types)
        self.classes: tuple[str, ...] = tuple(
            unicodedata.normalize("NFC", str(c)) for c in label_mapping["classes"]
        )
        self.display_labels: dict[int, str] = {
            int(item["class_id"]): str(item["display_label"])
            for item in label_mapping["ui_display_taxonomy"]
        }
        self.num_classes = len(self.classes)
        self.feature_dim = int(feature_config["parameters"]["vector_dim"])
        self.target_frames = int(feature_config["parameters"]["target_frames"])
        self.point_count = int(feature_config["parameters"]["point_count"])
        self.min_valid_hand_frames = int(feature_config["parameters"]["min_valid_hand_frames"])

    def _abstain(self, reason: str, metadata: dict[str, Any] | None = None) -> SafePredictionResult:
        return SafePredictionResult(
            stream="vocabulary",
            status="abstain_insufficient_data",
            is_valid=False,
            class_id=ABSTAIN_LABEL_ID,
            label=None,
            display_label=UNKNOWN_DISPLAY_LABEL,
            top1_raw_score=None,
            raw_probability_vector=None,
            probabilities_calibrated=False,
            confidence_threshold_applied=None,
            abstain_code=ABSTAIN_LABEL_ID,
            reason=reason,
            metadata=dict(metadata or {}),
            experimental_disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    def predict_feature_vector(
        self,
        feature_vector: np.ndarray | Sequence[float],
        *,
        valid: bool = True,
        reason_if_invalid: str = "insufficient_valid_hand_frames",
        extra_metadata: dict[str, Any] | None = None,
    ) -> SafePredictionResult:
        """Dự đoán trực tiếp từ vector động học 291 chiều float32 đã chiếu theo Phase 04."""
        if not valid:
            return self._abstain(reason_if_invalid, extra_metadata)

        arr = np.asarray(feature_vector, dtype=np.float32)
        if arr.ndim != 1 or arr.shape != (self.feature_dim,):
            raise ValueError(f"Vocabulary feature_vector phải có shape ({self.feature_dim},), nhận {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Vocabulary feature_vector chứa giá trị NaN hoặc Inf.")

        proba = _align_proba_single(self.estimator, arr.reshape(1, -1), self.num_classes)[0]
        pred_id = int(np.argmax(proba))
        return SafePredictionResult(
            stream="vocabulary",
            status="ok",
            is_valid=True,
            class_id=pred_id,
            label=self.classes[pred_id],
            display_label=self.display_labels[pred_id],
            top1_raw_score=float(proba[pred_id]),
            raw_probability_vector=[float(v) for v in proba],
            probabilities_calibrated=False,
            confidence_threshold_applied=None,
            abstain_code=ABSTAIN_LABEL_ID,
            reason=None,
            metadata=dict(extra_metadata or {}),
            experimental_disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    def predict_feature_batch(
        self,
        X: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dự đoán theo lô trên ma trận (N, 291) kèm mask hợp lệ tùy chọn; trả `(pred_ids, proba_Nx15)`."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.feature_dim:
            raise ValueError(f"X phải có shape (N, {self.feature_dim}), nhận {arr.shape}.")
        n = arr.shape[0]
        if valid_mask is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != (n,):
                raise ValueError(f"valid_mask phải có shape ({n},), nhận {mask.shape}.")

        if np.any(mask) and not np.all(np.isfinite(arr[mask])):
            raise ValueError("Ma trận đầu vào Vocabulary chứa NaN/Inf tại mẫu hợp lệ.")

        preds = np.full(n, ABSTAIN_LABEL_ID, dtype=np.int32)
        probas = np.zeros((n, self.num_classes), dtype=np.float64)
        if np.any(mask):
            valid_proba = _align_proba_single(self.estimator, arr[mask], self.num_classes)
            probas[mask] = valid_proba
            preds[mask] = np.argmax(valid_proba, axis=1).astype(np.int32)
        return preds, probas

    def predict_trajectory(
        self,
        trajectory: np.ndarray,
        valid_mask: np.ndarray,
    ) -> SafePredictionResult:
        """Dự đoán từ chuỗi chuẩn hóa `(32, 50, 2)` + `valid_mask (32, 50)` tái sử dụng Phase 04."""
        traj = np.asarray(trajectory, dtype=np.float32)
        msk = np.asarray(valid_mask)
        if msk.dtype != np.bool_:
            raise ValueError(f"valid_mask phải có dtype bool, nhận {msk.dtype}.")
        if traj.shape != (self.target_frames, self.point_count, 2):
            raise ValueError(
                f"trajectory phải có shape ({self.target_frames}, {self.point_count}, 2), nhận {traj.shape}."
            )
        if msk.shape != (self.target_frames, self.point_count):
            raise ValueError(
                f"valid_mask phải có shape ({self.target_frames}, {self.point_count}), nhận {msk.shape}."
            )
        if np.any(msk) and not np.all(np.isfinite(traj[msk])):
            raise ValueError("trajectory chứa tọa độ NaN/Inf tại vị trí có valid_mask=True.")

        valid_hand_frames = int(
            np.sum(np.any(msk[:, IDX_LEFT_HAND_START:IDX_RIGHT_HAND_END], axis=1))
        )
        if valid_hand_frames < self.min_valid_hand_frames:
            return self._abstain(
                "insufficient_valid_hand_frames",
                {
                    "valid_hand_frames": valid_hand_frames,
                    "min_valid_hand_frames": self.min_valid_hand_frames,
                },
            )

        vec = project_sequence_to_vector(traj, msk)
        return self.predict_feature_vector(
            vec,
            valid=True,
            extra_metadata={
                "valid_hand_frames": valid_hand_frames,
                "min_valid_hand_frames": self.min_valid_hand_frames,
            },
        )

    def predict_recognition_artifact(self, artifact_payload: Mapping[str, Any]) -> SafePredictionResult:
        """Cầu nối trực tiếp từ payload JSON `RecognitionInput`/artifact chuẩn TwinklingMotion."""
        if not isinstance(artifact_payload, Mapping):
            raise ValueError("artifact_payload phải là mapping/dict hợp lệ.")
        point_order = artifact_payload.get("point_order")
        if point_order is not None and tuple(point_order) != POINT_ORDER_50:
            raise ValueError("point_order trong artifact không khớp POINT_ORDER_50.")

        norm = artifact_payload.get("normalized")
        if not isinstance(norm, Mapping):
            raise ValueError("artifact_payload thiếu khóa 'normalized'.")

        status = norm.get("status", artifact_payload.get("status"))
        if status == "insufficient_data":
            return self._abstain("artifact_status_insufficient_data", {"artifact_status": status})

        shape = norm.get("shape")
        if list(shape or []) != [self.target_frames, self.point_count, 2]:
            raise ValueError(f"normalized.shape phải là [32, 50, 2], nhận {shape}.")

        points_raw = norm.get("points")
        mask_raw = norm.get("mask")
        if (
            not isinstance(points_raw, list)
            or not isinstance(mask_raw, list)
            or len(points_raw) != self.target_frames
            or len(mask_raw) != self.target_frames
        ):
            raise ValueError("normalized.points hoặc normalized.mask sai độ dài T=32.")

        traj = np.zeros((self.target_frames, self.point_count, 2), dtype=np.float32)
        msk = np.zeros((self.target_frames, self.point_count), dtype=bool)
        for t_idx in range(self.target_frames):
            row_p = points_raw[t_idx]
            row_m = mask_raw[t_idx]
            if len(row_p) != self.point_count or len(row_m) != self.point_count:
                raise ValueError(f"Khung {t_idx} sai số điểm (kỳ vọng 50).")
            for p_idx in range(self.point_count):
                present = row_m[p_idx]
                if not isinstance(present, bool):
                    raise ValueError("normalized.mask phải chứa giá trị bool thuần.")
                pt = row_p[p_idx]
                if present:
                    if (
                        not isinstance(pt, (list, tuple))
                        or len(pt) != 2
                        or not all(
                            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                            for v in pt
                        )
                    ):
                        raise ValueError(f"Tọa độ không hợp lệ tại (t={t_idx}, p={p_idx}).")
                    traj[t_idx, p_idx, 0] = float(pt[0])
                    traj[t_idx, p_idx, 1] = float(pt[1])
                    msk[t_idx, p_idx] = True
                elif pt is not None:
                    raise ValueError(f"Mask False nhưng điểm khác None tại (t={t_idx}, p={p_idx}).")

        # Xác minh thêm khả năng chiếu trực tiếp khớp project_recognition_artifact_to_vector
        res = self.predict_trajectory(traj, msk)
        if res.is_valid:
            _ = project_recognition_artifact_to_vector(dict(artifact_payload))
        return res


class AlphabetExportedModel:
    """Trình nạp & suy luận an toàn cho gói xuất local Alphabet (22 lớp, 119d, RandomForest trực tiếp)."""

    def __init__(
        self,
        package_dir: Path,
        manifest: dict[str, Any],
        estimator: Any,
        label_mapping: dict[str, Any],
        feature_config: dict[str, Any],
        trusted_types: list[str],
    ) -> None:
        self.package_dir = Path(package_dir).resolve()
        self.manifest = manifest
        self.estimator = estimator
        self.label_mapping = label_mapping
        self.feature_config = feature_config
        self.trusted_types = list(trusted_types)
        self.classes: tuple[str, ...] = tuple(
            unicodedata.normalize("NFC", str(c)) for c in label_mapping["classes"]
        )
        self.num_classes = len(self.classes)
        self.feature_dim = int(feature_config["parameters"]["vector_dim"])
        self.frames_per_clip_k = int(feature_config["parameters"]["frames_per_clip_k"])
        params = feature_config["parameters"]
        self.min_hand_scale_px = float(params["min_hand_scale_px"])
        self.min_hand_scale_ratio = float(params["min_hand_scale_ratio"])
        self.bounds_margin = float(params["coordinate_bounds_margin"])
        self.multi_hand_ambiguity_ratio = float(params["multi_hand_ambiguity_ratio"])
        self.eps = float(params["epsilon"])

    def _abstain(
        self,
        status: str,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> SafePredictionResult:
        return SafePredictionResult(
            stream="alphabet",
            status=status,
            is_valid=False,
            class_id=ABSTAIN_LABEL_ID,
            label=None,
            display_label=UNKNOWN_DISPLAY_LABEL,
            top1_raw_score=None,
            raw_probability_vector=None,
            probabilities_calibrated=False,
            confidence_threshold_applied=None,
            abstain_code=ABSTAIN_LABEL_ID,
            reason=reason,
            metadata=dict(metadata or {}),
            experimental_disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    def predict_feature_vector(
        self,
        feature_vector: np.ndarray | Sequence[float],
        *,
        valid: bool = True,
        status_if_invalid: str = "invalid_geometry",
        reason_if_invalid: str = "INVALID_GEOMETRY",
        extra_metadata: dict[str, Any] | None = None,
    ) -> SafePredictionResult:
        """Dự đoán trực tiếp trên 1 vector đặc trưng 119d float32 (KHÔNG StandardScaler)."""
        if not valid:
            return self._abstain(status_if_invalid, reason_if_invalid, extra_metadata)

        arr = np.asarray(feature_vector, dtype=np.float32)
        if arr.ndim != 1 or arr.shape != (self.feature_dim,):
            raise ValueError(f"Alphabet feature_vector phải có shape ({self.feature_dim},), nhận {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Alphabet feature_vector chứa giá trị NaN hoặc Inf.")

        proba = _align_proba_single(self.estimator, arr.reshape(1, -1), self.num_classes)[0]
        pred_id = int(np.argmax(proba))
        return SafePredictionResult(
            stream="alphabet",
            status="ok",
            is_valid=True,
            class_id=pred_id,
            label=self.classes[pred_id],
            display_label=self.classes[pred_id],
            top1_raw_score=float(proba[pred_id]),
            raw_probability_vector=[float(v) for v in proba],
            probabilities_calibrated=False,
            confidence_threshold_applied=None,
            abstain_code=ABSTAIN_LABEL_ID,
            reason=None,
            metadata=dict(extra_metadata or {}),
            experimental_disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    def predict_feature_batch(
        self,
        X: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dự đoán theo lô trên ma trận đơn khung `(N, 119)` (KHÔNG StandardScaler)."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.feature_dim:
            raise ValueError(f"X phải có shape (N, {self.feature_dim}), nhận {arr.shape}.")
        n = arr.shape[0]
        if valid_mask is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != (n,):
                raise ValueError(f"valid_mask phải có shape ({n},), nhận {mask.shape}.")

        if np.any(mask) and not np.all(np.isfinite(arr[mask])):
            raise ValueError("Ma trận đầu vào Alphabet chứa NaN/Inf tại khung hợp lệ.")

        preds = np.full(n, ABSTAIN_LABEL_ID, dtype=np.int32)
        probas = np.zeros((n, self.num_classes), dtype=np.float64)
        if np.any(mask):
            valid_proba = _align_proba_single(self.estimator, arr[mask], self.num_classes)
            probas[mask] = valid_proba
            preds[mask] = np.argmax(valid_proba, axis=1).astype(np.int32)
        return preds, probas

    def predict_single_frame_landmarks(
        self,
        hands: Sequence[Any],
        image_width: int,
        image_height: int,
        *,
        input_mirrored: bool = False,
    ) -> SafePredictionResult:
        """Suy luận trực tiếp 1 khung webcam (không cần future frames), tương thích `AlphabetClassifierInput`."""
        if input_mirrored:
            raise ValueError(
                "Hợp đồng Alphabet yêu cầu ảnh/landmarks KHÔNG lật ngang (input_mirrored=False); "
                "lật gương chỉ áp dụng một lần duy nhất ở lớp hiển thị UI."
            )
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"Kích thước ảnh không hợp lệ: ({image_width}, {image_height}).")

        feat_res = extract_alphabet_features_from_landmarks(
            hands=hands,
            image_width=int(image_width),
            image_height=int(image_height),
            min_hand_scale_px=self.min_hand_scale_px,
            min_hand_scale_ratio=self.min_hand_scale_ratio,
            bounds_margin=self.bounds_margin,
            multi_hand_ambiguity_ratio=self.multi_hand_ambiguity_ratio,
            eps=self.eps,
        )
        meta = {
            "inference_mode": "single_frame_direct_no_future_frames",
            "selected_hand_index": int(feat_res.selected_hand_index),
            "detected_hands_count": int(feat_res.detected_hands_count),
            "valid_hands_count": int(feat_res.valid_hands_count),
            "handedness": str(feat_res.handedness),
            "handedness_score": feat_res.handedness_score,
            "scale_px": float(feat_res.scale_px),
            "multi_hand_flag": bool(feat_res.multi_hand_flag),
            "multi_hand_ambiguous": bool(feat_res.multi_hand_ambiguous),
            "in_frame_bounds": bool(feat_res.in_frame_bounds),
            "overlay_landmarks_21x3": feat_res.raw_landmarks_norm_3d.tolist() if feat_res.valid else None,
        }
        if not feat_res.valid:
            return self._abstain(
                status=feat_res.status,
                reason=feat_res.failure_reason or feat_res.status,
                metadata=meta,
            )
        return self.predict_feature_vector(feat_res.feature_vector, valid=True, extra_metadata=meta)

    def predict_single_rgb_frame(
        self,
        rgb_frame: np.ndarray,
        landmarker: Any,
        *,
        input_mirrored: bool = False,
    ) -> SafePredictionResult:
        """Suy luận 1 khung RGB (H, W, 3) uint8 không lật -> MediaPipe IMAGE -> 119d -> RandomForest."""
        if input_mirrored:
            raise ValueError(
                "Hợp đồng Alphabet yêu cầu ảnh RGB KHÔNG lật ngang (input_mirrored=False)."
            )
        feat_res = extract_alphabet_features_from_rgb_frame(
            rgb_frame=rgb_frame,
            landmarker=landmarker,
            min_hand_scale_px=self.min_hand_scale_px,
            min_hand_scale_ratio=self.min_hand_scale_ratio,
            bounds_margin=self.bounds_margin,
            multi_hand_ambiguity_ratio=self.multi_hand_ambiguity_ratio,
            eps=self.eps,
        )
        meta = {
            "inference_mode": "single_frame_direct_no_future_frames",
            "selected_hand_index": int(feat_res.selected_hand_index),
            "detected_hands_count": int(feat_res.detected_hands_count),
            "valid_hands_count": int(feat_res.valid_hands_count),
            "handedness": str(feat_res.handedness),
            "handedness_score": feat_res.handedness_score,
            "scale_px": float(feat_res.scale_px),
            "multi_hand_flag": bool(feat_res.multi_hand_flag),
            "multi_hand_ambiguous": bool(feat_res.multi_hand_ambiguous),
            "in_frame_bounds": bool(feat_res.in_frame_bounds),
            "overlay_landmarks_21x3": feat_res.raw_landmarks_norm_3d.tolist() if feat_res.valid else None,
        }
        if not feat_res.valid:
            return self._abstain(
                status=feat_res.status,
                reason=feat_res.failure_reason or feat_res.status,
                metadata=meta,
            )
        return self.predict_feature_vector(feat_res.feature_vector, valid=True, extra_metadata=meta)

    def predict_offline_clip_features(
        self,
        clip_features_k: np.ndarray,
        frame_valid_mask: np.ndarray,
    ) -> SafePredictionResult:
        """Chính sách tổng hợp clip offline Phase 05 (mean-probability trên các khung hợp lệ trong K=7).

        Tách biệt hoàn toàn với suy luận webcam 1 khung trực tiếp; không dùng cho luồng live webcam.
        """
        feats = np.asarray(clip_features_k, dtype=np.float32)
        fmask = np.asarray(frame_valid_mask)
        if fmask.dtype != np.bool_:
            raise ValueError(f"frame_valid_mask phải có dtype bool, nhận {fmask.dtype}.")
        if feats.ndim != 2 or feats.shape[1] != self.feature_dim or fmask.shape != (feats.shape[0],):
            raise ValueError(
                f"Shape offline clip không hợp lệ: features={feats.shape}, mask={fmask.shape}."
            )
        valid_count = int(np.sum(fmask))
        meta = {
            "inference_mode": "offline_clip_mean_probability_phase05_policy",
            "k_slots": int(feats.shape[0]),
            "valid_frames": valid_count,
        }
        if valid_count == 0:
            return self._abstain("no_hand", "NO_VALID_FRAMES_IN_CLIP", metadata=meta)
        valid_x = feats[fmask]
        if not np.all(np.isfinite(valid_x)):
            raise ValueError("Offline clip features chứa NaN/Inf tại khung hợp lệ.")
        frame_probas = _align_proba_single(self.estimator, valid_x, self.num_classes)
        mean_proba = np.mean(frame_probas, axis=0)
        pred_id = int(np.argmax(mean_proba))
        return SafePredictionResult(
            stream="alphabet",
            status="ok",
            is_valid=True,
            class_id=pred_id,
            label=self.classes[pred_id],
            display_label=self.classes[pred_id],
            top1_raw_score=float(mean_proba[pred_id]),
            raw_probability_vector=[float(v) for v in mean_proba],
            probabilities_calibrated=False,
            confidence_threshold_applied=None,
            abstain_code=ABSTAIN_LABEL_ID,
            reason=None,
            metadata=meta,
            experimental_disclaimer=EXPERIMENTAL_DISCLAIMER,
        )


def load_exported_package(
    package_dir: Path,
    *,
    expected_stream: str | None = None,
) -> VocabularyExportedModel | AlphabetExportedModel:
    """Nạp an toàn gói xuất Phase 07 sau khi xác minh đầy đủ manifest, SHA-256, allowlist và schema."""
    pkg_root = Path(package_dir).resolve()
    manifest, verified_paths = verify_package_manifest(pkg_root)

    stream = str(manifest["stream"])
    if expected_stream is not None and stream != expected_stream:
        raise PackageIntegrityError(f"Gói có stream='{stream}' != kỳ vọng '{expected_stream}'.")
    if stream not in {"vocabulary", "alphabet"}:
        raise PackageIntegrityError(f"Stream không được hỗ trợ: {stream}")

    model_meta = manifest["model"]
    label_rel = manifest["deliverables"]["2_label_mapping"]["relpath"]
    fcfg_rel = manifest["deliverables"]["3_preprocessing"]["feature_config_relpath"]

    label_mapping = json.loads(verified_paths[label_rel].read_text(encoding="utf-8"))
    feature_config = json.loads(verified_paths[fcfg_rel].read_text(encoding="utf-8"))

    # Xác minh ánh xạ nhãn & kích thước lớp khớp manifest
    num_classes = int(label_mapping["num_classes"])
    classes = list(label_mapping["classes"])
    if len(classes) != num_classes or num_classes != int(model_meta["num_classes"]):
        raise PackageIntegrityError(
            f"Số lớp không nhất quán: mapping={len(classes)}/{num_classes}, manifest={model_meta['num_classes']}."
        )
    feature_dim = int(feature_config["parameters"]["vector_dim"])
    if feature_dim != int(model_meta["feature_dim"]):
        raise PackageIntegrityError(
            f"Số chiều đặc trưng không nhất quán: config={feature_dim}, manifest={model_meta['feature_dim']}."
        )

    estimator, trusted_types = _safe_load_skops_model(verified_paths[model_meta["relpath"]], model_meta)
    _validate_estimator_contract(
        estimator=estimator,
        model_meta=model_meta,
        expected_num_classes=num_classes,
        expected_feature_dim=feature_dim,
    )

    if stream == "vocabulary":
        return VocabularyExportedModel(
            package_dir=pkg_root,
            manifest=manifest,
            estimator=estimator,
            label_mapping=label_mapping,
            feature_config=feature_config,
            trusted_types=trusted_types,
        )
    return AlphabetExportedModel(
        package_dir=pkg_root,
        manifest=manifest,
        estimator=estimator,
        label_mapping=label_mapping,
        feature_config=feature_config,
        trusted_types=trusted_types,
    )
