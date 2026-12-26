"""Trợ giúp kiểm toán tương thích và chạy smoke nguồn sạch (source-only) cho Google Colab (Phase 08).

Quy tắc bảo mật & phạm vi:
- Tuyệt đối không nạp, đọc, tải lên hay chia sẻ dữ liệu thô, NPZ, landmarks dẫn xuất, `.skops`,
  mẫu tham chiếu hay artifact riêng tư trong chế độ `colab_source_only_smoke`.
- Không thay đổi hoặc hạ pin `requirements.txt` local, không sửa pipeline/thuật toán Phase 01–07.
- Mọi kiểm tra trong chế độ `colab_source_only_smoke` dùng hoàn toàn dữ liệu tổng hợp (synthetic
  fixtures) và cấu hình công khai trong repository; không trình bày như kết quả huấn luyện,
  đánh giá Test hay chứng nhận mô hình thật.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata as importlib_metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

VALID_EXECUTION_MODES: tuple[str, ...] = (
    "local_verified_canonical",
    "local_raw_reproduction",
    "colab_source_only_smoke",
)

DEFAULT_PUBLIC_REPO_URL = "https://github.com/CyanHuynh10/TwinklingMotionModel.git"
DEFAULT_COLAB_CLONE_DIR = "/content/TwinklingMotionModel"

PUBLIC_CONFIG_FILES: tuple[str, ...] = (
    "configs/training_protocol_phase05.json",
    "configs/evaluation_protocol_phase06.json",
    "configs/export_protocol_phase07.json",
    "configs/vocabulary_feature_config.json",
    "configs/vocabulary_label_mapping.json",
    "configs/alphabet_feature_config.json",
    "configs/alphabet_label_mapping.json",
)

# Danh sách gói kiểm toán theo requirements.txt (tên phân phối PyPI -> tên module import)
AUDITED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("joblib", "joblib"),
    ("skops", "skops"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("opencv-python", "cv2"),
    ("mediapipe", "mediapipe"),
    ("nbformat", "nbformat"),
)


def detect_colab_environment() -> dict[str, Any]:
    """Nhận diện xem kernel hiện tại có đang chạy trong Google Colab thực tế hay không."""
    in_modules = "google.colab" in sys.modules
    try:
        spec_found = importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        spec_found = False
    env_tag = os.environ.get("COLAB_RELEASE_TAG", "").strip() or None
    env_gpu = os.environ.get("COLAB_GPU", "").strip() or None
    content_exists = Path("/content").is_dir()
    is_colab = bool(in_modules or spec_found or env_tag is not None)
    return {
        "is_colab": is_colab,
        "google_colab_loaded": in_modules,
        "google_colab_spec_found": spec_found,
        "colab_release_tag": env_tag,
        "colab_gpu_env": env_gpu,
        "content_dir_exists": content_exists,
    }


def validate_execution_mode(mode: str) -> str:
    """Xác thực giá trị EXECUTION_MODE theo nguyên tắc fail-closed."""
    norm = str(mode).strip().lower()
    if norm not in VALID_EXECUTION_MODES:
        raise ValueError(
            f"FAIL-CLOSED: EXECUTION_MODE không hợp lệ: `{mode}`. "
            f"Chỉ chấp nhận một trong: {list(VALID_EXECUTION_MODES)}."
        )
    return norm


def resolve_portable_project_root(
    *,
    auto_clone_in_colab: bool = False,
    repo_url: str = DEFAULT_PUBLIC_REPO_URL,
    repo_ref: str = "main",
    colab_clone_dir: str = DEFAULT_COLAB_CLONE_DIR,
) -> Path:
    """Tìm thư mục gốc dự án theo đường dẫn tương đối di động (Windows/Linux/Colab)."""
    marker = Path("configs") / "training_protocol_phase05.json"

    env_root = os.environ.get("TM_PROJECT_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).resolve()
        if (cand / marker).is_file():
            return cand
        raise FileNotFoundError(
            f"FAIL-CLOSED: TM_PROJECT_ROOT={cand} không chứa `{marker.as_posix()}`."
        )

    candidates: list[Path] = [
        Path.cwd(),
        Path.cwd().parent,
        Path.cwd() / "TwinklingMotionModel",
    ]
    colab_info = detect_colab_environment()
    clone_path = Path(colab_clone_dir)
    if colab_info["is_colab"] or colab_info["content_dir_exists"]:
        candidates.append(clone_path)

    for cand in candidates:
        if (cand / marker).is_file():
            return cand.resolve()

    if auto_clone_in_colab and colab_info["is_colab"]:
        if not clone_path.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    str(repo_ref),
                    "--single-branch",
                    str(repo_url),
                    str(clone_path),
                ],
                check=True,
            )
        if (clone_path / marker).is_file():
            return clone_path.resolve()

    raise FileNotFoundError(
        "FAIL-CLOSED: Không tìm thấy thư mục gốc dự án chứa `configs/training_protocol_phase05.json`. "
        "Trên Google Colab, hãy chạy trước lệnh clone source-only công khai:\n"
        f"  git clone --depth 1 --branch {repo_ref} {repo_url} {colab_clone_dir}\n"
        "hoặc đặt TM_PROJECT_ROOT trỏ đúng thư mục mã nguồn (không upload dữ liệu/model riêng tư)."
    )


def parse_local_requirements_pins(requirements_path: Path) -> dict[str, str]:
    """Đọc chỉ-đọc các pin phiên bản local trong requirements.txt (không thay đổi file)."""
    pins: dict[str, str] = {}
    if not requirements_path.is_file():
        return pins
    pin_re = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s#]+)")
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        m = pin_re.match(line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def _get_git_head_sha(project_root: Path) -> str | None:
    """Lấy commit SHA hiện tại nếu thư mục là Git working tree hợp lệ."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        sha = res.stdout.strip()
        return sha if sha else None
    except Exception:
        return None


def audit_runtime_compatibility(project_root: Path) -> dict[str, Any]:
    """Kiểm toán môi trường OS/Python/dependencies hiện hành so với pin local Phase 01–07."""
    root = project_root.resolve()
    local_pins = parse_local_requirements_pins(root / "requirements.txt")
    colab_info = detect_colab_environment()

    package_rows: list[dict[str, Any]] = []
    missing_packages: list[str] = []
    mismatched_packages: list[str] = []

    for dist_name, import_name in AUDITED_PACKAGES:
        pinned = local_pins.get(dist_name.lower())
        installed_version: str | None = None
        spec_ok = importlib.util.find_spec(import_name) is not None
        if spec_ok:
            try:
                installed_version = importlib_metadata.version(dist_name)
            except importlib_metadata.PackageNotFoundError:
                try:
                    mod = __import__(import_name)
                    installed_version = getattr(mod, "__version__", "unknown")
                except Exception:
                    installed_version = "import_error"
        else:
            missing_packages.append(dist_name)

        if installed_version is None:
            status = "MISSING"
        elif pinned is None:
            status = "INSTALLED_UNPINNED"
        elif installed_version == pinned:
            status = "EXACT_PIN_MATCH"
        else:
            status = "VERSION_MISMATCH"
            mismatched_packages.append(f"{dist_name}: installed={installed_version} != local_pin={pinned}")

        package_rows.append(
            {
                "package": dist_name,
                "import_name": import_name,
                "local_pin": pinned,
                "installed": installed_version,
                "status": status,
            }
        )

    # Kiểm tra trực tiếp tương thích API LogisticRegression(alpha=..., l1_ratio=...) của scikit-learn 1.10.0
    logreg_supports_alpha: bool | None = None
    logreg_supports_l1_ratio: bool | None = None
    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.linear_model import LogisticRegression

        sig_params = inspect.signature(LogisticRegression.__init__).parameters
        logreg_supports_alpha = "alpha" in sig_params
        logreg_supports_l1_ratio = "l1_ratio" in sig_params

    if missing_packages:
        overall = "MISSING_REQUIRED_PACKAGES"
    elif mismatched_packages or logreg_supports_alpha is False:
        overall = "PARTIAL_RUNTIME_MISMATCH"
    else:
        overall = "EXACT_LOCAL_PIN_MATCH"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os_platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "local_reference_python": "3.14.5",
        "is_colab": colab_info["is_colab"],
        "colab_details": colab_info,
        "git_head_commit": _get_git_head_sha(root),
        "sklearn_logreg_supports_alpha": logreg_supports_alpha,
        "sklearn_logreg_supports_l1_ratio": logreg_supports_l1_ratio,
        "missing_packages": missing_packages,
        "mismatched_packages": mismatched_packages,
        "compatibility_status": overall,
        "packages": package_rows,
    }


def run_source_only_synthetic_smoke(project_root: Path) -> dict[str, Any]:
    """Chạy kiểm thử smoke thuần mã nguồn bằng fixture tổng hợp (0 dữ liệu/model thật)."""
    root = project_root.resolve()
    checks: list[dict[str, Any]] = []

    # 1) Xác minh toàn bộ tệp cấu hình công khai trong repository
    loaded_configs: dict[str, dict[str, Any]] = {}
    for rel in PUBLIC_CONFIG_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"FAIL-CLOSED: Thiếu cấu hình công khai `{rel}`.")
        loaded_configs[rel] = json.loads(p.read_text(encoding="utf-8"))

    p5_proto = loaded_configs["configs/training_protocol_phase05.json"]
    p6_proto = loaded_configs["configs/evaluation_protocol_phase06.json"]
    p7_proto = loaded_configs["configs/export_protocol_phase07.json"]
    v_map = loaded_configs["configs/vocabulary_label_mapping.json"]
    a_map = loaded_configs["configs/alphabet_label_mapping.json"]

    cfg_ok = bool(
        p5_proto.get("status") == "DECLARED_BEFORE_FIT"
        and p6_proto.get("schema_version") == "1.0.0-phase06b"
        and p7_proto.get("schema_version") == "1.0.0-phase07"
        and len(v_map.get("classes", [])) == 15
        and len(a_map.get("classes", [])) == 22
    )
    checks.append(
        {
            "check": "public_configs_and_protocols",
            "passed": cfg_ok,
            "detail": f"7/7 JSON công khai hợp lệ; Vocabulary=15 lớp, Alphabet=22 lớp",
        }
    )

    # 2) Kiểm tra mở rộng lưới siêu tham số từ giao thức công khai Phase 05 (không fit)
    from sklearn.model_selection import ParameterGrid

    def _expand_grid_portable(grid_spec: dict[str, Any]) -> list[dict[str, Any]]:
        fixed = dict(grid_spec.get("fixed", {}))
        param_axes = {k: v for k, v in grid_spec.items() if k not in {"fixed", "budget_configs"}}
        out = [{**fixed, **item} for item in ParameterGrid(param_axes)]
        expected = grid_spec.get("budget_configs")
        if expected is not None and len(out) != int(expected):
            raise ValueError(f"Grid count {len(out)} != expected {expected}")
        return out

    v_budgets = {
        a: len(_expand_grid_portable(p5_proto["streams"]["vocabulary"]["tuning_grids"][a]))
        for a in ("softmax", "knn", "random_forest")
    }
    a_budgets = {
        a: len(_expand_grid_portable(p5_proto["streams"]["alphabet"]["tuning_grids"][a]))
        for a in ("softmax", "knn", "random_forest", "knn_medoid_sensitivity")
    }
    grid_ok = (
        v_budgets == {"softmax": 36, "knn": 32, "random_forest": 96}
        and a_budgets == {"softmax": 36, "knn": 36, "random_forest": 96, "knn_medoid_sensitivity": 24}
    )
    checks.append(
        {
            "check": "phase05_tuning_grid_expansion",
            "passed": grid_ok,
            "detail": f"vocab={v_budgets}, alphabet={a_budgets}",
        }
    )

    # 3) Smoke chiếu đặc trưng Vocabulary 291d trên chuỗi tổng hợp (32, 50, 2) — không dữ liệu thật
    from src.features.vector_projection import project_sequence_to_vector

    rng = np.random.default_rng(42)
    synth_traj = rng.normal(loc=0.0, scale=0.25, size=(32, 50, 2)).astype(np.float32)
    synth_mask = np.ones((32, 50), dtype=bool)
    vec_291 = project_sequence_to_vector(synth_traj, synth_mask, num_bins=4)
    vocab_proj_ok = bool(
        vec_291.shape == (291,)
        and vec_291.dtype == np.float32
        and bool(np.all(np.isfinite(vec_291)))
    )
    checks.append(
        {
            "check": "synthetic_vocabulary_291d_projection",
            "passed": vocab_proj_ok,
            "detail": f"shape={vec_291.shape}, dtype={vec_291.dtype}, finite={bool(np.all(np.isfinite(vec_291)))}",
        }
    )

    # 4) Smoke trích đặc trưng Alphabet 119d trên bàn tay tổng hợp & kiểm tra fail-closed không thấy tay
    from src.features.alphabet_runtime_contract import (
        build_synthetic_hand_landmarks,
        extract_alphabet_features_from_landmarks,
    )

    synth_hand = build_synthetic_hand_landmarks(image_width=640, image_height=480)
    alpha_ok_res = extract_alphabet_features_from_landmarks(
        [{"landmarks": synth_hand, "handedness": "Right", "handedness_score": 0.99}],
        640,
        480,
    )
    alpha_empty_res = extract_alphabet_features_from_landmarks([], 640, 480)
    alpha_geom_ok = bool(
        alpha_ok_res.valid is True
        and alpha_ok_res.feature_vector.shape == (119,)
        and alpha_ok_res.feature_vector.dtype == np.float32
        and bool(np.all(np.isfinite(alpha_ok_res.feature_vector)))
        and alpha_empty_res.valid is False
    )
    checks.append(
        {
            "check": "synthetic_alphabet_119d_geometry_and_abstain",
            "passed": alpha_geom_ok,
            "detail": (
                f"valid_hand_dim={alpha_ok_res.feature_vector.shape}, "
                f"no_hand_valid={alpha_empty_res.valid} ({alpha_empty_res.failure_reason})"
            ),
        }
    )

    # 5) Smoke giao thức metric clip-level với ABSTAIN (-1) trên mảng giả lập
    from src.models.metrics import ABSTAIN_LABEL_ID, compute_clip_metrics

    dummy_y_true = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    dummy_y_pred = np.array([0, 1, ABSTAIN_LABEL_ID, 0, 2, 2], dtype=np.int64)
    dummy_valid = np.array([True, True, False, True, True, True], dtype=bool)
    dummy_m = compute_clip_metrics(dummy_y_true, dummy_y_pred, dummy_valid, ["c0", "c1", "c2"])
    metrics_ok = bool(
        dummy_m["n_total"] == 6
        and dummy_m["n_abstain"] == 1
        and abs(dummy_m["e2e_accuracy"] - (4.0 / 6.0)) < 1e-12
        and abs(dummy_m["cond_accuracy"] - (4.0 / 5.0)) < 1e-12
    )
    checks.append(
        {
            "check": "synthetic_clip_metrics_abstain_contract",
            "passed": metrics_ok,
            "detail": (
                f"n_total={dummy_m['n_total']}, n_abstain={dummy_m['n_abstain']}, "
                f"e2e_acc={dummy_m['e2e_accuracy']:.4f}, cond_acc={dummy_m['cond_accuracy']:.4f}"
            ),
        }
    )

    # 6) Smoke fail-closed hợp đồng nạp gói Phase 07 (KHÔNG nạp bất kỳ .skops thật nào)
    if importlib.util.find_spec("skops") is not None:
        from src.models.phase07_runtime import (
            PackageIntegrityError,
            UNKNOWN_DISPLAY_LABEL,
            verify_package_manifest,
        )

        rejected_empty = False
        with tempfile.TemporaryDirectory(prefix="p08_colab_smoke_pkg_") as td:
            try:
                verify_package_manifest(Path(td))
            except (PackageIntegrityError, FileNotFoundError):
                rejected_empty = True
        checks.append(
            {
                "check": "phase07_runtime_fail_closed_contract",
                "passed": bool(rejected_empty and UNKNOWN_DISPLAY_LABEL == "Chưa xác định"),
                "detail": f"empty_dir_rejected={rejected_empty}, unknown_label={UNKNOWN_DISPLAY_LABEL}",
            }
        )
    else:
        checks.append(
            {
                "check": "phase07_runtime_fail_closed_contract",
                "passed": False,
                "detail": "MISSING_DEPENDENCY: skops chưa được cài trong runtime này (không thể nạp phase07_runtime).",
            }
        )

    all_passed = all(c["passed"] for c in checks)
    return {
        "mode": "colab_source_only_smoke",
        "synthetic_smoke_only": True,
        "real_data_used": False,
        "real_models_loaded": False,
        "not_training_test_or_model_proof": True,
        "all_passed": all_passed,
        "checks": checks,
    }
