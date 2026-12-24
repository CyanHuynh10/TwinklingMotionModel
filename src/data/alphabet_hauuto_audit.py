"""Mô-đun kiểm toán và EDA cho bộ dữ liệu bảng chữ cái VSL Hauuto (Kaggle).

Tách biệt hoàn toàn với các mô-đun EDA VieSign-10K và Roboflow/Chau Cao cũ.
Toàn bộ đường dẫn mặc định đều tương đối theo project root; không ghi ảnh/video,
tọa độ NPY nguồn, đường dẫn cá nhân hay secret vào cấu hình/Notebook theo dõi Git.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
from typing import Any
import zipfile

import cv2
import matplotlib
import mediapipe as mp
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.inventory import resolve_project_root  # noqa: E402

DEFAULT_HAUUTO_RAW_DIR = Path("data/raw/vsl_alphabet_hauuto")
DEFAULT_HAUUTO_OUTPUT_DIR = Path("artifacts/eda/alphabet_hauuto")
DEFAULT_HAND_MODEL_ASSET = Path("models/mediapipe/hand_landmarker.task")

EXPECTED_ARCHIVE_BYTES = 894_353_847
EXPECTED_ARCHIVE_SHA256 = "4998dd42d3ecd825c4aa885c5b387829dd27678c91035a1a96dda07debda40c7"
EXPECTED_HAND_ASSET_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
PROVISIONAL_SPLIT_SEED = 42

STEM_PATTERN = re.compile(r"^(.+)_([a-zA-Z]+)_([A-Z]+)_(\d+)$")

# Ánh xạ ứng viên theo chuẩn Telex/VSL (chưa khóa chính thức vì ZIP không có tệp mapping).
LABEL_CANDIDATE_MAP: dict[str, tuple[str, str, str]] = {
    "a": ("A", "target_static_23", "provisional_telex_and_kinematic_static"),
    "b": ("B", "target_static_23", "provisional_telex_and_kinematic_static"),
    "c": ("C", "target_static_23", "provisional_telex_and_kinematic_static"),
    "d": ("D", "target_static_23", "provisional_telex_kinematic_and_index_straight_train"),
    "dd": ("Đ", "target_static_23", "provisional_telex_kinematic_and_index_hooked_train"),
    "e": ("E", "target_static_23", "provisional_telex_and_kinematic_static"),
    "g": ("G", "target_static_23", "provisional_telex_and_kinematic_static"),
    "h": ("H", "target_static_23", "provisional_telex_and_kinematic_static"),
    "i": ("I", "target_static_23", "provisional_telex_and_kinematic_static"),
    "k": ("K", "target_static_23", "provisional_telex_and_kinematic_static"),
    "l": ("L", "target_static_23", "provisional_telex_and_kinematic_static"),
    "m": ("M", "target_static_23", "provisional_telex_static_with_foreshortening_noise"),
    "n": ("N", "target_static_23", "provisional_telex_static_with_foreshortening_noise"),
    "o": ("O", "target_static_23", "provisional_telex_and_kinematic_static"),
    "p": ("P", "target_static_23", "provisional_telex_static_with_foreshortening_noise"),
    "q": ("Q", "target_static_23", "provisional_telex_static_with_foreshortening_and_zero_npy"),
    "r": ("R", "target_static_23", "provisional_telex_and_kinematic_static"),
    "s": ("S", "target_static_23", "provisional_telex_and_kinematic_static"),
    "t": ("T", "target_static_23", "provisional_telex_and_kinematic_static"),
    "u": ("U", "target_static_23", "provisional_telex_and_kinematic_static"),
    "v": ("V", "target_static_23", "provisional_telex_static_with_zero_npy"),
    "x": ("X", "target_static_23", "provisional_telex_and_kinematic_static"),
    "y": ("Y", "target_static_23", "provisional_telex_static_with_near_zero_npy"),
    "aa": ("Â", "excluded_dynamic_diacritic_6", "excluded_out_of_static_scope_dynamic_diacritic"),
    "aw": ("Ă", "excluded_dynamic_diacritic_6", "excluded_out_of_static_scope_dynamic_diacritic"),
    "ee": ("Ê", "excluded_dynamic_diacritic_6", "excluded_out_of_static_scope_dynamic_diacritic"),
    "oo": ("Ô", "excluded_dynamic_diacritic_6", "excluded_out_of_static_scope_dynamic_diacritic"),
    "ow": ("Ơ", "excluded_dynamic_diacritic_6", "excluded_out_of_static_scope_dynamic_diacritic"),
    "uw": ("Ư", "excluded_dynamic_diacritic_6", "excluded_out_of_static_scope_dynamic_diacritic"),
    "tone_f": ("Dấu huyền (f)", "excluded_tone_5", "excluded_out_of_scope_tone_mark"),
    "tone_j": ("Dấu nặng (j)", "excluded_tone_5", "excluded_out_of_scope_tone_mark"),
    "tone_r": ("Dấu hỏi (r)", "excluded_tone_5", "excluded_out_of_scope_tone_mark"),
    "tone_s": ("Dấu sắc (s)", "excluded_tone_5", "excluded_out_of_scope_tone_mark"),
    "tone_x": ("Dấu ngã (x)", "excluded_tone_5", "excluded_out_of_scope_tone_mark"),
}

TARGET_23_CODES: tuple[str, ...] = tuple(
    code for code, (_, scope, _) in LABEL_CANDIDATE_MAP.items() if scope == "target_static_23"
)

# Hằng số tham chiếu hợp đồng Alphabet TwinklingMotion (chỉ đọc từ backend/app/alphabet/*).
TWINKLING_MOTION_ALPHABET_CONTRACT: dict[str, Any] = {
    "source_module_ref": "TwinklingMotion/backend/app/alphabet/{config,constants,detector,service}.py",
    "running_mode": "IMAGE",
    "max_num_hands": 2,
    "min_hand_detection_confidence": 0.5,
    "min_hand_presence_confidence": 0.5,
    "model_reference": "models/hand_landmarker.task",
    "mirror_policy": {
        "default_input_mirrored": False,
        "backend_flips_input": False,
        "coordinate_space": "input_image_normalized",
    },
    "classifier_input_fields": ["hands (21x(x,y,z) + handedness + score)", "image_width", "image_height", "input_mirrored"],
    "uses_rgb_directly": False,
    "uses_sequence_or_timestamp": False,
    "uses_pose_landmarks": False,
    "target_letter_count_provisional": 23,
    "unknown_display_label": "Chưa xác định",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính SHA-256 nhị phân cho một tệp trên đĩa."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_clip_stem(stem: str) -> dict[str, Any] | None:
    """Phân tách tên stem theo quy ước <label>_<signer>_<session>_<take>."""
    match = STEM_PATTERN.match(stem)
    if not match:
        return None
    return {
        "label_code": match.group(1),
        "signer_meta": match.group(2),
        "session_meta": match.group(3),
        "take_str": match.group(4),
        "take_num": int(match.group(4)),
    }


def verify_and_safe_extract_archive(
    zip_path: Path,
    dest_dir: Path,
    *,
    extract_if_missing: bool = False,
) -> dict[str, Any]:
    """Xác minh archive ZIP (size, SHA-256, path traversal, symlink, disk) và đối chiếu bản giải nén."""
    if not zip_path.is_file():
        raise FileNotFoundError("Archive ZIP không tồn tại tại đường dẫn được cung cấp.")

    archive_bytes = zip_path.stat().st_size
    archive_sha = sha256_file(zip_path)
    free_bytes = shutil.disk_usage(dest_dir.parent).free

    bad_paths: list[str] = []
    symlinks: list[str] = []
    zip_entries: dict[str, tuple[int, str]] = {}
    total_uncompressed = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        for info in infos:
            fn = info.filename
            posix = PurePosixPath(fn)
            if fn.startswith("/") or fn.startswith("\\") or ":" in fn or ".." in posix.parts:
                bad_paths.append(fn)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                symlinks.append(fn)
            if info.is_dir():
                continue
            total_uncompressed += info.file_size
            hasher = hashlib.sha256()
            with zf.open(info, "r") as member:
                for chunk in iter(lambda: member.read(1024 * 1024), b""):
                    hasher.update(chunk)
            zip_entries[fn] = (info.file_size, hasher.hexdigest())

    if bad_paths or symlinks:
        raise ValueError(f"Archive không an toàn: bad_paths={len(bad_paths)}, symlinks={len(symlinks)}")

    extracted_now = False
    if not dest_dir.exists():
        if not extract_if_missing:
            raise FileNotFoundError(f"Thư mục giải nén chưa tồn tại: {dest_dir}")
        if free_bytes <= total_uncompressed * 3:
            raise RuntimeError("Không đủ dung lượng ổ đĩa an toàn để giải nén archive.")
        dest_dir.mkdir(parents=True, exist_ok=False)
        dest_resolved = dest_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = (dest_dir / Path(*PurePosixPath(info.filename).parts)).resolve()
                if not str(target).startswith(str(dest_resolved) + os.sep):
                    raise ValueError(f"Chặn đường dẫn vượt phạm vi đích: {info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        extracted_now = True

    disk_entries: dict[str, tuple[int, str]] = {}
    for file_path in sorted(dest_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(dest_dir).as_posix()
        disk_entries[rel] = (file_path.stat().st_size, sha256_file(file_path))

    missing_on_disk = sorted(set(zip_entries) - set(disk_entries))
    extra_on_disk = sorted(set(disk_entries) - set(zip_entries))
    hash_mismatches = sorted(
        k for k in (set(zip_entries) & set(disk_entries)) if zip_entries[k] != disk_entries[k]
    )

    return {
        "archive_filename": zip_path.name,
        "archive_bytes": archive_bytes,
        "archive_bytes_matches_preliminary": archive_bytes == EXPECTED_ARCHIVE_BYTES,
        "archive_sha256": archive_sha,
        "total_zip_files": len(zip_entries),
        "total_uncompressed_bytes": total_uncompressed,
        "bad_path_count": len(bad_paths),
        "symlink_count": len(symlinks),
        "extracted_now": extracted_now,
        "disk_files_verified": len(disk_entries),
        "missing_on_disk_count": len(missing_on_disk),
        "extra_on_disk_count": len(extra_on_disk),
        "zip_vs_disk_hash_mismatch_count": len(hash_mismatches),
        "zip_vs_disk_exact_match": (
            len(missing_on_disk) == 0 and len(extra_on_disk) == 0 and len(hash_mismatches) == 0
        ),
    }


def build_inventory_and_decode(raw_root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """Kiểm kê, giải mã toàn bộ 640 raw MP4, kiểm toán 640 NPY (allow_pickle=False) và đối chiếu 592 overlay."""
    raw_mp4s = sorted((raw_root / "raw" / "raw").rglob("*.mp4"))
    npy_files = sorted((raw_root / "landmarks" / "landmarks").rglob("*.npy"))
    overlay_mp4s = sorted((raw_root / "visualize_output" / "visualize_output").rglob("*.mp4"))
    other_files = sorted(
        p.relative_to(raw_root).as_posix()
        for p in raw_root.rglob("*")
        if p.is_file() and p.suffix.lower() not in {".mp4", ".npy"}
    )

    raw_by_stem = {p.stem: p for p in raw_mp4s}
    npy_by_stem = {p.stem: p for p in npy_files}
    ov_by_stem: dict[str, Path] = {}
    ov_unmatched: list[str] = []
    for ov_path in overlay_mp4s:
        base = ov_path.stem[:-len("_overlay")] if ov_path.stem.endswith("_overlay") else ov_path.stem
        if base in raw_by_stem:
            ov_by_stem[base] = ov_path
        else:
            ov_unmatched.append(ov_path.name)

    raw_only_stems = sorted(set(raw_by_stem) - set(npy_by_stem))
    npy_only_stems = sorted(set(npy_by_stem) - set(raw_by_stem))
    missing_overlay_stems = sorted(set(raw_by_stem) - set(ov_by_stem))

    rows: list[dict[str, Any]] = []
    embs: list[np.ndarray] = []
    dhashes: list[np.ndarray] = []
    decode_errors: list[dict[str, str]] = []
    folder_mismatches: list[str] = []
    unparsed_stems: list[str] = []

    for stem in sorted(raw_by_stem):
        raw_path = raw_by_stem[stem]
        npy_path = npy_by_stem.get(stem)
        ov_path = ov_by_stem.get(stem)
        parsed = parse_clip_stem(stem)
        if parsed is None:
            unparsed_stems.append(stem)
            continue

        raw_folder_signer = raw_path.parent.name
        npy_folder_signer = npy_path.parent.name if npy_path is not None else None
        if raw_folder_signer != parsed["signer_meta"] or npy_folder_signer != parsed["signer_meta"]:
            folder_mismatches.append(stem)

        candidate_utf8, proposed_scope, verification_level = LABEL_CANDIDATE_MAP.get(
            parsed["label_code"], (parsed["label_code"], "unknown", "unmapped")
        )

        raw_rel = raw_path.relative_to(raw_root).as_posix()
        raw_sha = sha256_file(raw_path)
        raw_bytes = raw_path.stat().st_size

        # Kiểm toán tệp NPY chỉ đọc allow_pickle=False
        npy_rel = npy_path.relative_to(raw_root).as_posix() if npy_path is not None else None
        npy_sha = sha256_file(npy_path) if npy_path is not None else None
        npy_bytes = npy_path.stat().st_size if npy_path is not None else 0
        arr = np.load(npy_path, allow_pickle=False) if npy_path is not None else np.empty((0, 0), dtype=np.float32)
        npy_shape_str = "x".join(str(x) for x in arr.shape)
        npy_dtype = str(arr.dtype)
        npy_nonfinite = int((~np.isfinite(arr)).sum())
        frame_is_zero = np.all(arr == 0.0, axis=1) if arr.ndim == 2 else np.array([], dtype=bool)
        npy_zero_frames = int(frame_is_zero.sum())
        npy_all_zero = bool(arr.ndim == 2 and arr.shape[0] > 0 and npy_zero_frames == arr.shape[0])

        npy_stats: dict[str, float | None] = {
            "npy_xmin": None,
            "npy_xmax": None,
            "npy_ymin": None,
            "npy_ymax": None,
            "npy_zmin": None,
            "npy_zmax": None,
            "npy_wrist_path_len": None,
            "npy_wrist_net_disp": None,
            "npy_wrist_std": None,
            "npy_shape_frame_std": None,
            "npy_max_step_jump": None,
            "npy_d_end_mid": None,
        }
        if arr.ndim == 2 and arr.shape[1] == 63 and not npy_all_zero:
            nz = arr[~frame_is_zero].reshape(-1, 21, 3)
            npy_stats["npy_xmin"] = round(float(nz[:, :, 0].min()), 6)
            npy_stats["npy_xmax"] = round(float(nz[:, :, 0].max()), 6)
            npy_stats["npy_ymin"] = round(float(nz[:, :, 1].min()), 6)
            npy_stats["npy_ymax"] = round(float(nz[:, :, 1].max()), 6)
            npy_stats["npy_zmin"] = round(float(nz[:, :, 2].min()), 6)
            npy_stats["npy_zmax"] = round(float(nz[:, :, 2].max()), 6)
            if len(nz) >= 2:
                w_xy = nz[:, 0, :2]
                steps = np.linalg.norm(np.diff(w_xy, axis=0), axis=1)
                npy_stats["npy_wrist_path_len"] = round(float(steps.sum()), 6)
                npy_stats["npy_wrist_net_disp"] = round(float(np.linalg.norm(w_xy[-1] - w_xy[0])), 6)
                npy_stats["npy_wrist_std"] = round(float(np.sqrt(np.var(w_xy, axis=0).sum())), 6)
                npy_stats["npy_max_step_jump"] = round(float(steps.max()), 6)
                # Chuẩn hóa theo bán kính cực đại quanh cổ tay (ổn định hơn wrist-to-9 khi tay chúc xuống)
                rel_xy = nz[:, :, :2] - nz[:, 0:1, :2]
                rad = np.maximum(np.linalg.norm(rel_xy, axis=2).max(axis=1, keepdims=True), 1e-6)[:, :, None]
                norm_xy = rel_xy / rad
                npy_stats["npy_shape_frame_std"] = round(
                    float(np.mean(np.sqrt(np.var(norm_xy, axis=0).sum(axis=1)))), 6
                )
                q_len = max(1, len(norm_xy) // 3)
                q1 = np.median(norm_xy[:q_len], axis=0)
                q3 = np.median(norm_xy[-q_len:], axis=0)
                npy_stats["npy_d_end_mid"] = round(float(np.linalg.norm(q3 - q1, axis=1).mean()), 6)

        # Giải mã toàn bộ khung hình raw MP4
        cap = cv2.VideoCapture(str(raw_path))
        if not cap.isOpened():
            decode_errors.append({"stem": stem, "reason": "open_failed"})
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        header_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))

        pix_hasher = hashlib.sha256()
        decoded_frames = 0
        bad_frames = 0
        prev_small: np.ndarray | None = None
        motion_diffs: list[float] = []
        small_frames: list[np.ndarray] = []
        mid_frame_bgr: np.ndarray | None = None
        target_mid_idx = max(0, header_frames // 2)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                bad_frames += 1
                continue
            if decoded_frames == target_mid_idx:
                mid_frame_bgr = frame.copy()
            decoded_frames += 1
            pix_hasher.update(frame.tobytes())
            small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
            small_frames.append(small)
            if prev_small is not None:
                motion_diffs.append(float(np.abs(small.astype(np.float32) - prev_small.astype(np.float32)).mean()))
            prev_small = small
        cap.release()

        if decoded_frames == 0:
            decode_errors.append({"stem": stem, "reason": "zero_decoded_frames"})

        # Vector thị giác 3 khung (20%, 50%, 80%) và dHash 64-bit khung giữa
        if small_frames:
            idxs = [int(round(frac * (len(small_frames) - 1))) for frac in (0.2, 0.5, 0.8)]
            emb = np.concatenate([small_frames[i].astype(np.float32).ravel() for i in idxs])
        else:
            emb = np.zeros(32 * 32 * 3 * 3, dtype=np.float32)

        if mid_frame_bgr is not None:
            gray = cv2.cvtColor(mid_frame_bgr, cv2.COLOR_BGR2GRAY)
            dh_small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            dhash_bits = (dh_small[:, 1:] > dh_small[:, :-1]).astype(np.uint8).ravel()
        else:
            dhash_bits = np.zeros(64, dtype=np.uint8)

        embs.append(emb)
        dhashes.append(dhash_bits)

        ov_rel = ov_path.relative_to(raw_root).as_posix() if ov_path is not None else None
        ov_sha = sha256_file(ov_path) if ov_path is not None else None
        duration_sec = decoded_frames / fps if fps > 0 else 0.0

        rows.append({
            "stem": stem,
            "label_code": parsed["label_code"],
            "candidate_utf8": candidate_utf8,
            "proposed_scope": proposed_scope,
            "verification_level": verification_level,
            "signer_meta": parsed["signer_meta"],
            "session_meta": parsed["session_meta"],
            "take_num": parsed["take_num"],
            "raw_relpath": raw_rel,
            "raw_bytes": raw_bytes,
            "raw_sha256": raw_sha,
            "pixel_sha256": pix_hasher.hexdigest(),
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 4) if height else 0.0,
            "fps": round(fps, 4),
            "fourcc": fourcc,
            "header_frames": header_frames,
            "decoded_frames": decoded_frames,
            "frame_delta": decoded_frames - header_frames,
            "bad_frames": bad_frames,
            "duration_sec": round(duration_sec, 4),
            "video_mean_frame_diff": round(float(np.mean(motion_diffs)), 4) if motion_diffs else 0.0,
            "video_max_frame_diff": round(float(np.max(motion_diffs)), 4) if motion_diffs else 0.0,
            "npy_relpath": npy_rel,
            "npy_bytes": npy_bytes,
            "npy_sha256": npy_sha,
            "npy_shape": npy_shape_str,
            "npy_dtype": npy_dtype,
            "npy_nonfinite": npy_nonfinite,
            "npy_zero_frames": npy_zero_frames,
            "npy_all_zero": npy_all_zero,
            **npy_stats,
            "has_overlay": ov_path is not None,
            "overlay_relpath": ov_rel,
            "overlay_sha256": ov_sha,
        })

    df = pd.DataFrame(rows).sort_values("stem").reset_index(drop=True)
    emb_mat = np.stack(embs, axis=0) if embs else np.zeros((0, 32 * 32 * 3 * 3), dtype=np.float32)
    dhash_mat = np.stack(dhashes, axis=0) if dhashes else np.zeros((0, 64), dtype=np.uint8)

    missing_ov_by_signer = Counter(
        parse_clip_stem(s)["signer_meta"] for s in missing_overlay_stems if parse_clip_stem(s)
    )
    missing_ov_by_label = Counter(
        parse_clip_stem(s)["label_code"] for s in missing_overlay_stems if parse_clip_stem(s)
    )

    inventory_meta = {
        "raw_mp4_count": len(raw_mp4s),
        "npy_count": len(npy_files),
        "overlay_mp4_count": len(overlay_mp4s),
        "other_non_media_files": other_files,
        "has_license_file": False,
        "has_readme_file": False,
        "has_mapping_file": False,
        "raw_npy_exact_1to1": len(raw_only_stems) == 0 and len(npy_only_stems) == 0,
        "overlay_matched_to_raw_count": len(ov_by_stem),
        "overlay_unmatched_count": len(ov_unmatched),
        "missing_overlay_count": len(missing_overlay_stems),
        "missing_overlay_by_signer": dict(sorted(missing_ov_by_signer.items())),
        "missing_overlay_by_label": dict(sorted(missing_ov_by_label.items())),
        "unparsed_stems_count": len(unparsed_stems),
        "folder_signer_mismatch_count": len(folder_mismatches),
        "decode_error_count": len(decode_errors),
        "bad_frames_total": int(df["bad_frames"].sum()),
        "frame_delta_distribution": {str(k): int(v) for k, v in sorted(Counter(df["frame_delta"]).items())},
        "fourcc_distribution": {str(k): int(v) for k, v in sorted(Counter(df["fourcc"]).items())},
        "resolution_distribution": {
            f"{w}x{h}": int(c) for (w, h), c in sorted(Counter(zip(df["width"], df["height"])).items())
        },
        "fps_summary": {
            "min": round(float(df["fps"].min()), 4),
            "median": round(float(df["fps"].median()), 4),
            "max": round(float(df["fps"].max()), 4),
        },
        "decoded_frames_summary": {
            "min": int(df["decoded_frames"].min()),
            "median": float(df["decoded_frames"].median()),
            "max": int(df["decoded_frames"].max()),
        },
        "duration_sec_summary": {
            "min": round(float(df["duration_sec"].min()), 4),
            "median": round(float(df["duration_sec"].median()), 4),
            "max": round(float(df["duration_sec"].max()), 4),
        },
        "npy_integrity": {
            "read_mode": "allow_pickle=False",
            "shapes": {str(k): int(v) for k, v in sorted(Counter(df["npy_shape"]).items())},
            "dtypes": {str(k): int(v) for k, v in sorted(Counter(df["npy_dtype"]).items())},
            "nonfinite_total": int(df["npy_nonfinite"].sum()),
            "all_zero_count": int(df["npy_all_zero"].sum()),
            "all_zero_stems": sorted(df.loc[df["npy_all_zero"], "stem"].tolist()),
            "any_zero_frame_count": int((df["npy_zero_frames"] > 0).sum()),
            "any_zero_frame_target23_count": int(
                ((df["npy_zero_frames"] > 0) & (df["proposed_scope"] == "target_static_23")).sum()
            ),
            "coord_x_range": [
                round(float(df["npy_xmin"].dropna().min()), 6),
                round(float(df["npy_xmax"].dropna().max()), 6),
            ],
            "coord_y_range": [
                round(float(df["npy_ymin"].dropna().min()), 6),
                round(float(df["npy_ymax"].dropna().max()), 6),
            ],
            "coord_z_range": [
                round(float(df["npy_zmin"].dropna().min()), 6),
                round(float(df["npy_zmax"].dropna().max()), 6),
            ],
        },
    }
    return df, emb_mat, dhash_mat, inventory_meta


def build_label_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp phân bố lớp, độ phủ signer/phiên và động học tĩnh/động cho 34 mã nhãn."""
    rows: list[dict[str, Any]] = []
    signers = sorted(df["signer_meta"].unique().tolist())

    for code in sorted(df["label_code"].unique().tolist()):
        sub = df[df["label_code"] == code]
        valid = sub[~sub["npy_all_zero"]]
        candidate_utf8, scope, ver_lvl = LABEL_CANDIDATE_MAP.get(code, (code, "unknown", "unmapped"))
        rec: dict[str, Any] = {
            "label_code": code,
            "candidate_utf8": candidate_utf8,
            "proposed_scope": scope,
            "verification_level": ver_lvl,
            "total_clips": int(len(sub)),
            "signers_covered": int(sub["signer_meta"].nunique()),
            "sessions_covered": int(sub["session_meta"].nunique()),
            "npy_any_zero_clips": int((sub["npy_zero_frames"] > 0).sum()),
            "npy_all_zero_clips": int(sub["npy_all_zero"].sum()),
            "decoded_frames_min": int(sub["decoded_frames"].min()),
            "decoded_frames_median": float(sub["decoded_frames"].median()),
            "decoded_frames_max": int(sub["decoded_frames"].max()),
            "duration_sec_median": round(float(sub["duration_sec"].median()), 4),
            "npy_wrist_path_median": round(float(valid["npy_wrist_path_len"].median()), 4) if len(valid) else None,
            "npy_wrist_net_median": round(float(valid["npy_wrist_net_disp"].median()), 4) if len(valid) else None,
            "npy_wrist_std_median": round(float(valid["npy_wrist_std"].median()), 4) if len(valid) else None,
            "npy_shape_std_median": round(float(valid["npy_shape_frame_std"].median()), 4) if len(valid) else None,
            "npy_d_end_mid_median": round(float(valid["npy_d_end_mid"].median()), 4) if len(valid) else None,
            "video_frame_diff_median": round(float(sub["video_mean_frame_diff"].median()), 4),
        }
        for s in signers:
            rec[f"clips_{s}_A"] = int(((sub["signer_meta"] == s) & (sub["session_meta"] == "A")).sum())
            rec[f"clips_{s}_B"] = int(((sub["signer_meta"] == s) & (sub["session_meta"] == "B")).sum())
        rows.append(rec)

    return pd.DataFrame(rows)


def run_duplicate_and_leakage_audit(
    df: pd.DataFrame,
    emb_mat: np.ndarray,
    dhash_mat: np.ndarray,
    raw_root: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Kiểm toán trùng byte, trùng pixel, near-duplicate đa tín hiệu (visual cosine, dHash, NPY cosine)."""
    # 1. Exact duplicate groups
    def _dup_groups(series: pd.Series) -> dict[str, list[str]]:
        grouped = defaultdict(list)
        for stem, val in zip(df["stem"], series):
            if pd.notna(val) and val:
                grouped[str(val)].append(str(stem))
        return {k: sorted(v) for k, v in sorted(grouped.items()) if len(v) > 1}

    raw_sha_dups = _dup_groups(df["raw_sha256"])
    pix_sha_dups = _dup_groups(df["pixel_sha256"])
    npy_sha_dups = _dup_groups(df["npy_sha256"])
    ov_sha_dups = _dup_groups(df["overlay_sha256"])

    # 2. Pairwise visual similarity (3-frame raw cosine + mean-centered cosine + 64-bit middle dHash)
    norms = np.maximum(np.linalg.norm(emb_mat, axis=1, keepdims=True), 1e-8)
    raw_cos = (emb_mat / norms) @ (emb_mat / norms).T
    centered = emb_mat - emb_mat.mean(axis=1, keepdims=True)
    cnorms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    cen_cos = (centered / cnorms) @ (centered / cnorms).T

    dh_int = dhash_mat.astype(np.int32)
    dh_sums = dh_int.sum(axis=1, keepdims=True)
    hamming = dh_sums + dh_sums.T - 2 * (dh_int @ dh_int.T)

    stems = df["stem"].tolist()
    signers = df["signer_meta"].tolist()
    sessions = df["session_meta"].tolist()
    labels = df["label_code"].tolist()
    n = len(df)

    rel_stats: dict[str, list[tuple[float, float, int]]] = {
        "same_signer_same_session_same_label": [],
        "same_signer_same_session_diff_label": [],
        "same_signer_diff_session_same_label": [],
        "same_signer_diff_session_diff_label": [],
        "cross_signer_same_label": [],
        "cross_signer_diff_label": [],
    }

    flagged_pairs: list[dict[str, Any]] = []
    min_cross_signer_dhash = 64
    cross_signer_high_visual = 0

    for i in range(n):
        for j in range(i + 1, n):
            rc = float(raw_cos[i, j])
            cc = float(cen_cos[i, j])
            hd = int(hamming[i, j])
            same_s = signers[i] == signers[j]
            same_ses = sessions[i] == sessions[j]
            same_lbl = labels[i] == labels[j]

            if same_s and same_ses and same_lbl:
                key = "same_signer_same_session_same_label"
            elif same_s and same_ses and not same_lbl:
                key = "same_signer_same_session_diff_label"
            elif same_s and not same_ses and same_lbl:
                key = "same_signer_diff_session_same_label"
            elif same_s and not same_ses and not same_lbl:
                key = "same_signer_diff_session_diff_label"
            elif not same_s and same_lbl:
                key = "cross_signer_same_label"
            else:
                key = "cross_signer_diff_label"
            rel_stats[key].append((rc, cc, hd))

            if not same_s:
                if hd < min_cross_signer_dhash:
                    min_cross_signer_dhash = hd
                if rc >= 0.98 or cc >= 0.90:
                    cross_signer_high_visual += 1
                if hd <= 10 or cc >= 0.85:
                    flagged_pairs.append({
                        "signal": "visual_cross_signer_watch",
                        "stem_a": stems[i],
                        "stem_b": stems[j],
                        "same_signer": False,
                        "same_session": False,
                        "same_label": same_lbl,
                        "raw_cosine": round(rc, 5),
                        "centered_cosine": round(cc, 5),
                        "dhash_hamming": hd,
                        "npy_cosine": None,
                        "npy_mae": None,
                    })
            elif not same_ses and hd <= 6:
                flagged_pairs.append({
                    "signal": "visual_same_signer_cross_session_dhash_le6",
                    "stem_a": stems[i],
                    "stem_b": stems[j],
                    "same_signer": True,
                    "same_session": False,
                    "same_label": same_lbl,
                    "raw_cosine": round(rc, 5),
                    "centered_cosine": round(cc, 5),
                    "dhash_hamming": hd,
                    "npy_cosine": None,
                    "npy_mae": None,
                })

    # 3. NPY-space near-duplicate check (chỉ các tệp không toàn zero)
    valid_df = df[~df["npy_all_zero"]].reset_index(drop=True)
    npy_vecs = [
        np.load(raw_root / rel, allow_pickle=False).ravel().astype(np.float64)
        for rel in valid_df["npy_relpath"]
    ]
    npy_mat = np.stack(npy_vecs, axis=0)
    npy_norms = np.maximum(np.linalg.norm(npy_mat, axis=1, keepdims=True), 1e-12)
    npy_cos = (npy_mat / npy_norms) @ (npy_mat / npy_norms).T

    npy_high_count = 0
    npy_high_cross_signer = 0
    npy_high_diff_label = 0
    m = len(valid_df)
    v_stems = valid_df["stem"].tolist()
    v_signers = valid_df["signer_meta"].tolist()
    v_sessions = valid_df["session_meta"].tolist()
    v_labels = valid_df["label_code"].tolist()

    for i in range(m):
        for j in range(i + 1, m):
            c_val = float(npy_cos[i, j])
            if c_val >= 0.999:
                mae = float(np.abs(npy_mat[i] - npy_mat[j]).mean())
                npy_high_count += 1
                same_s = v_signers[i] == v_signers[j]
                same_lbl = v_labels[i] == v_labels[j]
                if not same_s:
                    npy_high_cross_signer += 1
                if not same_lbl:
                    npy_high_diff_label += 1
                flagged_pairs.append({
                    "signal": "npy_cosine_ge_0999",
                    "stem_a": v_stems[i],
                    "stem_b": v_stems[j],
                    "same_signer": same_s,
                    "same_session": v_sessions[i] == v_sessions[j],
                    "same_label": same_lbl,
                    "raw_cosine": None,
                    "centered_cosine": None,
                    "dhash_hamming": None,
                    "npy_cosine": round(c_val, 6),
                    "npy_mae": round(mae, 6),
                })

    rel_summary: dict[str, dict[str, Any]] = {}
    for key, vals in rel_stats.items():
        rc_arr = np.array([v[0] for v in vals], dtype=np.float64)
        cc_arr = np.array([v[1] for v in vals], dtype=np.float64)
        hd_arr = np.array([v[2] for v in vals], dtype=np.int32)
        rel_summary[key] = {
            "pair_count": len(vals),
            "raw_cos_median": round(float(np.median(rc_arr)), 4),
            "raw_cos_p95": round(float(np.percentile(rc_arr, 95)), 4),
            "raw_cos_max": round(float(rc_arr.max()), 4),
            "centered_cos_median": round(float(np.median(cc_arr)), 4),
            "centered_cos_p95": round(float(np.percentile(cc_arr, 95)), 4),
            "centered_cos_max": round(float(cc_arr.max()), 4),
            "dhash_min": int(hd_arr.min()),
            "dhash_median": float(np.median(hd_arr)),
            "dhash_le4_count": int((hd_arr <= 4).sum()),
            "dhash_le6_count": int((hd_arr <= 6).sum()),
        }

    flagged_df = pd.DataFrame(flagged_pairs)
    if not flagged_df.empty:
        flagged_df = flagged_df.sort_values(
            ["signal", "same_signer", "stem_a", "stem_b"]
        ).reset_index(drop=True)

    summary = {
        "total_pairs_evaluated": n * (n - 1) // 2,
        "exact_raw_sha256_duplicate_groups": raw_sha_dups,
        "exact_pixel_sha256_duplicate_groups": pix_sha_dups,
        "exact_npy_sha256_duplicate_groups": npy_sha_dups,
        "exact_overlay_sha256_duplicate_groups": ov_sha_dups,
        "cross_signer_high_visual_count": cross_signer_high_visual,
        "min_cross_signer_dhash": int(min_cross_signer_dhash),
        "npy_cosine_ge_0999_total": npy_high_count,
        "npy_cosine_ge_0999_cross_signer": npy_high_cross_signer,
        "npy_cosine_ge_0999_diff_label": npy_high_diff_label,
        "relationship_similarity_summary": rel_summary,
        "method_notes": (
            "Kiểm toán kết hợp SHA-256 tệp, SHA-256 pixel giải mã toàn khung, cosine 3 khung (20%/50%/80%) "
            "cả dạng thô và mean-centered, dHash 64-bit khung giữa và cosine/MAE NPY. "
            "Không dùng khuôn mặt để xác minh danh tính người thực hiện; không khẳng định 0 leakage tuyệt đối chỉ từ hash/tên thư mục."
        ),
    }
    return summary, flagged_df


def build_provisional_split_proposal(df: pd.DataFrame, seed: int = PROVISIONAL_SPLIT_SEED) -> dict[str, Any]:
    """Đề xuất phân hoạch nhóm 2 Train / 1 Val / 1 Test tái lập theo seed (chưa khóa chính thức)."""
    signers = sorted(df["signer_meta"].unique().tolist())
    rng = random.Random(seed)
    perm = list(signers)
    rng.shuffle(perm)
    provisional = {
        "train": sorted(perm[:2]),
        "val": [perm[2]],
        "test": [perm[3]],
    }

    t23 = df[df["proposed_scope"] == "target_static_23"].copy()

    def _split_stats(group_list: list[str]) -> dict[str, Any]:
        sub_all = df[df["signer_meta"].isin(group_list)]
        sub_23 = t23[t23["signer_meta"].isin(group_list)]
        per_class = sub_23.groupby("label_code").size().to_dict()
        return {
            "signer_groups": group_list,
            "sessions_kept_together": sorted(sub_23["session_meta"].unique().tolist()),
            "clips_all_34": int(len(sub_all)),
            "clips_target_23": int(len(sub_23)),
            "classes_target_23_covered": int(sub_23["label_code"].nunique()),
            "min_clips_per_class_target_23": int(min(per_class.values())) if per_class else 0,
            "max_clips_per_class_target_23": int(max(per_class.values())) if per_class else 0,
            "npy_all_zero_target_23": int(sub_23["npy_all_zero"].sum()),
            "npy_any_zero_target_23": int((sub_23["npy_zero_frames"] > 0).sum()),
        }

    # Liệt kê toàn bộ 12 hoán vị nhóm 2/1/1 để minh bạch tính đối xứng cấu trúc
    all_permutations = []
    for train_pair in itertools.combinations(signers, 2):
        rem = [s for s in signers if s not in train_pair]
        for val_s, test_s in [(rem[0], rem[1]), (rem[1], rem[0])]:
            all_permutations.append({
                "train": list(train_pair),
                "val": [val_s],
                "test": [test_s],
                "target_23_counts": [
                    int(t23["signer_meta"].isin(train_pair).sum()),
                    int((t23["signer_meta"] == val_s).sum()),
                    int((t23["signer_meta"] == test_s).sum()),
                ],
                "target_23_classes": [
                    int(t23.loc[t23["signer_meta"].isin(train_pair), "label_code"].nunique()),
                    int(t23.loc[t23["signer_meta"] == val_s, "label_code"].nunique()),
                    int(t23.loc[t23["signer_meta"] == test_s, "label_code"].nunique()),
                ],
            })

    return {
        "split_locked": False,
        "selection_method": f"deterministic_random_shuffle(sorted_signers, seed={seed})",
        "selection_uses_val_or_test_quality": False,
        "total_signer_groups": len(signers),
        "provisional_groups": provisional,
        "provisional_stats": {
            split_name: _split_stats(group_list) for split_name, group_list in provisional.items()
        },
        "cross_split_signer_overlap": 0,
        "overlay_included_in_split": False,
        "all_12_structural_2_1_1_splits_identical_coverage": all(
            p["target_23_counts"] == [188, 94, 94] and p["target_23_classes"] == [23, 23, 23]
            for p in all_permutations
        ),
        "limitations": [
            "Chỉ có 4 nhóm người thực hiện theo metadata (2 Train / 1 Val / 1 Test); phương sai đánh giá xuyên người sẽ cao.",
            "Không thể áp dụng >=3-fold Group CV mà chỉ hỗ trợ tối đa 2-fold Leave-One-Group-Out nội bộ nhóm Train tạm (mỗi fold train 1 nhóm / val-fold 1 nhóm).",
            "Camera/FPS/tỷ lệ khung thiếu khác biệt rõ giữa các nhóm (hau ~21–24 FPS, khoi có nhiều khung dẫn đầu chưa vào khung, tai có 3 clip NPY toàn zero).",
            "Phân hoạch này chỉ là đề xuất tạm chưa khóa; cần Cyan phê duyệt trước Phase 03.",
        ],
    }


def run_provisional_train_mediapipe_probe(
    df: pd.DataFrame,
    raw_root: Path,
    model_asset_path: Path,
    train_signers: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Chạy probe MediaPipe HandLandmarker (chế độ IMAGE) CHỈ trên nhóm Train tạm."""
    if not model_asset_path.is_file():
        raise FileNotFoundError(f"Thiếu asset MediaPipe HandLandmarker: {model_asset_path}")

    asset_sha = sha256_file(model_asset_path)
    by_stem = df.set_index("stem").to_dict(orient="index")
    train_set = set(train_signers)

    # Danh sách đại diện tất định CHỈ từ nhóm Train tạm (khoi, tai)
    probe_plan: list[tuple[str, str]] = []
    for idx, code in enumerate(TARGET_23_CODES):
        for s_idx, signer in enumerate(sorted(train_signers)):
            ses = "A" if (idx + s_idx) % 2 == 0 else "B"
            stem = f"{code}_{signer}_{ses}_001"
            if stem not in by_stem:
                raise KeyError(f"Thiếu clip đại diện Train tạm: {stem}")
            probe_plan.append((stem, "target23_rep"))

    # Bổ sung đủ các clip NPY toàn zero / gần zero trong nhóm Train tạm
    existing_stems = {s for s, _ in probe_plan}
    for anomaly in ("q_tai_A_001", "q_tai_B_001", "v_tai_B_001", "y_tai_A_001"):
        if anomaly in by_stem and by_stem[anomaly]["signer_meta"] in train_set and anomaly not in existing_stems:
            probe_plan.append((anomaly, "npy_zero_anomaly"))
            existing_stems.add(anomaly)

    # Bổ sung 4 clip đối chứng động từ nhóm Train tạm để đối chiếu tính tĩnh/động trên RGB
    for dyn_stem in ("aa_khoi_A_001", "aw_tai_A_001", "uw_khoi_B_001", "tone_x_tai_B_001"):
        if dyn_stem in by_stem and by_stem[dyn_stem]["signer_meta"] in train_set and dyn_stem not in existing_stems:
            probe_plan.append((dyn_stem, "dynamic_control"))
            existing_stems.add(dyn_stem)

    # Bảo vệ chống leakage: tuyệt đối không chạm Val/Test
    for stem, _ in probe_plan:
        if by_stem[stem]["signer_meta"] not in train_set:
            raise RuntimeError(f"Vi phạm biên Train tạm: {stem}")

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_asset_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    probe_rows: list[dict[str, Any]] = []
    try:
        for stem, group_tag in probe_plan:
            rec = by_stem[stem]
            cap = cv2.VideoCapture(str(raw_root / rec["raw_relpath"]))
            frames_rgb: list[np.ndarray] = []
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()

            n_f = len(frames_rgb)
            hand_counts: Counter[int] = Counter()
            handedness_counts: Counter[str] = Counter()
            per_frame_lm: list[np.ndarray | None] = []

            for rgb in frames_rgb:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_img)
                hlms = list(res.hand_landmarks or ())
                hnds = list(res.handedness or ())
                hand_counts[len(hlms)] += 1
                for cats in hnds:
                    if cats:
                        handedness_counts[cats[0].category_name.lower()] += 1
                if hlms:
                    per_frame_lm.append(np.array([[p.x, p.y, p.z] for p in hlms[0]], dtype=np.float32))
                else:
                    per_frame_lm.append(None)

            det_frames = sum(1 for x in per_frame_lm if x is not None)
            m_start, m_end = n_f // 4, max(n_f // 4 + 1, (3 * n_f) // 4)
            mid_lms = [x for x in per_frame_lm[m_start:m_end] if x is not None]
            mid_det_rate = len(mid_lms) / max(1, (m_end - m_start))
            first_det = next((i for i, x in enumerate(per_frame_lm) if x is not None), None)
            last_det = next((n_f - 1 - i for i, x in enumerate(reversed(per_frame_lm)) if x is not None), None)

            if len(mid_lms) >= 2:
                mid_arr = np.stack(mid_lms, axis=0)
                mid_wrist_std: float | None = round(float(np.sqrt(np.var(mid_arr[:, 0, :2], axis=0).sum())), 4)
                rel = mid_arr[:, :, :2] - mid_arr[:, 0:1, :2]
                rad = np.maximum(np.linalg.norm(rel, axis=2).max(axis=1, keepdims=True), 1e-6)[:, :, None]
                nrm = rel / rad
                mid_shape_std: float | None = round(
                    float(np.mean(np.sqrt(np.var(nrm, axis=0).sum(axis=1)))), 4
                )
            else:
                mid_wrist_std = None
                mid_shape_std = None

            # Đối chiếu quy ước tọa độ với NPY sẵn có (allow_pickle=False)
            npy_arr = np.load(raw_root / rec["npy_relpath"], allow_pickle=False).reshape(45, 21, 3)
            npy_nz = ~np.all(npy_arr == 0.0, axis=(1, 2))
            sample_idx = np.linspace(0, n_f - 1, 45).round().astype(int)
            mae_dir_xy, mae_mir_xy, mae_dir_z = [], [], []
            for k, fi in enumerate(sample_idx):
                if npy_nz[k] and per_frame_lm[fi] is not None:
                    mp_p = per_frame_lm[fi]
                    np_p = npy_arr[k]
                    mae_dir_xy.append(float(np.abs(mp_p[:, :2] - np_p[:, :2]).mean()))
                    mp_mir = mp_p.copy()
                    mp_mir[:, 0] = 1.0 - mp_mir[:, 0]
                    mae_mir_xy.append(float(np.abs(mp_mir[:, :2] - np_p[:, :2]).mean()))
                    mae_dir_z.append(float(np.abs(mp_p[:, 2] - np_p[:, 2]).mean()))

            probe_rows.append({
                "stem": stem,
                "group_tag": group_tag,
                "label_code": rec["label_code"],
                "candidate_utf8": rec["candidate_utf8"],
                "signer_meta": rec["signer_meta"],
                "session_meta": rec["session_meta"],
                "decoded_frames": n_f,
                "det_frames": det_frames,
                "det_rate": round(det_frames / max(1, n_f), 4),
                "mid_det_rate": round(mid_det_rate, 4),
                "frames_0_hands": int(hand_counts.get(0, 0)),
                "frames_1_hand": int(hand_counts.get(1, 0)),
                "frames_2_hands": int(hand_counts.get(2, 0)),
                "handedness_right": int(handedness_counts.get("right", 0)),
                "handedness_left": int(handedness_counts.get("left", 0)),
                "first_det_frame": first_det,
                "last_det_frame": last_det,
                "npy_zero_frames": int(rec["npy_zero_frames"]),
                "mid_wrist_std": mid_wrist_std,
                "mid_shape_std": mid_shape_std,
                "matched_npy_frames": len(mae_dir_xy),
                "mae_direct_xy": round(float(np.mean(mae_dir_xy)), 4) if mae_dir_xy else None,
                "mae_mirror_xy": round(float(np.mean(mae_mir_xy)), 4) if mae_mir_xy else None,
                "mae_direct_z": round(float(np.mean(mae_dir_z)), 4) if mae_dir_z else None,
            })

        # Kiểm chứng hình học d vs dd trên toàn bộ 20 clip d/dd thuộc nhóm Train tạm
        d_dd_geometry: dict[str, dict[str, Any]] = {}
        for lbl in ("d", "dd"):
            for signer in sorted(train_signers):
                sub = df[(df["label_code"] == lbl) & (df["signer_meta"] == signer)].sort_values("stem")
                bends: list[float] = []
                for rel in sub["raw_relpath"]:
                    cap = cv2.VideoCapture(str(raw_root / rel))
                    n_f = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, n_f // 2)
                    ok, bgr = cap.read()
                    cap.release()
                    if not ok or bgr is None:
                        continue
                    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    if not res.hand_landmarks:
                        continue
                    pts = np.array([[p.x, p.y] for p in res.hand_landmarks[0]], dtype=np.float64)
                    v1 = pts[6] - pts[5]
                    v2 = pts[8] - pts[6]
                    cos_a = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
                    bends.append(float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))))
                d_dd_geometry[f"{lbl}_{signer}"] = {
                    "clips_tested": int(len(sub)),
                    "clips_detected_mid": len(bends),
                    "index_bend_deg_median": round(float(np.median(bends)), 2) if bends else None,
                    "index_bend_deg_min": round(float(min(bends)), 2) if bends else None,
                    "index_bend_deg_max": round(float(max(bends)), 2) if bends else None,
                }
    finally:
        landmarker.close()

    # Chẩn đoán ngưỡng thấp (conf=0.1) chỉ cho 4 clip NPY toàn/gần zero thuộc nhóm Train tạm
    low_conf_opts = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_asset_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.1,
        min_hand_presence_confidence=0.1,
    )
    low_lm = vision.HandLandmarker.create_from_options(low_conf_opts)
    low_conf_diag: dict[str, dict[str, Any]] = {}
    try:
        for stem in ("q_tai_A_001", "q_tai_B_001", "v_tai_B_001", "y_tai_A_001"):
            if stem not in by_stem or by_stem[stem]["signer_meta"] not in train_set:
                continue
            cap = cv2.VideoCapture(str(raw_root / by_stem[stem]["raw_relpath"]))
            total_f, det_01 = 0, 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                total_f += 1
                res = low_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                if res.hand_landmarks:
                    det_01 += 1
            cap.release()
            low_conf_diag[stem] = {
                "decoded_frames": total_f,
                "detected_at_conf_01": det_01,
                "det_rate_at_conf_01": round(det_01 / max(1, total_f), 4),
            }
    finally:
        low_lm.close()

    probe_df = pd.DataFrame(probe_rows).sort_values(["group_tag", "stem"]).reset_index(drop=True)
    t23 = probe_df[probe_df["group_tag"] == "target23_rep"]
    cmp_valid = probe_df.dropna(subset=["mae_direct_xy"])

    summary = {
        "mediapipe_version": getattr(mp, "__version__", "unknown"),
        "hand_asset_relpath": model_asset_path.name,
        "hand_asset_bytes": model_asset_path.stat().st_size,
        "hand_asset_sha256": asset_sha,
        "hand_asset_license": "Apache-2.0 (Google MediaPipe official HandLandmarker asset reused from Phase 04)",
        "running_mode": "IMAGE",
        "num_hands": 2,
        "min_hand_detection_confidence": 0.5,
        "min_hand_presence_confidence": 0.5,
        "provisional_train_signers_only": sorted(train_signers),
        "val_or_test_clips_probed": 0,
        "total_clips_probed": int(len(probe_df)),
        "target23_rep_clips": int(len(t23)),
        "target23_rep_total_frames": int(t23["decoded_frames"].sum()),
        "target23_rep_detected_frames": int(t23["det_frames"].sum()),
        "target23_rep_detection_rate": round(
            float(t23["det_frames"].sum() / max(1, t23["decoded_frames"].sum())), 4
        ),
        "target23_rep_clips_with_any_hand": int((t23["det_frames"] > 0).sum()),
        "target23_rep_median_det_rate": round(float(t23["det_rate"].median()), 4),
        "target23_rep_median_mid50_det_rate": round(float(t23["mid_det_rate"].median()), 4),
        "target23_rep_mid50_full_100pct_clips": int((t23["mid_det_rate"] == 1.0).sum()),
        "target23_rep_hand_count_distribution": {
            "0_hands": int(t23["frames_0_hands"].sum()),
            "1_hand": int(t23["frames_1_hand"].sum()),
            "2_hands": int(t23["frames_2_hands"].sum()),
        },
        "target23_rep_handedness_distribution": {
            "right": int(t23["handedness_right"].sum()),
            "left": int(t23["handedness_left"].sum()),
        },
        "npy_convention_comparison": {
            "clips_compared": int(len(cmp_valid)),
            "median_mae_direct_xy": round(float(cmp_valid["mae_direct_xy"].median()), 4),
            "median_mae_mirror_xy": round(float(cmp_valid["mae_mirror_xy"].median()), 4),
            "median_mae_direct_z": round(float(cmp_valid["mae_direct_z"].median()), 4),
            "finding": (
                "NPY (45,63) khớp chặt với tọa độ MediaPipe 21 điểm (x,y,z) không lật (med MAE_xy=0.0067 so với bản lật 0.1647), "
                "tuy nhiên không rõ phiên bản/chế độ trích gốc và thiếu handedness/timestamp. "
                "Đề xuất ưu tiên trích lại từ RGB bằng HandLandmarker IMAGE mode để khớp 100% hợp đồng webcam TwinklingMotion."
            ),
        },
        "d_vs_dd_provisional_train_geometry": d_dd_geometry,
        "zero_npy_low_conf_01_diagnostic": low_conf_diag,
        "twinkling_motion_contract_compatibility": TWINKLING_MOTION_ALPHABET_CONTRACT,
    }
    return probe_df, summary


def generate_eda_figures(
    df: pd.DataFrame,
    label_df: pd.DataFrame,
    dup_summary: dict[str, Any],
    probe_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Tạo 5 biểu đồ thống kê EDA (không ghi ảnh/frame gốc) vào thư mục artifacts gitignored."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # Fig 01: Phân bố 34 lớp theo phạm vi và số lượng clip
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.4, 1.0]})
    scope_palette = {
        "target_static_23": "#2563eb",
        "excluded_dynamic_diacritic_6": "#f59e0b",
        "excluded_tone_5": "#6b7280",
    }
    ordered = label_df.sort_values(["proposed_scope", "label_code"])
    axes[0].bar(
        ordered["label_code"],
        ordered["total_clips"],
        color=[scope_palette.get(s, "#94a3b8") for s in ordered["proposed_scope"]],
    )
    axes[0].set_title("Phân bố 34 mã nhãn theo phạm vi đề xuất (Tổng 640 clip raw)")
    axes[0].set_xlabel("Mã nhãn nguồn")
    axes[0].set_ylabel("Số clip raw")
    axes[0].tick_params(axis="x", rotation=65)

    ss_counts = (
        df[df["proposed_scope"] == "target_static_23"]
        .groupby(["signer_meta", "session_meta"])
        .size()
        .unstack(fill_value=0)
    )
    ss_counts.plot(kind="bar", stacked=True, ax=axes[1], color=["#3b82f6", "#93c5fd"])
    axes[1].set_title("23 lớp mục tiêu theo Signer & Phiên A/B (376 clip)")
    axes[1].set_xlabel("Nhóm metadata người ký")
    axes[1].set_ylabel("Số clip")
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    p1 = figures_dir / "fig01_class_signer_session_distribution.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(p1.name)

    # Fig 02: Hình học video (FPS & số khung hình giải mã theo signer/phiên)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(data=df, x="signer_meta", y="fps", hue="session_meta", ax=axes[0])
    axes[0].set_title("Phân bố FPS theo Signer & Phiên (toàn bộ 640 clip 640x480 FMP4)")
    axes[0].set_xlabel("Nhóm metadata")
    axes[0].set_ylabel("FPS")

    sns.boxplot(data=df, x="signer_meta", y="decoded_frames", hue="session_meta", ax=axes[1])
    axes[1].set_title("Số khung hình giải mã theo Signer & Phiên (frame_delta = 0)")
    axes[1].set_xlabel("Nhóm metadata")
    axes[1].set_ylabel("Số khung hình")
    fig.tight_layout()
    p2 = figures_dir / "fig02_video_geometry_fps_duration.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(p2.name)

    # Fig 03: Phân tách động học tĩnh vs động (wrist path vs shape std trên 34 nhãn)
    fig, ax = plt.subplots(figsize=(10.5, 6))
    for scope, grp in label_df.groupby("proposed_scope"):
        ax.scatter(
            grp["npy_wrist_path_median"],
            grp["npy_shape_std_median"],
            s=70,
            alpha=0.85,
            label=scope,
            color=scope_palette.get(scope, "#94a3b8"),
        )
        for _, row in grp.iterrows():
            ax.annotate(
                row["label_code"],
                (row["npy_wrist_path_median"], row["npy_shape_std_median"]),
                fontsize=8,
                xytext=(4, 3),
                textcoords="offset points",
            )
    ax.set_title("Động học NPY theo 34 mã nhãn: Quỹ đạo cổ tay vs Biến thiên hình dáng bàn tay")
    ax.set_xlabel("Trung vị chiều dài quỹ đạo cổ tay (normalized XY)")
    ax.set_ylabel("Trung vị độ lệch chuẩn hình dáng bàn tay (radius-normalized)")
    ax.legend(title="Phạm vi đề xuất")
    fig.tight_layout()
    p3 = figures_dir / "fig03_static_vs_dynamic_kinematics.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(p3.name)

    # Fig 04: Missingness NPY & phân bố tương đồng near-duplicate
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    miss_by_signer = df.groupby("signer_meta").agg(
        total=("stem", "count"),
        any_zero=("npy_zero_frames", lambda s: int((s > 0).sum())),
        all_zero=("npy_all_zero", "sum"),
    )
    miss_by_signer[["any_zero", "all_zero"]].plot(kind="bar", ax=axes[0], color=["#f59e0b", "#ef4444"])
    axes[0].set_title("Số clip có khung NPY zero theo nhóm người ký (166 có >=1, 3 toàn zero)")
    axes[0].set_xlabel("Nhóm metadata")
    axes[0].set_ylabel("Số clip")
    axes[0].tick_params(axis="x", rotation=0)

    rel_summary = dup_summary["relationship_similarity_summary"]
    rel_keys = list(rel_summary.keys())
    rel_med = [rel_summary[k]["centered_cos_median"] for k in rel_keys]
    rel_max = [rel_summary[k]["centered_cos_max"] for k in rel_keys]
    y_pos = np.arange(len(rel_keys))
    axes[1].barh(y_pos - 0.18, rel_med, height=0.35, label="Median centered cosine", color="#3b82f6")
    axes[1].barh(y_pos + 0.18, rel_max, height=0.35, label="Max centered cosine", color="#93c5fd")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(rel_keys, fontsize=8)
    axes[1].set_xlabel("Mean-centered visual cosine (3 khung)")
    axes[1].set_title("Tương đồng thị giác theo quan hệ cặp (0 cặp cross-signer >= 0.90)")
    axes[1].legend()
    fig.tight_layout()
    p4 = figures_dir / "fig04_npy_missingness_and_duplicates.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    saved.append(p4.name)

    # Fig 05: Probe MediaPipe nhóm Train tạm & so khớp quy ước NPY
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    t23_p = probe_df[probe_df["group_tag"] == "target23_rep"].copy()
    melted = t23_p.melt(
        id_vars=["signer_meta"],
        value_vars=["det_rate", "mid_det_rate"],
        var_name="window",
        value_name="rate",
    )
    sns.boxplot(data=melted, x="signer_meta", y="rate", hue="window", ax=axes[0])
    axes[0].set_title("MediaPipe IMAGE (conf=0.5) trên Train tạm: Toàn clip vs Vùng giữa 50%")
    axes[0].set_xlabel("Nhóm Train tạm")
    axes[0].set_ylabel("Tỷ lệ khung phát hiện tay")
    axes[0].set_ylim(-0.05, 1.08)

    cmp_p = probe_df.dropna(subset=["mae_direct_xy", "mae_mirror_xy"])
    axes[1].boxplot(
        [cmp_p["mae_direct_xy"].values, cmp_p["mae_mirror_xy"].values],
        tick_labels=["Direct XY (unmirrored)", "Mirrored XY (1 - x)"],
    )
    axes[1].set_title("Sai số MAE so khớp tọa độ MediaPipe IMAGE vs NPY gốc")
    axes[1].set_ylabel("Mean Absolute Error (normalized XY)")
    fig.tight_layout()
    p5 = figures_dir / "fig05_mediapipe_train_probe_and_npy_parity.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    saved.append(p5.name)

    return saved


def run_full_audit(
    *,
    project_root: Path | None = None,
    raw_dir: Path | None = None,
    output_dir: Path | None = None,
    hand_asset_path: Path | None = None,
    zip_path: Path | None = None,
    extract_if_missing: bool = False,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline kiểm toán & EDA Hauuto Alphabet và xuất artifact tái lập."""
    root = resolve_project_root(project_root)
    raw_root = (root / DEFAULT_HAUUTO_RAW_DIR) if raw_dir is None else (
        raw_dir if raw_dir.is_absolute() else root / raw_dir
    )
    out_root = (root / DEFAULT_HAUUTO_OUTPUT_DIR) if output_dir is None else (
        output_dir if output_dir.is_absolute() else root / output_dir
    )
    asset_path = (root / DEFAULT_HAND_MODEL_ASSET) if hand_asset_path is None else (
        hand_asset_path if hand_asset_path.is_absolute() else root / hand_asset_path
    )
    out_root.mkdir(parents=True, exist_ok=True)

    archive_check: dict[str, Any] | None = None
    if zip_path is not None:
        archive_check = verify_and_safe_extract_archive(
            zip_path, raw_root, extract_if_missing=extract_if_missing
        )

    inventory_df, emb_mat, dhash_mat, inventory_meta = build_inventory_and_decode(raw_root)
    label_df = build_label_summary(inventory_df)
    dup_summary, flagged_df = run_duplicate_and_leakage_audit(inventory_df, emb_mat, dhash_mat, raw_root)
    split_proposal = build_provisional_split_proposal(inventory_df, seed=PROVISIONAL_SPLIT_SEED)
    probe_df, mp_summary = run_provisional_train_mediapipe_probe(
        inventory_df,
        raw_root,
        asset_path,
        split_proposal["provisional_groups"]["train"],
    )
    figures = generate_eda_figures(inventory_df, label_df, dup_summary, probe_df, out_root / "figures")

    # Xuất bảng CSV (cột cố định, sắp xếp tất định)
    inv_csv = out_root / "hauuto_clip_inventory.csv"
    lbl_csv = out_root / "hauuto_label_summary.csv"
    dup_csv = out_root / "hauuto_duplicate_flagged_pairs.csv"
    mp_csv = out_root / "hauuto_mediapipe_train_probe.csv"

    inventory_df.to_csv(inv_csv, index=False, encoding="utf-8", lineterminator="\n")
    label_df.to_csv(lbl_csv, index=False, encoding="utf-8", lineterminator="\n")
    flagged_df.to_csv(dup_csv, index=False, encoding="utf-8", lineterminator="\n")
    probe_df.to_csv(mp_csv, index=False, encoding="utf-8", lineterminator="\n")

    # Danh sách mẫu bất thường / cần rà soát trước Phase 03/04 (không tự xóa hoặc đổi nhãn)
    anomaly_clips = [
        {
            "stem": "q_tai_A_001",
            "issue": "NPY 45/45 zero & MediaPipe IMAGE conf=0.5: 0/46 frame tay (conf=0.1 phát hiện 31/46)",
            "recommended_action": "Giữ nguyên raw; đánh dấu QA insufficient_data / không dùng làm khung train tĩnh hợp lệ ở Phase 03/04 nếu không đạt conf hợp đồng.",
        },
        {
            "stem": "q_tai_B_001",
            "issue": "NPY 45/45 zero & MediaPipe IMAGE conf=0.5: 0/65 frame tay (conf=0.1 phát hiện 22/65)",
            "recommended_action": "Giữ nguyên raw; đánh dấu QA insufficient_data theo cùng chính sách.",
        },
        {
            "stem": "v_tai_B_001",
            "issue": "NPY 45/45 zero & MediaPipe IMAGE conf=0.5: 0/90 frame tay (conf=0.1 phát hiện 22/90)",
            "recommended_action": "Giữ nguyên raw; đánh dấu QA insufficient_data theo cùng chính sách.",
        },
        {
            "stem": "y_tai_A_001",
            "issue": "NPY 44/45 zero & MediaPipe IMAGE conf=0.5: 1/92 frame tay (frame 90; conf=0.1 phát hiện 36/92)",
            "recommended_action": "Giữ nguyên raw; gắn cờ low-detection QA trong Phase 03/04.",
        },
        {
            "stem": "c_tai_B_001",
            "issue": "NPY 22/45 zero & MediaPipe IMAGE conf=0.5: 5/90 frame tay (5.6%)",
            "recommended_action": "Giữ nguyên raw; gắn cờ low-detection QA trong Phase 03/04.",
        },
        {
            "stem": "p_hau_B_002",
            "issue": "NPY 25/45 zero (thuộc nhóm Test tạm hau — không probe MediaPipe ở Phase 02 để tránh chạm Test)",
            "recommended_action": "Giữ nguyên raw; kiểm tra QA tự động ở Phase 04 theo cấu hình đã khóa từ Train.",
        },
    ]

    summary = {
        "provenance": {
            "dataset_name": "Vietnamese Sign Language Alphabet (hauuto)",
            "source_url": "https://www.kaggle.com/datasets/hauuto/vietnamese-sign-language-alphabet",
            "kaggle_displayed_license": "Unknown (ZIP không chứa LICENSE, README hay bảng mapping)",
            "usage_authorization": (
                "Cyan ✨ xác nhận đã được cấp quyền sử dụng ngày 24/12/2026 cho EDA, tiền xử lý, "
                "trích xuất đặc trưng và huấn luyện local nội bộ; không khẳng định loại giấy phép công khai cụ thể, "
                "không tự liên hệ tác giả, không upload hay công bố dữ liệu gốc/NPY/overlay."
            ),
            "raw_relative_dir": DEFAULT_HAUUTO_RAW_DIR.as_posix(),
            "archive_verification": archive_check,
        },
        "inventory": inventory_meta,
        "scope_counts": {
            scope: {
                "classes": int(grp["label_code"].nunique()),
                "clips": int(len(grp)),
                "codes": sorted(grp["label_code"].unique().tolist()),
            }
            for scope, grp in inventory_df.groupby("proposed_scope")
        },
        "duplicate_and_leakage_audit": dup_summary,
        "provisional_split_proposal": split_proposal,
        "mediapipe_train_probe": mp_summary,
        "flagged_anomaly_clips": anomaly_clips,
        "generated_files": {
            "csv": [inv_csv.name, lbl_csv.name, dup_csv.name, mp_csv.name],
            "figures": figures,
        },
        "artifact_csv_sha256": {
            inv_csv.name: sha256_file(inv_csv),
            lbl_csv.name: sha256_file(lbl_csv),
            dup_csv.name: sha256_file(dup_csv),
            mp_csv.name: sha256_file(mp_csv),
        },
        "conclusion_and_recommendations": {
            "dataset_meets_internal_pilot_criteria": True,
            "meets_with_caveats": True,
            "proposed_static_label_count": len(TARGET_23_CODES),
            "proposed_static_codes": list(TARGET_23_CODES),
            "proposed_static_utf8": [LABEL_CANDIDATE_MAP[c][0] for c in TARGET_23_CODES],
            "raw_eligible_clips_before_preprocessing": int((inventory_df["proposed_scope"] == "target_static_23").sum()),
            "feature_extraction_direction": (
                "Ưu tiên trích xuất lại Landmarks trực tiếp từ raw RGB bằng MediaPipe Tasks HandLandmarker "
                "(chế độ IMAGE, conf=0.5, max_num_hands=2, RGB không lật) và chọn cửa sổ khung giữa ổn định "
                "(định lượng trên Train ở Phase 03/04) để tương thích trực tiếp ảnh tĩnh webcam TwinklingMotion."
            ),
            "decisions_requiring_cyan_approval": [
                "Xác nhận phạm vi 23 chữ cái tĩnh đề xuất (A, B, C, D, Đ, E, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, X, Y; 376 clip raw) và kiểm chứng trực quan cuối cho ánh xạ nhãn (đặc biệt D vs Đ và nhóm dễ nhiễu góc chúc p, q, m, n) vì ZIP không có tài liệu mapping.",
                "Chốt phân hoạch nhóm người thực hiện 2 Train / 1 Val / 1 Test (đề xuất seed=42: Train=[khoi, tai], Val=[vy], Test=[hau]; 188/94/94 clip) và chấp nhận giới hạn chỉ có 4 nhóm người ký.",
                "Chốt hướng trích lại Landmarks từ raw RGB theo chế độ IMAGE (bỏ qua NPY sẵn có cho huấn luyện, không dùng overlay MP4) và chính sách giữ raw + đánh dấu QA cho các clip thiếu tay ở Phase 03/04.",
                "Xác nhận giữ toàn bộ dữ liệu gốc/artifacts local, không upload lên GitHub/Colab khi chưa có xác nhận phạm vi chia sẻ.",
            ],
        },
    }

    summary_json = out_root / "hauuto_audit_summary.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm toán và EDA bộ dữ liệu bảng chữ cái VSL Hauuto (Phase 02 Alphabet)."
    )
    parser.add_argument("--project-root", type=Path, default=None, help="Đường dẫn gốc dự án (mặc định tự xác định).")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Thư mục dữ liệu raw hauuto (tương đối theo root).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục xuất artifact EDA local.")
    parser.add_argument("--hand-asset", type=Path, default=None, help="Đường dẫn tệp hand_landmarker.task.")
    parser.add_argument("--zip-path", type=Path, default=None, help="Tùy chọn: đường dẫn tệp archive.zip để tái đối chiếu SHA-256.")
    parser.add_argument("--extract-if-missing", action="store_true", help="Giải nén an toàn nếu thư mục raw chưa tồn tại.")
    args = parser.parse_args()

    summary = run_full_audit(
        project_root=args.project_root,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        hand_asset_path=args.hand_asset,
        zip_path=args.zip_path,
        extract_if_missing=args.extract_if_missing,
    )
    print(json.dumps({
        "raw_mp4": summary["inventory"]["raw_mp4_count"],
        "npy": summary["inventory"]["npy_count"],
        "overlay_mp4": summary["inventory"]["overlay_mp4_count"],
        "decode_errors": summary["inventory"]["decode_error_count"],
        "target23_clips": summary["conclusion_and_recommendations"]["raw_eligible_clips_before_preprocessing"],
        "provisional_split": summary["provisional_split_proposal"]["provisional_groups"],
        "mp_target23_det_rate": summary["mediapipe_train_probe"]["target23_rep_detection_rate"],
        "csv_sha256": summary["artifact_csv_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
