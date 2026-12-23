"""Mô-đun kiểm kê và kiểm tra tính toàn vẹn dữ liệu VieSign-10K cục bộ.

Chức năng chính:
- Đối chiếu các file metadata chính thức (ISLR_447_all_rows.csv,
  ISLR_447classes_4252videos.csv, signer_assignment.csv, class_split_audit.csv,
  split_summary.json, validation_checks.csv) với thư mục video_raw/.
- Tính mã băm SHA-256 để phát hiện file video trùng lặp chính xác theo byte.
- Đọc thông số kỹ thuật video bằng OpenCV (khả năng mở, khung hình đầu tiên,
  FPS, số khung hình, độ phân giải, codec, thời lượng tính toán).
- Xuất bảng kiểm kê và báo cáo tổng hợp định dạng CSV/JSON vào thư mục cục bộ
  (mặc định artifacts/eda/), không ghi đường dẫn cá nhân tuyệt đối.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv"}
DEFAULT_DATASET_DIR = Path("data/raw/VieSign10K")
DEFAULT_OUTPUT_DIR = Path("artifacts/eda")


def resolve_project_root(start: Path | None = None) -> Path:
    """Tìm thư mục gốc dự án dựa trên tệp requirements.txt hoặc .gitignore."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "requirements.txt").is_file() and (candidate / ".gitignore").is_file():
            return candidate
    return current


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 của một tệp theo từng khối để tiết kiệm bộ nhớ."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def decode_fourcc(fourcc_int: int) -> str:
    """Chuyển mã FOURCC dạng số nguyên của OpenCV sang chuỗi ASCII đọc được."""
    chars = [chr((fourcc_int >> (8 * idx)) & 0xFF) for idx in range(4)]
    text = "".join(chars).strip("\x00").strip()
    return text if all(32 <= ord(ch) <= 126 for ch in text) else ""


def probe_video_file(file_path: Path, dataset_dir: Path) -> dict[str, Any]:
    """Đọc thông số kỹ thuật và mã băm SHA-256 cho một tệp video cục bộ."""
    rel_path = file_path.relative_to(dataset_dir).as_posix()
    file_size = file_path.stat().st_size
    sha256_hex = compute_sha256(file_path) if file_size > 0 else ""

    opened = False
    first_frame_ok = False
    width = 0
    height = 0
    fps = float("nan")
    frame_count = 0
    computed_duration_s = float("nan")
    fourcc = ""

    if file_size > 0:
        cap = cv2.VideoCapture(str(file_path))
        try:
            opened = bool(cap.isOpened())
            if opened:
                width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
                raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fourcc = decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))

                if math.isfinite(raw_fps) and raw_fps > 0:
                    fps = raw_fps
                if math.isfinite(raw_frames) and raw_frames > 0:
                    frame_count = int(round(raw_frames))
                if not math.isnan(fps) and frame_count > 0:
                    computed_duration_s = frame_count / fps

                ok, frame = cap.read()
                first_frame_ok = bool(ok and frame is not None and frame.size > 0)
        finally:
            cap.release()

    aspect_ratio = round(width / height, 4) if width > 0 and height > 0 else float("nan")
    is_readable = bool(file_size > 0 and opened and first_frame_ok and width > 0 and height > 0)

    return {
        "ID_video": file_path.stem,
        "relative_path": rel_path,
        "extension": file_path.suffix.lower(),
        "file_size_bytes": file_size,
        "sha256": sha256_hex,
        "video_opened": opened,
        "first_frame_ok": first_frame_ok,
        "is_readable": is_readable,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "fps": round(fps, 4) if not math.isnan(fps) else float("nan"),
        "frame_count": frame_count,
        "computed_duration_s": round(computed_duration_s, 4)
        if not math.isnan(computed_duration_s)
        else float("nan"),
        "fourcc": fourcc,
    }


def load_manifests(dataset_dir: Path) -> dict[str, Any]:
    """Đọc toàn bộ tệp metadata chính thức đi kèm bộ dữ liệu VieSign-10K."""
    required_files = [
        "ISLR_447_all_rows.csv",
        "ISLR_447classes_4252videos.csv",
        "signer_assignment.csv",
        "class_split_audit.csv",
        "validation_checks.csv",
        "split_summary.json",
    ]
    missing = [name for name in required_files if not (dataset_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu tệp metadata bắt buộc trong {dataset_dir}: {missing}")

    with (dataset_dir / "split_summary.json").open("r", encoding="utf-8") as handle:
        split_summary = json.load(handle)

    return {
        "all_rows": pd.read_csv(dataset_dir / "ISLR_447_all_rows.csv"),
        "si447": pd.read_csv(dataset_dir / "ISLR_447classes_4252videos.csv"),
        "signers": pd.read_csv(dataset_dir / "signer_assignment.csv"),
        "class_audit": pd.read_csv(dataset_dir / "class_split_audit.csv"),
        "validation_checks": pd.read_csv(dataset_dir / "validation_checks.csv"),
        "split_summary": split_summary,
    }


def verify_manifest_consistency(manifests: dict[str, Any]) -> dict[str, Any]:
    """Kiểm tra tính nhất quán giữa các manifest chính thức và tài liệu đi kèm."""
    df_all = manifests["all_rows"]
    df_si = manifests["si447"]
    df_sig = manifests["signers"]

    # Đối chiếu cột split của ISLR_447classes_4252videos.csv với split_signer_independent
    df_all_retained = df_all[df_all["split_signer_independent"] != "excluded"].copy()
    merged = df_si.merge(
        df_all_retained,
        on="ID_video",
        how="outer",
        suffixes=("_si447", "_all"),
    )

    si_split_matches = bool(
        len(merged) == len(df_si)
        and (merged["split_si447"] == merged["split_signer_independent"]).all()
        and (merged["Meaning_si447"] == merged["Meaning_all"]).all()
        and (merged["Signer_si447"] == merged["Signer_all"]).all()
    )

    # Kiểm tra phân tách người thực hiện (signer-disjoint) trong VieSign-SI447
    split_signers = {
        sp: set(df_si.loc[df_si["split"] == sp, "Signer"].unique())
        for sp in ("train", "val", "test")
    }
    overlap = {
        "train_val": len(split_signers["train"] & split_signers["val"]),
        "train_test": len(split_signers["train"] & split_signers["test"]),
        "val_test": len(split_signers["val"] & split_signers["test"]),
    }

    # Kiểm tra độ phủ lớp trong cả 3 tập train/val/test của VieSign-SI447
    classes_per_split = {
        sp: set(df_si.loc[df_si["split"] == sp, "Meaning"].unique())
        for sp in ("train", "val", "test")
    }
    all_si_classes = set(df_si["Meaning"].unique())
    classes_in_all_three = len(
        classes_per_split["train"] & classes_per_split["val"] & classes_per_split["test"]
    )

    # Kiểm tra trùng lặp Signer giữa các tập trong VieSign-1182 gốc
    orig_signers = {
        sp: set(df_all.loc[df_all["split"] == sp, "Signer"].unique())
        for sp in ("train", "valid", "test")
    }
    orig_overlap = {
        "train_valid": len(orig_signers["train"] & orig_signers["valid"]),
        "train_test": len(orig_signers["train"] & orig_signers["test"]),
        "valid_test": len(orig_signers["valid"] & orig_signers["test"]),
    }

    # Kiểm tra nhãn bất thường (chỉ chứa mã số/chữ cái dạng ID hoặc có khoảng trắng thừa)
    meanings_all = sorted(df_all["Meaning"].astype(str).unique())
    meanings_si = sorted(df_si["Meaning"].astype(str).unique())
    suspicious_labels_si = [
        lbl
        for lbl in meanings_si
        if lbl != lbl.strip()
        or lbl.startswith(("Y0", "A0", "B0", "D0", "V0", "W0", "T0"))
        or lbl.isdigit()
    ]

    return {
        "all_rows_count": int(len(df_all)),
        "all_rows_unique_videos": int(df_all["ID_video"].nunique()),
        "all_rows_duplicate_ids": int(df_all["ID_video"].duplicated().sum()),
        "all_rows_unique_classes": int(df_all["Meaning"].nunique()),
        "all_rows_unique_signers": int(df_all["Signer"].nunique()),
        "all_rows_null_counts": {k: int(v) for k, v in df_all.isna().sum().items()},
        "all_rows_orig_split_counts": {
            str(k): int(v) for k, v in df_all["split"].value_counts().items()
        },
        "all_rows_si_split_counts": {
            str(k): int(v) for k, v in df_all["split_signer_independent"].value_counts().items()
        },
        "si447_count": int(len(df_si)),
        "si447_unique_videos": int(df_si["ID_video"].nunique()),
        "si447_duplicate_ids": int(df_si["ID_video"].duplicated().sum()),
        "si447_unique_classes": int(len(all_si_classes)),
        "si447_unique_signers": int(df_si["Signer"].nunique()),
        "si447_columns": list(df_si.columns),
        "si447_has_split_signer_independent_col": "split_signer_independent" in df_si.columns,
        "si447_matches_all_rows_retained": si_split_matches,
        "si447_split_counts": {str(k): int(v) for k, v in df_si["split"].value_counts().items()},
        "si447_signer_counts_by_split": {k: len(v) for k, v in split_signers.items()},
        "si447_signer_overlap": overlap,
        "si447_classes_in_all_three_splits": classes_in_all_three,
        "viesign1182_signer_overlap": orig_overlap,
        "signer_assignment_total": int(len(df_sig)),
        "signer_assignment_by_split": {
            str(k): int(v) for k, v in df_sig["benchmark_split"].value_counts().items()
        },
        "suspicious_or_numeric_labels_in_si447": suspicious_labels_si,
        "total_labels_viesign1182": len(meanings_all),
    }


def build_inventory(
    dataset_dir: Path,
    output_dir: Path,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Chạy kiểm kê đầy đủ video_raw/ và các manifest, lưu kết quả vào output_dir."""
    video_dir = dataset_dir / "video_raw"
    if not video_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục video_raw tại {video_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifests = load_manifests(dataset_dir)
    manifest_audit = verify_manifest_consistency(manifests)

    all_files = sorted([p for p in video_dir.iterdir() if p.is_file()])
    non_video_files = [p.name for p in all_files if p.suffix.lower() not in VIDEO_EXTENSIONS]
    video_files = [p for p in all_files if p.suffix.lower() in VIDEO_EXTENSIONS]

    # Kiểm tra trùng tên gốc (stem) giữa các phần mở rộng khác nhau
    stem_counts = pd.Series([p.stem for p in video_files]).value_counts()
    duplicate_stems = stem_counts[stem_counts > 1].to_dict()

    # Đọc thông số kỹ thuật và SHA-256 trên toàn bộ video_raw/
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        probed_rows = list(
            executor.map(lambda p: probe_video_file(p, dataset_dir), video_files)
        )

    df_raw = pd.DataFrame(probed_rows)
    df_all = manifests["all_rows"].copy()
    df_si = manifests["si447"].copy()

    all_ids = set(df_all["ID_video"])
    si_ids = set(df_si["ID_video"])
    raw_ids = set(df_raw["ID_video"])

    df_raw["in_viesign1182"] = df_raw["ID_video"].isin(all_ids)
    df_raw["in_viesign_si447"] = df_raw["ID_video"].isin(si_ids)

    # Đánh dấu các tệp có nội dung byte trùng lặp chính xác qua SHA-256
    sha_counts = df_raw.loc[df_raw["sha256"] != "", "sha256"].value_counts()
    dup_hashes = set(sha_counts[sha_counts > 1].index)
    df_raw["is_exact_byte_duplicate"] = df_raw["sha256"].isin(dup_hashes)

    # Liên kết bảng manifest với thông số video thực đo
    df_1182 = df_all.merge(df_raw, on="ID_video", how="left")
    df_1182["duration_diff_s"] = (
        df_1182["computed_duration_s"] - df_1182["Duration (s)"]
    ).round(4)

    df_si447 = df_si.merge(df_raw, on="ID_video", how="left")
    df_si447["duration_diff_s"] = (
        df_si447["computed_duration_s"] - df_si447["Duration (s)"]
    ).round(4)

    # Tổng hợp các nhóm trùng lặp byte (nếu có)
    dup_groups_all = []
    if dup_hashes:
        for digest, grp in df_raw[df_raw["is_exact_byte_duplicate"]].groupby("sha256"):
            ids = sorted(grp["ID_video"].tolist())
            sub_1182 = df_all[df_all["ID_video"].isin(ids)]
            dup_groups_all.append(
                {
                    "sha256_prefix": digest[:16],
                    "count": len(ids),
                    "video_ids": ids,
                    "meanings_in_1182": sorted(sub_1182["Meaning"].unique().tolist()),
                    "signers_in_1182": sorted(
                        [int(x) for x in sub_1182["Signer"].unique().tolist()]
                    ),
                    "si447_splits": sorted(
                        sub_1182["split_signer_independent"].unique().tolist()
                    ),
                }
            )

    # Xuất các bảng inventory cục bộ
    df_raw.to_csv(output_dir / "video_inventory_all_raw.csv", index=False, encoding="utf-8-sig")
    df_1182.to_csv(output_dir / "inventory_viesign1182.csv", index=False, encoding="utf-8-sig")
    df_si447.to_csv(output_dir / "inventory_viesign_si447.csv", index=False, encoding="utf-8-sig")

    def summarize_quality(frame: pd.DataFrame, has_meta_duration: bool) -> dict[str, Any]:
        readable = frame["is_readable"].fillna(False)
        valid_fps = frame["fps"].dropna()
        valid_dur = frame["computed_duration_s"].dropna()
        res_series = (
            frame.loc[readable, "width"].astype(int).astype(str)
            + "x"
            + frame.loc[readable, "height"].astype(int).astype(str)
        )
        result: dict[str, Any] = {
            "total_rows": int(len(frame)),
            "missing_file_count": int(frame["relative_path"].isna().sum()),
            "zero_byte_count": int((frame["file_size_bytes"].fillna(0) == 0).sum()),
            "unreadable_count": int((~readable).sum()),
            "readable_count": int(readable.sum()),
            "exact_byte_duplicate_rows": int(frame["is_exact_byte_duplicate"].fillna(False).sum()),
            "extensions": {str(k): int(v) for k, v in frame["extension"].value_counts().items()},
            "fourcc_counts": {str(k): int(v) for k, v in frame["fourcc"].value_counts().items()},
            "fps_summary": {
                "missing_or_invalid": int(frame["fps"].isna().sum()),
                "min": float(valid_fps.min()) if len(valid_fps) else None,
                "median": float(valid_fps.median()) if len(valid_fps) else None,
                "max": float(valid_fps.max()) if len(valid_fps) else None,
                "top_values": {
                    str(round(float(k), 3)): int(v)
                    for k, v in valid_fps.round(3).value_counts().head(10).items()
                },
            },
            "computed_duration_s_summary": {
                "missing_or_invalid": int(frame["computed_duration_s"].isna().sum()),
                "min": float(valid_dur.min()) if len(valid_dur) else None,
                "p05": float(np.percentile(valid_dur, 5)) if len(valid_dur) else None,
                "median": float(valid_dur.median()) if len(valid_dur) else None,
                "mean": float(round(valid_dur.mean(), 4)) if len(valid_dur) else None,
                "p95": float(np.percentile(valid_dur, 95)) if len(valid_dur) else None,
                "max": float(valid_dur.max()) if len(valid_dur) else None,
                "under_0_5s": int((valid_dur < 0.5).sum()),
                "over_10s": int((valid_dur > 10.0).sum()),
            },
            "frame_count_summary": {
                "min": int(frame.loc[readable, "frame_count"].min()) if readable.any() else None,
                "median": float(frame.loc[readable, "frame_count"].median())
                if readable.any()
                else None,
                "max": int(frame.loc[readable, "frame_count"].max()) if readable.any() else None,
                "zero_or_invalid": int((frame["frame_count"].fillna(0) <= 0).sum()),
            },
            "top_resolutions": {str(k): int(v) for k, v in res_series.value_counts().head(15).items()},
            "unique_resolutions": int(res_series.nunique()),
        }
        if has_meta_duration:
            diff = frame["duration_diff_s"].abs().dropna()
            result["duration_vs_metadata_abs_diff_s"] = {
                "median": float(round(diff.median(), 4)) if len(diff) else None,
                "p95": float(round(float(np.percentile(diff, 95)), 4)) if len(diff) else None,
                "max": float(round(diff.max(), 4)) if len(diff) else None,
                "over_0_5s_count": int((diff > 0.5).sum()),
                "over_1_0s_count": int((diff > 1.0).sum()),
            }
        return result

    summary = {
        "scope": {
            "raw_video_files_probed": int(len(df_raw)),
            "non_video_files_in_video_raw": non_video_files,
            "duplicate_stems_in_video_raw": duplicate_stems,
            "missing_from_video_raw_in_viesign1182": sorted(all_ids - raw_ids),
            "missing_from_video_raw_in_viesign_si447": sorted(si_ids - raw_ids),
            "unindexed_raw_videos_not_in_viesign1182": int(len(raw_ids - all_ids)),
            "note_full_10k_manifest": (
                "VieSign10K.zip không chứa tệp manifest cho toàn bộ 10,515 video / 3,659 lớp; "
                "chỉ có manifest VieSign-1182 (7,664 dòng) và VieSign-SI447 (4,252 dòng)."
            ),
        },
        "manifest_audit": manifest_audit,
        "quality_all_raw_videos": summarize_quality(df_raw, has_meta_duration=False),
        "quality_viesign1182": summarize_quality(df_1182, has_meta_duration=True),
        "quality_viesign_si447": summarize_quality(df_si447, has_meta_duration=True),
        "exact_byte_duplicate_groups_count": len(dup_groups_all),
        "exact_byte_duplicate_groups_sample": dup_groups_all[:30],
        "missing_metadata_fields": [
            "Manifest đầy đủ cho 2,889 video chưa gắn nhãn trong video_raw/",
            "Nguồn gốc từng video (URL YouTube / QIPEDC) và điều kiện phân phối riêng từng nguồn",
            "Phương ngữ vùng miền VSL (Bắc/Trung/Nam)",
            "Thông tin nhân khẩu học người thực hiện hoặc tay thuận (chỉ có mã ẩn danh Signer 1..57)",
            "Góc quay, bối cảnh, điều kiện ánh sáng",
            "MediaPipe Landmarks trích xuất sẵn (chỉ cung cấp video thô)",
            "Cột class_id số nguyên (chỉ có nhãn văn bản Meaning)",
        ],
    }

    with (output_dir / "inventory_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    """Điểm vào dòng lệnh cho mô-đun kiểm kê VieSign-10K."""
    parser = argparse.ArgumentParser(description="Kiểm kê và đối chiếu dữ liệu VieSign-10K.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Đường dẫn tương đối hoặc cấu hình tới thư mục VieSign10K đã giải nén.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Thư mục lưu bảng kiểm kê và báo cáo JSON cục bộ.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Số luồng đọc thông số video song song.",
    )
    args = parser.parse_args()

    project_root = resolve_project_root()
    dataset_dir = (
        args.dataset_dir if args.dataset_dir.is_absolute() else project_root / args.dataset_dir
    )
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    )

    summary = build_inventory(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        max_workers=args.workers,
    )
    print(json.dumps(summary["scope"], ensure_ascii=False, indent=2))
    print("SI447 readable:", summary["quality_viesign_si447"]["readable_count"], "/", summary["quality_viesign_si447"]["total_rows"])
    print("Exact byte-duplicate groups (all raw):", summary["exact_byte_duplicate_groups_count"])


if __name__ == "__main__":
    main()
