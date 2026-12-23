"""Quy trình tiền xử lý video cơ bản có thể tái lập cho luồng Vocabulary (Phase 03).

Nguyên tắc thiết kế Phase 03:
- Xử lý trực tiếp theo nhu cầu (on-the-fly) từ video gốc, KHÔNG tạo bản sao video hàng loạt.
- Đọc tuần tự khung hình để bảo toàn thứ tự thời gian và tránh sai lệch -1 frame của
  CAP_PROP_FRAME_COUNT trên codec WebM/VP80 và VP90.
- Bảo toàn orientation gốc (tôn trọng CAP_PROP_ORIENTATION_AUTO), KHÔNG xoay/lật ngang
  tùy ý làm thay đổi hướng ký hiệu.
- Bảo toàn tỷ lệ khung hình (aspect ratio): nếu cần resize, chỉ dùng letterbox padding,
  tuyệt đối không stretch làm biến dạng hình học bàn tay/cơ thể.
- Chuyển đổi màu BGR -> RGB (contiguous uint8) sẵn sàng cho OpenCV/MediaPipe.
- KHÔNG trích toàn bộ MediaPipe landmarks hay feature tensor ở Phase 03;
  KHÔNG fit scaler/PCA/augmentation học từ dữ liệu; KHÔNG dùng Val/Test để điều chỉnh.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd

from src.data.inventory import resolve_project_root
from src.preprocessing.vocabulary_split import (
    DEFAULT_AUDIT_DIR,
    DEFAULT_SPLIT_DIR,
    LOCKED_VOCABULARY_15_CLASSES,
)

ColorSpace = Literal["RGB", "BGR"]
ResizeMode = Literal["none", "letterbox_max_side", "letterbox_fixed"]


@dataclass(frozen=True)
class VideoPreprocessConfig:
    """Cấu hình tiền xử lý video cơ bản (các thông số chuỗi/khung chưa khóa ở Phase 03)."""

    color_space: ColorSpace = "RGB"
    respect_orientation_meta: bool = True
    resize_mode: ResizeMode = "none"
    max_side: int | None = None
    target_size: tuple[int, int] | None = None  # (width, height) khi resize_mode == "letterbox_fixed"
    pad_value: tuple[int, int, int] = (0, 0, 0)
    enforce_consistent_frame_shape: bool = True
    max_frames: int | None = None  # Giới hạn chỉ dùng khi smoke-test; None = đọc toàn bộ clip


@dataclass(frozen=True)
class LetterboxTransform:
    """Thông số biến đổi letterbox để đảm bảo bảo toàn aspect ratio và ánh xạ ngược tọa độ."""

    orig_width: int
    orig_height: int
    out_width: int
    out_height: int
    scale: float
    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int


@dataclass
class VideoDecodeResult:
    """Kết quả giải mã và kiểm tra toàn vẹn một video clip."""

    ok: bool
    error_code: str | None
    error_message: str | None
    relative_path: str
    fps: float
    declared_frame_count: int
    decoded_frame_count: int
    bad_frame_count: int
    shape_mismatch_count: int
    orientation_meta_deg: float
    orientation_auto_applied: bool
    timestamp_source: str
    timestamps_monotonic: bool
    duration_s: float
    orig_shape: tuple[int, int, int] | None
    output_shape: tuple[int, int, int] | None
    color_space: ColorSpace
    letterbox: LetterboxTransform | None = None
    frames: np.ndarray | None = field(default=None, repr=False)
    frame_indices: np.ndarray | None = field(default=None, repr=False)
    timestamps_ms: np.ndarray | None = field(default=None, repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        """Chuyển sang dict gọn phục vụ lưu báo cáo JSON (không chứa mảng pixel)."""
        return {
            "ok": self.ok,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "relative_path": self.relative_path,
            "fps": round(self.fps, 4) if math.isfinite(self.fps) else None,
            "declared_frame_count": self.declared_frame_count,
            "decoded_frame_count": self.decoded_frame_count,
            "bad_frame_count": self.bad_frame_count,
            "shape_mismatch_count": self.shape_mismatch_count,
            "orientation_meta_deg": self.orientation_meta_deg,
            "orientation_auto_applied": self.orientation_auto_applied,
            "timestamp_source": self.timestamp_source,
            "timestamps_monotonic": self.timestamps_monotonic,
            "duration_s": round(self.duration_s, 4) if math.isfinite(self.duration_s) else None,
            "orig_shape": list(self.orig_shape) if self.orig_shape is not None else None,
            "output_shape": list(self.output_shape) if self.output_shape is not None else None,
            "color_space": self.color_space,
            "letterbox": asdict(self.letterbox) if self.letterbox is not None else None,
            "frames_dtype": str(self.frames.dtype) if self.frames is not None else None,
            "frames_contiguous": bool(self.frames.flags["C_CONTIGUOUS"])
            if self.frames is not None
            else None,
        }


def letterbox_frame(
    frame: np.ndarray,
    target_width: int,
    target_height: int,
    pad_value: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, LetterboxTransform]:
    """Thay đổi kích thước khung hình theo kiểu letterbox, bảo toàn nguyên vẹn aspect ratio."""
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target_width và target_height phải là số nguyên dương.")

    orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])
    scale = min(target_width / orig_w, target_height / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    pad_w = target_width - new_w
    pad_h = target_height - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        top=pad_top,
        bottom=pad_bottom,
        left=pad_left,
        right=pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )

    transform = LetterboxTransform(
        orig_width=orig_w,
        orig_height=orig_h,
        out_width=target_width,
        out_height=target_height,
        scale=round(scale, 6),
        pad_left=pad_left,
        pad_right=pad_right,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
    )
    return padded, transform


def _resize_with_aspect_preservation(
    frame: np.ndarray,
    config: VideoPreprocessConfig,
) -> tuple[np.ndarray, LetterboxTransform | None]:
    """Áp dụng chế độ resize đã chọn mà không bao giờ làm biến dạng tỷ lệ khung hình."""
    orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])

    if config.resize_mode == "none":
        return frame, None

    if config.resize_mode == "letterbox_max_side":
        if config.max_side is None or config.max_side <= 0:
            raise ValueError("Cần chỉ định max_side > 0 khi resize_mode='letterbox_max_side'.")
        longest = max(orig_w, orig_h)
        if longest <= config.max_side:
            return frame, LetterboxTransform(
                orig_width=orig_w,
                orig_height=orig_h,
                out_width=orig_w,
                out_height=orig_h,
                scale=1.0,
                pad_left=0,
                pad_right=0,
                pad_top=0,
                pad_bottom=0,
            )
        scale = config.max_side / longest
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, LetterboxTransform(
            orig_width=orig_w,
            orig_height=orig_h,
            out_width=new_w,
            out_height=new_h,
            scale=round(scale, 6),
            pad_left=0,
            pad_right=0,
            pad_top=0,
            pad_bottom=0,
        )

    if config.resize_mode == "letterbox_fixed":
        if config.target_size is None:
            raise ValueError("Cần chỉ định target_size=(w, h) khi resize_mode='letterbox_fixed'.")
        tw, th = config.target_size
        return letterbox_frame(frame, tw, th, pad_value=config.pad_value)

    raise ValueError(f"Chế độ resize không hỗ trợ: {config.resize_mode}")


def _apply_manual_orientation_if_needed(
    frame: np.ndarray,
    orientation_meta_deg: float,
    orientation_auto_applied: bool,
) -> np.ndarray:
    """Xoay khung hình đúng theo orientation metadata nếu OpenCV không tự xoay."""
    if orientation_auto_applied or not math.isfinite(orientation_meta_deg):
        return frame
    angle = int(round(orientation_meta_deg)) % 360
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def decode_video_clip(
    video_path: Path,
    config: VideoPreprocessConfig | None = None,
    display_relative_path: str | None = None,
) -> VideoDecodeResult:
    """Giải mã tuần tự 1 video clip với đầy đủ kiểm tra lỗi, orientation, thời gian và màu sắc."""
    cfg = config or VideoPreprocessConfig()
    rel_label = display_relative_path or video_path.name

    def _fail(code: str, message: str) -> VideoDecodeResult:
        return VideoDecodeResult(
            ok=False,
            error_code=code,
            error_message=message,
            relative_path=rel_label,
            fps=float("nan"),
            declared_frame_count=0,
            decoded_frame_count=0,
            bad_frame_count=0,
            shape_mismatch_count=0,
            orientation_meta_deg=0.0,
            orientation_auto_applied=False,
            timestamp_source="none",
            timestamps_monotonic=False,
            duration_s=float("nan"),
            orig_shape=None,
            output_shape=None,
            color_space=cfg.color_space,
        )

    if not video_path.exists() or not video_path.is_file():
        return _fail("FILE_NOT_FOUND", "Không tìm thấy tệp video.")
    if video_path.stat().st_size == 0:
        return _fail("EMPTY_FILE", "Tệp video có dung lượng 0 byte.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return _fail("UNOPENABLE_VIDEO", "OpenCV không mở được luồng video (hỏng hoặc sai định dạng).")

    orientation_auto_applied = False
    if cfg.respect_orientation_meta and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
        orientation_auto_applied = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) >= 0.5)

    orient_meta = (
        float(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        if hasattr(cv2, "CAP_PROP_ORIENTATION_META")
        else 0.0
    )
    if not math.isfinite(orient_meta):
        orient_meta = 0.0

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0) else float("nan")
    raw_decl = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    declared_frames = int(round(raw_decl)) if (math.isfinite(raw_decl) and raw_decl > 0) else 0

    frames_out: list[np.ndarray] = []
    frame_indices: list[int] = []
    pos_msec_list: list[float] = []
    bad_frames = 0
    shape_mismatches = 0
    orig_shape: tuple[int, int, int] | None = None
    first_transform: LetterboxTransform | None = None

    try:
        idx = 0
        while True:
            if cfg.max_frames is not None and len(frames_out) >= cfg.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
                bad_frames += 1
                idx += 1
                continue

            if cfg.respect_orientation_meta:
                frame = _apply_manual_orientation_if_needed(
                    frame, orient_meta, orientation_auto_applied
                )

            cur_shape = (int(frame.shape[0]), int(frame.shape[1]), int(frame.shape[2]))
            if orig_shape is None:
                orig_shape = cur_shape
            elif cur_shape != orig_shape:
                shape_mismatches += 1
                if cfg.enforce_consistent_frame_shape:
                    idx += 1
                    continue

            processed, transform = _resize_with_aspect_preservation(frame, cfg)
            if first_transform is None and transform is not None:
                first_transform = transform

            if cfg.color_space == "RGB":
                processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            processed = np.ascontiguousarray(processed, dtype=np.uint8)

            ts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            frames_out.append(processed)
            frame_indices.append(idx)
            pos_msec_list.append(ts_ms)
            idx += 1
    finally:
        cap.release()

    if not frames_out:
        return _fail("NO_DECODABLE_FRAMES", "Không giải mã được khung hình hợp lệ nào từ clip.")

    # Kiểm tra tính đơn điệu và hợp lệ của timestamp từ container; fallback sang FPS nếu cần
    pos_arr = np.asarray(pos_msec_list, dtype=np.float64)
    idx_arr = np.asarray(frame_indices, dtype=np.int32)
    valid_pos_msec = (
        len(pos_arr) == 1
        or (
            np.all(np.isfinite(pos_arr))
            and np.all(np.diff(pos_arr) >= -1e-3)
            and float(pos_arr[-1]) > float(pos_arr[0])
        )
    )
    if valid_pos_msec:
        timestamps_arr = pos_arr
        timestamp_source = "opencv_pos_msec"
    elif math.isfinite(fps) and fps > 0:
        timestamps_arr = idx_arr.astype(np.float64) * (1000.0 / fps)
        timestamp_source = "computed_from_fps"
    else:
        timestamps_arr = idx_arr.astype(np.float64)
        timestamp_source = "frame_index_fallback"

    monotonic = bool(len(timestamps_arr) <= 1 or np.all(np.diff(timestamps_arr) >= -1e-3))
    stacked = np.ascontiguousarray(np.stack(frames_out, axis=0), dtype=np.uint8)
    out_shape = (int(stacked.shape[1]), int(stacked.shape[2]), int(stacked.shape[3]))
    duration_s = (
        len(frames_out) / fps
        if (math.isfinite(fps) and fps > 0)
        else (float(timestamps_arr[-1] - timestamps_arr[0]) / 1000.0 if len(timestamps_arr) > 1 else 0.0)
    )

    return VideoDecodeResult(
        ok=True,
        error_code=None,
        error_message=None,
        relative_path=rel_label,
        fps=fps,
        declared_frame_count=declared_frames,
        decoded_frame_count=len(frames_out),
        bad_frame_count=bad_frames,
        shape_mismatch_count=shape_mismatches,
        orientation_meta_deg=orient_meta,
        orientation_auto_applied=orientation_auto_applied,
        timestamp_source=timestamp_source,
        timestamps_monotonic=monotonic,
        duration_s=duration_s,
        orig_shape=orig_shape,
        output_shape=out_shape,
        color_space=cfg.color_space,
        letterbox=first_transform,
        frames=stacked,
        frame_indices=idx_arr,
        timestamps_ms=timestamps_arr,
    )


def sample_temporal_indices_uniform(
    num_frames: int,
    target_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hàm minh họa lấy mẫu chỉ số thời gian đều và tạo valid_mask (chưa khóa target_length ở Phase 03).

    - Nếu num_frames >= target_length: chọn đều trên toàn trục [0, num_frames - 1], mask = True toàn bộ.
    - Nếu num_frames < target_length: giữ nguyên mọi frame hiện có, lặp chỉ số cuối nhưng đánh dấu
      mask = False ở phần đệm để mô hình/trích đặc trưng Phase 04 không hiểu nhầm là chuyển động thật.
    """
    if num_frames <= 0 or target_length <= 0:
        raise ValueError("num_frames và target_length phải dương.")
    if num_frames >= target_length:
        idxs = np.linspace(0, num_frames - 1, target_length).round().astype(np.int32)
        mask = np.ones(target_length, dtype=bool)
        return idxs, mask
    idxs = np.empty(target_length, dtype=np.int32)
    idxs[:num_frames] = np.arange(num_frames, dtype=np.int32)
    idxs[num_frames:] = num_frames - 1
    mask = np.zeros(target_length, dtype=bool)
    mask[:num_frames] = True
    return idxs, mask


def build_preprocessing_spec_draft() -> dict[str, Any]:
    """Đặc tả tiền xử lý video cơ bản Phase 03 và danh sách rõ các thông số CHƯA CHỐT (chờ Phase 04)."""
    return {
        "phase": "Phase 03: Data Splitting & Preprocessing - Vocabulary",
        "scope_note": (
            "Tiền xử lý video cơ bản có thể tái lập, chạy on-the-fly từ video gốc. "
            "Chưa trích toàn bộ MediaPipe landmarks/features và chưa học tham số từ dữ liệu."
        ),
        "locked_basic_video_rules": {
            "decoding_strategy": (
                "Đọc tuần tự toàn bộ khung hình bằng OpenCV VideoCapture; "
                "KHÔNG dựa vào CAP_PROP_FRAME_COUNT để seek do 24/302 clip VP80/VP90 chênh -1 frame."
            ),
            "temporal_order_and_timestamp": (
                "Bảo toàn nghiêm ngặt thứ tự khung hình tăng dần và timestamp (ms) đơn điệu; "
                "fallback sang frame_index * 1000 / fps nếu container thiếu timestamp."
            ),
            "orientation_policy": (
                "Bật CAP_PROP_ORIENTATION_AUTO=1 và tôn trọng CAP_PROP_ORIENTATION_META; "
                "KHÔNG xoay hay lật ngang (horizontal flip) tùy ý vì làm biến đổi ngữ nghĩa ký hiệu."
            ),
            "geometry_and_aspect_ratio": (
                "Bảo toàn aspect ratio tuyệt đối (không stretch); chỉ dùng giữ nguyên độ phân giải gốc "
                "hoặc letterbox padding kèm lưu hệ số scale/pad để ánh xạ ngược tọa độ."
            ),
            "color_space_for_mediapipe": "Chuyển BGR -> RGB, mảng contiguous uint8 (N, H, W, 3).",
            "storage_policy": "Xử lý on-the-fly khi đọc clip; KHÔNG tạo bản sao video đã resize hàng loạt.",
            "leakage_prevention": (
                "Không fit scaler/PCA/augmentation học từ dữ liệu trước split; "
                "mọi kiểm thử kỹ thuật tiền xử lý ở Phase 03 chỉ chạy trên mẫu Train nhỏ, "
                "tuyệt đối không dùng Val/Test để chọn tham số."
            ),
        },
        "deferred_parameters_not_locked_in_phase_03": {
            "target_fps_or_sequence_length_T": (
                "CHƯA CHỐT — cần kiểm chứng bằng chứng từ đặc trưng chuyển động ở Phase 04 "
                "(dải thời lượng thực tế 1.17s–6.48s, 30–181 frame, FPS 23.976–30.0)."
            ),
            "input_resize_resolution": (
                "CHƯA CHỐT — ưu tiên giữ nguyên độ phân giải gốc hoặc giới hạn cạnh dài theo "
                "tỷ lệ phát hiện landmark thực tế trên Train ở Phase 04 (tránh làm mờ tay trên clip nhỏ)."
            ),
            "landmark_subset_and_schema": (
                "CHƯA CHỐT — Phase 04 xác định bộ điểm mốc thực sự cần (2 bàn tay / thân trên) "
                "và bảo đảm tương thích hợp đồng đầu vào của TwinklingMotion."
            ),
            "coordinate_normalization_and_missing_hand_imputation": (
                "CHƯA CHỐT — chuẩn hóa tọa độ tương đối theo vai/cổ tay, xử lý frame mất tay, "
                "valid_mask và padding/truncation cuối cùng sẽ chốt ở Phase 04 trên Train."
            ),
            "data_dependent_scaling_pca_augmentation": (
                "CHƯA CHỐT — mọi scaler/PCA/augmentation (nếu có) chỉ được fit trên Train ở Phase 04–05."
            ),
        },
    }


def _select_diverse_train_probe_samples(train_df: pd.DataFrame) -> pd.DataFrame:
    """Chọn tất định một mẫu Train nhỏ đa dạng (15 clip: 1 clip/lớp, phủ đủ codec/FPS/orientation).

    CHỈ sử dụng tập Train — tuyệt đối không đọc Val hoặc Test.
    """
    selected_rows = []
    used_ids: set[str] = set()

    # Ưu tiên đảm bảo mẫu nhỏ chứa đủ: .webm VP80, .mp4 VP90, FPS 23.976, FPS 30.0, portrait (h>w), min/max frame
    special_filters = [
        ("fourcc == 'VP90'", train_df["fourcc"] == "VP90"),
        ("fps < 24.5", train_df["fps"] < 24.5),
        ("extension == '.webm'", train_df["extension"] == ".webm"),
        ("portrait (h > w)", train_df["height"] > train_df["width"]),
        ("shortest clip", train_df["decoded_frame_count"] == train_df["decoded_frame_count"].min()),
        ("longest clip", train_df["decoded_frame_count"] == train_df["decoded_frame_count"].max()),
    ]
    covered_classes: set[str] = set()

    for tag, mask in special_filters:
        candidates = train_df[mask & (~train_df["meaning"].isin(covered_classes))].sort_values("video_id")
        if candidates.empty:
            candidates = train_df[mask & (~train_df["video_id"].isin(used_ids))].sort_values("video_id")
        if not candidates.empty:
            row = candidates.iloc[0].to_dict()
            row["probe_reason"] = tag
            selected_rows.append(row)
            used_ids.add(str(row["video_id"]))
            covered_classes.add(str(row["meaning"]))

    # Bổ sung cho đủ đúng 1 clip đại diện cho mỗi lớp trong 15 lớp (tổng 15 clip nếu không trùng lớp)
    for cls in LOCKED_VOCABULARY_15_CLASSES:
        if cls in covered_classes:
            continue
        candidates = train_df[
            (train_df["meaning"] == cls) & (~train_df["video_id"].isin(used_ids))
        ].sort_values("video_id")
        if not candidates.empty:
            row = candidates.iloc[0].to_dict()
            row["probe_reason"] = "class_coverage"
            selected_rows.append(row)
            used_ids.add(str(row["video_id"]))
            covered_classes.add(cls)

    return pd.DataFrame(selected_rows).sort_values(["label_id", "video_id"]).reset_index(drop=True)


def probe_video_pipeline_on_train_sample(
    project_root: Path | None = None,
    split_rel_dir: Path = DEFAULT_SPLIT_DIR,
    audit_rel_dir: Path = DEFAULT_AUDIT_DIR,
    temp_dir_for_negative_tests: Path | None = None,
) -> dict[str, Any]:
    """Kiểm thử kỹ thuật pipeline tiền xử lý trên mẫu Train nhỏ + các ca lỗi tổng hợp.

    - Không chạm Val/Test.
    - Không trích toàn bộ MediaPipe landmarks.
    - Dọn sạch mọi file lỗi tổng hợp tạm ngay trong khối finally.
    """
    root = resolve_project_root(project_root)
    train_csv = root / split_rel_dir / "train.csv"
    audit_dir = root / audit_rel_dir
    audit_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv, encoding="utf-8")
    if not (train_df["split"] == "train").all():
        raise ValueError("Tệp train.csv chứa dòng không thuộc split='train'.")

    sample_df = _select_diverse_train_probe_samples(train_df)

    # 1. Chế độ mặc định (nguyên kích thước, RGB, giữ nguyên orientation & thứ tự thời gian)
    cfg_native = VideoPreprocessConfig(color_space="RGB", resize_mode="none")
    # 2. Chế độ kiểm thử letterbox bảo toàn aspect ratio (chỉ kiểm tra hình học trên cùng mẫu Train)
    cfg_letterbox = VideoPreprocessConfig(
        color_space="RGB",
        resize_mode="letterbox_fixed",
        target_size=(640, 480),
    )

    sample_results = []
    reproducibility_ok = True
    all_native_ok = True
    all_letterbox_ok = True

    for idx_row, row in enumerate(sample_df.itertuples(index=False)):
        vpath = root / str(row.relative_path)
        res_native = decode_video_clip(
            vpath, config=cfg_native, display_relative_path=str(row.relative_path)
        )
        res_lb = decode_video_clip(
            vpath, config=cfg_letterbox, display_relative_path=str(row.relative_path)
        )

        # Kiểm tra tái lập (chạy lần 2 trên 3 clip đầu và so sánh byte-exact frame & timestamp)
        repeat_exact_match: bool | None = None
        if idx_row < 3 and res_native.ok:
            res_repeat = decode_video_clip(
                vpath, config=cfg_native, display_relative_path=str(row.relative_path)
            )
            repeat_exact_match = bool(
                res_repeat.ok
                and res_native.frames is not None
                and res_repeat.frames is not None
                and np.array_equal(res_native.frames, res_repeat.frames)
                and np.array_equal(res_native.timestamps_ms, res_repeat.timestamps_ms)
            )
            if not repeat_exact_match:
                reproducibility_ok = False

        # Kiểm tra bảo toàn tỷ lệ khung hình của letterbox
        lb_aspect_preserved = False
        if res_lb.ok and res_lb.letterbox is not None:
            lb = res_lb.letterbox
            content_w = lb.out_width - lb.pad_left - lb.pad_right
            content_h = lb.out_height - lb.pad_top - lb.pad_bottom
            orig_ar = lb.orig_width / lb.orig_height
            new_ar = content_w / content_h
            lb_aspect_preserved = abs(orig_ar - new_ar) <= 0.02

        # Kiểm tra hàm minh họa temporal sampling + valid_mask (trên chỉ số, chưa khóa T=32)
        t_idxs_32, t_mask_32 = sample_temporal_indices_uniform(res_native.decoded_frame_count, 32)
        temporal_helper_ok = bool(
            len(t_idxs_32) == 32
            and len(t_mask_32) == 32
            and np.all(np.diff(t_idxs_32) >= 0)
            and int(t_idxs_32[0]) == 0
            and int(t_idxs_32[-1]) == res_native.decoded_frame_count - 1
        )

        if not (res_native.ok and res_native.timestamps_monotonic and res_native.bad_frame_count == 0):
            all_native_ok = False
        if not (res_lb.ok and lb_aspect_preserved and res_lb.output_shape == (480, 640, 3)):
            all_letterbox_ok = False

        sample_results.append(
            {
                "video_id": str(row.video_id),
                "meaning": str(row.meaning),
                "split": str(row.split),
                "fourcc": str(row.fourcc),
                "extension": str(row.extension),
                "probe_reason": str(row.probe_reason),
                "native_decode": res_native.to_summary_dict(),
                "letterbox_640x480_check": {
                    "ok": res_lb.ok,
                    "output_shape": list(res_lb.output_shape) if res_lb.output_shape else None,
                    "letterbox": asdict(res_lb.letterbox) if res_lb.letterbox else None,
                    "aspect_ratio_preserved": lb_aspect_preserved,
                },
                "temporal_helper_check_T32_not_locked": {
                    "ok": temporal_helper_ok,
                    "valid_mask_true_count": int(t_mask_32.sum()),
                },
                "repeat_exact_match": repeat_exact_match,
            }
        )

    # 3. Kiểm thử các trường hợp lỗi (negative error handling) bằng tệp tạm, dọn ngay sau khi chạy
    tmp_base = temp_dir_for_negative_tests or (audit_dir / "_tmp_negative_probe")
    tmp_base.mkdir(parents=True, exist_ok=True)
    negative_tests: dict[str, Any] = {}
    try:
        missing_path = tmp_base / "nonexistent_clip.mp4"
        res_missing = decode_video_clip(
            missing_path, config=cfg_native, display_relative_path="tmp/nonexistent_clip.mp4"
        )
        negative_tests["missing_file"] = {
            "handled_gracefully": (not res_missing.ok) and (res_missing.error_code == "FILE_NOT_FOUND"),
            "error_code": res_missing.error_code,
        }

        empty_path = tmp_base / "empty_zero_byte.mp4"
        empty_path.write_bytes(b"")
        res_empty = decode_video_clip(
            empty_path, config=cfg_native, display_relative_path="tmp/empty_zero_byte.mp4"
        )
        negative_tests["zero_byte_file"] = {
            "handled_gracefully": (not res_empty.ok) and (res_empty.error_code == "EMPTY_FILE"),
            "error_code": res_empty.error_code,
        }

        corrupt_path = tmp_base / "corrupt_payload.mp4"
        corrupt_path.write_bytes(b"NOT_A_VALID_MP4_CONTAINER_BYTES_1234567890")
        res_corrupt = decode_video_clip(
            corrupt_path, config=cfg_native, display_relative_path="tmp/corrupt_payload.mp4"
        )
        negative_tests["corrupt_video_file"] = {
            "handled_gracefully": (not res_corrupt.ok)
            and (res_corrupt.error_code in {"UNOPENABLE_VIDEO", "NO_DECODABLE_FRAMES"}),
            "error_code": res_corrupt.error_code,
        }
    finally:
        for child in list(tmp_base.glob("*")):
            if child.is_file():
                child.unlink()
        if tmp_base.exists():
            try:
                tmp_base.rmdir()
            except OSError:
                pass

    all_negative_ok = all(v["handled_gracefully"] for v in negative_tests.values())

    report = {
        "phase": "Phase 03: Data Splitting & Preprocessing - Vocabulary",
        "probe_scope": "TRAIN-ONLY technical validation (0 Val clips, 0 Test clips used).",
        "sample_size": int(len(sample_df)),
        "classes_covered_in_probe": int(sample_df["meaning"].nunique()),
        "codecs_covered_in_probe": {
            str(k): int(v) for k, v in sample_df["fourcc"].value_counts().items()
        },
        "extensions_covered_in_probe": {
            str(k): int(v) for k, v in sample_df["extension"].value_counts().items()
        },
        "fps_covered_in_probe": sorted(float(x) for x in sample_df["fps"].unique()),
        "portrait_clips_in_probe": int((sample_df["height"] > sample_df["width"]).sum()),
        "checks": {
            "all_native_decode_ok": all_native_ok,
            "all_letterbox_aspect_preserved": all_letterbox_ok,
            "reproducibility_byte_exact_on_repeated_runs": reproducibility_ok,
            "all_negative_error_cases_handled": all_negative_ok,
            "zero_val_or_test_clips_used": True,
            "zero_bulk_video_copies_created": True,
            "zero_full_mediapipe_extraction_performed": True,
        },
        "negative_error_tests": negative_tests,
        "sample_results": sample_results,
    }

    spec_draft = build_preprocessing_spec_draft()
    (audit_dir / "video_preprocessing_probe_train.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (audit_dir / "preprocessing_spec_draft.json").write_text(
        json.dumps(spec_draft, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return report


if __name__ == "__main__":
    probe = probe_video_pipeline_on_train_sample()
    print(
        json.dumps(
            {
                "sample_size": probe["sample_size"],
                "classes_covered": probe["classes_covered_in_probe"],
                "codecs_covered": probe["codecs_covered_in_probe"],
                "checks": probe["checks"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
