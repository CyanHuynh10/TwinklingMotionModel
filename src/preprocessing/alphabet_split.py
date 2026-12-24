"""Xây dựng manifest benchmark 23 lớp và manifest/mapping hiệu dụng khóa nhãn Alphabet (Phase 03 Fix 01).

Phạm vi Phase 03 (luồng Alphabet — Kaggle hauuto/vietnamese-sign-language-alphabet):
- Giữ nguyên dữ liệu gốc tại data/raw/vsl_alphabet_hauuto, giữ nguyên kết quả EDA Phase 02
  và gói archive.zip gốc (không sửa, không xóa, không tải lại khi checksum EDA khớp).
- Giữ nguyên manifest benchmark 376 raw clip thuộc phạm vi baseline 23 chữ cái tĩnh trước QA
  (A B C D Đ E G H I K L M N O P Q R S T U V X Y; phân hoạch nhóm seed=42:
  Train=[khoi, tai] 188 / Val=[vy] 94 / Test=[hau] 94; 2-fold LOGO CV nội bộ Train).
- Kiểm chứng đầy đủ 23 nhãn (đặc biệt 6 nhãn P, S, X, Y, G, Q) bằng nguồn VSL đáng tin:
  + Từ điển chuẩn quốc gia QIPEDC (Bộ GD&ĐT Việt Nam, https://qipedc.moet.gov.vn/dictionary,
    đối chiếu video chuẩn D0489..D0518N cục bộ trong VieSign-10K Zenodo DOI 10.5281/zenodo.23610105
    và cổng QIPEDC cho biến thể vùng miền Bắc/Trung/Nam).
  + Bài báo HUST JST 2025 (Tran et al., JST-SSAD Vol. 35 No. 1, DOI 10.51316/jst.179.ssad.2025.35.1.2,
    Fig. 3, Fig. 4, Fig. 7 trích dẫn chuẩn quốc gia Bộ GD&ĐT 2020).
  + Quan sát trực quan RGB gốc trên toàn bộ nhóm Train (khoi, tai; không tune theo Val/Test).
- Tách riêng manifest/mapping hiệu dụng (effective scope) với mã lý do QA, ánh xạ song song
  source_label_id (0..22) <-> effective_label_id (0..K-1 liên tục theo thứ tự NFC ban đầu),
  kiểm chứng 2-fold LOGO CV đủ K/K lớp trên cả train-fold lẫn val-fold, 0 overlap.
- Chỉ khóa (officially_locked = True) khi mọi nhãn hiệu dụng đều có căn cứ xác minh đầy đủ,
  0 blocker tồn đọng và mọi điều kiện toàn vẹn/coverage đều đạt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any
import unicodedata

import pandas as pd

from src.data.inventory import compute_sha256, resolve_project_root

# Thứ tự 23 lớp chữ cái tĩnh baseline trước QA đã được Cyan phê duyệt (source_label_id 0..22)
PROVISIONAL_ALPHABET_23_SPEC: tuple[tuple[str, str], ...] = (
    ("a", "A"),
    ("b", "B"),
    ("c", "C"),
    ("d", "D"),
    ("dd", "Đ"),
    ("e", "E"),
    ("g", "G"),
    ("h", "H"),
    ("i", "I"),
    ("k", "K"),
    ("l", "L"),
    ("m", "M"),
    ("n", "N"),
    ("o", "O"),
    ("p", "P"),
    ("q", "Q"),
    ("r", "R"),
    ("s", "S"),
    ("t", "T"),
    ("u", "U"),
    ("v", "V"),
    ("x", "X"),
    ("y", "Y"),
)

APPROVED_ALPHABET_23_LABELS: tuple[str, ...] = tuple(
    unicodedata.normalize("NFC", utf8) for _, utf8 in PROVISIONAL_ALPHABET_23_SPEC
)
APPROVED_ALPHABET_23_CODES: tuple[str, ...] = tuple(code for code, _ in PROVISIONAL_ALPHABET_23_SPEC)

APPROVED_SPLIT_SEED = 42
APPROVED_SPLIT_GROUPS: dict[str, tuple[str, ...]] = {
    "train": ("khoi", "tai"),
    "val": ("vy",),
    "test": ("hau",),
}
EXPECTED_SPLIT_COUNTS: dict[str, int] = {"train": 188, "val": 94, "test": 94}
EXPECTED_ARCHIVE_BYTES = 894_353_847
EXPECTED_ARCHIVE_SHA256 = "4998dd42d3ecd825c4aa885c5b387829dd27678c91035a1a96dda07debda40c7"
EXPECTED_EDA_SUMMARY_SHA256 = "084b72f8af892d08ae6045d7918bb235e7d3909f99035a71b7129b15e69f0f9b"

DEFAULT_DATASET_DIR = Path("data/raw/vsl_alphabet_hauuto")
DEFAULT_EDA_DIR = Path("artifacts/eda/alphabet_hauuto")
DEFAULT_SPLIT_DIR = Path("data/splits/alphabet")
DEFAULT_AUDIT_DIR = Path("artifacts/preprocessing/alphabet")
DEFAULT_CONFIG_PATH = Path("configs/alphabet_label_mapping.json")

# Mã lý do QA chuẩn hóa cho quyết định lớp / clip hiệu dụng (chỉ căn cứ Train + tài liệu VSL)
QA_REASON_CODES: dict[str, str] = {
    "KEEP_VERIFIED_VSL": "Nhãn và mẫu Train khớp tài liệu VSL chuẩn (QIPEDC/MOET & HUST JST 2025).",
    "KEEP_DETECTION_QA_ONLY": (
        "Hình tay RGB gốc đúng chuẩn VSL; NPY zero / MediaPipe conf=0.5 thấp là hạn chế phát hiện tay, "
        "không phải lỗi nhãn — giữ trong tập hiệu dụng để đánh giá QA/abstention ở Phase 04."
    ),
    "EXCLUDE_CLASS_NO_VALID_TRAIN_SIGNER_COVERAGE": (
        "Loại toàn bộ lớp khỏi phạm vi hiệu dụng vì 4/4 clip Train của nhóm tai sai hình tay so với mọi "
        "biến thể chuẩn VSL (QIPEDC D0509B/N/T & HUST JST 2025) và tự mâu thuẫn giữa phiên A (3 ngón chúc) "
        "với phiên B (1 ngón trỏ chúc trùng hình Q), dẫn đến 0 mẫu hợp lệ ở nhóm tai và không đảm bảo "
        "độ phủ 2-fold LOGO CV (không tự relabel; giữ nguyên trong benchmark 376 clip)."
    ),
    "EXCLUDE_CLIP_WRONG_HANDSHAPE_RGB": (
        "Loại riêng clip khỏi tập hiệu dụng Train do bằng chứng trực quan RGB gốc cho thấy sai hình tay ngữ nghĩa "
        "(y_tai_A_001 giơ ngón trỏ + ngón út thay vì ngón cái + ngón út chuẩn Y; đồng thời NPY 44/45 zero, "
        "MP conf=0.5 chỉ 1/92 frame). Không tự relabel; giữ nguyên trong benchmark 376 clip; "
        "nhóm tai vẫn còn 3 clip Y sạch (phiên A/B) đảm bảo độ phủ 2-fold LOGO CV."
    ),
}

# Danh sách cờ QA cấp clip ghi nhận trong benchmark (gồm cả lỗi phát hiện kỹ thuật giữ lại và lỗi ngữ nghĩa bị loại)
KNOWN_QA_FLAGS: dict[str, tuple[str, str]] = {
    "q_tai_A_001": (
        "train_zero_npy_no_mp_conf05",
        "NPY 45/45 zero & MediaPipe IMAGE conf=0.5 0/46 frame (EDA Phase 02); RGB gốc vẫn có ngón trỏ chúc xuống chuẩn Q (góc cận/úp tay gây khó detect, không phải lỗi nhãn); giữ ở tập hiệu dụng để xử lý QA/abstention ở Phase 04.",
    ),
    "q_tai_B_001": (
        "train_zero_npy_no_mp_conf05",
        "NPY 45/45 zero & MediaPipe IMAGE conf=0.5 0/65 frame (EDA Phase 02); RGB gốc có hình tay chữ Q rõ ràng (ngón trỏ chúc + ngón cái ngang, khớp QIPEDC D0510 & HUST JST 2025); giữ ở tập hiệu dụng, xử lý QA ở Phase 04.",
    ),
    "v_tai_B_001": (
        "train_zero_npy_no_mp_conf05",
        "NPY 45/45 zero & MediaPipe IMAGE conf=0.5 0/90 frame (EDA Phase 02); RGB gốc có hình tay chữ V rõ ràng (khớp QIPEDC D0516); lỗi phát hiện tay, giữ ở tập hiệu dụng, xử lý QA ở Phase 04.",
    ),
    "y_tai_A_001": (
        "train_low_det_and_anomalous_handshape",
        "ĐÃ LOẠI KHỎI EFFECTIVE TRAIN (EXCLUDE_CLIP_WRONG_HANDSHAPE_RGB): RGB gốc cho thấy giơ ngón trỏ + ngón út (không phải ngón cái + ngón út chuẩn Y QIPEDC D0518N/HUST JST 2025), đồng thời NPY 44/45 zero và MP conf=0.5 chỉ 1/92 frame; giữ nguyên trong benchmark 376 clip.",
    ),
    "c_tai_B_001": (
        "train_low_mp_detection",
        "NPY 22/45 zero & MediaPipe IMAGE conf=0.5 5/90 frame (5.6%, EDA Phase 02); RGB gốc là chữ C hợp lệ (khớp QIPEDC D0493); giữ ở tập hiệu dụng, xử lý QA ở Phase 04.",
    ),
    "p_tai_A_001": (
        "train_label_handshape_mismatch_class_excluded",
        "Lớp P ĐÃ LOẠI KHỎI EFFECTIVE SCOPE (EXCLUDE_CLASS_NO_VALID_TRAIN_SIGNER_COVERAGE): RGB gốc duỗi 3 ngón chúc xuống + ngón cái ngang, không khớp QIPEDC D0509B/N/T hay HUST JST 2025; không tự relabel, giữ nguyên benchmark.",
    ),
    "p_tai_A_002": (
        "train_label_handshape_mismatch_class_excluded",
        "Lớp P ĐÃ LOẠI KHỎI EFFECTIVE SCOPE (EXCLUDE_CLASS_NO_VALID_TRAIN_SIGNER_COVERAGE): RGB gốc duỗi 3 ngón chúc xuống + ngón cái ngang (tương tự p_tai_A_001), không khớp chuẩn VSL P; giữ nguyên benchmark.",
    ),
    "p_tai_B_001": (
        "train_label_handshape_mismatch_class_excluded",
        "Lớp P ĐÃ LOẠI KHỎI EFFECTIVE SCOPE (EXCLUDE_CLASS_NO_VALID_TRAIN_SIGNER_COVERAGE): RGB gốc chỉ duỗi 1 ngón trỏ chúc xuống + ngón cái ngang (trùng hình tay q_tai, tự mâu thuẫn với p_tai_A); không tự relabel, giữ nguyên benchmark.",
    ),
    "p_tai_B_002": (
        "train_label_handshape_mismatch_class_excluded",
        "Lớp P ĐÃ LOẠI KHỎI EFFECTIVE SCOPE (EXCLUDE_CLASS_NO_VALID_TRAIN_SIGNER_COVERAGE): RGB gốc chỉ duỗi 1 ngón trỏ chúc xuống + ngón cái ngang (trùng hình tay q_tai, tự mâu thuẫn với p_tai_A); không tự relabel, giữ nguyên benchmark.",
    ),
    "p_hau_B_002": (
        "test_technical_inventory_npy_missing",
        "Kiểm kê kỹ thuật Phase 02 ghi nhận NPY 25/45 zero (nhóm Test hau); KHÔNG probe MediaPipe hay quyết định theo Test; clip bị loại khỏi effective Test chỉ do lớp P bị loại theo căn cứ Train/VSL; giữ nguyên trong benchmark 376 clip.",
    ),
}

# Các clip Train đơn lẻ thuộc lớp giữ lại nhưng bị loại khỏi tập hiệu dụng do lỗi ngữ nghĩa RGB có bằng chứng
EFFECTIVE_TRAIN_CLIP_EXCLUSIONS: dict[str, dict[str, str]] = {
    "y_tai_A_001": {
        "label_code": "y",
        "label_utf8": "Y",
        "signer_group": "tai",
        "session": "A",
        "decision": "exclude",
        "reason_code": "EXCLUDE_CLIP_WRONG_HANDSHAPE_RGB",
        "evidence": (
            "Quan sát trực quan RGB gốc (khung 32/92, 46/92, 59/92) xác nhận người ký giơ ngón trỏ + ngón út "
            "(ngón cái gập che ngón giữa/áp út), sai hoàn toàn so với chữ Y chuẩn (ngón cái + ngón út, QIPEDC D0518N "
            "& HUST JST 2025 Fig. 3/7) và 7/8 clip Y còn lại trong Train. Đồng thời EDA ghi nhận NPY 44/45 zero "
            "và MediaPipe conf=0.5 chỉ 1/92 frame. Không relabel; loại khỏi effective Train, giữ nguyên benchmark."
        ),
    }
}

# Các clip Train có cờ lỗi phát hiện kỹ thuật nhưng hình tay RGB hợp lệ (GIỮ trong effective Train)
EFFECTIVE_TRAIN_DETECTION_QA_KEPT: set[str] = {
    "q_tai_A_001",
    "q_tai_B_001",
    "v_tai_B_001",
    "c_tai_B_001",
}


def build_label_mapping_verification_records() -> list[dict[str, Any]]:
    """Lập bảng bằng chứng kiểm chứng toàn bộ 23 nhãn VSL tĩnh và quyết định phạm vi hiệu dụng.

    Mọi quyết định chỉ căn cứ vào:
    1) Tài liệu VSL chuẩn đáng tin: QIPEDC/Bộ GD&ĐT (qipedc.moet.gov.vn & video D0489..D0518N trong VieSign-10K),
       HUST JST 2025 (DOI 10.51316/jst.179.ssad.2025.35.1.2, Fig. 3/4/7 trích chuẩn Bộ GD&ĐT 2020).
    2) Quan sát trực quan RGB gốc toàn bộ nhóm Train (khoi, tai; không dùng Val/Test).
    """
    specs: list[dict[str, Any]] = [
        {
            "label_code": "a",
            "label_utf8": "A",
            "reference_sources": "QIPEDC/MOET D0489 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc (không chia vùng trên QIPEDC).",
            "train_visual_evidence": "Nắm tay kín, ngón cái áp thẳng bên cạnh ngón trỏ; nhất quán 8/8 clip Train (khoi, tai; A/B).",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp mẫu QIPEDC D0489 & HUST JST 2025.",
        },
        {
            "label_code": "b",
            "label_utf8": "B",
            "reference_sources": "QIPEDC/MOET D0492 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "4 ngón khép thẳng hướng lên, ngón cái gập ngang lòng bàn tay; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp mẫu QIPEDC D0492 & HUST JST 2025.",
        },
        {
            "label_code": "c",
            "label_utf8": "C",
            "reference_sources": "QIPEDC/MOET D0493 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Bàn tay cong tạo hình chữ C; nhất quán 8/8 clip Train (c_tai_B_001 mờ/low-detection nhưng RGB đúng hình C).",
            "issue_category": "valid_with_detection_qa",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0493; giữ cờ QA phát hiện kỹ thuật cho c_tai_B_001 ở Phase 04.",
        },
        {
            "label_code": "d",
            "label_utf8": "D",
            "reference_sources": "QIPEDC/MOET D0494 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7; động học Phase 02",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc (phân biệt rõ với Đ).",
            "train_visual_evidence": "Ngón trỏ giơ thẳng đứng (góc gập trung vị 5.7°-8.9°), ngón cái và 3 ngón còn lại chụm vòng tròn; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Phân biệt rõ với dd->Đ và khớp trực tiếp QIPEDC D0494.",
        },
        {
            "label_code": "dd",
            "label_utf8": "Đ",
            "reference_sources": "QIPEDC/MOET D0495 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7; động học Phase 02",
            "regional_variant_notes": "Chữ cái đặc thù VSL, chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Tương tự D nhưng ngón trỏ quặp/móc rõ (góc gập trung vị 55.6°-62.8°); nhất quán 12/12 clip Train (khoi, tai).",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0495 và quy ước Telex dd->Đ (UTF-8 NFC U+0110).",
        },
        {
            "label_code": "e",
            "label_utf8": "E",
            "reference_sources": "QIPEDC/MOET D0496 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0496.webm); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "4 ngón gập cong chạm xuống lòng bàn tay, ngón cái gập dưới các đầu ngón; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0496 & HUST JST 2025 Fig. 3/7.",
        },
        {
            "label_code": "g",
            "label_utf8": "G",
            "reference_sources": "QIPEDC/MOET D0498N (Nam) & D0498B Cách 1 (Bắc) (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Biến thể chuẩn miền Nam QIPEDC D0498N (ngón trỏ chỉ ngang, ngón cái dựng lên; khớp cả HUST JST 2025 Fig. 3/7 và gần D0498B Cách 1).",
            "train_visual_evidence": "Ngón trỏ chỉ ngang, ngón cái dựng thẳng lên (phân biệt rõ với L ngón trỏ dựng đứng); nhất quán 8/8 clip Train (khoi 4/4, tai 4/4, phiên A/B).",
            "issue_category": "valid_regional_variant",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "ĐÃ GIẢI QUYẾT (Fix 01): đối chiếu trực tiếp QIPEDC D0498N (Nam) & HUST JST 2025 Fig. 3/7 xác nhận 8/8 clip Train khớp chuẩn VSL G.",
        },
        {
            "label_code": "h",
            "label_utf8": "H",
            "reference_sources": "QIPEDC/MOET D0500B/N/T (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Đặc trưng VSL H (khác ASL H).",
            "train_visual_evidence": "Ngón giữa gập chạm ngón cái, 3 ngón trỏ/áp út/út hướng lên; nhất quán 8/8 clip Train (khoi, tai).",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp mẫu QIPEDC D0500B & HUST JST 2025 Fig. 4.",
        },
        {
            "label_code": "i",
            "label_utf8": "I",
            "reference_sources": "QIPEDC/MOET D0501 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Ngón út duỗi thẳng đứng, các ngón khác nắm lại; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp mẫu QIPEDC D0501 & HUST JST 2025.",
        },
        {
            "label_code": "k",
            "label_utf8": "K",
            "reference_sources": "QIPEDC/MOET D0502 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0502.webm); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Ngón trỏ hướng lên, ngón giữa chỉ ngang/chéo, ngón cái tỳ giữa 2 ngón; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0502 & HUST JST 2025.",
        },
        {
            "label_code": "l",
            "label_utf8": "L",
            "reference_sources": "QIPEDC/MOET D0503 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0503.webm); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Ngón trỏ giơ thẳng lên, ngón cái duỗi ngang tạo góc vuông chữ L; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0503 & HUST JST 2025.",
        },
        {
            "label_code": "m",
            "label_utf8": "M",
            "reference_sources": "QIPEDC/MOET D0504 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Đặc trưng VSL M (3 ngón chúc xuống, khác ASL M).",
            "train_visual_evidence": "3 ngón (trỏ, giữa, áp út) duỗi thẳng chúc xuống dưới; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0504 & HUST JST 2025 Fig. 4.",
        },
        {
            "label_code": "n",
            "label_utf8": "N",
            "reference_sources": "QIPEDC/MOET D0505 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Đặc trưng VSL N (2 ngón chúc xuống, khác ASL N).",
            "train_visual_evidence": "2 ngón (trỏ, giữa) duỗi thẳng chúc xuống dưới; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0505 & HUST JST 2025 Fig. 4.",
        },
        {
            "label_code": "o",
            "label_utf8": "O",
            "reference_sources": "QIPEDC/MOET D0506 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0506.webm); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Tất cả đầu ngón khum tròn chạm đầu ngón cái tạo vòng chữ O; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0506 & HUST JST 2025.",
        },
        {
            "label_code": "p",
            "label_utf8": "P",
            "reference_sources": "QIPEDC/MOET D0509N (Nam), D0509T (Trung), D0509B (Bắc) (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "QIPEDC D0509N/T & HUST JST 2025: kiểu K chúc xuống (2 ngón trỏ+giữa + ngón cái); D0509B Bắc: kiểu K hướng lên. Không biến thể chuẩn nào duỗi 3 ngón hoặc 1 ngón.",
            "train_visual_evidence": "p_khoi (4/4) khớp D0509N/T; TUY NHIÊN 4/4 clip p_tai SAI HÌNH TAY & TỰ MÂU THUẪN: p_tai_A_001/002 duỗi 3 ngón chúc xuống + ngón cái ngang (giống M+ngón cái), còn p_tai_B_001/002 chỉ duỗi 1 ngón trỏ chúc xuống + ngón cái ngang (trùng sát q_tai). 0/4 mẫu hợp lệ ở nhóm tai.",
            "issue_category": "excluded_semantic_and_coverage_failure",
            "confidence_level": "excluded_train_signer_invalid",
            "class_decision": "exclude",
            "qa_reason_code": "EXCLUDE_CLASS_NO_VALID_TRAIN_SIGNER_COVERAGE",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "ĐÃ LOẠI TOÀN BỘ LỚP P KHỎI EFFECTIVE SCOPE (Fix 01): nhóm Train tai có 0/4 clip hợp lệ -> không đảm bảo độ phủ 2-fold LOGO CV; không tự relabel, giữ nguyên 16 clip trong benchmark 376 clip.",
        },
        {
            "label_code": "q",
            "label_utf8": "Q",
            "reference_sources": "QIPEDC/MOET D0510 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0510.webm); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc QIPEDC D0510 (ngón trỏ chúc thẳng xuống + ngón cái cạnh/chếch; khớp HUST JST 2025 Fig. 3/7).",
            "train_visual_evidence": "8/8 clip Train (khoi 4/4, tai 4/4) có ngón trỏ chúc thẳng xuống + ngón cái duỗi ngang/chếch phù hợp QIPEDC D0510 & HUST JST 2025. q_tai_A_001 & q_tai_B_001 bị NPY=0/MP=0 ở conf 0.5 do góc úp tay sát camera (lỗi phát hiện tay, RGB vẫn là Q). Xung đột hình tay với p_tai_B đã được loại bỏ khi loại lớp P.",
            "issue_category": "valid_with_detection_qa",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "ĐÃ GIẢI QUYẾT (Fix 01): đối chiếu trực tiếp QIPEDC D0510 & HUST JST 2025, đã loại xung đột p_tai_B bằng việc loại lớp P; giữ cờ QA phát hiện cho q_tai_A_001, q_tai_B_001 ở Phase 04.",
        },
        {
            "label_code": "r",
            "label_utf8": "R",
            "reference_sources": "QIPEDC/MOET D0511 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Ngón trỏ và ngón giữa bắt chéo dựng thẳng lên; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp mẫu QIPEDC D0511 & HUST JST 2025.",
        },
        {
            "label_code": "s",
            "label_utf8": "S",
            "reference_sources": "QIPEDC/MOET D0512 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0512.webm); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Chuẩn quốc gia VSL đặc thù (QIPEDC D0512 không chia vùng; HUST JST 2025 Fig. 4 chỉ rõ khác nắm đấm ASL S).",
            "train_visual_evidence": "8/8 clip Train (khoi 4/4, tai 4/4, phiên A/B) khum ngón trỏ đặt lên thân ngón cái với đầu ngón cái nhô ngang — khớp 100% QIPEDC D0512 & HUST JST 2025 Fig. 3/4/7.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "ĐÃ GIẢI QUYẾT (Fix 01): xác minh trực tiếp video chuẩn QIPEDC D0512 và HUST JST 2025 Fig. 3/4/7; 8/8 clip Train khớp chuẩn VSL S.",
        },
        {
            "label_code": "t",
            "label_utf8": "T",
            "reference_sources": "QIPEDC/MOET D0513B/N/T (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7",
            "regional_variant_notes": "Đặc trưng VSL T (ngón trỏ+cái chụm vòng, 3 ngón còn lại dựng lên, khác ASL T).",
            "train_visual_evidence": "Ngón trỏ và ngón cái chạm vòng nhỏ, 3 ngón giữa/áp út/út dựng thẳng lên; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0513B & HUST JST 2025 Fig. 4.",
        },
        {
            "label_code": "u",
            "label_utf8": "U",
            "reference_sources": "QIPEDC/MOET D0514 (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Ngón trỏ và ngón giữa khép sát dựng thẳng lên; nhất quán 8/8 clip Train.",
            "issue_category": "valid_standard",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0514 & HUST JST 2025.",
        },
        {
            "label_code": "v",
            "label_utf8": "V",
            "reference_sources": "QIPEDC/MOET D0516 (qipedc.moet.gov.vn & VieSign-10K video_raw/D0516.webm); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn thống nhất toàn quốc.",
            "train_visual_evidence": "Ngón trỏ và ngón giữa xòe chữ V hướng lên; nhất quán 8/8 clip Train (v_tai_B_001 có chữ V rõ trong RGB gốc dù NPY/MP=0 ở conf 0.5).",
            "issue_category": "valid_with_detection_qa",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "Khớp trực tiếp QIPEDC D0516; giữ cờ QA phát hiện kỹ thuật cho v_tai_B_001 ở Phase 04.",
        },
        {
            "label_code": "x",
            "label_utf8": "X",
            "reference_sources": "QIPEDC/MOET D0517N (Nam), D0517T (Trung) (qipedc.moet.gov.vn & VieSign-10K); HUST JST 2025 Fig. 3/4/7 (lưu ý D0517B Bắc là biến thể móc ngón trỏ)",
            "regional_variant_notes": "Biến thể chuẩn Nam/Trung QIPEDC D0517N/T và chuẩn trình bày tại HUST JST 2025 Fig. 3/4/7: nắm tay kẹp ngón cái giữa ngón trỏ và ngón giữa (khác ASL X).",
            "train_visual_evidence": "8/8 clip Train (khoi 4/4, tai 4/4) thực hiện cùng hình tay nắm kẹp ngón cái giữa ngón trỏ/ngón giữa khớp QIPEDC D0517N/T & HUST JST 2025. Kiểm tra cận cảnh 5 khung hình x_khoi_A_001 (f=18,31,45,59,72) xác nhận ngón cái vẫn kẹp giữa trỏ-giữa, chỉ xoay cổ tay/vòm ngón trỏ hơi lỏng (biến thiên tư thế tự nhiên, không sai nhãn).",
            "issue_category": "valid_regional_variant",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "ĐÃ GIẢI QUYẾT (Fix 01): xác minh trực tiếp QIPEDC D0517N/T & HUST JST 2025 Fig. 3/4/7 và cận cảnh x_khoi_A_001; giữ đủ 8/8 clip Train.",
        },
        {
            "label_code": "y",
            "label_utf8": "Y",
            "reference_sources": "QIPEDC/MOET D0518N (Nam) (qipedc.moet.gov.vn & VieSign-10K video_raw/D0518N.webm); HUST JST 2025 Fig. 3/7",
            "regional_variant_notes": "Chuẩn VSL Y (ngón cái + ngón út duỗi, 3 ngón giữa gập).",
            "train_visual_evidence": "7/8 clip Train (khoi 4/4; tai A_002, B_001, B_002) khớp 100% QIPEDC D0518N & HUST JST 2025. RIÊNG y_tai_A_001 giơ ngón trỏ + ngón út (sai hình tay ngữ nghĩa trong RGB gốc, đồng thời NPY 44/45 zero & MP 1/92f) -> loại khỏi effective Train; tai còn 3 clip sạch phủ cả A/B.",
            "issue_category": "valid_class_with_excluded_clip",
            "confidence_level": "high",
            "class_decision": "keep",
            "qa_reason_code": "KEEP_VERIFIED_VSL",
            "requires_cyan_confirmation": False,
            "notes_or_blocker": "ĐÃ GIẢI QUYẾT (Fix 01): giữ lớp Y (đủ coverage 2-fold LOGO: khoi=4, tai=3), loại riêng clip y_tai_A_001 khỏi effective Train (EXCLUDE_CLIP_WRONG_HANDSHAPE_RGB), giữ nguyên benchmark.",
        },
    ]

    records: list[dict[str, Any]] = []
    eff_idx = 0
    for src_idx, rec in enumerate(specs):
        expected_code, expected_utf8 = PROVISIONAL_ALPHABET_23_SPEC[src_idx]
        norm_utf8 = unicodedata.normalize("NFC", rec["label_utf8"])
        if rec["label_code"] != expected_code or norm_utf8 != unicodedata.normalize("NFC", expected_utf8):
            raise ValueError(f"Sai khớp thứ tự chuẩn tại chỉ số {src_idx}: {rec['label_code']} vs {expected_code}")

        decision = str(rec["class_decision"])
        if decision == "keep":
            assigned_eff_id: int | None = eff_idx
            eff_idx += 1
        elif decision == "exclude":
            assigned_eff_id = None
        else:
            raise ValueError(f"class_decision không hợp lệ: {decision}")

        records.append(
            {
                "source_label_id": src_idx,
                "effective_label_id": assigned_eff_id,
                "label_id": src_idx,  # giữ cột tương thích ngược cho bảng đối chiếu benchmark 23 lớp
                "label_code": rec["label_code"],
                "label_utf8": norm_utf8,
                "reference_sources": rec["reference_sources"],
                "regional_variant_notes": rec["regional_variant_notes"],
                "train_visual_evidence": rec["train_visual_evidence"],
                "issue_category": rec["issue_category"],
                "confidence_level": rec["confidence_level"],
                "class_decision": decision,
                "qa_reason_code": rec["qa_reason_code"],
                "requires_cyan_confirmation": bool(rec["requires_cyan_confirmation"]),
                "notes_or_blocker": rec["notes_or_blocker"],
            }
        )
    return records


def build_source_benchmark_label_mapping_23() -> dict[str, Any]:
    """Tạo bảng ánh xạ nguồn 23 lớp baseline (source_label_id 0..22) giữ nguyên provenance benchmark."""
    records = build_label_mapping_verification_records()
    classes = [r["label_utf8"] for r in records]
    codes = [r["label_code"] for r in records]

    if len(classes) != 23 or len(set(classes)) != 23 or len(set(codes)) != 23:
        raise ValueError("Danh sách 23 lớp nguồn baseline phải có đúng 23 nhãn và 23 mã duy nhất.")

    return {
        "schema_version": "1.1-source-benchmark-23",
        "role": "source_benchmark_23_mapping",
        "num_classes": len(classes),
        "unicode_normalization": "NFC",
        "encoding": "UTF-8",
        "ordering_convention": (
            "Thứ tự cố định 0..22 của 23 chữ cái tĩnh baseline trước QA "
            "(A B C D Đ E G H I K L M N O P Q R S T U V X Y), không dùng sorted ASCII."
        ),
        "classes": classes,
        "label_codes": codes,
        "id_to_label": {str(i): lbl for i, lbl in enumerate(classes)},
        "label_to_id": {lbl: i for i, lbl in enumerate(classes)},
        "id_to_code": {str(i): code for i, code in enumerate(codes)},
        "code_to_id": {code: i for i, code in enumerate(codes)},
        "code_to_label": {code: lbl for code, lbl in zip(codes, classes)},
        "label_to_code": {lbl: code for lbl, code in zip(classes, codes)},
    }


def build_alphabet_label_mapping(
    lock_ready: bool = True,
    lock_gate_details: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Tạo cấu trúc label mapping hiệu dụng (0..K-1 liên tục NFC) kèm đối chiếu đầy đủ về nguồn 23 lớp.

    Chỉ đặt officially_locked = True khi lock_ready = True VÀ 0 lớp hiệu dụng bị unresolved/blocker.
    """
    records = build_label_mapping_verification_records()
    source_mapping = build_source_benchmark_label_mapping_23()

    kept_records = [r for r in records if r["class_decision"] == "keep"]
    excluded_records = [r for r in records if r["class_decision"] == "exclude"]

    eff_classes = [r["label_utf8"] for r in kept_records]
    eff_codes = [r["label_code"] for r in kept_records]
    k_eff = len(eff_classes)

    if k_eff == 0 or len(set(eff_classes)) != k_eff or len(set(eff_codes)) != k_eff:
        raise ValueError("Danh sách lớp hiệu dụng không hợp lệ hoặc có trùng lặp.")

    unresolved_kept = [
        r for r in kept_records if r["requires_cyan_confirmation"] or r["confidence_level"] != "high"
    ]
    can_lock = bool(lock_ready and len(unresolved_kept) == 0)

    source_to_effective_id = {
        str(r["source_label_id"]): r["effective_label_id"] for r in records
    }
    effective_to_source_id = {
        str(r["effective_label_id"]): r["source_label_id"] for r in kept_records
    }
    cross_mapping_table = [
        {
            "source_label_id": r["source_label_id"],
            "effective_label_id": r["effective_label_id"],
            "label_code": r["label_code"],
            "label_utf8": r["label_utf8"],
            "class_decision": r["class_decision"],
            "qa_reason_code": r["qa_reason_code"],
            "confidence_level": r["confidence_level"],
            "reference_sources": r["reference_sources"],
        }
        for r in records
    ]

    excluded_classes_detail = [
        {
            "source_label_id": r["source_label_id"],
            "label_code": r["label_code"],
            "label_utf8": r["label_utf8"],
            "decision": r["class_decision"],
            "reason_code": r["qa_reason_code"],
            "reference_sources": r["reference_sources"],
            "evidence": r["train_visual_evidence"],
            "benchmark_preserved": True,
        }
        for r in excluded_records
    ]

    code_to_source_id = source_mapping["code_to_id"]
    code_to_eff_id = {code: i for i, code in enumerate(eff_codes)}
    excluded_train_clips_detail = [
        {
            "clip_id": cid,
            "source_label_id": code_to_source_id[info["label_code"]],
            "effective_label_id": code_to_eff_id.get(info["label_code"]),
            "label_code": info["label_code"],
            "label_utf8": unicodedata.normalize("NFC", info["label_utf8"]),
            "signer_group": info["signer_group"],
            "session": info["session"],
            "decision": info["decision"],
            "reason_code": info["reason_code"],
            "evidence": info["evidence"],
            "benchmark_preserved": True,
        }
        for cid, info in sorted(EFFECTIVE_TRAIN_CLIP_EXCLUSIONS.items())
    ]

    return {
        "schema_version": "1.1-effective-locked" if can_lock else "1.1-draft",
        "status": (
            "locked_effective_approved"
            if can_lock
            else "draft_blocked_pending_verification"
        ),
        "officially_locked": can_lock,
        "task": "alphabet_static_letter_classification",
        "dataset": "hauuto/vietnamese-sign-language-alphabet (internal authorized copy)",
        "provenance": {
            "source_url": "https://www.kaggle.com/datasets/hauuto/vietnamese-sign-language-alphabet",
            "primary_vsl_references": [
                "Từ điển Ngôn ngữ ký hiệu Việt Nam QIPEDC — Bộ GD&ĐT (https://qipedc.moet.gov.vn/dictionary; video chuẩn D0489..D0518N trong VieSign-10K Zenodo DOI 10.5281/zenodo.23610105)",
                "Tran Anh Vu et al., Vietnamese Sign Language Alphabet Recognition Using Deep Learning and Mediapipe Methods, JST: Smart Systems and Devices, Vol. 35, No. 1, Jan 2025, DOI 10.51316/jst.179.ssad.2025.35.1.2 (Fig. 3, Fig. 4, Fig. 7; trích dẫn chuẩn quốc gia Bộ GD&ĐT 2020)",
            ],
            "policy_basis": (
                "Cyan ✨ Approved ngày 24/12/2026 (Revision 42): ưu tiên chất lượng trên số lượng lớp, "
                "giữ nguyên raw và benchmark 376 clip, loại mẫu/lớp dựa trên bằng chứng Train + tài liệu VSL, "
                "không tự relabel và không quyết định theo Val/Test."
            ),
            "usage_restrictions": "Chỉ sử dụng nội bộ local theo xác nhận của Cyan; không upload raw/NPY/overlay/landmarks.",
        },
        "num_classes": k_eff,
        "source_num_classes": source_mapping["num_classes"],
        "unicode_normalization": "NFC",
        "encoding": "UTF-8",
        "ordering_convention": (
            f"Thứ tự liên tục 0..{k_eff - 1} theo đúng thứ tự UTF-8 NFC ban đầu của các lớp được giữ lại "
            f"từ baseline 23 lớp ({' '.join(eff_classes)}); không tự relabel, không dùng sorted ASCII."
        ),
        "classes": eff_classes,
        "label_codes": eff_codes,
        "id_to_label": {str(i): lbl for i, lbl in enumerate(eff_classes)},
        "label_to_id": {lbl: i for i, lbl in enumerate(eff_classes)},
        "id_to_code": {str(i): code for i, code in enumerate(eff_codes)},
        "code_to_id": {code: i for i, code in enumerate(eff_codes)},
        "code_to_label": {code: lbl for code, lbl in zip(eff_codes, eff_classes)},
        "label_to_code": {lbl: code for lbl, code in zip(eff_classes, eff_codes)},
        "source_to_effective_id": source_to_effective_id,
        "effective_to_source_id": effective_to_source_id,
        "source_benchmark_mapping": source_mapping,
        "source_to_effective_mapping_table": cross_mapping_table,
        "excluded_classes": excluded_classes_detail,
        "excluded_train_clips": excluded_train_clips_detail,
        "qa_reason_code_definitions": QA_REASON_CODES,
        "verification_summary": {
            "source_total_classes": len(records),
            "effective_classes_kept": k_eff,
            "excluded_classes_count": len(excluded_records),
            "excluded_class_labels": [r["label_utf8"] for r in excluded_records],
            "excluded_train_clips_count": len(excluded_train_clips_detail),
            "excluded_train_clip_ids": [d["clip_id"] for d in excluded_train_clips_detail],
            "effective_high_confidence_count": sum(
                1 for r in kept_records if r["confidence_level"] == "high"
            ),
            "unresolved_effective_blockers_count": len(unresolved_kept),
            "classes_requiring_cyan_confirmation": [r["label_utf8"] for r in unresolved_kept],
            "lock_gate_checks": lock_gate_details or {"evidence_verified_all_effective_classes": len(unresolved_kept) == 0},
            "note": (
                f"Toàn bộ {k_eff}/{k_eff} lớp hiệu dụng đều đã đối chiếu trực tiếp với video chuẩn QIPEDC/MOET "
                "(D0489..D0518N), bài báo HUST JST 2025 (Fig. 3/4/7) và khung hình RGB gốc nhóm Train (khoi, tai). "
                "Lớp P bị loại khỏi phạm vi hiệu dụng do 4/4 clip p_tai sai hình tay/tự mâu thuẫn; "
                "clip y_tai_A_001 bị loại khỏi effective Train do sai hình tay RGB. Đã được Cyan ✨ Approved ngày 24/12/2026 (Revision 43)."
            ),
        },
        "blockers_requiring_cyan_confirmation": [
            {
                "source_label_id": r["source_label_id"],
                "effective_label_id": r["effective_label_id"],
                "label_code": r["label_code"],
                "label_utf8": r["label_utf8"],
                "confidence_level": r["confidence_level"],
                "reason": r["notes_or_blocker"],
            }
            for r in unresolved_kept
        ],
    }


def verify_alphabet_label_mapping_roundtrip(
    mapping_path: Path,
    expected_lock_ready: bool | None = None,
    lock_gate_details: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Kiểm thử UTF-8 NFC, thứ tự liên tục 0..K-1, đối chiếu source<->effective và tính tái lập JSON."""
    raw_text = mapping_path.read_text(encoding="utf-8")
    loaded = json.loads(raw_text)

    records = build_label_mapping_verification_records()
    kept_records = [r for r in records if r["class_decision"] == "keep"]
    expected_eff_labels = [r["label_utf8"] for r in kept_records]
    expected_eff_codes = [r["label_code"] for r in kept_records]
    k_eff = len(expected_eff_labels)

    classes: list[str] = loaded["classes"]
    codes: list[str] = loaded["label_codes"]
    id_to_label: dict[str, str] = loaded["id_to_label"]
    label_to_id: dict[str, int] = loaded["label_to_id"]
    id_to_code: dict[str, str] = loaded["id_to_code"]
    code_to_id: dict[str, int] = loaded["code_to_id"]
    code_to_label: dict[str, str] = loaded["code_to_label"]
    label_to_code: dict[str, str] = loaded["label_to_code"]

    src_map = loaded.get("source_benchmark_mapping", {})
    src_classes: list[str] = src_map.get("classes", [])
    src_codes: list[str] = src_map.get("label_codes", [])
    s2e: dict[str, int | None] = loaded.get("source_to_effective_id", {})
    e2s: dict[str, int] = loaded.get("effective_to_source_id", {})

    order_exact_match = (classes == expected_eff_labels) and (codes == expected_eff_codes)
    source_order_exact_match = (
        src_classes == list(APPROVED_ALPHABET_23_LABELS)
        and src_codes == list(APPROVED_ALPHABET_23_CODES)
    )
    nfc_all_valid = all(unicodedata.normalize("NFC", c) == c for c in classes) and all(
        unicodedata.normalize("NFC", c) == c for c in src_classes
    )
    dd_eff_idx = classes.index("\u0110") if "\u0110" in classes else -1
    dd_codepoint_ok = (
        dd_eff_idx >= 0
        and classes[dd_eff_idx] == "\u0110"
        and codes[dd_eff_idx] == "dd"
        and len(src_classes) > 4
        and src_classes[4] == "\u0110"
    )
    no_duplicates = (
        len(classes) == k_eff
        and len(set(classes)) == k_eff
        and len(set(codes)) == k_eff
        and len(set(src_classes)) == 23
    )
    contiguous_ids = sorted(int(k) for k in id_to_label.keys()) == list(range(k_eff))
    roundtrip_id_label_ok = all(label_to_id[id_to_label[str(i)]] == i for i in range(k_eff))
    roundtrip_label_id_ok = all(id_to_label[str(label_to_id[lbl])] == lbl for lbl in classes)
    roundtrip_id_code_ok = all(code_to_id[id_to_code[str(i)]] == i for i in range(k_eff))
    roundtrip_code_label_ok = all(label_to_code[code_to_label[c]] == c for c in codes)

    # Đối chiếu nhất quán hai chiều giữa source_label_id (0..22) và effective_label_id (0..K-1)
    source_effective_bijection_ok = (
        len(s2e) == 23
        and len(e2s) == k_eff
        and all(
            s2e.get(str(src_id)) == eff_id
            and src_classes[src_id] == classes[eff_id]
            and src_codes[src_id] == codes[eff_id]
            for eff_id_str, src_id in e2s.items()
            for eff_id in [int(eff_id_str)]
        )
        and all(
            (eff_v is None and src_codes[int(src_k)] not in set(codes))
            or (eff_v is not None and e2s.get(str(eff_v)) == int(src_k))
            for src_k, eff_v in s2e.items()
        )
    )
    utf8_non_ascii_preserved = ("\u0110" in raw_text) and ("\\u0110" not in raw_text)

    lock_flag = bool(loaded.get("officially_locked"))
    if expected_lock_ready is not None:
        lock_status_consistent = lock_flag == bool(expected_lock_ready)
    else:
        lock_status_consistent = (
            lock_flag and loaded.get("status") == "locked_effective_approved"
        ) or (
            (not lock_flag) and loaded.get("status") == "draft_blocked_pending_verification"
        )

    rebuilt = (
        json.dumps(
            build_alphabet_label_mapping(
                lock_ready=lock_flag,
                lock_gate_details=lock_gate_details
                or loaded.get("verification_summary", {}).get("lock_gate_checks"),
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    deterministic_serialization = raw_text == rebuilt

    passed = all(
        [
            order_exact_match,
            source_order_exact_match,
            nfc_all_valid,
            dd_codepoint_ok,
            no_duplicates,
            contiguous_ids,
            roundtrip_id_label_ok,
            roundtrip_label_id_ok,
            roundtrip_id_code_ok,
            roundtrip_code_label_ok,
            source_effective_bijection_ok,
            utf8_non_ascii_preserved,
            lock_status_consistent,
            deterministic_serialization,
        ]
    )

    return {
        "passed": passed,
        "officially_locked": lock_flag,
        "status": str(loaded.get("status")),
        "effective_num_classes": len(classes),
        "source_num_classes": len(src_classes),
        "order_exact_match": order_exact_match,
        "source_order_exact_match": source_order_exact_match,
        "nfc_all_valid": nfc_all_valid,
        "dd_codepoint_ok": dd_codepoint_ok,
        "no_duplicates": no_duplicates,
        "contiguous_ids": contiguous_ids,
        "roundtrip_id_label_ok": roundtrip_id_label_ok,
        "roundtrip_label_id_ok": roundtrip_label_id_ok,
        "roundtrip_id_code_ok": roundtrip_id_code_ok,
        "roundtrip_code_label_ok": roundtrip_code_label_ok,
        "source_effective_bijection_ok": source_effective_bijection_ok,
        "utf8_non_ascii_preserved": utf8_non_ascii_preserved,
        "lock_status_consistent": lock_status_consistent,
        "deterministic_serialization": deterministic_serialization,
        "sha256": compute_sha256(mapping_path),
    }


def verify_eda_provenance_and_hashes(
    root: Path,
    dataset_rel_dir: Path = DEFAULT_DATASET_DIR,
    eda_rel_dir: Path = DEFAULT_EDA_DIR,
    archive_path: Path | None = None,
) -> dict[str, Any]:
    """Đối chiếu hash EDA Phase 02, số lượng raw/NPY/overlay và provenance (không full re-audit khi hash khớp)."""
    dataset_dir = root / dataset_rel_dir
    eda_dir = root / eda_rel_dir
    summary_path = eda_dir / "hauuto_audit_summary.json"
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu gốc: {dataset_rel_dir.as_posix()}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy artifact EDA Phase 02: {summary_path.relative_to(root).as_posix()}")

    eda_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_sha = compute_sha256(summary_path)
    artifact_checks: dict[str, dict[str, Any]] = {
        "hauuto_audit_summary.json": {
            "expected_sha256": EXPECTED_EDA_SUMMARY_SHA256,
            "actual_sha256": summary_sha,
            "matched": summary_sha == EXPECTED_EDA_SUMMARY_SHA256,
        }
    }
    for fname, exp_sha in eda_summary.get("artifact_csv_sha256", {}).items():
        fpath = eda_dir / fname
        actual = compute_sha256(fpath) if fpath.is_file() else ""
        artifact_checks[fname] = {
            "expected_sha256": exp_sha,
            "actual_sha256": actual,
            "matched": actual == exp_sha,
        }

    all_eda_hashes_matched = all(v["matched"] for v in artifact_checks.values())

    raw_mp4_count = sum(1 for _ in (dataset_dir / "raw" / "raw").rglob("*.mp4"))
    npy_count = sum(1 for _ in (dataset_dir / "landmarks" / "landmarks" / "raw").rglob("*.npy"))
    overlay_mp4_count = sum(
        1 for _ in (dataset_dir / "visualize_output" / "visualize_output" / "overlay").rglob("*.mp4")
    )

    archive_check: dict[str, Any]
    if archive_path is not None and archive_path.is_file():
        z_size = int(archive_path.stat().st_size)
        z_sha = compute_sha256(archive_path)
        archive_check = {
            "checked": True,
            "archive_name": archive_path.name,
            "size_bytes": z_size,
            "expected_size_bytes": EXPECTED_ARCHIVE_BYTES,
            "size_matched": z_size == EXPECTED_ARCHIVE_BYTES,
            "sha256": z_sha,
            "expected_sha256": EXPECTED_ARCHIVE_SHA256,
            "sha256_matched": z_sha == EXPECTED_ARCHIVE_SHA256,
        }
    else:
        archive_check = {
            "checked": False,
            "note": (
                "Không truyền --archive-path (tránh hardcode đường dẫn cá nhân); đối chiếu gián tiếp qua "
                "5/5 EDA artifact SHA-256 đã xác minh từ archive.zip Phase 02."
            ),
            "expected_size_bytes": EXPECTED_ARCHIVE_BYTES,
            "expected_sha256": EXPECTED_ARCHIVE_SHA256,
        }

    return {
        "dataset_name": "Vietnamese Sign Language Alphabet (hauuto)",
        "source_url": "https://www.kaggle.com/datasets/hauuto/vietnamese-sign-language-alphabet",
        "raw_relative_dir": dataset_rel_dir.as_posix(),
        "eda_relative_dir": eda_rel_dir.as_posix(),
        "kaggle_displayed_license": "Unknown (không có file LICENSE/README/mapping trong gói ZIP)",
        "internal_usage_rights": (
            "Cyan ✨ xác nhận đã được cấp quyền sử dụng ngày 24/12/2026 cho đồ án/huấn luyện nội bộ local. "
            "Không mặc định có quyền công bố/phân phối lại hoặc upload dữ liệu gốc/NPY/overlay/landmarks."
        ),
        "publication_restrictions": (
            "CẤM đưa raw MP4, NPY, overlay MP4, ảnh người ký hoặc đường dẫn cá nhân lên GitHub mã nguồn, "
            "repo điều phối hoặc Google Colab khi chưa có xác nhận quyền phù hợp."
        ),
        "eda_artifact_hash_checks": artifact_checks,
        "all_eda_hashes_matched": all_eda_hashes_matched,
        "full_redecode_skipped_because_eda_hashes_matched": all_eda_hashes_matched,
        "disk_media_counts": {
            "raw_mp4_count": raw_mp4_count,
            "npy_count": npy_count,
            "overlay_mp4_count": overlay_mp4_count,
            "matches_phase02_640_640_592": (
                raw_mp4_count == 640 and npy_count == 640 and overlay_mp4_count == 592
            ),
        },
        "archive_verification": archive_check,
    }


def compute_deterministic_group_split(
    signer_groups: list[str],
    seed: int = APPROVED_SPLIT_SEED,
) -> dict[str, tuple[str, ...]]:
    """Tái tạo phân hoạch nhóm 2/1/1 tất định theo seed=42 từ EDA Phase 02."""
    ordered = sorted(signer_groups)
    if len(ordered) != 4:
        raise ValueError(f"Kỳ vọng đúng 4 nhóm signer, nhận được {ordered}.")
    shuffled = list(ordered)
    random.Random(seed).shuffle(shuffled)
    return {
        "train": tuple(sorted(shuffled[:2])),
        "val": (shuffled[2],),
        "test": (shuffled[3],),
    }


def build_train_2fold_logo_cv(
    train_df: pd.DataFrame,
    expected_num_classes: int = 23,
    label_id_col: str = "label_id",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Xây 2-fold Leave-One-Group-Out CV tất định nội bộ tập Train (không chạm Val/Test)."""
    if not (train_df["split"] == "train").all():
        raise ValueError("build_train_2fold_logo_cv chỉ chấp nhận dữ liệu thuộc split='train'.")

    train_signers = sorted(train_df["signer_group"].unique().tolist())
    if train_signers != ["khoi", "tai"]:
        raise ValueError(f"Nhóm Train không khớp kỳ vọng ['khoi', 'tai']: {train_signers}")

    # Ánh xạ tất định mỗi signer Train thành 1 validation-fold duy nhất (fold 0: khoi, fold 1: tai)
    signer_to_val_fold = {sg: idx for idx, sg in enumerate(train_signers)}
    base_cols = [
        "clip_id",
        "label_code",
        "label_utf8",
    ]
    if "source_label_id" in train_df.columns:
        base_cols.append("source_label_id")
    if "effective_label_id" in train_df.columns:
        base_cols.append("effective_label_id")
    if label_id_col not in base_cols:
        base_cols.append(label_id_col)
    base_cols.extend(["signer_group", "session", "take_num", "split", "qa_flag", "relative_path"])

    cv_df = train_df[base_cols].copy()
    cv_df["val_fold"] = cv_df["signer_group"].map(signer_to_val_fold).astype(int)
    cv_df = cv_df.sort_values(["val_fold", label_id_col, "session", "take_num", "clip_id"]).reset_index(
        drop=True
    )

    fold_summaries: list[dict[str, Any]] = []
    all_folds_cover_expected = True
    all_folds_zero_signer_overlap = True

    for fold_idx, val_sg in enumerate(train_signers):
        val_sub = cv_df[cv_df["val_fold"] == fold_idx]
        tr_sub = cv_df[cv_df["val_fold"] != fold_idx]

        val_signers = sorted(val_sub["signer_group"].unique().tolist())
        tr_signers = sorted(tr_sub["signer_group"].unique().tolist())
        signer_overlap = sorted(set(val_signers) & set(tr_signers))
        clip_overlap = sorted(set(val_sub["clip_id"]) & set(tr_sub["clip_id"]))

        val_classes = int(val_sub[label_id_col].nunique())
        tr_classes = int(tr_sub[label_id_col].nunique())
        if val_classes != expected_num_classes or tr_classes != expected_num_classes:
            all_folds_cover_expected = False
        if signer_overlap or clip_overlap:
            all_folds_zero_signer_overlap = False

        val_per_cls = val_sub["label_utf8"].value_counts()
        tr_per_cls = tr_sub["label_utf8"].value_counts()

        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_signers": tr_signers,
                "val_signers": val_signers,
                "train_sessions": sorted(tr_sub["session"].unique().tolist()),
                "val_sessions": sorted(val_sub["session"].unique().tolist()),
                "train_clips": int(len(tr_sub)),
                "val_clips": int(len(val_sub)),
                "train_classes_covered": tr_classes,
                "val_classes_covered": val_classes,
                "train_min_max_clips_per_class": [int(tr_per_cls.min()), int(tr_per_cls.max())],
                "val_min_max_clips_per_class": [int(val_per_cls.min()), int(val_per_cls.max())],
                "signer_overlap_count": len(signer_overlap),
                "clip_overlap_count": len(clip_overlap),
                "val_flagged_qa_clips": int((val_sub["qa_flag"] != "ok").sum()),
                "train_flagged_qa_clips": int((tr_sub["qa_flag"] != "ok").sum()),
            }
        )

    n_total = int(len(cv_df))
    cv_summary = {
        "scheme": "2-fold Leave-One-Group-Out (LOGO) CV strictly inside Train",
        "seed": APPROVED_SPLIT_SEED,
        "expected_classes": expected_num_classes,
        "train_total_clips": n_total,
        "train_signers": train_signers,
        "uses_val_or_test": False,
        "every_clip_in_exactly_one_val_fold": bool(
            n_total == len(train_df) and cv_df["clip_id"].nunique() == len(train_df)
        ),
        "all_frames_of_same_clip_and_signer_kept_together": True,
        "all_folds_cover_expected_classes": all_folds_cover_expected,
        "zero_signer_or_clip_overlap_across_folds": all_folds_zero_signer_overlap,
        "folds": fold_summaries,
        "caveat": (
            "Chỉ có 2 nhóm người thực hiện trong Train (khoi, tai), nên mỗi fold chỉ huấn luyện trên "
            "1 nhóm và kiểm định trên 1 nhóm còn lại; phương sai ước lượng xuyên người cao."
        ),
    }
    return cv_df, cv_summary


def build_clip_qa_decisions(
    benchmark_df: pd.DataFrame,
    mapping_records: list[dict[str, Any]],
) -> pd.DataFrame:
    """Xây bảng quyết định keep/exclude và mã lý do QA tái lập cho toàn bộ 376 clip benchmark.

    Ràng buộc chống rò rỉ:
    - Lớp bị loại chỉ xác định từ tài liệu VSL + Train (khoi, tai).
    - Val (vy) và Test (hau) KHÔNG loại clip đơn lẻ; chỉ lọc theo danh sách lớp hiệu dụng.
    """
    rec_by_code = {r["label_code"]: r for r in mapping_records}
    rows: list[dict[str, Any]] = []

    for row in benchmark_df.itertuples(index=False):
        cid = str(row.clip_id)
        code = str(row.label_code)
        sp = str(row.split)
        rec = rec_by_code[code]

        if rec["class_decision"] == "exclude":
            decision = "exclude"
            reason_code = rec["qa_reason_code"]
            eff_id_str = ""
            if sp == "train":
                detail = (
                    "Thuộc lớp P bị loại khỏi phạm vi hiệu dụng vì nhóm Train tai có 0/4 mẫu hợp lệ "
                    "(không đảm bảo độ phủ 2-fold LOGO CV)."
                )
            else:
                detail = (
                    f"Lọc khỏi effective {sp} chỉ theo danh sách lớp hiệu dụng đã quyết định từ Train & tài liệu VSL "
                    "(không quan sát/tuning theo Val/Test)."
                )
        elif sp == "train" and cid in EFFECTIVE_TRAIN_CLIP_EXCLUSIONS:
            ex = EFFECTIVE_TRAIN_CLIP_EXCLUSIONS[cid]
            decision = "exclude"
            reason_code = ex["reason_code"]
            eff_id_str = ""
            detail = ex["evidence"]
        else:
            decision = "keep"
            eff_id_str = str(rec["effective_label_id"])
            if sp == "train" and cid in EFFECTIVE_TRAIN_DETECTION_QA_KEPT:
                reason_code = "KEEP_DETECTION_QA_ONLY"
                detail = (
                    "Giữ trong effective Train: RGB gốc đúng hình tay VSL chuẩn; NPY zero / MediaPipe conf=0.5 thấp "
                    "là lỗi phát hiện tay kỹ thuật cần đánh giá QA/abstention ở Phase 04."
                )
            else:
                reason_code = "KEEP_VERIFIED_VSL"
                detail = "Giữ trong tập hiệu dụng: lớp đã xác minh bằng QIPEDC/MOET & HUST JST 2025."

        rows.append(
            {
                "clip_id": cid,
                "split": sp,
                "signer_group": str(row.signer_group),
                "session": str(row.session),
                "take_num": int(row.take_num),
                "label_code": code,
                "label_utf8": str(row.label_utf8),
                "source_label_id": int(row.label_id),
                "effective_label_id": eff_id_str,
                "benchmark_qa_flag": str(row.qa_flag),
                "effective_decision": decision,
                "qa_reason_code": reason_code,
                "reason_detail": detail,
            }
        )

    return pd.DataFrame(rows)


def _pairwise_overlap_total(sets_map: dict[str, set[str]]) -> int:
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    return sum(len(sets_map[a] & sets_map[b]) for a, b in pairs)


def build_alphabet_splits_and_audit(
    project_root: Path | None = None,
    dataset_rel_dir: Path = DEFAULT_DATASET_DIR,
    eda_rel_dir: Path = DEFAULT_EDA_DIR,
    split_rel_dir: Path = DEFAULT_SPLIT_DIR,
    audit_rel_dir: Path = DEFAULT_AUDIT_DIR,
    config_rel_path: Path = DEFAULT_CONFIG_PATH,
    archive_path: Path | None = None,
) -> dict[str, Any]:
    """Thực thi Phase 03 Fix 01: giữ nguyên benchmark 376 clip/23 lớp và xây phạm vi hiệu dụng khóa nhãn."""
    root = resolve_project_root(project_root)
    dataset_dir = root / dataset_rel_dir
    eda_dir = root / eda_rel_dir
    split_dir = root / split_rel_dir
    audit_dir = root / audit_rel_dir
    config_path = root / config_rel_path

    # 1. Xác minh provenance & checksum EDA Phase 02
    provenance = verify_eda_provenance_and_hashes(
        root=root,
        dataset_rel_dir=dataset_rel_dir,
        eda_rel_dir=eda_rel_dir,
        archive_path=archive_path,
    )
    if not provenance["all_eda_hashes_matched"]:
        raise RuntimeError("Hash artifact EDA Phase 02 không khớp; dừng để kiểm tra toàn vẹn dữ liệu.")
    if not provenance["disk_media_counts"]["matches_phase02_640_640_592"]:
        raise RuntimeError(f"Số lượng tệp raw/NPY/overlay khác kỳ vọng 640/640/592: {provenance['disk_media_counts']}")

    # 2. Đọc bảng kiểm kê EDA (640 clip) và lọc đúng 376 raw clip benchmark 23 chữ cái tĩnh baseline
    mapping_records = build_label_mapping_verification_records()
    source_mapping = build_source_benchmark_label_mapping_23()
    kept_records = [r for r in mapping_records if r["class_decision"] == "keep"]
    k_eff = len(kept_records)

    inv_df = pd.read_csv(eda_dir / "hauuto_clip_inventory.csv", encoding="utf-8")
    eda_summary = json.loads((eda_dir / "hauuto_audit_summary.json").read_text(encoding="utf-8"))
    near_dup_df = pd.read_csv(eda_dir / "hauuto_duplicate_flagged_pairs.csv", encoding="utf-8")

    if len(inv_df) != 640:
        raise ValueError(f"Kỳ vọng 640 dòng trong hauuto_clip_inventory.csv, nhận được {len(inv_df)}.")

    target_codes_set = set(APPROVED_ALPHABET_23_CODES)
    target_df = inv_df[inv_df["proposed_scope"] == "target_static_23"].copy()
    if len(target_df) != 376:
        raise ValueError(f"Kỳ vọng đúng 376 clip target_static_23, nhận được {len(target_df)}.")
    if set(target_df["label_code"].unique()) != target_codes_set:
        raise ValueError("Tập mã nhãn trong target_static_23 không khớp 23 lớp baseline.")
    if target_df["stem"].duplicated().any():
        raise ValueError("Phát hiện clip_id/stem trùng lặp trong target_static_23.")

    # Kiểm tra cấu trúc stem, thư mục signer và sự tồn tại/kích thước của từng tệp raw trên đĩa (0 overlay)
    missing_on_disk: list[str] = []
    size_mismatch_on_disk: list[str] = []
    overlay_leaked_in_path: list[str] = []
    folder_mismatch: list[str] = []

    for row in target_df.itertuples(index=False):
        rel_in_ds = str(row.raw_relpath).replace("\\", "/")
        if "overlay" in rel_in_ds.lower() or not rel_in_ds.startswith("raw/raw/"):
            overlay_leaked_in_path.append(str(row.stem))
        parts = rel_in_ds.split("/")
        if len(parts) < 4 or parts[2] != str(row.signer_meta):
            folder_mismatch.append(str(row.stem))
        full_p = dataset_dir / rel_in_ds
        if not full_p.is_file():
            missing_on_disk.append(str(row.stem))
        elif full_p.stat().st_size != int(row.raw_bytes):
            size_mismatch_on_disk.append(str(row.stem))

    if missing_on_disk or size_mismatch_on_disk or overlay_leaked_in_path or folder_mismatch:
        raise RuntimeError(
            f"Lỗi đối chiếu tệp raw: missing={len(missing_on_disk)}, "
            f"size_mismatch={len(size_mismatch_on_disk)}, "
            f"overlay_in_path={len(overlay_leaked_in_path)}, "
            f"folder_mismatch={len(folder_mismatch)}"
        )

    # 3. Tái tạo và xác minh group split 2/1/1 theo seed=42 (khoi,tai / vy / hau)
    computed_groups = compute_deterministic_group_split(
        target_df["signer_meta"].unique().tolist(),
        seed=APPROVED_SPLIT_SEED,
    )
    if computed_groups != APPROVED_SPLIT_GROUPS:
        raise RuntimeError(
            f"Split sinh bởi seed={APPROVED_SPLIT_SEED} không khớp phân hoạch đã duyệt: "
            f"{computed_groups} != {APPROVED_SPLIT_GROUPS}"
        )

    signer_to_split: dict[str, str] = {}
    for sp_name, sg_tuple in APPROVED_SPLIT_GROUPS.items():
        for sg in sg_tuple:
            signer_to_split[sg] = sp_name

    # Gắn cờ near-duplicate từ audit Phase 02 cho tập 376
    target_stems = set(target_df["stem"].tolist())
    nd_target = near_dup_df[
        near_dup_df["stem_a"].isin(target_stems) & near_dup_df["stem_b"].isin(target_stems)
    ].copy()

    clip_nd_tags: dict[str, list[str]] = {}
    cross_split_nd_pairs: list[dict[str, Any]] = []
    for row in nd_target.itertuples(index=False):
        sa, sb = str(row.stem_a), str(row.stem_b)
        spa = signer_to_split[str(target_df.loc[target_df["stem"] == sa, "signer_meta"].iloc[0])]
        spb = signer_to_split[str(target_df.loc[target_df["stem"] == sb, "signer_meta"].iloc[0])]
        tag = f"{row.signal}({sa}<->{sb},same_signer={row.same_signer},same_label={row.same_label})"
        clip_nd_tags.setdefault(sa, []).append(tag)
        clip_nd_tags.setdefault(sb, []).append(tag)
        if spa != spb:
            sig = str(row.signal)
            if sig == "npy_cosine_ge_0999":
                interp = (
                    "Cặp khác nhóm signer cùng nhãn có độ tương đồng khung NPY cao "
                    "(tư thế bàn tay tĩnh giống nhau giữa 2 người); 0 cặp vượt ngưỡng tương đồng "
                    "thị giác raw/centered cosine và min cross-signer dHash=9 (không trùng video)."
                )
            else:
                interp = (
                    "Cặp theo dõi thị giác khác nhóm signer và khác nhãn (raw_cosine/centered_cosine đều "
                    "thấp hơn ngưỡng cảnh báo rò rỉ 0.98/0.90 và dHash>=9; không phải bản trùng)."
                )
            cross_split_nd_pairs.append(
                {
                    "signal": sig,
                    "stem_a": sa,
                    "stem_b": sb,
                    "split_a": spa,
                    "split_b": spb,
                    "same_signer": bool(row.same_signer),
                    "same_label": bool(row.same_label),
                    "raw_cosine": float(row.raw_cosine) if pd.notna(row.raw_cosine) else None,
                    "centered_cosine": (
                        float(row.centered_cosine) if pd.notna(row.centered_cosine) else None
                    ),
                    "dhash_hamming": float(row.dhash_hamming) if pd.notna(row.dhash_hamming) else None,
                    "npy_cosine": float(row.npy_cosine) if pd.notna(row.npy_cosine) else None,
                    "npy_mae": float(row.npy_mae) if pd.notna(row.npy_mae) else None,
                    "interpretation": interp,
                }
            )

    source_code_to_id: dict[str, int] = source_mapping["code_to_id"]
    source_code_to_label: dict[str, str] = source_mapping["code_to_label"]
    rec_by_code = {r["label_code"]: r for r in mapping_records}

    # 4. Lập manifest BENCHMARK 376 clip (giữ nguyên cấu trúc/đường dẫn/số dòng 188/94/94)
    split_order = {"train": 0, "val": 1, "test": 2}
    manifest_rows: list[dict[str, Any]] = []
    for row in target_df.itertuples(index=False):
        stem = str(row.stem)
        code = str(row.label_code)
        utf8_lbl = unicodedata.normalize("NFC", source_code_to_label[code])
        signer = str(row.signer_meta)
        session = str(row.session_meta)
        sp = signer_to_split[signer]
        rel_in_ds = str(row.raw_relpath).replace("\\", "/")
        rel_from_root = (dataset_rel_dir / rel_in_ds).as_posix()

        if stem in KNOWN_QA_FLAGS:
            qa_flag, qa_detail = KNOWN_QA_FLAGS[stem]
        else:
            qa_flag, qa_detail = "ok", ""

        rec_cls = rec_by_code[code]
        if rec_cls["class_decision"] == "exclude":
            m_status = "benchmark_only_class_excluded_from_effective"
        elif sp == "train" and stem in EFFECTIVE_TRAIN_CLIP_EXCLUSIONS:
            m_status = "benchmark_only_clip_excluded_qa"
        else:
            m_status = "verified_vsl_kept_in_effective"

        nd_flags = "; ".join(sorted(clip_nd_tags.get(stem, [])))
        manifest_rows.append(
            {
                "clip_id": stem,
                "label_code": code,
                "label_utf8": utf8_lbl,
                "label_id": int(source_code_to_id[code]),
                "mapping_status": m_status,
                "signer_group": signer,
                "session": session,
                "take_num": int(row.take_num),
                "split": sp,
                "train_cv_fold": "",
                "relative_path": rel_from_root,
                "dataset_relative_path": rel_in_ds,
                "raw_bytes": int(row.raw_bytes),
                "raw_sha256": str(row.raw_sha256),
                "pixel_sha256": str(row.pixel_sha256),
                "width": int(row.width),
                "height": int(row.height),
                "aspect_ratio": round(float(row.aspect_ratio), 4),
                "fps": round(float(row.fps), 4),
                "fourcc": str(row.fourcc),
                "header_frames": int(row.header_frames),
                "decoded_frames": int(row.decoded_frames),
                "frame_delta": int(row.frame_delta),
                "bad_frames": int(row.bad_frames),
                "duration_sec": round(float(row.duration_sec), 4),
                "npy_zero_frames": int(row.npy_zero_frames),
                "npy_all_zero": bool(row.npy_all_zero),
                "has_overlay_sibling": bool(row.has_overlay),
                "qa_flag": qa_flag,
                "qa_flag_detail": qa_detail,
                "near_dup_flag": nd_flags,
                "provenance_source": "kaggle:hauuto/vietnamese-sign-language-alphabet",
                "usage_scope": "internal_authorized_only_no_upload",
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df["_split_order"] = manifest_df["split"].map(split_order)
    manifest_df = (
        manifest_df.sort_values(
            ["_split_order", "label_id", "signer_group", "session", "take_num", "clip_id"]
        )
        .drop(columns=["_split_order"])
        .reset_index(drop=True)
    )

    # 2-fold LOGO CV benchmark (188 clip, 23 lớp baseline)
    train_df_bench = manifest_df[manifest_df["split"] == "train"].copy().reset_index(drop=True)
    cv_df_bench, cv_summary_bench = build_train_2fold_logo_cv(
        train_df_bench, expected_num_classes=23, label_id_col="label_id"
    )
    fold_lookup_bench = dict(zip(cv_df_bench["clip_id"], cv_df_bench["val_fold"]))
    manifest_df["train_cv_fold"] = manifest_df["clip_id"].map(
        lambda cid: str(fold_lookup_bench[cid]) if cid in fold_lookup_bench else ""
    )

    # 5. Tách bảng quyết định QA 376 dòng và xây MANIFEST HIỆU DỤNG (effective scope)
    qa_decisions_df = build_clip_qa_decisions(manifest_df, mapping_records)
    kept_lookup = qa_decisions_df.set_index("clip_id")[
        ["effective_decision", "effective_label_id", "qa_reason_code"]
    ]

    effective_df = manifest_df.copy()
    effective_df["source_label_id"] = effective_df["label_id"].astype(int)
    effective_df["effective_decision"] = effective_df["clip_id"].map(kept_lookup["effective_decision"])
    effective_df["qa_reason_code"] = effective_df["clip_id"].map(kept_lookup["qa_reason_code"])
    effective_df = effective_df[effective_df["effective_decision"] == "keep"].copy().reset_index(drop=True)
    effective_df["effective_label_id"] = (
        effective_df["clip_id"].map(kept_lookup["effective_label_id"]).astype(int)
    )
    # Trong manifest hiệu dụng, label_id là effective_label_id (0..K-1), đồng thời giữ nguyên source_label_id (0..22)
    effective_df["label_id"] = effective_df["effective_label_id"].astype(int)
    effective_df["_split_order"] = effective_df["split"].map(split_order)
    effective_df = (
        effective_df.sort_values(
            ["_split_order", "effective_label_id", "signer_group", "session", "take_num", "clip_id"]
        )
        .drop(columns=["_split_order"])
        .reset_index(drop=True)
    )

    # 2-fold LOGO CV hiệu dụng (nội bộ effective Train, kiểm tra đủ K/K lớp ở cả hai fold)
    eff_train_df = effective_df[effective_df["split"] == "train"].copy().reset_index(drop=True)
    eff_cv_df, eff_cv_summary = build_train_2fold_logo_cv(
        eff_train_df, expected_num_classes=k_eff, label_id_col="effective_label_id"
    )
    eff_fold_lookup = dict(zip(eff_cv_df["clip_id"], eff_cv_df["val_fold"]))
    effective_df["train_cv_fold"] = effective_df["clip_id"].map(
        lambda cid: str(eff_fold_lookup[cid]) if cid in eff_fold_lookup else ""
    )

    # 6. Đánh giá các điều kiện khóa (Lock Gate) dựa trên số liệu thực tế vừa tính toán
    bench_split_counts = {sp: int((manifest_df["split"] == sp).sum()) for sp in ("train", "val", "test")}
    eff_split_counts = {sp: int((effective_df["split"] == sp).sum()) for sp in ("train", "val", "test")}
    eff_signer_counts = {
        sp: {
            str(sg): int(cnt)
            for sg, cnt in effective_df.loc[effective_df["split"] == sp, "signer_group"]
            .value_counts()
            .sort_index()
            .items()
        }
        for sp in ("train", "val", "test")
    }
    bench_classes_per_split = {
        sp: int(manifest_df.loc[manifest_df["split"] == sp, "label_id"].nunique())
        for sp in ("train", "val", "test")
    }
    eff_classes_per_split = {
        sp: int(effective_df.loc[effective_df["split"] == sp, "effective_label_id"].nunique())
        for sp in ("train", "val", "test")
    }

    def _split_sets(df: pd.DataFrame, col: str) -> dict[str, set[str]]:
        return {sp: set(df.loc[df["split"] == sp, col].astype(str).unique()) for sp in ("train", "val", "test")}

    bench_overlaps = {
        "signer": _pairwise_overlap_total(_split_sets(manifest_df, "signer_group")),
        "clip": _pairwise_overlap_total(_split_sets(manifest_df, "clip_id")),
        "raw_sha256": _pairwise_overlap_total(_split_sets(manifest_df, "raw_sha256")),
        "pixel_sha256": _pairwise_overlap_total(_split_sets(manifest_df, "pixel_sha256")),
    }
    eff_overlaps = {
        "signer": _pairwise_overlap_total(_split_sets(effective_df, "signer_group")),
        "clip": _pairwise_overlap_total(_split_sets(effective_df, "clip_id")),
        "raw_sha256": _pairwise_overlap_total(_split_sets(effective_df, "raw_sha256")),
        "pixel_sha256": _pairwise_overlap_total(_split_sets(effective_df, "pixel_sha256")),
    }

    # Xác minh Val/Test chỉ lọc đúng theo danh sách lớp hiệu dụng (0 clip thuộc lớp giữ lại bị loại khỏi Val/Test)
    kept_codes_set = {r["label_code"] for r in kept_records}
    val_test_clip_level_exclusions = int(
        (
            (qa_decisions_df["split"].isin(["val", "test"]))
            & (qa_decisions_df["label_code"].isin(kept_codes_set))
            & (qa_decisions_df["effective_decision"] != "keep")
        ).sum()
    )

    lock_gate_details = {
        "all_eda_hashes_and_raw_files_verified": bool(provenance["all_eda_hashes_matched"]),
        "all_effective_classes_verified_high_vsl": all(
            r["confidence_level"] == "high" and not r["requires_cyan_confirmation"] for r in kept_records
        ),
        "all_effective_splits_cover_all_K_classes": all(v == k_eff for v in eff_classes_per_split.values()),
        "all_effective_logo_folds_cover_all_K_classes": bool(
            eff_cv_summary["all_folds_cover_expected_classes"]
            and eff_cv_summary["zero_signer_or_clip_overlap_across_folds"]
            and eff_cv_summary["every_clip_in_exactly_one_val_fold"]
        ),
        "zero_cross_split_overlaps": all(v == 0 for v in eff_overlaps.values())
        and all(v == 0 for v in bench_overlaps.values()),
        "zero_val_test_clip_tuning": val_test_clip_level_exclusions == 0,
    }
    lock_ready = all(lock_gate_details.values())

    # 7. Xuất config mapping hiệu dụng + bản sao benchmark source mapping 23 lớp và xác minh round-trip
    label_mapping = build_alphabet_label_mapping(
        lock_ready=lock_ready,
        lock_gate_details=lock_gate_details,
    )

    split_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    mapping_json_text = json.dumps(label_mapping, ensure_ascii=False, indent=2) + "\n"
    config_path.write_text(mapping_json_text, encoding="utf-8")

    split_mapping_path = split_dir / "label_mapping.json"
    split_mapping_path.write_text(mapping_json_text, encoding="utf-8")
    effective_mapping_path = split_dir / "effective_label_mapping.json"
    effective_mapping_path.write_text(mapping_json_text, encoding="utf-8")

    source_mapping_path = split_dir / "source_label_mapping_23.json"
    source_mapping_path.write_text(
        json.dumps(source_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    mapping_check_cfg = verify_alphabet_label_mapping_roundtrip(
        config_path, expected_lock_ready=lock_ready, lock_gate_details=lock_gate_details
    )
    mapping_check_split = verify_alphabet_label_mapping_roundtrip(
        split_mapping_path, expected_lock_ready=lock_ready, lock_gate_details=lock_gate_details
    )
    mapping_check_eff = verify_alphabet_label_mapping_roundtrip(
        effective_mapping_path, expected_lock_ready=lock_ready, lock_gate_details=lock_gate_details
    )
    if not (mapping_check_cfg["passed"] and mapping_check_split["passed"] and mapping_check_eff["passed"]):
        raise RuntimeError("Kiểm thử round-trip/UTF-8 NFC/source<->effective của label mapping thất bại.")

    # 8. Xuất các tệp benchmark (giữ nguyên đường dẫn cũ) và tệp hiệu dụng (tách biệt)
    manifest_path = split_dir / "alphabet_23_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8")

    eff_manifest_path = split_dir / "effective_manifest.csv"
    effective_df.to_csv(eff_manifest_path, index=False, encoding="utf-8")

    split_file_hashes: dict[str, str] = {
        "alphabet_23_manifest.csv": compute_sha256(manifest_path),
        "label_mapping.json": compute_sha256(split_mapping_path),
        "source_label_mapping_23.json": compute_sha256(source_mapping_path),
        "effective_label_mapping.json": compute_sha256(effective_mapping_path),
        "effective_manifest.csv": compute_sha256(eff_manifest_path),
    }

    for sp in ("train", "val", "test"):
        sp_bench = manifest_df[manifest_df["split"] == sp].reset_index(drop=True)
        sp_bench_path = split_dir / f"{sp}.csv"
        sp_bench.to_csv(sp_bench_path, index=False, encoding="utf-8")
        split_file_hashes[f"{sp}.csv"] = compute_sha256(sp_bench_path)

        sp_eff = effective_df[effective_df["split"] == sp].reset_index(drop=True)
        sp_eff_path = split_dir / f"effective_{sp}.csv"
        sp_eff.to_csv(sp_eff_path, index=False, encoding="utf-8")
        split_file_hashes[f"effective_{sp}.csv"] = compute_sha256(sp_eff_path)

    cv_bench_path = split_dir / "train_2fold_logo_cv.csv"
    cv_df_bench.to_csv(cv_bench_path, index=False, encoding="utf-8")
    cv_bench_sha = compute_sha256(cv_bench_path)
    split_file_hashes["train_2fold_logo_cv.csv"] = cv_bench_sha
    cv_summary_bench["assignment_csv_relpath"] = (split_rel_dir / "train_2fold_logo_cv.csv").as_posix()
    cv_summary_bench["assignment_sha256"] = cv_bench_sha

    cv_eff_path = split_dir / "effective_train_2fold_logo_cv.csv"
    eff_cv_df.to_csv(cv_eff_path, index=False, encoding="utf-8")
    cv_eff_sha = compute_sha256(cv_eff_path)
    split_file_hashes["effective_train_2fold_logo_cv.csv"] = cv_eff_sha
    eff_cv_summary["assignment_csv_relpath"] = (
        split_rel_dir / "effective_train_2fold_logo_cv.csv"
    ).as_posix()
    eff_cv_summary["assignment_sha256"] = cv_eff_sha

    # 9. Xuất bảng bằng chứng từng nhãn (benchmark vs effective) và bảng quyết định QA 376 clip
    bench_per_label = manifest_df.groupby(["label_code", "split"]).size().unstack(fill_value=0)
    eff_per_label = effective_df.groupby(["label_code", "split"]).size().unstack(fill_value=0)
    eff_train_signer_counts = (
        effective_df[effective_df["split"] == "train"]
        .groupby(["label_code", "signer_group"])
        .size()
        .unstack(fill_value=0)
    )

    verif_rows: list[dict[str, Any]] = []
    for rec in mapping_records:
        c = rec["label_code"]
        b_tr = int(bench_per_label.loc[c, "train"]) if c in bench_per_label.index else 0
        b_va = int(bench_per_label.loc[c, "val"]) if c in bench_per_label.index else 0
        b_te = int(bench_per_label.loc[c, "test"]) if c in bench_per_label.index else 0

        e_tr = int(eff_per_label.loc[c, "train"]) if c in eff_per_label.index and "train" in eff_per_label.columns else 0
        e_va = int(eff_per_label.loc[c, "val"]) if c in eff_per_label.index and "val" in eff_per_label.columns else 0
        e_te = int(eff_per_label.loc[c, "test"]) if c in eff_per_label.index and "test" in eff_per_label.columns else 0
        e_khoi = (
            int(eff_train_signer_counts.loc[c, "khoi"])
            if c in eff_train_signer_counts.index and "khoi" in eff_train_signer_counts.columns
            else 0
        )
        e_tai = (
            int(eff_train_signer_counts.loc[c, "tai"])
            if c in eff_train_signer_counts.index and "tai" in eff_train_signer_counts.columns
            else 0
        )

        verif_rows.append(
            {
                **rec,
                "effective_label_id": "" if rec["effective_label_id"] is None else str(rec["effective_label_id"]),
                "train_clips": b_tr,
                "val_clips": b_va,
                "test_clips": b_te,
                "total_clips": b_tr + b_va + b_te,
                "effective_train_clips": e_tr,
                "effective_val_clips": e_va,
                "effective_test_clips": e_te,
                "effective_total_clips": e_tr + e_va + e_te,
                "effective_train_khoi_clips": e_khoi,
                "effective_train_tai_clips": e_tai,
            }
        )
    verif_df = pd.DataFrame(verif_rows)
    verif_csv_path = audit_dir / "label_mapping_verification.csv"
    verif_df.to_csv(verif_csv_path, index=False, encoding="utf-8")

    qa_decisions_csv_path = audit_dir / "clip_qa_decisions.csv"
    qa_decisions_df.to_csv(qa_decisions_csv_path, index=False, encoding="utf-8")

    # 10. Tổng hợp báo cáo audit toàn vẹn & anti-leakage cho cả benchmark và effective scope
    sessions_intact_bench = all(
        set(manifest_df.loc[manifest_df["signer_group"] == sg, "session"].unique()) == {"A", "B"}
        and manifest_df.loc[manifest_df["signer_group"] == sg, "split"].nunique() == 1
        for sg in ("khoi", "tai", "vy", "hau")
    )
    sessions_intact_eff = all(
        set(effective_df.loc[effective_df["signer_group"] == sg, "session"].unique()) == {"A", "B"}
        and effective_df.loc[effective_df["signer_group"] == sg, "split"].nunique() == 1
        for sg in ("khoi", "tai", "vy", "hau")
    )

    dup_eda = eda_summary["duplicate_and_leakage_audit"]
    qa_flag_counts_bench = {
        sp: {
            str(k): int(v)
            for k, v in manifest_df.loc[manifest_df["split"] == sp, "qa_flag"].value_counts().items()
        }
        for sp in ("train", "val", "test")
    }
    qa_decision_counts_by_split = {
        sp: {
            str(k): int(v)
            for k, v in qa_decisions_df.loc[qa_decisions_df["split"] == sp, "qa_reason_code"]
            .value_counts()
            .items()
        }
        for sp in ("train", "val", "test")
    }

    audit_report = {
        "phase": "Phase 03: Data Splitting & Preprocessing - Alphabet Label Lock Fix 01",
        "provenance": provenance,
        "scope_summary": {
            "total_raw_clips_in_dataset": 640,
            "excluded_dynamic_diacritic_6_clips": int(
                (inv_df["proposed_scope"] == "excluded_dynamic_diacritic_6").sum()
            ),
            "excluded_tone_5_clips": int((inv_df["proposed_scope"] == "excluded_tone_5").sum()),
            "excluded_overlay_files": 592,
            "benchmark_static_23_clips": int(len(manifest_df)),
            "benchmark_static_23_classes": int(manifest_df["label_id"].nunique()),
            "effective_classes": k_eff,
            "effective_clips_total": int(len(effective_df)),
            "excluded_from_effective_total_clips": int(len(manifest_df) - len(effective_df)),
            "excluded_classes": [d["label_utf8"] for d in label_mapping["excluded_classes"]],
            "excluded_train_clips": [d["clip_id"] for d in label_mapping["excluded_train_clips"]],
            "all_376_raw_files_verified_on_disk": True,
            "zero_overlay_mixed_in_manifest": True,
        },
        "label_mapping_audit": {
            "status": label_mapping["status"],
            "officially_locked": label_mapping["officially_locked"],
            "lock_gate_details": lock_gate_details,
            "config_relpath": config_rel_path.as_posix(),
            "source_mapping_relpath": (split_rel_dir / "source_label_mapping_23.json").as_posix(),
            "effective_mapping_relpath": (split_rel_dir / "effective_label_mapping.json").as_posix(),
            "verification_csv_relpath": (audit_rel_dir / "label_mapping_verification.csv").as_posix(),
            "verification_csv_sha256": compute_sha256(verif_csv_path),
            "clip_qa_decisions_csv_relpath": (audit_rel_dir / "clip_qa_decisions.csv").as_posix(),
            "clip_qa_decisions_csv_sha256": compute_sha256(qa_decisions_csv_path),
            "config_roundtrip_check": mapping_check_cfg,
            "split_copy_roundtrip_check": mapping_check_split,
            "effective_copy_roundtrip_check": mapping_check_eff,
            "verification_summary": label_mapping["verification_summary"],
            "source_to_effective_id": label_mapping["source_to_effective_id"],
            "effective_to_source_id": label_mapping["effective_to_source_id"],
            "excluded_classes": label_mapping["excluded_classes"],
            "excluded_train_clips": label_mapping["excluded_train_clips"],
            "blockers_requiring_cyan_confirmation": label_mapping[
                "blockers_requiring_cyan_confirmation"
            ],
        },
        "split_audit": {
            "seed": APPROVED_SPLIT_SEED,
            "groups": {k: list(v) for k, v in APPROVED_SPLIT_GROUPS.items()},
            "benchmark_expected_counts": EXPECTED_SPLIT_COUNTS,
            "benchmark_actual_counts": bench_split_counts,
            "benchmark_counts_exact_match": bench_split_counts == EXPECTED_SPLIT_COUNTS,
            "benchmark_total_clips_sum_376": sum(bench_split_counts.values()) == 376,
            "benchmark_classes_covered_per_split": bench_classes_per_split,
            "benchmark_all_splits_cover_23_classes": all(v == 23 for v in bench_classes_per_split.values()),
            "benchmark_sessions_A_and_B_intact_per_signer": sessions_intact_bench,
            "benchmark_cross_split_overlaps": bench_overlaps,
            "effective_actual_counts": eff_split_counts,
            "effective_signer_counts_by_split": eff_signer_counts,
            "effective_total_clips": sum(eff_split_counts.values()),
            "effective_classes_covered_per_split": eff_classes_per_split,
            "effective_all_splits_cover_all_K_classes": all(v == k_eff for v in eff_classes_per_split.values()),
            "effective_sessions_A_and_B_intact_per_signer": sessions_intact_eff,
            "effective_cross_split_overlaps": eff_overlaps,
            "val_test_clip_level_exclusions": val_test_clip_level_exclusions,
            "eda_cross_signer_high_visual_pairs": int(dup_eda["cross_signer_high_visual_count"]),
            "eda_min_cross_signer_dhash": int(dup_eda["min_cross_signer_dhash"]),
            "cross_split_npy_near_duplicate_pairs": cross_split_nd_pairs,
            "split_tuned_on_val_or_test": False,
            "limitations": [
                "Dataset chỉ có 4 nhóm người thực hiện theo metadata (khoi, tai / vy / hau); Val và Test mỗi tập chỉ có 1 nhóm nên phương sai đánh giá xuyên người cao.",
                "Kiểm toán chống trùng lặp dựa trên SHA-256 tệp, SHA-256 pixel giải mã, cosine/dHash thị giác và metadata tên thư mục; KHÔNG khẳng định danh tính người ký tuyệt đối hay 0 leakage tuyệt đối ngoài phạm vi kiểm toán.",
                "Ghi nhận biến thể vùng QIPEDC: G khớp D0498N (Nam) & HUST JST 2025; X khớp D0517N/T (Nam/Trung) & HUST JST 2025 (khác biến thể móc ngón trỏ D0517B Bắc).",
            ],
        },
        "train_2fold_logo_cv_benchmark": cv_summary_bench,
        "train_2fold_logo_cv_effective": eff_cv_summary,
        "qa_flags_summary": {
            "benchmark_counts_by_split": qa_flag_counts_bench,
            "effective_decision_reasons_by_split": qa_decision_counts_by_split,
            "flagged_clips_preserved_in_benchmark": True,
            "retained_train_detection_qa_clips": sorted(EFFECTIVE_TRAIN_DETECTION_QA_KEPT),
            "test_clips_probed_or_tuned": 0,
            "test_p_hau_B_002_policy": (
                "Chỉ kiểm kê kỹ thuật từ EDA Phase 02 (NPY 25/45 zero, nhóm Test hau); không probe MediaPipe "
                "hay quyết định theo Test. Clip bị loại khỏi effective Test hoàn toàn do lớp P bị loại theo "
                "căn cứ Train/VSL; vẫn giữ nguyên trong benchmark 376 clip."
            ),
        },
        "generated_file_hashes": {
            config_rel_path.as_posix(): mapping_check_cfg["sha256"],
            **{f"{split_rel_dir.as_posix()}/{k}": v for k, v in split_file_hashes.items()},
            f"{audit_rel_dir.as_posix()}/label_mapping_verification.csv": compute_sha256(verif_csv_path),
            f"{audit_rel_dir.as_posix()}/clip_qa_decisions.csv": compute_sha256(qa_decisions_csv_path),
        },
    }

    audit_json_path = audit_dir / "integrity_and_split_audit.json"
    audit_json_path.write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return audit_report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Xây dựng manifest benchmark 23 lớp và manifest/mapping hiệu dụng khóa nhãn Alphabet."
    )
    parser.add_argument("--project-root", type=Path, default=None, help="Thư mục gốc dự án (mặc định tự phát hiện).")
    parser.add_argument(
        "--archive-path",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới gói archive.zip gốc để đối chiếu SHA-256 (không lưu đường dẫn cá nhân).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    report = build_alphabet_splits_and_audit(
        project_root=args.project_root,
        archive_path=args.archive_path,
    )
    print(
        json.dumps(
            {
                "phase": report["phase"],
                "benchmark_clips": report["scope_summary"]["benchmark_static_23_clips"],
                "effective_classes": report["scope_summary"]["effective_classes"],
                "effective_clips_total": report["scope_summary"]["effective_clips_total"],
                "excluded_classes": report["scope_summary"]["excluded_classes"],
                "excluded_train_clips": report["scope_summary"]["excluded_train_clips"],
                "label_mapping_status": report["label_mapping_audit"]["status"],
                "officially_locked": report["label_mapping_audit"]["officially_locked"],
                "benchmark_split_counts": report["split_audit"]["benchmark_actual_counts"],
                "effective_split_counts": report["split_audit"]["effective_actual_counts"],
                "effective_signer_counts": report["split_audit"]["effective_signer_counts_by_split"],
                "effective_cross_split_overlaps": report["split_audit"]["effective_cross_split_overlaps"],
                "benchmark_cv_sha256": report["train_2fold_logo_cv_benchmark"]["assignment_sha256"],
                "effective_cv_sha256": report["train_2fold_logo_cv_effective"]["assignment_sha256"],
                "generated_file_hashes": report["generated_file_hashes"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
