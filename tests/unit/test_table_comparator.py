from __future__ import annotations

import inspect

from rav_idp.components.comparators.table import _parse_ocr_to_signature


def test_parse_ocr_to_signature_takes_no_prediction_input() -> None:
    # Bootstrap constraint: the OCR-side signature must be derived from the
    # original crop's OCR text only, never from the extractor's prediction.
    params = list(inspect.signature(_parse_ocr_to_signature).parameters)
    assert params == ["ocr_text"]


def test_parse_ocr_to_signature_derives_counts_from_ocr_text() -> None:
    ocr_text = "Header A  Header B\nrow1 col1  row1 col2\n\nrow2 col1  row2 col2\n"
    signature = _parse_ocr_to_signature(ocr_text)

    assert signature["row_count"] == 3
    assert signature["col_count"] == 2
    assert signature["headers"] == []
    assert signature["cells"] == [
        "Header A  Header B",
        "row1 col1  row1 col2",
        "row2 col1  row2 col2",
    ]


def test_parse_ocr_to_signature_empty_text() -> None:
    signature = _parse_ocr_to_signature("")

    assert signature["row_count"] == 0
    assert signature["col_count"] == 0
    assert signature["cells"] == []
