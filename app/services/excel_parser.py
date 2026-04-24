"""Parse uploaded Excel/CSV files and extract scenario rows."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import openpyxl

logger = logging.getLogger(__name__)


def parse_excel_bytes(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
) -> Tuple[List[str], List[Dict[str, Any]], Optional[List[str]]]:
    """
    Parse an .xlsx file from raw bytes.

    Returns:
        (headers, rows, sheet_names)
        - headers: list of column header strings
        - rows: list of dicts, one per data row  {header: cell_value}
        - sheet_names: list of sheet names (for sheet picker UI)
    """
    from io import BytesIO

    wb = openpyxl.load_workbook(BytesIO(file_bytes), read_only=True, data_only=True)
    sheet_names = wb.sheetnames

    ws = wb[sheet_name] if sheet_name and sheet_name in sheet_names else wb.active

    rows_iter = ws.iter_rows(values_only=True)
    raw_headers = next(rows_iter, None)
    if not raw_headers:
        return [], [], sheet_names

    headers = [str(h).strip() if h is not None else f"column_{i}" for i, h in enumerate(raw_headers)]

    rows: List[Dict[str, Any]] = []
    for row_idx, row_values in enumerate(rows_iter):
        if all(v is None for v in row_values):
            continue
        row_dict: Dict[str, Any] = {}
        for col_idx, value in enumerate(row_values):
            if col_idx < len(headers):
                row_dict[headers[col_idx]] = value
        row_dict["__row_index"] = row_idx + 1
        rows.append(row_dict)

    wb.close()
    logger.info(f"Parsed {filename}: {len(headers)} columns, {len(rows)} rows")
    return headers, rows, sheet_names


def parse_csv_bytes(
    file_bytes: bytes,
    filename: str,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Parse a CSV file from raw bytes."""
    import csv
    from io import StringIO

    text = file_bytes.decode("utf-8-sig")
    reader = csv.DictReader(StringIO(text))
    headers = reader.fieldnames or []
    rows: List[Dict[str, Any]] = []
    for row_idx, row in enumerate(reader):
        row["__row_index"] = row_idx + 1
        rows.append(dict(row))
    logger.info(f"Parsed {filename}: {len(headers)} columns, {len(rows)} rows")
    return headers, rows
