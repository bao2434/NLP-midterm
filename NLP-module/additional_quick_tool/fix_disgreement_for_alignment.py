import argparse
import re
import unicodedata
from copy import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openpyxl
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

# Matches: [DISAGREE_001] anywhere in a disagreement cell
DISAGREE_ID_RE = re.compile(r"\[(DISAGREE_\d+)\]")

# Splits multiple API pairs like:
#   H[12,13] <-> V[9,10]: ... ||| ...; H[14] <-> V[11]: ... ||| ...
# Lookahead prevents splitting on semicolons inside normal text.
PAIR_SPLIT_RE = re.compile(r";\s*(?=H\[[^\]]*\]\s*<->\s*V\[[^\]]*\]:)")
PAIR_PARSE_RE = re.compile(r"^H\[[^\]]*\]\s*<->\s*V\[[^\]]*\]:\s*(.*)$", re.DOTALL)

# 8-digit ARGB light red fill (works across Excel, LibreOffice, WPS, Google Sheets)
RED_FILL = PatternFill(fill_type="solid", start_color="FFFFC7CE", end_color="FFFFC7CE")


def _norm(text: str) -> str:
    """Unicode NFC + lowercase + collapse spaces/underscores."""
    text = unicodedata.normalize("NFC", text).strip().lower()
    return re.sub(r"[\s_]+", "_", text)


def _base_key(stem: str) -> str:
    """Fallback key with trailing _note / _resolved / _segment(s) stripped."""
    return re.sub(r"(_note|_resolved|_segments?)+$", "", _norm(stem))


def discover_triplets(folder: Path) -> List[Tuple[Path, Path, Path]]:
    """Discover (.tsv, .xlsx, _note.xlsx) triplets with Unicode & suffix normalization."""
    all_files = [p for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith("~$")]

    note_files = [p for p in all_files if _norm(p.name).endswith("_note.xlsx")]
    tsv_files = [p for p in all_files if p.suffix.lower() == ".tsv"]
    xlsx_files = [
        p for p in all_files
        if p.suffix.lower() == ".xlsx" and not _norm(p.name).endswith("_note.xlsx")
    ]

    tsv_exact = {_norm(p.stem): p for p in tsv_files}
    tsv_base = {_base_key(p.stem): p for p in tsv_files}
    xlsx_exact = {_norm(p.stem): p for p in xlsx_files}
    xlsx_base = {_base_key(p.stem): p for p in xlsx_files}

    triplets: List[Tuple[Path, Path, Path]] = []
    for note_path in note_files:
        prefix_norm = re.sub(r"_note$", "", _norm(note_path.stem))
        base = _base_key(note_path.stem)

        tsv_path = tsv_exact.get(prefix_norm) or tsv_base.get(base)
        xlsx_path = xlsx_exact.get(prefix_norm) or xlsx_base.get(base)

        if not tsv_path or not xlsx_path:
            missing = []
            if not tsv_path:
                missing.append(".tsv")
            if not xlsx_path:
                missing.append(".xlsx")
            print(f"[WARN] Skipping '{note_path.name}': no matching {', '.join(missing)} found")
            continue

        triplets.append((tsv_path, xlsx_path, note_path))

    if len(triplets) < len(note_files):
        print("\n[DEBUG] Available .tsv files:", [p.name for p in tsv_files])
        print("[DEBUG] Available .xlsx files:", [p.name for p in xlsx_files])

    return triplets


def parse_api_from_note(
    note_cell: str, fallback_han: str = "", fallback_viet: str = ""
) -> List[Tuple[str, str]]:
    """
    Extract and parse the 'api:' line from 'Chỉnh sửa (ghi chú đề xuất)'.
    If api is empty or '(no alignment)', falls back to (fallback_han, fallback_viet)
    from the note's 'Câu Hán' / 'Câu Việt' columns so non-empty text is preserved
    and the empty side remains empty.
    """
    api_text = ""
    for line in str(note_cell).splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("api:"):
            api_text = stripped[4:].strip()
            break

    if not api_text or api_text.lower() == "(no alignment)":
        return [(fallback_han.strip(), fallback_viet.strip())]

    pairs: List[Tuple[str, str]] = []
    for raw_pair in PAIR_SPLIT_RE.split(api_text):
        match = PAIR_PARSE_RE.match(raw_pair.strip())
        if not match:
            raise ValueError(f"Unrecognized API alignment format: {raw_pair!r}")
        body = match.group(1)
        if "|||" in body:
            han, viet = body.split("|||", 1)
            pairs.append((han.strip(), viet.strip()))
        else:
            pairs.append((body.strip(), ""))
    return pairs


def load_api_map(note_path: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Read sheet 'NOTES' and map each DISAGREE_XXX ID to its parsed API pair(s)."""
    df = pd.read_excel(note_path, sheet_name="NOTES", dtype=str, keep_default_na=False)
    required_cols = {"Tên tác phẩm", "Câu Hán", "Câu Việt", "Chỉnh sửa (ghi chú đề xuất)"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{note_path.name} missing required columns: {required_cols - set(df.columns)}")

    api_map: Dict[str, List[Tuple[str, str]]] = {}
    for _, row in df.iterrows():
        dis_id = row["Tên tác phẩm"].strip()
        if not dis_id:
            continue
        api_map[dis_id] = parse_api_from_note(
            row["Chỉnh sửa (ghi chú đề xuất)"],
            fallback_han=row["Câu Hán"],
            fallback_viet=row["Câu Việt"],
        )
    return api_map


def find_disagree_id(values: List[str]) -> Optional[str]:
    """Return DISAGREE_XXX if present in any cell of the row, else None."""
    for text in values:
        if text:
            m = DISAGREE_ID_RE.search(text)
            if m:
                return m.group(1)
    return None


def find_han_viet_indices(headers: List[str]) -> Tuple[int, int]:
    """Detect 0-based indices for Hán and Việt columns, defaulting to (0, 1)."""
    han_idx, viet_idx = None, None
    for i, h in enumerate(headers):
        norm_h = _norm(str(h))
        if han_idx is None and ("hán" in norm_h or "han" in norm_h):
            han_idx = i
        elif viet_idx is None and ("việt" in norm_h or "viet" in norm_h or "quốc_ngữ" in norm_h):
            viet_idx = i
    return (0 if han_idx is None else han_idx, 1 if viet_idx is None else viet_idx)


def clean_tsv_cell(text: str) -> str:
    """Ensure no stray tabs or newlines break TSV columns."""
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def update_tsv(tsv_path: Path, out_path: Path, api_map: Dict[str, List[Tuple[str, str]]]) -> Tuple[int, int]:
    """Replace disagreement rows in TSV (headerless, UTF-8 with BOM)."""
    new_lines: List[str] = []
    replaced = 0

    with open(tsv_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            parts = line.split("\t", 1)
            col1 = parts[0] if len(parts) > 0 else ""
            col2 = parts[1] if len(parts) > 1 else ""

            dis_id = find_disagree_id([col1, col2])
            if dis_id and dis_id in api_map:
                replaced += 1
                for han, viet in api_map[dis_id]:
                    new_lines.append(f"{clean_tsv_cell(han)}\t{clean_tsv_cell(viet)}")
            else:
                new_lines.append(line)

    with open(out_path, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write("\n".join(new_lines) + ("\n" if new_lines else ""))

    return replaced, len(new_lines)


def update_xlsx(
    xlsx_path: Path, out_path: Path, api_map: Dict[str, List[Tuple[str, str]]]
) -> Tuple[int, int, int]:
    """
    Replace disagreement rows in XLSX and highlight in red EVERY cell belonging
    to a header field on any row that:
      - originated from a disagreement, OR
      - has any empty field.
    """
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb["DONG_HANG"] if "DONG_HANG" in wb.sheetnames else wb.active
    sheet_name = ws.title

    # Collect all header fields (trimming any trailing blank columns)
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    while headers and (headers[-1] is None or str(headers[-1]).strip() == ""):
        headers.pop()
    num_cols = max(len(headers), 2)
    han_idx, viet_idx = find_han_viet_indices(headers)

    col_widths = {
        c: ws.column_dimensions[get_column_letter(c)].width
        for c in range(1, num_cols + 1)
    }

    # Store (row_values_list, is_disagreement)
    new_rows: List[Tuple[List[str], bool]] = []
    replaced = 0

    for r in range(2, ws.max_row + 1):
        vals = [
            "" if ws.cell(r, c).value is None else str(ws.cell(r, c).value)
            for c in range(1, num_cols + 1)
        ]

        dis_id = find_disagree_id(vals)
        if dis_id and dis_id in api_map:
            replaced += 1
            for han, viet in api_map[dis_id]:
                row_vals = list(vals)
                row_vals[han_idx] = han
                row_vals[viet_idx] = viet
                new_rows.append((row_vals, True))
        else:
            is_dis = dis_id is not None or any("DISAGREE" in v for v in vals)
            new_rows.append((vals, is_dis))

    new_wb = openpyxl.Workbook()
    new_ws = new_wb.active
    new_ws.title = sheet_name
    new_ws.append(headers)

    highlighted = 0
    for row_idx, (row_vals, is_disagreement) in enumerate(new_rows, start=2):
        has_empty = any(not v.strip() for v in row_vals)
        should_highlight = is_disagreement or has_empty

        for col_idx, val in enumerate(row_vals, start=1):
            cell = new_ws.cell(row=row_idx, column=col_idx, value=val)
            if should_highlight:
                cell.fill = copy(RED_FILL)

        if should_highlight:
            highlighted += 1

    for c, width in col_widths.items():
        if width:
            new_ws.column_dimensions[get_column_letter(c)].width = width

    new_wb.save(out_path)
    return replaced, len(new_rows), highlighted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace 3-way alignment disagreements in .tsv/.xlsx triplets using API results from _note.xlsx."
    )
    parser.add_argument("folder", type=Path, help="Folder containing the file triplets")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (default: <folder>/resolved_api). Ignored if --in-place is set.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the original .tsv and .xlsx files directly.",
    )
    args = parser.parse_args()

    folder: Path = args.folder.resolve()
    triplets = discover_triplets(folder)
    if not triplets:
        print(f"No valid triplets found in {folder}")
        return

    out_dir = folder if args.in_place else (args.out_dir or folder / "resolved_api")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(triplets)} triplet(s). Writing outputs to: {out_dir}\n")

    for tsv_path, xlsx_path, note_path in triplets:
        api_map = load_api_map(note_path)
        tsv_out = out_dir / tsv_path.name
        xlsx_out = out_dir / xlsx_path.name

        tsv_rep, tsv_rows = update_tsv(tsv_path, tsv_out, api_map)
        xlsx_rep, xlsx_rows, xlsx_hl = update_xlsx(xlsx_path, xlsx_out, api_map)

        print(f"[OK] {tsv_path.stem}")
        print(f"     Notes loaded : {len(api_map)} disagreements")
        print(f"     TSV          : replaced {tsv_rep}, total rows = {tsv_rows}")
        print(f"     XLSX         : replaced {xlsx_rep}, total data rows = {xlsx_rows}, highlighted red = {xlsx_hl}")


if __name__ == "__main__":
    main()