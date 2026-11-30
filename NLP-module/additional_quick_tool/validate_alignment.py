
from pathlib import Path
from collections import defaultdict
from openpyxl import load_workbook

# ============================================================
# CONFIGURATION
# ============================================================

FOLDER = Path(r"./res/alignment_res")

TARGET_SHEET = "DONG_HANG"
EXPECTED_HEADERS = ["Hán", "Việt"]

# ============================================================
# VALIDATION FUNCTIONS
# ============================================================

def validate_tsv(path):
    errors = []
    pairs = []

    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            content = f.read()
    except Exception as e:
        return [f"Cannot read file: {e}"], None

    # Handle CRLF, LF and CR as physical line endings.
    lines = content.splitlines()

    if not lines:
        return ["File is empty."], []

    for line_no, line in enumerate(lines, start=1):

        if not line.strip():
            errors.append(f"Line {line_no}: Empty alignment row.")
            continue

        tab_count = line.count("\t")

        if tab_count != 1:
            errors.append(
                f"Line {line_no}: Expected exactly 1 TAB, "
                f"found {tab_count}."
            )
            continue

        han, viet = line.split("\t")

        if not han:
            errors.append(f"Line {line_no}: Empty Chinese column.")

        if not viet:
            errors.append(f"Line {line_no}: Empty Vietnamese column.")

        if han and viet:
            pairs.append((han, viet))

    return errors, pairs


def validate_xlsx(path):
    errors = []
    pairs = []

    try:
        wb = load_workbook(path, data_only=False)
    except Exception as e:
        return [f"Cannot open workbook: {e}"], None

    try:
        # Check required sheet
        if TARGET_SHEET not in wb.sheetnames:
            return [
                f"Missing required sheet '{TARGET_SHEET}'."
            ], None

        ws = wb[TARGET_SHEET]

        # Check merged cells
        if ws.merged_cells.ranges:
            errors.append(
                f"Merged cells found: "
                f"{list(ws.merged_cells.ranges)}"
            )

        # Check that there are exactly two populated columns.
        populated_columns = set()

        for row in ws.iter_rows():
            for cell in row:
                if cell.value is not None:
                    populated_columns.add(cell.column)

        if populated_columns != {1, 2}:
            errors.append(
                f"Expected exactly columns A and B, "
                f"found populated columns: {sorted(populated_columns)}."
            )

        # Check headers
        header = [
            ws.cell(row=1, column=1).value,
            ws.cell(row=1, column=2).value
        ]

        if header != EXPECTED_HEADERS:
            errors.append(
                f"Incorrect headers: {header}. "
                f"Expected {EXPECTED_HEADERS}."
            )

        # Check all data rows
        for row_no in range(2, ws.max_row + 1):

            han_cell = ws.cell(row=row_no, column=1)
            viet_cell = ws.cell(row=row_no, column=2)

            han = han_cell.value
            viet = viet_cell.value

            # Check formulas
            for cell in (han_cell, viet_cell):
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    errors.append(
                        f"Row {row_no}: Formula found in "
                        f"column {cell.column_letter}."
                    )

            # Check empty rows/cells
            if han is None and viet is None:
                errors.append(f"Row {row_no}: Empty alignment row.")
                continue

            if han is None or han == "":
                errors.append(f"Row {row_no}: Empty Chinese column.")

            if viet is None or viet == "":
                errors.append(f"Row {row_no}: Empty Vietnamese column.")

            if han is not None and viet is not None:
                pairs.append((han, viet))

        # Check for data outside columns A and B.
        for row in ws.iter_rows():
            for cell in row:
                if cell.column > 2 and cell.value is not None:
                    errors.append(
                        f"Cell {cell.coordinate}: "
                        f"Unexpected data outside the two columns."
                    )

        return errors, pairs

    finally:
        wb.close()


# ============================================================
# CROSS-FILE COMPARISON
# ============================================================

def compare_pairs(tsv_pairs, xlsx_pairs):
    errors = []

    if len(tsv_pairs) != len(xlsx_pairs):
        errors.append(
            f"Different number of alignment pairs: "
            f"TSV={len(tsv_pairs)}, XLSX={len(xlsx_pairs)}."
        )

    for i, (tsv_pair, xlsx_pair) in enumerate(
        zip(tsv_pairs, xlsx_pairs), start=1
    ):
        # XLSX values must be strings and match TSV exactly.
        if tsv_pair != xlsx_pair:
            errors.append(
                f"Pair {i}: Content mismatch.\n"
                f"    TSV : {tsv_pair}\n"
                f"    XLSX: {xlsx_pair}"
            )

    return errors


# ============================================================
# MAIN SCANNER
# ============================================================

def main():
    if not FOLDER.is_dir():
        print(f"Folder does not exist: {FOLDER}")
        return

    # Discover only files directly inside the specified folder.
    files = [
        p for p in FOLDER.iterdir()
        if p.is_file()
    ]

    tsv_files = [
        p for p in files
        if p.suffix.lower() == ".tsv"
    ]

    all_xlsx_files = [
        p for p in files
        if p.suffix.lower() == ".xlsx"
    ]

    # Exclude note workbooks from validation.
    note_files = [
        p for p in all_xlsx_files
        if "note" in p.stem.lower()
    ]

    xlsx_files = [
        p for p in all_xlsx_files
        if "note" not in p.stem.lower()
    ]

    print("=" * 70)
    print("PARALLEL ALIGNMENT FILE VALIDATOR")
    print("=" * 70)

    print(f"\nFolder: {FOLDER}")
    print(f"TSV files: {len(tsv_files)}")
    print(f"XLSX files to validate: {len(xlsx_files)}")
    print(f"Note files skipped: {len(note_files)}")

    # List skipped files
    print("\n" + "-" * 70)
    print("SKIPPED NOTE FILES")
    print("-" * 70)

    if note_files:
        for p in note_files:
            print(f"[SKIPPED] {p.name}")
    else:
        print("None.")

    # Store validation results
    tsv_results = {}
    xlsx_results = {}

    # Validate TSV files
    print("\n" + "=" * 70)
    print("TSV VALIDATION")
    print("=" * 70)

    for path in sorted(tsv_files):
        errors, pairs = validate_tsv(path)
        tsv_results[path.stem.lower()] = (path, errors, pairs)

        if errors:
            print(f"\n[FAIL] {path.name}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(
                f"\n[PASS] {path.name} "
                f"({len(pairs)} alignment pairs)"
            )

    # Validate XLSX files
    print("\n" + "=" * 70)
    print("XLSX VALIDATION")
    print("=" * 70)

    for path in sorted(xlsx_files):
        errors, pairs = validate_xlsx(path)
        xlsx_results[path.stem.lower()] = (path, errors, pairs)

        if errors:
            print(f"\n[FAIL] {path.name}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(
                f"\n[PASS] {path.name} "
                f"({len(pairs)} alignment pairs)"
            )

    # Cross-check matching TSV/XLSX pairs
    print("\n" + "=" * 70)
    print("TSV / XLSX CONSISTENCY CHECK")
    print("=" * 70)

    all_stems = sorted(set(tsv_results) | set(xlsx_results))

    for stem in all_stems:

        has_tsv = stem in tsv_results
        has_xlsx = stem in xlsx_results

        if not has_tsv:
            print(
                f"\n[MISSING TSV] "
                f"{xlsx_results[stem][0].name}"
            )
            continue

        if not has_xlsx:
            print(
                f"\n[MISSING XLSX] "
                f"{tsv_results[stem][0].name}"
            )
            continue

        tsv_path, tsv_errors, tsv_pairs = tsv_results[stem]
        xlsx_path, xlsx_errors, xlsx_pairs = xlsx_results[stem]

        # Compare only if both files passed individual validation.
        if tsv_errors or xlsx_errors:
            print(
                f"\n[NOT CHECKED] {tsv_path.name} <-> "
                f"{xlsx_path.name} "
                f"(individual validation failed)"
            )
            continue

        comparison_errors = compare_pairs(
            tsv_pairs, xlsx_pairs
        )

        if comparison_errors:
            print(
                f"\n[MISMATCH] {tsv_path.name} <-> "
                f"{xlsx_path.name}"
            )
            for error in comparison_errors:
                print(f"  - {error}")
        else:
            print(
                f"\n[PASS] {tsv_path.name} <-> "
                f"{xlsx_path.name} "
                f"({len(tsv_pairs)} identical pairs)"
            )

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    tsv_pass = sum(
        not result[1] for result in tsv_results.values()
    )

    xlsx_pass = sum(
        not result[1] for result in xlsx_results.values()
    )

    print(f"TSV:  {tsv_pass}/{len(tsv_files)} passed")
    print(f"XLSX: {xlsx_pass}/{len(xlsx_files)} passed")
    print(f"Skipped note files: {len(note_files)}")

    print("\nValidation completed.")


if __name__ == "__main__":
    main()
