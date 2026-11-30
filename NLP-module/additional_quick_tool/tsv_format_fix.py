
import csv
from pathlib import Path

FOLDER = Path(r"res\alignment_res")


def clean_tsv(path: Path):
    # Decode existing CSV-style TSV quoting
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quotechar='"'))

    # Validate all rows before modifying the file
    for line_number, row in enumerate(rows, start=1):
        if len(row) != 2:
            raise ValueError(
                f"Line {line_number}: expected 2 columns, "
                f"found {len(row)}"
            )

    # Write fields literally, without CSV quote escaping
    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8-sig", newline="") as f:
        for row in rows:
            f.write(row[0] + "\t" + row[1] + "\n")

    # Replace the original TSV
    temp_path.replace(path)

    print(f"[CLEANED] {path.name}: {len(rows)} rows")


def main():
    if not FOLDER.is_dir():
        raise FileNotFoundError(FOLDER)

    files = sorted(FOLDER.glob("*.tsv"))

    success = 0
    failed = 0

    for path in files:
        try:
            clean_tsv(path)
            success += 1
        except Exception as e:
            print(f"[ERROR] {path.name}: {e}")
            failed += 1

    print("\n========== SUMMARY ==========")
    print(f"Successfully cleaned: {success}")
    print(f"Failed: {failed}")
    print(f"Total: {len(files)}")


if __name__ == "__main__":
    main()
