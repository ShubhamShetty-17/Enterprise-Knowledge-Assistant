"""Index the fictional Zenvora documents with their audience/department tags.

Run from the project root:   uv run python scripts/seed_company_data.py
Safe to re-run: files that are already indexed are skipped.
"""
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # data/chroma_db is a relative path
sys.path.insert(0, str(ROOT / "src"))

from contextiq.ingestion.pipeline import ingest_file  # noqa: E402

COMPANY_DIR = ROOT / "data" / "company"
SECONDS_PER_CHUNK = 0.8   # keeps us under the free-tier embedding limit across files


def main() -> None:
    with open(COMPANY_DIR / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        began = time.monotonic()
        added = ingest_file(
            str(COMPANY_DIR / row["file_name"]),
            audience=row["audience"],
            department=row["department"],
            chunk_size=500,
            chunk_overlap=80,
        )
        status = f"{added} chunks" if added else "already indexed"
        print(f"{row['file_name']:45} {row['audience']:8} {row['department']:12} {status}")
        pause = added * SECONDS_PER_CHUNK - (time.monotonic() - began)
        if pause > 0:
            time.sleep(pause)
    print("Done.")


if __name__ == "__main__":
    main()
