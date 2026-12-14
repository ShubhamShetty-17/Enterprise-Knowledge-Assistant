"""Remove everything from the local index that is not one of the shipped company documents.

Run this BEFORE committing data/chroma_db, so personal test uploads (books, notes, PDFs)
never reach GitHub. It makes no API calls, so it works even when the Gemini quota is used up.

    uv run python scripts/prune_index.py          # shows what would be removed
    uv run python scripts/prune_index.py --apply  # removes it
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from contextiq.bootstrap import pending_company_files, stale_files  # noqa: E402
from contextiq.ingestion.pipeline import delete_file, list_indexed_files  # noqa: E402

COMPANY_DIR = ROOT / "data" / "company"
indexed = list_indexed_files()
stale = stale_files(indexed, COMPANY_DIR)
missing = [r["file_name"] for r in pending_company_files(COMPANY_DIR, indexed)]

print(f"Indexed files: {len(indexed)}")
for name in stale:
    print(f"  not company data: {name}")
for name in missing:
    print(f"  company file NOT indexed yet: {name}")

if stale and "--apply" in sys.argv:
    for name in stale:
        delete_file(name)
    print(f"Removed {len(stale)} file(s) from the index.")
elif stale:
    print("Run again with --apply to remove them.")
if missing:
    print("Some company files are missing from the index. Do not commit the index until the quota resets "
          "and `scripts/seed_company_data.py` has indexed them.")
if not stale and not missing:
    print("The index contains exactly the company documents. Safe to commit.")
