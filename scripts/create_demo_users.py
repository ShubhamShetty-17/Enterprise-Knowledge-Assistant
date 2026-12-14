"""Create demo accounts for the Zenvora portal.

Run from the project root:   uv run python scripts/create_demo_users.py
Set CONTEXTIQ_DEMO_PASSWORD to choose the password. Existing accounts are skipped.
(The app also does this by itself on first start.)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from contextiq.auth.users import create_user  # noqa: E402
from contextiq.bootstrap import demo_password, seed_demo_users  # noqa: E402

created = seed_demo_users(create_user)
print("created:", ", ".join(created) or "nothing new")
print(f"\nPassword for every demo account: {demo_password()}")
