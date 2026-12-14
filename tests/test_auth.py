import json

import pytest

from contextiq.access.policy import UserContext
from contextiq.auth import users as auth


@pytest.fixture
def users_file(tmp_path, monkeypatch):
    path = tmp_path / "users.json"
    monkeypatch.setattr(auth, "USERS_FILE", path)
    return path


def make(username="kavya", role="employee", department="engineering", password="correct-horse"):
    auth.create_user(username, "Kavya Patil", role, department, password, iterations=1000)


def test_login_success_returns_user_context(users_file):
    make()
    result = auth.authenticate("kavya", "correct-horse")
    assert result["user"] == UserContext(role="employee", department="engineering", username="kavya")
    assert result["name"] == "Kavya Patil"


def test_username_is_case_insensitive(users_file):
    make()
    assert auth.authenticate("  KAVYA ", "correct-horse") is not None


@pytest.mark.parametrize("username,password", [
    ("kavya", "wrong-password"), ("nobody", "correct-horse"), ("kavya", ""), ("", ""),
])
def test_bad_credentials_rejected(users_file, username, password):
    make()
    assert auth.authenticate(username, password) is None


def test_password_is_never_stored_in_plain_text(users_file):
    make(password="correct-horse")
    text = users_file.read_text()
    assert "correct-horse" not in text
    assert "pbkdf2_sha256$" in text


def test_same_password_gets_different_hashes():
    assert auth.hash_password("same-password", iterations=1000) != auth.hash_password("same-password", iterations=1000)


def test_tampered_role_grants_nothing(users_file):
    make()
    data = json.loads(users_file.read_text())
    data["kavya"]["role"] = "superuser"
    users_file.write_text(json.dumps(data))
    assert auth.authenticate("kavya", "correct-horse") is None


def test_customer_accounts_cannot_be_created(users_file):
    with pytest.raises(ValueError):
        auth.create_user("x", "X", "customer", "", "long-enough-pw")


def test_validation(users_file):
    make()
    with pytest.raises(ValueError):
        make()  # duplicate
    with pytest.raises(ValueError):
        auth.create_user("a", "A", "employee", "engineering", "short")
    with pytest.raises(ValueError):
        auth.create_user("b", "B", "employee", "not-a-department", "long-enough-pw")


def test_malformed_stored_hash_is_rejected():
    assert auth.verify_password("pw", "garbage") is False
    assert auth.verify_password("pw", "md5$1$00$00") is False
