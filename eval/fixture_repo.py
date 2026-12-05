"""The repository the evaluation runs against: a small login application.

Stored as strings so that neither pytest nor the linter treats it as project code.
Chain: LoginForm.tsx -> authClient.ts -> POST /api/login -> routes.py -> auth_service.py
-> user_store.py -> database.py.
"""

from __future__ import annotations

FAILING_LOG = """\
============================= test session starts =============================
tests/test_auth_service.py F
_______________________ test_locked_account_is_refused ________________________
    def test_locked_account_is_refused():
        store = FakeStore(failed_attempts=5)
>       with pytest.raises(AccountLockedError):
E       Failed: DID NOT RAISE <class 'backend.errors.AccountLockedError'>
tests/test_auth_service.py:21: Failed
FAILED tests/test_auth_service.py::test_locked_account_is_refused
"""

FILES: dict[str, str] = {
    "README.md": """\
# Acme Portal

A small web portal where customers sign in and see their account.
The React frontend calls a Python API; accounts live in SQLite.

## Layout
- `frontend/` TypeScript user interface
- `backend/` Python API, business logic and storage
- `tests/` automated tests
""",
    "docs/architecture.md": """\
# Architecture

The browser posts credentials to the API. The API layer validates the payload and
delegates to the authentication service, which reads the account through the user
store. A successful sign-in issues a session token. Too many wrong passwords lock
the account.
""",
    "frontend/src/components/LoginForm.tsx": """\
import { login } from "../api/authClient";
import { saveSession } from "../session";

export function LoginForm({ onDone }: { onDone: () => void }) {
  async function handleSubmit(event: Event) {
    event.preventDefault();
    const form = new FormData(event.target as HTMLFormElement);
    const session = await login(String(form.get("email")), String(form.get("password")));
    saveSession(session.token);
    onDone();
  }
  return <form onSubmit={handleSubmit as never}><input name="email" /></form>;
}
""",
    "frontend/src/api/authClient.ts": """\
import { postJson } from "./http";

export interface Session {
  token: string;
}

export function login(email: string, password: string): Promise<Session> {
  return postJson<Session>("/api/login", { email, password });
}
""",
    "frontend/src/api/http.ts": """\
export async function postJson<T>(url: string, body: unknown): Promise<T> {
  const response = await fetch(url, { method: "POST", body: JSON.stringify(body) });
  if (!response.ok) {
    throw new Error(`Request failed with status ${response.status}`);
  }
  return (await response.json()) as T;
}
""",
    "frontend/src/session.ts": """\
const STORAGE_KEY = "acme.session";

export function saveSession(token: string): void {
  window.sessionStorage.setItem(STORAGE_KEY, token);
}

export function readSession(): string | null {
  return window.sessionStorage.getItem(STORAGE_KEY);
}
""",
    "backend/routes.py": """\
\"\"\"HTTP endpoints.\"\"\"

from backend.auth_service import AuthService
from backend.database import connect
from backend.errors import AccountLockedError, InvalidCredentialsError
from backend.user_store import UserStore


def post_login(payload: dict) -> tuple[int, dict]:
    \"\"\"Handle POST /api/login.\"\"\"
    service = AuthService(UserStore(connect()))
    try:
        token = service.authenticate(payload["email"], payload["password"])
    except InvalidCredentialsError:
        return 401, {"error": "invalid credentials"}
    except AccountLockedError:
        return 423, {"error": "account locked"}
    return 200, {"token": token}
""",
    "backend/auth_service.py": """\
\"\"\"Authentication rules.\"\"\"

from backend.errors import AccountLockedError, InvalidCredentialsError
from backend.passwords import verify_password
from backend.tokens import issue_token

MAX_FAILED_ATTEMPTS = 5


class AuthService:
    def __init__(self, store):
        self.store = store

    def authenticate(self, email: str, password: str) -> str:
        user = self.store.find_by_email(email)
        if user is None:
            raise InvalidCredentialsError(email)
        if user["failed_attempts"] > MAX_FAILED_ATTEMPTS:
            raise AccountLockedError(email)
        if not verify_password(password, user["password_hash"]):
            self.store.record_failure(email)
            raise InvalidCredentialsError(email)
        return issue_token(user["id"])
""",
    "backend/user_store.py": """\
\"\"\"Account persistence.\"\"\"

from backend.database import Connection


class UserStore:
    def __init__(self, connection: Connection):
        self.connection = connection

    def find_by_email(self, email: str):
        query = "SELECT id, password_hash, failed_attempts FROM users WHERE email = ?"
        return self.connection.execute(query, (email,)).fetchone()

    def record_failure(self, email: str) -> None:
        query = "UPDATE users SET failed_attempts = failed_attempts + 1 WHERE email = ?"
        self.connection.execute(query, (email,))
""",
    "backend/database.py": """\
\"\"\"SQLite connection handling.\"\"\"

import os
import sqlite3

Connection = sqlite3.Connection


def connect() -> Connection:
    path = os.environ.get("ACME_DB_PATH", "acme.db")
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection
""",
    "backend/passwords.py": """\
\"\"\"Password hashing.\"\"\"

import hashlib
import hmac


def hash_password(password: str, salt: bytes) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt_hex, _ = stored.split(":")
    return hmac.compare_digest(hash_password(password, bytes.fromhex(salt_hex)), stored)
""",
    "backend/tokens.py": """\
\"\"\"Session tokens.\"\"\"

import secrets

TOKEN_TTL_SECONDS = 3600


def issue_token(user_id: int) -> str:
    return f"{user_id}.{secrets.token_urlsafe(32)}"
""",
    "backend/errors.py": """\
class InvalidCredentialsError(Exception):
    \"\"\"Wrong email or password.\"\"\"


class AccountLockedError(Exception):
    \"\"\"ERR_ACCOUNT_LOCKED: too many failed sign-in attempts.\"\"\"
""",
    "backend/reports.py": """\
\"\"\"Nightly usage report.\"\"\"

from backend.database import connect


def count_locked_accounts(threshold: int) -> int:
    query = "SELECT COUNT(*) FROM users WHERE failed_attempts >= ?"
    return connect().execute(query, (threshold,)).fetchone()[0]
""",
    "tests/test_auth_service.py": """\
import pytest

from backend.auth_service import AuthService
from backend.errors import AccountLockedError


class FakeStore:
    def __init__(self, failed_attempts):
        self.failed_attempts = failed_attempts

    def find_by_email(self, email):
        return {"id": 1, "password_hash": "00:00", "failed_attempts": self.failed_attempts}

    def record_failure(self, email):
        self.failed_attempts += 1


def test_locked_account_is_refused():
    store = FakeStore(failed_attempts=5)
    with pytest.raises(AccountLockedError):
        AuthService(store).authenticate("a@acme.test", "pw")
""",
}
