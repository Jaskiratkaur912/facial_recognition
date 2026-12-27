"""Phase 1, Role 4: login, sessions and access checks.

Uses the users / cases / case_assignments tables from vector_storage and the
AuditLogger from audit_log. Returns ActorContext, which the other modules expect.
Sessions and lockout counters are held in memory, so a restart clears them.
"""
from __future__ import annotations

import hashlib
import secrets
import time

from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error, InvalidHashError

from vector_storage.models import ActorContext, Role

MIN_PASSWORD, MAX_FAILS = 10, 5
LOCK_SECONDS, IDLE_SECONDS = 15 * 60, 15 * 60


class AuthService:
    def __init__(self, conn, audit_logger):
        self.conn, self.audit = conn, audit_logger
        self._ph = PasswordHasher()
        self._dummy = self._ph.hash(secrets.token_hex(16))  # same work for unknown users
        self._fails: dict[str, tuple[int, float]] = {}
        self._sessions: dict[str, tuple[str, float]] = {}

    # ---- users ----
    def _role(self, user_id):
        row = self.conn.execute("SELECT role FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return Role(row[0]) if row else None

    def _insert_user(self, user_id, password, role):
        if not user_id.strip() or len(password) < MIN_PASSWORD:
            raise ValueError(f"need a user_id and a password of {MIN_PASSWORD}+ characters")
        self.conn.execute(
            "INSERT INTO users (user_id, role, password_hash) VALUES (?, ?, ?)",
            (user_id, Role(role).value, self._ph.hash(password)),
        )

    def create_first_admin(self, user_id, password):
        if self.conn.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            raise PermissionError("users already exist")
        self._insert_user(user_id, password, Role.ADMINISTRATOR)

    def create_user(self, actor: ActorContext, user_id, password, role):
        if self._role(actor.user_id) != Role.ADMINISTRATOR:
            raise PermissionError("only an Administrator can create users")
        self._insert_user(user_id, password, role)

    # ---- login and sessions ----
    def _log(self, user_id, role, session_id, action, outcome):
        self.audit.log_event(actor_id=user_id or "unknown", role=role, session_id=session_id,
                             action=action, target_uuid=user_id or "unknown", outcome=outcome)

    def login(self, user_id, password):
        """Return a session token, or None."""
        user_id = user_id.strip()
        count, last = self._fails.get(user_id, (0, 0.0))
        if count >= MAX_FAILS:
            if time.time() - last < LOCK_SECONDS:
                self._log(user_id, "Unknown", "none", "LOGIN", "LOCKED")
                return None
            count = 0
        row = self.conn.execute(
            "SELECT password_hash FROM users WHERE user_id = ?", (user_id,)).fetchone()
        try:
            self._ph.verify(row[0] if row else self._dummy, password)
            ok = row is not None
        except (Argon2Error, InvalidHashError):
            ok = False
        if not ok:
            self._fails[user_id] = (count + 1, time.time())
            self._log(user_id, "Unknown", "none", "LOGIN", "FAILED")
            return None
        self._fails.pop(user_id, None)
        token = secrets.token_urlsafe(32)
        key = hashlib.sha256(token.encode()).hexdigest()
        self._log(user_id, self._role(user_id).value, key[:16], "LOGIN", "SUCCESS")
        self._sessions[key] = (user_id, time.time())
        return token

    def current_actor(self, token) -> ActorContext | None:
        """Call on every request. None means the person must log in again."""
        if not token:
            return None
        key = hashlib.sha256(token.encode()).hexdigest()
        user_id, last = self._sessions.get(key, (None, 0.0))
        role = self._role(user_id) if user_id else None  # re-read, so role changes apply
        if role is None or time.time() - last > IDLE_SECONDS:
            self._sessions.pop(key, None)
            return None
        self._sessions[key] = (user_id, time.time())
        return ActorContext(user_id=user_id, role=role)

    def logout(self, token):
        self._sessions.pop(hashlib.sha256((token or "").encode()).hexdigest(), None)

    # ---- access checks ----
    def can_access(self, actor: ActorContext, case_uuid):
        return self.conn.execute(
            """SELECT 1 FROM cases c WHERE c.case_uuid = ? AND (c.owner_user_id = ?
               OR EXISTS (SELECT 1 FROM case_assignments a
                          WHERE a.case_uuid = c.case_uuid AND a.user_id = ?))""",
            (case_uuid, actor.user_id, actor.user_id)).fetchone() is not None

    def can_edit(self, actor: ActorContext, case_uuid):
        return actor.role != Role.REVIEWER and self.can_access(actor, case_uuid)
