"""Daemon-owned state (data/email_cmd/state.db — NOT bets.db/historical.db) + append-only logs."""
from __future__ import annotations

import json
import secrets
import sqlite3
import time
from datetime import datetime, timezone

from email_cmd import config as C

_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"     # no 0/O/1/I/L


def _con():
    C.STATE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.STATE_DB, timeout=10)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS processed (msgid TEXT PRIMARY KEY, gm_msgid TEXT, at REAL, outcome TEXT);
        CREATE TABLE IF NOT EXISTS accepted (at REAL);
        CREATE TABLE IF NOT EXISTS pending (code TEXT PRIMARY KEY, command TEXT, args TEXT, created REAL,
                                            expires REAL, thread_msgid TEXT, subject TEXT, attempts INTEGER DEFAULT 0,
                                            state TEXT DEFAULT 'open');
    """)
    return con


def seen(msgid: str) -> bool:
    with _con() as con:
        return con.execute("SELECT 1 FROM processed WHERE msgid=?", (msgid,)).fetchone() is not None


def mark(msgid: str, gm_msgid: str, outcome: str):
    with _con() as con:
        con.execute("INSERT OR REPLACE INTO processed VALUES (?,?,?,?)", (msgid, gm_msgid, time.time(), outcome))


def rate_ok(max_per_hour: int) -> bool:
    with _con() as con:
        n = con.execute("SELECT COUNT(*) FROM accepted WHERE at > ?", (time.time() - 3600,)).fetchone()[0]
        return n < max_per_hour


def count_accept():
    with _con() as con:
        con.execute("INSERT INTO accepted VALUES (?)", (time.time(),))
        con.execute("DELETE FROM accepted WHERE at < ?", (time.time() - 86400,))


def new_pending(command: str, args: list, thread_msgid: str, subject: str) -> str:
    code = "".join(secrets.choice(_ALPHABET) for _ in range(6))
    now = time.time()
    with _con() as con:
        con.execute("INSERT INTO pending (code, command, args, created, expires, thread_msgid, subject) VALUES (?,?,?,?,?,?,?)",
                    (code, command, json.dumps(args), now, now + C.CONFIRM_TTL_MIN * 60, thread_msgid, subject))
    return code


def take_pending(code: str) -> tuple[dict | None, str]:
    """Consume a confirmation code (single use).  → (pending, reason)."""
    with _con() as con:
        r = con.execute("SELECT code, command, args, expires, state, thread_msgid, subject FROM pending WHERE code=?",
                        (code.upper(),)).fetchone()
        if not r:
            return None, "unknown code"
        if r[4] != "open":
            return None, f"code already {r[4]}"
        if time.time() > r[3]:
            con.execute("UPDATE pending SET state='expired' WHERE code=?", (r[0],))
            return None, "code expired"
        con.execute("UPDATE pending SET state='used' WHERE code=?", (r[0],))
        return {"code": r[0], "command": r[1], "args": json.loads(r[2]), "thread_msgid": r[5], "subject": r[6]}, "ok"


def open_pending() -> list[dict]:
    with _con() as con:
        rows = con.execute("SELECT code, command, args, expires FROM pending WHERE state='open' AND expires > ?",
                           (time.time(),)).fetchall()
    return [{"code": r[0], "command": r[1], "args": json.loads(r[2]), "expires": r[3]} for r in rows]


def log(event: dict):
    """Append-only command log.  Callers pass headers with tokens already redacted."""
    C.STATE_DIR.mkdir(parents=True, exist_ok=True)
    event = {"ts": datetime.now(timezone.utc).isoformat(), **event}
    with open(C.CMD_LOG, "a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def record_sent(message_id: str, kind: str):
    """Message-IDs BetIQ sent (alerts + replies) — inbound replies are matched against these."""
    C.STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.SENT_IDS, "a") as f:
        f.write(json.dumps({"id": message_id, "kind": kind, "at": time.time()}) + "\n")


def sent_ids(max_age_days: int = 30) -> set:
    if not C.SENT_IDS.exists():
        return set()
    cut = time.time() - max_age_days * 86400
    out = set()
    for line in open(C.SENT_IDS):
        try:
            j = json.loads(line)
            if j.get("at", 0) >= cut:
                out.add(j["id"].strip())
        except Exception:
            continue
    return out
