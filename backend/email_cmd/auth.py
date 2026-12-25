"""Sender authentication + token checks.  Both must pass; failures are silent (logged, never answered).

Sender paths (user decision 2026-12-25: accept both):
  A. internal  — mail the account sent to itself (phone Gmail → +betiq).  Gmail adds NO Authentication-Results
                 to intra-account mail, so DKIM cannot be checked; instead require Gmail's server-side \\Sent
                 label (X-GM-LABELS — not a header, cannot be forged by an outside sender), From == account
                 exactly, Return-Path == account, and NO Authentication-Results header at all (anything that
                 came in through Gmail's MX gets one).
  B. external  — mail from an allow-listed address (EMAILCMD_EXTERNAL_FROM) delivered through mx.google.com:
                 the TOPMOST Authentication-Results (Gmail prepends; anything below can be attacker-supplied)
                 must be from mx.google.com with dkim=pass (d= aligned with the From domain) and
                 dmarc=pass header.from=<From domain>, and From must match exactly.
Tokens in the subject: [BETIQ:<token>].  READ → Tier 1.  WRITE (scrypt-verified) → Tier 1-3.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
from email.message import Message
from email.utils import parseaddr

TOKEN_RE = re.compile(r"\[BETIQ:([A-Za-z0-9_\-]{8,128})\]")


def _addr(h: str | None) -> str:
    return parseaddr(h or "")[1].strip().lower()


def sender_auth(msg: Message, labels: str, cfg: dict) -> tuple[bool, str, str]:
    """→ (ok, path, reason)."""
    frm = _addr(msg.get("From"))
    user = (cfg["user"] or "").lower()
    ars = msg.get_all("Authentication-Results") or []
    if "\\Sent" in labels:
        if ars:
            return False, "internal", "\\Sent label but Authentication-Results present"
        if frm != user:
            return False, "internal", f"From {frm!r} != account"
        if _addr(msg.get("Return-Path")) not in ("", user):
            return False, "internal", "Return-Path mismatch"
        return True, "internal", "authenticated submission by account (\\Sent label)"
    # external path
    if frm not in cfg["external_from"]:
        return False, "external", f"From {frm!r} not in allow-list"
    if not ars:
        return False, "external", "no Authentication-Results"
    top = " ".join(ars[0].split())
    if not top.lower().startswith("mx.google.com"):
        return False, "external", "topmost Authentication-Results not from mx.google.com"
    dom = frm.rsplit("@", 1)[-1]
    dkim_ok = re.search(r"\bdkim=pass\b[^;]*header\.(?:i=@|d=)" + re.escape(dom) + r"\b", top, re.I)
    dmarc_ok = re.search(r"\bdmarc=pass\b[^;]*header\.from=" + re.escape(dom) + r"\b", top, re.I)
    if not dkim_ok:
        return False, "external", "dkim not pass/aligned"
    if not dmarc_ok:
        return False, "external", "dmarc not pass for From domain"
    return True, "external", "dkim+dmarc pass, From allow-listed"


def hash_token(token: str, salt: bytes | None = None) -> str:
    import os
    salt = salt or os.urandom(16)
    h = hashlib.scrypt(token.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(h).decode()


def _check_write(token: str, stored: str | None) -> bool:
    if not stored or not stored.startswith("scrypt$"):
        return False
    try:
        _, s, h = stored.split("$")
        cand = hashlib.scrypt(token.encode(), salt=base64.b64decode(s), n=2 ** 14, r=8, p=1, dklen=32)
        return hmac.compare_digest(cand, base64.b64decode(h))
    except Exception:
        return False


def token_scope(subject: str, cfg: dict) -> str | None:
    """'write' | 'read' | None.  Any token in the subject is checked; WRITE wins."""
    scope = None
    for tok in TOKEN_RE.findall(subject or ""):
        if _check_write(tok, cfg["write_hash"]):
            return "write"
        if cfg["read_token"] and hmac.compare_digest(tok, cfg["read_token"]):
            scope = "read"
    return scope


def subject_of(msg) -> str:
    """Decoded Subject (RFC 2047 encoded-words, folded lines) — tokens must be found in the decoded text."""
    from email.header import decode_header, make_header
    try:
        return " ".join(str(make_header(decode_header(msg.get("Subject", "") or ""))).split())
    except Exception:
        return " ".join((msg.get("Subject", "") or "").split())


def redact_subject(subject: str) -> str:
    return TOKEN_RE.sub("[BETIQ:***]", subject or "")
