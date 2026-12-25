"""BetIQ email command poller — run under launchd (com.betiq.emailcmd), separate from the API server.

Every POLL_SECONDS: IMAP-search the inbox for recent mail to +betiq or with BETIQ in the subject (targeted Gmail
search — the inbox has tens of thousands of unread messages that must never be touched), then for each new message:
  own outbound? → skip · stale (>15 min by Gmail receive time)? → reject · sender auth fail → reject (silent)
  · no valid token → reject (silent) · rate limit → reply · parse → Tier 1 run / Tier 2-3 confirmation flow.
Every decision is appended to data/email_cmd/commands.jsonl with the full headers (tokens redacted).
"""
from __future__ import annotations

import email
import imaplib
import json
import logging
import re
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # backend/

from email_cmd import auth, commands, mailer, store  # noqa: E402
from email_cmd import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(C.ROOT / "logs" / "emailcmd.log"), logging.StreamHandler()])
log = logging.getLogger("emailcmd")

CONFIRM_RE = re.compile(r"^\s*confirm\s+([A-Za-z0-9]{6})\b", re.I)


def _headers(msg) -> dict:
    h = {}
    for k, v in msg.items():
        v = " ".join(str(v).split())
        if k.lower() == "subject":
            v = auth.redact_subject(auth.subject_of(msg))
        h.setdefault(k, []).append(v)
    return h


def _body_text(msg) -> str:
    parts = msg.walk() if msg.is_multipart() else [msg]
    for p in parts:
        if p.get_content_type() == "text/plain" and not p.get("Content-Disposition", "").startswith("attachment"):
            try:
                return p.get_payload(decode=True).decode(p.get_content_charset() or "utf-8", errors="replace")
            except Exception:
                continue
    return ""


def _command_line(msg) -> str:
    """First non-quoted, non-empty body line; else the subject minus token / Re: / alert prefix."""
    for ln in _body_text(msg).splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">") or re.match(r"^On .+wrote:$", s) or s.startswith("—") or s.startswith("--"):
            break
        return s
    subj = auth.TOKEN_RE.sub("", auth.subject_of(msg))
    subj = re.sub(r"^\s*((re|fwd?):\s*)+", "", subj, flags=re.I).strip()
    return subj


def _request_text(msg) -> str:
    """The new part of the email: drop quoted history (> lines, 'On … wrote:', our footer)."""
    out = []
    for ln in _body_text(msg).splitlines():
        s = ln.strip()
        if s.startswith(">") or re.match(r"^On .+wrote:\s*$", s) or s == "—" or s.startswith("Reply to run a command"):
            break
        out.append(ln.rstrip())
    return "\n".join(out).strip()[:8000]


def _validate(name: str, args: list):
    """Arg checks before a confirmation code is issued (so a code is never minted for a bad command)."""
    if name == "restart" and (not args or args[0].lower() not in commands.SERVICES):
        raise ValueError("service must be one of: " + ", ".join(sorted(commands.SERVICES)))
    if name == "rerun" and (not args or args[0].lower() not in commands.PIPELINES):
        raise ValueError("pipeline must be one of: " + ", ".join(sorted(commands.PIPELINES)))
    if name in ("backfill", "grade"):
        commands._week_arg(args)
    if name == "ask" and not args:
        raise ValueError("usage: ask <question>")


def _run(name, args, cfg) -> str:
    tier, fn = commands.REGISTRY[name]
    return fn(args, cfg)


def handle(M, num: bytes, cfg: dict, sent: set):
    typ, data = M.fetch(num, "(X-GM-LABELS X-GM-MSGID INTERNALDATE BODY.PEEK[])")
    meta = data[0][0].decode(errors="replace")
    raw = data[0][1]
    msg = email.message_from_bytes(raw)
    mid = (msg.get("Message-ID") or "").strip()
    gm = re.search(r"X-GM-MSGID (\d+)", meta)
    gm = gm.group(1) if gm else ""
    key = mid or f"gm:{gm}"
    if store.seen(key):
        return
    hdrs = _headers(msg)
    # 1. our own outbound (alerts + replies) — never treated as commands
    if msg.get("X-BetIQ-Outbound") or mid in sent:
        store.mark(key, gm, "own-outbound")
        return
    to_all = " ".join(msg.get_all("To", []) + msg.get_all("Cc", []) + msg.get_all("Delivered-To", [])).lower()
    refs = set((msg.get("In-Reply-To", "") + " " + msg.get("References", "")).split())
    relevant = cfg["cmd_address"].lower() in to_all or bool(refs & sent) or bool(auth.TOKEN_RE.search(auth.subject_of(msg)))
    if not relevant:
        store.mark(key, gm, "irrelevant")
        return
    labels = (re.search(r"X-GM-LABELS \((.*?)\)", meta) or [None, ""])[1]
    idate = imaplib.Internaldate2tuple(data[0][0])
    received = datetime.fromtimestamp(time.mktime(idate), timezone.utc) if idate else None
    base = {"msgid": mid, "gm_msgid": gm, "labels": labels, "received": received, "headers": hdrs,
            "reply_to_ours": bool(refs & sent)}
    # 2. replay protection on Gmail's receive time
    if not received or datetime.now(timezone.utc) - received > timedelta(minutes=C.MAX_AGE_MIN):
        store.mark(key, gm, "rejected:stale")
        store.log({**base, "event": "REJECTED", "reason": "older than 15 min (replay protection)"})
        log.warning("REJECTED stale %s", mid)
        return
    # 3. sender authentication — silent on failure
    ok, path, why = auth.sender_auth(msg, labels, cfg)
    if not ok:
        store.mark(key, gm, "rejected:sender")
        store.log({**base, "event": "REJECTED", "reason": f"sender auth [{path}]: {why}"})
        log.warning("REJECTED sender-auth [%s] %s From=%s : %s", path, mid, msg.get("From"), why)
        return
    # 4a. session mode: queue the email for the interactive BetIQ Claude Code session (no token, no auto-reply)
    if cfg["mode"] == "session":
        C.QUEUE.mkdir(parents=True, exist_ok=True)
        item = {"id": f"{int(time.time())}_{gm or abs(hash(mid))}", "from": msg.get("From"), "auth_path": path,
                "subject": auth.redact_subject(auth.subject_of(msg)), "body": _request_text(msg),
                "message_id": mid, "references": msg.get("References"), "received": received.isoformat(),
                "reply_to_ours": bool(refs & sent)}
        tmp = C.QUEUE / f".{item['id']}.tmp"
        tmp.write_text(json.dumps(item))
        tmp.rename(C.QUEUE / f"{item['id']}.json")          # atomic: watcher never sees a partial file
        M.store(num, "+FLAGS", "\\Seen")
        store.mark(key, gm, "queued")
        store.log({**base, "event": "QUEUED", "auth_path": path, "queue_id": item["id"]})
        log.info("QUEUED %s for BetIQ session (%s)", item["id"], path)
        return
    # 4. token — silent on failure
    scope = auth.token_scope(auth.subject_of(msg), cfg)
    if not scope:
        store.mark(key, gm, "rejected:token")
        store.log({**base, "event": "REJECTED", "reason": "missing/invalid token", "auth_path": path})
        log.warning("REJECTED token %s (auth ok via %s)", mid, path)
        return
    # authenticated + token-valid from here on: always reply, never silent
    M.store(num, "+FLAGS", "\\Seen")
    line = _command_line(msg)
    base.update(auth_path=path, scope=scope, command_line=line[:200])
    if not store.rate_ok(cfg["max_per_hour"]):
        store.mark(key, gm, "rate-limited")
        store.log({**base, "event": "RATE_LIMITED"})
        mailer.reply(cfg, msg, f"Rate limit: max {cfg['max_per_hour']} commands/hour. Try again later.")
        return
    store.count_accept()
    try:
        cm = CONFIRM_RE.match(line)
        if cm:
            if scope != "write":
                store.mark(key, gm, "confirm-denied")
                store.log({**base, "event": "CONFIRM_DENIED", "reason": "confirmation needs WRITE token"})
                mailer.reply(cfg, msg, "Not executed: the confirmation reply must carry the WRITE token in the subject.")
                return
            pend, why = store.take_pending(cm.group(1))
            if not pend:
                store.mark(key, gm, f"confirm-failed:{why}")
                store.log({**base, "event": "CONFIRM_FAILED", "reason": why})
                mailer.reply(cfg, msg, f"Not executed: {why}. Send the command again to get a new code.")
                return
            store.log({**base, "event": "CONFIRMED", "command": pend["command"], "args": pend["args"]})
            out = _run(pend["command"], pend["args"], cfg)
            store.mark(key, gm, f"executed:{pend['command']}")
            store.log({**base, "event": "EXECUTED", "command": pend["command"], "args": pend["args"], "output": out[:2000]})
            mailer.reply(cfg, msg, f"✅ {pend['command']} {' '.join(pend['args'])} — done\n\n{out}")
            return
        parts = line.split()
        name, args = (parts[0].lower(), parts[1:]) if parts else ("", [])
        if name not in commands.REGISTRY:
            store.mark(key, gm, "unknown")
            store.log({**base, "event": "UNKNOWN_COMMAND"})
            mailer.reply(cfg, msg, f"Unrecognized command: {line[:80]!r}\n\n{commands.HELP}")
            return
        tier = commands.REGISTRY[name][0]
        if tier == 1:
            out = _run(name, args, cfg)
            store.mark(key, gm, f"executed:{name}")
            store.log({**base, "event": "EXECUTED", "command": name, "args": args, "output": out[:2000]})
            mailer.reply(cfg, msg, out)
            return
        if scope != "write":
            store.mark(key, gm, "denied:read-token")
            store.log({**base, "event": "DENIED", "reason": f"{name} is Tier {tier}; READ token cannot escalate"})
            mailer.reply(cfg, msg, f"Not executed: `{name}` needs the WRITE token. The READ token only runs "
                                   f"status / health / report / logs / props / teaser.")
            return
        if tier == 3 and not cfg["tier3_enabled"]:
            store.mark(key, gm, "denied:tier3-off")
            store.log({**base, "event": "DENIED", "reason": "tier 3 disabled"})
            mailer.reply(cfg, msg, commands.cmd_ask([], cfg))
            return
        _validate(name, args)
        code = store.new_pending(name, args, mid, auth.redact_subject(auth.subject_of(msg)))
        store.mark(key, gm, f"pending:{name}")
        store.log({**base, "event": "PENDING", "command": name, "args": args, "code_issued": True})
        mailer.reply(cfg, msg, f"Confirm: {name} {' '.join(args)}\n\nReply within {C.CONFIRM_TTL_MIN} min with the "
                               f"WRITE token in the subject and this line as the body:\n\nconfirm {code}\n\n"
                               f"No reply = nothing happens. The code works once.")
    except Exception as e:
        store.mark(key, gm, "error")
        store.log({**base, "event": "ERROR", "error": str(e), "trace": traceback.format_exc()[-1500:]})
        log.error("command error %s: %s", mid, e)
        try:
            mailer.reply(cfg, msg, f"❌ Error: {e}")
        except Exception as e2:
            log.error("could not send error reply: %s", e2)


def poll_once(cfg: dict):
    # timeout: a dropped Gmail connection otherwise blocks a read forever (hung 30 min on 2026-12-25)
    M = imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=60)
    try:
        M.login(cfg["user"], cfg["password"])
        M.select("INBOX")
        q = f'newer_than:1d {{to:{cfg["cmd_address"]} subject:BETIQ}}'
        typ, d = M.search(None, "X-GM-RAW", f'"{q}"')
        nums = d[0].split() if d and d[0] else []
        sent = store.sent_ids()
        for n in nums:
            try:
                handle(M, n, cfg, sent)
            except (imaplib.IMAP4.abort, OSError) as e:
                log.error("IMAP connection lost while handling %s (%s) — abandoning this poll, retry next cycle", n, e)
                break
            except Exception as e:
                log.error("handle failed for %s: %s\n%s", n, e, traceback.format_exc())
        return len(nums)
    finally:
        try:
            M.logout()
        except Exception:
            pass


def _hung(signum, frame):
    raise TimeoutError("poll exceeded 300 s")


def main():
    import signal
    signal.signal(signal.SIGALRM, _hung)
    log.info("BetIQ email command poller starting (poll %ss)", C.POLL_SECONDS)
    fails = 0
    while True:
        cfg = C.load()            # re-read each cycle: token rotation / allow-list edits apply without restart
        try:
            if not (cfg["user"] and cfg["password"]):
                raise RuntimeError("mail credentials missing (delivery_config smtp_user / SMTP_PASS)")
            if cfg["mode"] != "session" and not cfg["read_token"] and not cfg["write_hash"]:
                raise RuntimeError("no tokens configured (EMAILCMD_READ_TOKEN / EMAILCMD_WRITE_TOKEN_HASH)")
            signal.alarm(300)               # hard per-poll deadline; anything still hanging → TimeoutError
            try:
                n = poll_once(cfg)
            finally:
                signal.alarm(0)
            fails = 0
            json.dump({"at": datetime.now(timezone.utc).isoformat(), "candidates": n, "ok": True}, open(C.HEARTBEAT, "w"))
        except Exception as e:
            fails += 1
            log.error("poll failed (%d in a row): %s", fails, e)
            json.dump({"at": datetime.now(timezone.utc).isoformat(), "ok": False, "error": str(e)}, open(C.HEARTBEAT, "w"))
            if fails == 10:      # ~10 min of failures → email alert (no DB writes from this process)
                try:
                    mailer.send(cfg, cfg["user"], "BETIQ DOWN: email command poller",
                                f"10 consecutive poll failures. Last error: {e}" + mailer.footer("_default", ["logs emailcmd"]),
                                kind="alert")
                except Exception as e2:
                    log.error("could not send alert: %s", e2)
        time.sleep(C.POLL_SECONDS)


if __name__ == "__main__":
    main()
