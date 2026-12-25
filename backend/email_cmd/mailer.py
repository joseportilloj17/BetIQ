"""Outbound mail for the command channel (threaded replies) + helpers used by researcher.delivery for alerts."""
from __future__ import annotations

import smtplib
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate, make_msgid

from email_cmd import config as C
from email_cmd import store

# Commands suggested at the bottom of alert emails, by pipeline / alert kind.
SUGGEST = {
    "_default": ["status", "health", "logs server"],
    "nfl_daily_report": ["logs app", "rerun nfl_daily_report"],
    "nfl_model_rebuild": ["logs app", "rerun nfl_model_rebuild"],
    "nfl_grading": ["report <week>", "grade <week>"],
    "model_scorecard": ["report <week>", "backfill <week>"],
    "researcher": ["logs app", "rerun researcher"],
    "server": ["restart server", "logs server"],
    "db_backup": ["status", "logs app"],
}
_TIER2 = ("restart", "rerun", "backfill", "grade", "ask")


def footer(kind: str | None = None, extra: list | None = None) -> str:
    cmds = list(dict.fromkeys((extra or []) + SUGGEST.get(kind or "", []) + SUGGEST["_default"]))
    lines = ["", "—", "Reply to run a command (one per email). Put your token in the subject: [BETIQ:<token>].",
             "Read token: status/health/report/logs/props/teaser. WRITE token: restart/rerun/backfill/grade."]
    for c in cmds:
        lines.append(f"  {c}" + ("   (WRITE token + confirm)" if c.split()[0] in _TIER2 else ""))
    return "\n".join(lines)


def scrub(text: str, cfg: dict) -> str:
    for s in cfg.get("secrets", []):
        text = text.replace(s, "***")
    return text


def send(cfg: dict, to: str, subject: str, body: str, in_reply_to: str | None = None,
         references: str | None = None, attachment: tuple[str, str] | None = None, kind: str = "reply") -> str:
    """Send plain-text mail from the account.  Reply-To = +betiq so replies reach the poller.  Returns Message-ID."""
    msg = MIMEMultipart()
    mid = make_msgid(domain="betiq.local")
    msg["Message-ID"] = mid
    msg["Subject"] = subject
    msg["From"] = cfg["user"]
    msg["To"] = to
    msg["Reply-To"] = cfg["cmd_address"]
    msg["Date"] = formatdate(localtime=True)
    msg["X-BetIQ-Outbound"] = kind
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = ((references or "") + " " + in_reply_to).strip()
    msg.attach(MIMEText(scrub(body, cfg), "plain", "utf-8"))
    if attachment:
        part = MIMEApplication(scrub(attachment[1], cfg).encode("utf-8"), Name=attachment[0])
        part["Content-Disposition"] = f'attachment; filename="{attachment[0]}"'
        msg.attach(part)
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as s:
        s.starttls()
        s.login(cfg["user"], cfg["password"])
        s.send_message(msg)
    store.record_sent(mid, kind)
    return mid


def reply(cfg: dict, orig, body: str, full: str | None = None, subject_prefix: str = "") -> str:
    """Threaded reply: lead with the answer, truncate for phone, attach full output as .txt."""
    from email_cmd.auth import redact_subject, subject_of
    subj = " ".join(redact_subject(subject_of(orig)).replace("[BETIQ:***]", "").split())
    subj = subject_prefix + (subj if subj.lower().startswith("re:") else f"Re: {subj}")
    full = full if full is not None else body
    att = None
    if len(body) > C.REPLY_MAX_CHARS:
        body = body[:C.REPLY_MAX_CHARS].rsplit("\n", 1)[0] + "\n\n[truncated — full output attached]"
        att = ("betiq_output.txt", full)
    elif full != body:
        att = ("betiq_output.txt", full)
    return send(cfg, cfg["user"], subj, body, in_reply_to=orig.get("Message-ID"),
                references=orig.get("References"), attachment=att, kind="reply")
