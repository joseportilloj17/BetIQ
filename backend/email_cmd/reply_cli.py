#!/usr/bin/env python3
"""Reply in-thread to a queued email request and mark it done (used by the BetIQ Claude Code session).

    python backend/email_cmd/reply_cli.py <queue_id> < reply.txt      # reply body on stdin
    python backend/email_cmd/reply_cli.py --list                       # pending requests

Plain text; the first lines should be the answer (read on a phone).  Long replies are truncated with the full
text attached as .txt.  Secrets from .env are scrubbed by mailer.
"""
import email.message
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from email_cmd import config as C, mailer  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    C.QUEUE_DONE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "--list":
        for f in sorted(C.QUEUE.glob("*.json")):
            j = json.loads(f.read_text())
            print(f"{j['id']}  {j['received'][:19]}  {j['subject'][:60]!r}  {j['body'][:80]!r}")
        return
    qid = sys.argv[1]
    f = C.QUEUE / f"{qid}.json"
    if not f.exists():
        sys.exit(f"no pending request {qid}")
    item = json.loads(f.read_text())
    body = sys.stdin.read().strip()
    if not body:
        sys.exit("empty reply body")
    orig = email.message.Message()
    orig["Subject"] = item["subject"] or "BetIQ"
    orig["Message-ID"] = item["message_id"]
    if item.get("references"):
        orig["References"] = item["references"]
    mid = mailer.reply(C.load(), orig, body)
    item["replied_message_id"] = mid
    (C.QUEUE_DONE / f.name).write_text(json.dumps(item))
    f.unlink()
    print(f"replied {qid} → {mid}")


if __name__ == "__main__":
    main()
