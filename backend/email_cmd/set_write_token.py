#!/usr/bin/env python3
"""Set the email-channel WRITE token.  RUN THIS YOURSELF in Terminal (not via Claude / an agent / `!`):

    /Users/joseportillo/anaconda3/envs/betiq/bin/python backend/email_cmd/set_write_token.py

It generates a random token (or lets you type your own passphrase, hidden), shows it ONCE on your screen so you
can save it on your phone, and writes only an scrypt hash to backend/.env (EMAILCMD_WRITE_TOKEN_HASH).
The token itself is never written to disk, so nothing on this machine — agents included — can read it.
Re-run any time to rotate; the old token stops working within one poll (≤60 s).
"""
import getpass
import re
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from email_cmd.auth import hash_token  # noqa: E402

ENV = Path(__file__).resolve().parents[1] / ".env"


def main():
    if not sys.stdin.isatty():
        sys.exit("Refusing: run this in an interactive terminal so the token is only shown to you.")
    choice = input("Generate a random WRITE token? [Y/n] (n = type your own passphrase): ").strip().lower()
    if choice == "n":
        tok = getpass.getpass("Passphrase (8–128 chars, letters/digits/-/_ only): ")
        if getpass.getpass("Again: ") != tok:
            sys.exit("Mismatch — nothing changed.")
    else:
        tok = secrets.token_urlsafe(15)          # 20 chars
    if not re.fullmatch(r"[A-Za-z0-9_\-]{8,128}", tok):
        sys.exit("Token must be 8–128 chars of letters, digits, - or _. Nothing changed.")
    lines = ENV.read_text().splitlines() if ENV.exists() else []
    lines = [l for l in lines if not l.startswith("EMAILCMD_WRITE_TOKEN_HASH=")]
    lines.append(f"EMAILCMD_WRITE_TOKEN_HASH={hash_token(tok)}")
    ENV.write_text("\n".join(lines) + "\n")
    if choice != "n":
        print("\nYour WRITE token (shown once — save it on your phone now):\n\n    " + tok + "\n")
    print("Use it in the subject as  [BETIQ:<token>]  for restart / rerun / backfill / grade and on every "
          "`confirm <code>` reply.  Only its hash was saved to backend/.env.")
    input("Press Enter to clear the screen…")
    print("\033[2J\033[H", end="")


if __name__ == "__main__":
    main()
