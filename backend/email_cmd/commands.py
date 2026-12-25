"""Whitelisted command registry.  No shell passthrough: every command is a fixed function with validated args.

Tier 1 (read-only, READ or WRITE token): status, health, report <week>, logs <component> [n], props <team>, teaser, help
Tier 2 (WRITE token + confirmation reply carrying WRITE token): restart <service>, rerun <pipeline>,
        backfill <week>, grade <week>
Tier 3 (WRITE token + confirmation, OFF unless EMAILCMD_TIER3_ENABLED=1): ask <free text>
Mutations go through the API server (single-writer rule); the daemon never writes bets.db / historical.db.
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import time
from collections import deque
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests

from email_cmd import config as C

CT = ZoneInfo("America/Chicago")
UID = None


def _uid() -> str:
    import os
    return str(os.getuid())


def _api(method: str, path: str, timeout: int = 120, **kw):
    r = requests.request(method, C.API + path, timeout=timeout, **kw)
    r.raise_for_status()
    return r.json()


def _week_arg(args) -> int:
    if not args or not re.fullmatch(r"\d{1,2}", args[0]) or not 1 <= int(args[0]) <= 22:
        raise ValueError("week must be a number 1–22, e.g. `report 15`")
    return int(args[0])


# ───────────────────────── Tier 1 ─────────────────────────
def cmd_status(args, cfg):
    lines = []
    try:
        h = _api("GET", "/api/health", timeout=45)
        ok = h.get("version_match")
        lines.append(f"Server: UP · commit {h.get('git_commit_running')} · version_match={ok}"
                     + (" · ⚠️ DIRTY TREE" if h.get("working_tree_dirty") else ""))
        dbh = h.get("db_write_health") or {}
        if dbh:
            lines.append(f"DB writes: {json.dumps(dbh)[:200]}")
    except requests.exceptions.Timeout:
        lines.insert(0, "Server: UP but SLOW — /api/health did not answer within 45 s (busy?). Retry `status`.")
    except Exception as e:
        lines.insert(0, f"Server: DOWN or unreachable ({e})")
    out = subprocess.run(["launchctl", "list"], capture_output=True, text=True, timeout=10).stdout
    for ln in out.splitlines():
        if "com.betiq." in ln:
            pid, code, label = ln.split("\t")
            periodic = label in ("com.betiq.heartbeat", "com.betiq.amcycle")
            state = f"running pid {pid}" if pid != "-" else ("idle (periodic job)" if periodic else "NOT running")
            lines.append(f"{label}: {state} · last exit {code}")
    # DB integrity: bets.db quick_check read-only (≈350MB); historical.db (7GB) → last nightly maintenance result
    try:
        t0 = time.time()
        con = sqlite3.connect(f"file:{C.ROOT / 'data' / 'bets.db'}?mode=ro", uri=True, timeout=10)
        r = con.execute("PRAGMA quick_check(1)").fetchone()[0]
        con.close()
        lines.append(f"bets.db quick_check: {r} ({time.time() - t0:.1f}s)")
    except Exception as e:
        lines.append(f"bets.db quick_check FAILED: {e}")
    try:
        ph = _api("GET", "/api/ops/health-block", timeout=30)["summary"]
        for nm in ("nightly_maintenance", "db_backup"):
            db = next((p for p in ph if p["pipeline"] == nm), None)
            if db:
                lines.append(f"{nm}: {db['status']} (last {str(db['last_run'] or 'none in 24h')[:16]})")
        bad = [p for p in ph if any(k in p["status"] for k in ("DOWN", "DEGRADED", "STALE"))]
        lines.append(f"Pipelines: {len(ph)} tracked, {len(bad)} not OK" + (": " + ", ".join(
            f"{p['pipeline']}={p['status']}" for p in bad[:8]) if bad else ""))
        recent = sorted(ph, key=lambda p: p["last_run"] or "", reverse=True)[:6]
        lines.append("Last runs: " + "; ".join(f"{p['pipeline']} {str(p['last_run'])[5:16]}" for p in recent))
    except Exception as e:
        lines.append(f"pipeline health unavailable: {e}")
    try:
        hb = json.load(open(C.HEARTBEAT))
        lines.append(f"Email poller: last poll {hb.get('at', '?')[:19]}Z")
    except Exception:
        pass
    return "\n".join(lines)


def cmd_health(args, cfg):
    return _api("GET", "/api/ops/health-block", timeout=30)["text"]


def cmd_report(args, cfg):
    wk = _week_arg(args)
    rows = _api("GET", f"/api/scorecard/nfl?week={wk}&season=2026", timeout=30)["rows"]
    rows = [r for r in rows if r.get("model_version") == "_ALL_" and r.get("line_depth") == "_ALL_"]
    if not rows:
        return f"No NFL scorecard for 2026 W{wk} (not graded/computed yet). Try `grade {wk}` then `backfill {wk}`."
    out = [f"NFL model scorecard — 2026 W{wk} (all model versions, all lines)",
           "pos/stat: N · MAE (mkt MAE) · direction% (expected) · Brier (mkt Brier)"]
    rows.sort(key=lambda r: (r["stat_type"] != "_ALL_", r["position"], r["stat_type"]))
    for r in rows:
        if r["stat_type"] != "_ALL_" and r["n_preds"] < 30:
            continue
        out.append(f"{r['position']}/{r['stat_type']}: N={r['n_preds']} · MAE {r['mae']} ({r.get('market_mae')}) · "
                   f"dir {r['direction_pct']:.1%} ({(r.get('direction_expected_pct') or 0):.1%}) · "
                   f"Brier {r.get('brier')} ({r.get('market_brier')})")
    out.append("Lower Brier/MAE is better; market column is the benchmark. Segments with N<30 omitted.")
    return "\n".join(out)


LOGS = {"server": "logs/betiq_server.log", "app": "logs/betiq_app.log", "uvicorn": "logs/uvicorn.log",
        "heartbeat": "logs/betiq_heartbeat.log", "emailcmd": "logs/emailcmd.log",
        "launchd": "/tmp/betiq_launchd_stderr.log"}
LOGS["researcher"] = LOGS["scheduler"] = LOGS["app"]


def cmd_logs(args, cfg):
    if not args or args[0].lower() not in LOGS:
        raise ValueError("component must be one of: " + ", ".join(sorted(LOGS)))
    n = int(args[1]) if len(args) > 1 and args[1].isdigit() else 40
    n = max(1, min(n, 300))
    p = LOGS[args[0].lower()]
    path = p if p.startswith("/") else str(C.ROOT / p)
    with open(path, errors="replace") as f:
        tail = deque(f, maxlen=n)
    return f"{args[0]} — last {len(tail)} lines of {p}\n" + "".join(tail)


def _slate():
    """Current + next week games from the NFL daily report builder (ESPN)."""
    from researcher import nfl_daily
    return nfl_daily.fetch_slate(datetime.now(timezone.utc))


_ESPN2NFLV = {"LAR": "LA", "WSH": "WAS"}


def cmd_props(args, cfg):
    if not args:
        raise ValueError("usage: props <team>   e.g. props CHI")
    t = args[0].upper()
    g = next((x for x in _slate() if t in (x["home"], x["away"], _ESPN2NFLV.get(x["home"]), _ESPN2NFLV.get(x["away"]))), None)
    if not g:
        raise ValueError(f"no upcoming game for {t}")
    home, away = _ESPN2NFLV.get(g["home"], g["home"]), _ESPN2NFLV.get(g["away"], g["away"])
    m = re.match(r"([A-Z]+)\s+(-?\d+(?:\.\d+)?)", g.get("spread") or "")
    if not m:
        raise ValueError(f"no spread posted for {g['short']}")
    fav, pts = _ESPN2NFLV.get(m.group(1), m.group(1)), float(m.group(2))
    spread_home = -pts if fav == home else pts          # expected HOME margin
    wk = g.get("week") or 0
    d = _api("GET", "/api/nfl/players", timeout=240, params={
        "home": home, "away": away, "spread": spread_home, "total": g.get("total"), "season": 2026,
        "week": wk, "kickoff": g["kickoff"]})
    if d.get("error"):
        raise RuntimeError(d["error"])
    ko = datetime.fromisoformat(g["kickoff"].replace("Z", "+00:00")).astimezone(CT).strftime("%a %-I:%M %p CT")
    out = [f"{away} @ {home} — {ko} · {g.get('spread')}, total {g.get('total')}",
           f"Weather: {d.get('weather_note') or 'n/a'}",
           "BetIQ player model — descriptive, NOT a betting signal (Brier worse than market on props).",
           "Only validated NFL prop edge: receptions UNDER at best book.", ""]
    def mk(market: dict) -> str:
        bits = []
        for k, x in (market or {}).items():
            if isinstance(x, dict) and x.get("line") is not None and x.get("mkt") is not None:
                gap = (x["ours"] - x["mkt"]) * 100
                bits.append(f"{k} {x['line']}: ours {x['ours']:.0%} / mkt {x['mkt']:.0%} ({gap:+.0f}pp)")
        return (" | " + "; ".join(bits)) if bits else ""

    for tm in (away, home):
        v = d["teams"][tm]
        q = v["pass"].get("qb") or {}
        out.append(f"{tm}: team pass att {v['pass']['team_pass_att']['mean']:.1f}")
        if q:
            out.append(f"  QB {q.get('name')}: {q['pass_yds']['mean']:.0f} yds, {q['pass_td']['mean']:.2f} TD"
                       + mk(q.get("market")))
        for p in v["rush"].get("players", [])[:3]:
            line = f"  RB {p['name']}: {p['carries']['mean']:.1f} car, {p['rush_yds']['mean']:.0f} yds"
            if p.get("line_carries") is not None and p.get("mkt_over_carries") is not None:
                line += f" | carries {p['line_carries']}: ours {p['p_over_carries']:.0%} / mkt {p['mkt_over_carries']:.0%}"
            if p.get("line_yds") is not None and p.get("mkt_over_yds") is not None:
                line += f"; rush yds {p['line_yds']}: ours {p['p_over_yds']:.0%} / mkt {p['mkt_over_yds']:.0%}"
            out.append(line)
        for p in sorted(v["pass"]["players"], key=lambda p: -p["targets"]["mean"])[:5]:
            out.append(f"  {p['pos']} {p['name']}: {p['receptions']['mean']:.1f} rec, {p['rec_yds']['mean']:.0f} yds"
                       + mk(p.get("market")))
        out.append("")
    out.append("ours/mkt = P(over) at the market main line (mkt = no-vig). Gaps are NOT edges except receptions UNDER.")
    return "\n".join(out)


def cmd_teaser(args, cfg):
    from shadow_teaser import _WONG_DOG_MAX, _WONG_DOG_MIN
    out = [f"Wong DOG teaser legs (dog +{_WONG_DOG_MIN}…+{_WONG_DOG_MAX}, tease +6) — current lines (DraftKings via ESPN)",
           "Validated edge: blind per-leg 80.0% (N=135); 2-leg breakeven at −120 ≈ 73.9%/leg.", ""]
    n = 0
    for g in _slate():
        m = re.match(r"([A-Z]+)\s+(-?\d+(?:\.\d+)?)", g.get("spread") or "")
        if not m:
            continue
        fav, pts = m.group(1), abs(float(m.group(2)))
        dog = g["away"] if fav == g["home"] else g["home"]
        if _WONG_DOG_MIN <= pts <= _WONG_DOG_MAX:
            ko = datetime.fromisoformat(g["kickoff"].replace("Z", "+00:00")).astimezone(CT).strftime("%a %-m/%-d %-I:%M %p")
            out.append(f"• {dog} +{pts:g} → +{pts + 6:g}  ({g['away']}@{g['home']}, {ko} CT)")
            n += 1
    if not n:
        out.append("No qualifying dog legs on the current board (none at +1.5 to +2.5).")
    out.append("\nLines move: re-check before betting; qualification is on the line you actually get.")
    return "\n".join(out)


# ───────────────────────── Tier 2 ─────────────────────────
SERVICES = {"server": "com.betiq.server", "heartbeat": "com.betiq.heartbeat", "amcycle": "com.betiq.amcycle"}
SERVICES.update(researcher="com.betiq.server", scheduler="com.betiq.server", api="com.betiq.server")


def cmd_restart(args, cfg):
    if not args or args[0].lower() not in SERVICES:
        raise ValueError("service must be one of: " + ", ".join(sorted(SERVICES)))
    label = SERVICES[args[0].lower()]
    r = subprocess.run(["launchctl", "kickstart", "-k", f"gui/{_uid()}/{label}"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"launchctl kickstart failed ({r.returncode}): {r.stderr.strip()}")
    msg = f"Restarted {label}."
    if label == "com.betiq.server":
        for _ in range(40):
            time.sleep(3)
            try:
                h = _api("GET", "/api/health", timeout=5)
                return msg + f" Server back up: commit {h.get('git_commit_running')}, version_match={h.get('version_match')}."
            except Exception:
                continue
        raise RuntimeError(msg + " Server did NOT come back within 2 min — check `logs server`.")
    return msg


PIPELINES = {
    "nfl_daily_report": ("POST", "/api/nfl/daily-report/run"),
    "researcher": ("POST", "/api/researcher/run"),
    "nfl_model_rebuild": ("POST", "/api/nfl/model/rebuild"),
}


def cmd_rerun(args, cfg):
    if not args or args[0].lower() not in PIPELINES:
        raise ValueError("pipeline must be one of: " + ", ".join(sorted(PIPELINES)))
    m, path = PIPELINES[args[0].lower()]
    r = _api(m, path, timeout=600)
    return f"rerun {args[0]}: {json.dumps(r)[:1500]}"


def cmd_backfill(args, cfg):
    wk = _week_arg(args)
    r = _api("POST", "/api/scorecard/nfl/compute", json={"season": 2026, "week": wk}, timeout=600)
    return f"Scorecard recomputed for 2026 W{wk}: {json.dumps(r)}"


def cmd_grade(args, cfg):
    wk = _week_arg(args)
    r = _api("POST", f"/api/nfl/grade?week={wk}&season=2026", timeout=600)
    if r.get("error"):
        raise RuntimeError(r["error"])
    return f"Graded 2026 W{wk}: {r.get('graded')} rows graded, {r.get('resolved')} resolved, overall {r.get('overall')}"


# ───────────────────────── Tier 3 ─────────────────────────
def cmd_ask(args, cfg):
    if not cfg["tier3_enabled"]:
        return "`ask` is DISABLED (EMAILCMD_TIER3_ENABLED != 1). Enable only after tiers 1–2 are proven."
    text = " ".join(args).strip()
    if not text:
        raise ValueError("usage: ask <question>")
    r = subprocess.run(["claude", "-p", text, "--allowedTools", "Read,Bash,Edit", "--output-format", "json",
                        "--max-budget-usd", f"{cfg['tier3_budget']:.2f}"],
                       cwd=str(C.ROOT), capture_output=True, text=True, timeout=1800)
    try:
        j = json.loads(r.stdout)
        return f"{j.get('result', '')}\n\n(cost ${j.get('total_cost_usd', 0):.2f}, cap ${cfg['tier3_budget']:.2f})"
    except Exception:
        raise RuntimeError(f"claude exited {r.returncode}: {(r.stderr or r.stdout)[-800:]}")


def cmd_help(args, cfg):
    return HELP


REGISTRY = {
    "status": (1, cmd_status), "health": (1, cmd_health), "report": (1, cmd_report), "logs": (1, cmd_logs),
    "props": (1, cmd_props), "teaser": (1, cmd_teaser), "help": (1, cmd_help),
    "restart": (2, cmd_restart), "rerun": (2, cmd_rerun), "backfill": (2, cmd_backfill), "grade": (2, cmd_grade),
    "ask": (3, cmd_ask),
}

HELP = """BetIQ email commands — one per email, token in the subject [BETIQ:<token>].
READ token (Tier 1, runs immediately):
  status · health · report <week> · logs <server|app|uvicorn|heartbeat|emailcmd|launchd> [n] · props <team> · teaser · help
WRITE token (Tier 2 — you get a 6-char code; reply with WRITE token in subject + `confirm <code>` within 10 min):
  restart <server|heartbeat|amcycle> · rerun <nfl_daily_report|researcher|nfl_model_rebuild> · backfill <week> · grade <week>
Tier 3 (disabled unless enabled on the server): ask <question>"""
