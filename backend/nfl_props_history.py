"""
nfl_props_history.py — Backfill historical NFL player-prop snapshots (TheOddsAPI historical event odds).

Purpose: re-test the 2026-only prop candidates (NFL-RATT-U rush-attempt unders, NFL-RUSH-U rush-yds unders,
NFL-PLAYER gaps) on an independent season.  One snapshot per game at kickoff − 90 min (≈ the "last pre-kick"
snapshot the 2026 tests used).

Runs INSIDE the API server (single-writer rule): credits go through creator_tier._get → credits_log.
Event ids come from the already-stored game-odds snapshots in data/odds_history/nfl/ (no extra calls).
Raw responses → data/odds_history/nfl_props/<season>/<event_id>.json (resumable; existing files skipped).
Cost ≈ 10 credits × markets per event.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ODDS = os.path.join(_ROOT, "data", "odds_history", "nfl")
_OUT = os.path.join(_ROOT, "data", "odds_history", "nfl_props")
_BOOKS = "fanduel,draftkings,betmgm,williamhill_us,espnbet,betrivers,bovada,betonlineag"
STATUS: dict = {"running": False}
_LOCK = threading.Lock()


def events(season: int) -> list[dict]:
    """Unique events (id, teams, commence) for a season's REG games from stored game-odds snapshots."""
    ev = {}
    for f in sorted(glob.glob(os.path.join(_ODDS, "*.json"))):
        try:
            d = json.load(open(f))
        except Exception as e:
            logger.warning("[PropsHistory] bad snapshot %s: %s", f, e)
            continue
        if int(d.get("season", 0)) != season:
            continue
        for g in d.get("data", []):
            ev.setdefault(g["id"], {"id": g["id"], "home": g["home_team"], "away": g["away_team"],
                                    "commence": g["commence_time"], "week": d.get("week")})
    return sorted(ev.values(), key=lambda x: x["commence"])


def run_backfill(season=2025, markets="player_rush_attempts,player_rush_yds", dry_run=False, limit=None,
                 minutes_before=90):
    import creator_tier as ct
    with _LOCK:
        if STATUS.get("running"):
            return {"error": "already running", **STATUS}
        STATUS.clear()
        STATUS.update(running=True, started=datetime.now(timezone.utc).isoformat(), season=season, markets=markets,
                      done=0, failed=0, skipped=0, empty=0)
    try:
        evs = events(season)
        if limit:
            evs = evs[:limit]
        n_mk = len(markets.split(","))
        STATUS.update(total=len(evs), est_credits=len(evs) * 10 * n_mk)
        out = os.path.join(_OUT, str(season))
        os.makedirs(out, exist_ok=True)
        for e in evs:
            fp = os.path.join(out, f"{e['id']}.json")
            if os.path.exists(fp) or dry_run:
                STATUS["skipped"] += 1
                continue
            ko = datetime.fromisoformat(e["commence"].replace("Z", "+00:00"))
            ts = (ko - timedelta(minutes=minutes_before)).strftime("%Y-%m-%dT%H:%M:%SZ")
            data = ct._get(f"/historical/sports/americanfootball_nfl/events/{e['id']}/odds",
                           {"regions": "us", "markets": markets, "oddsFormat": "decimal", "date": ts,
                            "bookmakers": _BOOKS})
            if not data or not isinstance(data, dict) or "data" not in data:
                logger.warning("[PropsHistory] failed %s %s@%s", e["id"], e["away"], e["home"])
                STATUS["failed"] += 1
                continue
            if not data["data"].get("bookmakers"):
                STATUS["empty"] += 1
            with open(fp, "w") as f:
                json.dump({**e, "snapshot": ts, "timestamp": data.get("timestamp"), "data": data["data"]}, f)
            STATUS["done"] += 1
            time.sleep(0.3)
        if STATUS["failed"] or STATUS["empty"]:
            logger.warning("[PropsHistory] finished: %d failed, %d empty of %d", STATUS["failed"], STATUS["empty"], len(evs))
        return dict(STATUS)
    except Exception as exc:
        logger.error("[PropsHistory] backfill error: %s", exc, exc_info=True)
        STATUS["error"] = str(exc)
        return dict(STATUS)
    finally:
        STATUS["running"] = False
        STATUS["finished"] = datetime.now(timezone.utc).isoformat()


def start_background(**kw):
    threading.Thread(target=run_backfill, kwargs=kw, daemon=True, name="NFLPropsHistory").start()
    return {"started": True, **kw}
