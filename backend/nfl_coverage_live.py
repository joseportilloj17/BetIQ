"""
nfl_coverage_live.py — live 2026 defensive coverage rates (season-to-date, per team) from Sharp Football Analysis.

Why: nflverse participation (per-play man/zone) is discontinued / unpublished for 2026, and the coverage
forecaster's key input is the defense's CURRENT-season man rate (analysis/nfl_coverage_forecast.py).
Source: https://www.sharpfootballanalysis.com/stats-nfl/nfl-coverage-schemes/ (public page; robots.txt allows it).
Columns: Man Rate, Zone Rate, Middle Closed Rate, Middle Open Rate (%), one row per team, season-to-date.

Snapshots: data/nfl_coverage/sharp_<YYYY-MM-DD>.csv (+ .json meta) written only when the table changes, so
consecutive snapshots give week-over-week changes (≈ the newest week's games).  Definitions differ from NGS/PFF —
use league-relative values (rate − league mean of the same snapshot), never mix absolute levels across sources.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import logging
import os
import re
import time
from datetime import datetime, timezone

import pandas as pd
import requests

logger = logging.getLogger(__name__)

URL = "https://www.sharpfootballanalysis.com/stats-nfl/nfl-coverage-schemes/"
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nfl_coverage")
_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/120.0 Safari/537.36"}
_COLS = {"Team": "team_name", "Man Rate": "man", "Zone Rate": "zone",
         "Middle Closed Rate": "mid_closed", "Middle Open Rate": "mid_open"}


def _abbr_map() -> dict:
    from nfl_quarters import _FULL          # full name → abbr ('LAR' for the Rams)
    m = dict(_FULL)
    m["Los Angeles Rams"] = "LA"            # nflverse code used by the player/rush models
    m["Washington Commanders"] = "WAS"
    return m


def fetch(tries: int = 3) -> tuple[pd.DataFrame, str | None]:
    """Fetch + parse + validate.  Raises on any structural problem (never returns partial data)."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(URL, headers=_UA, timeout=30)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            html = r.text
            break
        except Exception as e:
            last = e
            time.sleep(2 * (i + 1))
    else:
        raise RuntimeError(f"fetch failed: {last}")
    tables = pd.read_html(io.StringIO(html))
    t = next((x for x in tables if set(_COLS) <= set(x.columns)), None)
    if t is None:
        raise RuntimeError("coverage table not found — page structure changed")
    t = t[list(_COLS)].rename(columns=_COLS)
    amap = _abbr_map()
    t["team"] = t.team_name.map(amap)
    bad = t[t.team.isna()].team_name.tolist()
    if bad:
        raise RuntimeError(f"unmapped team names: {bad}")
    if len(t) != 32 or t.team.nunique() != 32:
        raise RuntimeError(f"expected 32 teams, got {len(t)} rows / {t.team.nunique()} unique")
    for c in ("man", "zone", "mid_closed", "mid_open"):
        t[c] = pd.to_numeric(t[c], errors="raise")
        if not t[c].between(0, 100).all():
            raise RuntimeError(f"{c} outside 0–100")
    m = re.search(r"Updated:\s*([A-Z][a-z]+ \d{1,2})", html)
    return t[["team", "team_name", "man", "zone", "mid_closed", "mid_open"]], (m.group(1) if m else None)


def _latest_path() -> str | None:
    f = sorted(glob.glob(os.path.join(_DIR, "sharp_*.csv")))
    return f[-1] if f else None


def snapshot() -> dict:
    """Fetch; write a dated snapshot only if the table changed.  Returns a status dict (raises on failure)."""
    os.makedirs(_DIR, exist_ok=True)
    t, upd = fetch()
    digest = hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()[:16]
    prev = _latest_path()
    prev_digest = None
    if prev:
        try:
            prev_digest = json.load(open(prev.replace(".csv", ".json"))).get("digest")
        except Exception as e:
            logger.warning("[CoverageLive] unreadable meta for %s: %s", prev, e)
    now = datetime.now(timezone.utc)
    status = {"checked_at": now.isoformat(), "page_updated": upd, "digest": digest, "changed": digest != prev_digest,
              "league_man": round(float(t.man.mean()), 2), "teams": len(t)}
    if status["changed"]:
        path = os.path.join(_DIR, f"sharp_{now.strftime('%Y-%m-%d')}.csv")
        t.to_csv(path, index=False)
        json.dump({**status, "source": URL}, open(path.replace(".csv", ".json"), "w"), indent=1)
        status["path"] = path
        logger.info("[CoverageLive] new snapshot %s (page updated %s, league man %.1f%%)", path, upd, status["league_man"])
    return status


def latest() -> tuple[pd.DataFrame | None, dict | None]:
    """Most recent snapshot with league-relative columns (man_rel = man − league mean, in pp)."""
    p = _latest_path()
    if not p:
        return None, None
    t = pd.read_csv(p)
    meta = json.load(open(p.replace(".csv", ".json")))
    for c in ("man", "zone", "mid_closed", "mid_open"):
        t[f"{c}_rel"] = t[c] - t[c].mean()
    return t, meta


def weekly_changes() -> pd.DataFrame | None:
    """Consecutive-snapshot differences per team (season-to-date drift ≈ the latest week's games)."""
    f = sorted(glob.glob(os.path.join(_DIR, "sharp_*.csv")))
    if len(f) < 2:
        return None
    a, b = pd.read_csv(f[-2]).set_index("team"), pd.read_csv(f[-1]).set_index("team")
    d = (b[["man", "zone", "mid_closed", "mid_open"]] - a[["man", "zone", "mid_closed", "mid_open"]]).add_prefix("d_")
    d["from"], d["to"] = os.path.basename(f[-2])[6:16], os.path.basename(f[-1])[6:16]
    return d.reset_index()
