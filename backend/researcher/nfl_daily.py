"""
nfl_daily.py — NFL Daily Report (raw layer).

Sections, for every game not yet final in the next 8 days:
  1. Source health   — every feed's status, item count and freshness.  A failed required feed marks the
                        report INCOMPLETE (never silently omitted) and raises a scheduler alert.
  2. Slate           — ESPN scoreboard: kickoff, spread, total (DraftKings via ESPN), venue indoor flag.
  3. Injuries        — ESPN league injury feed (official status + practice notes, RotoWire-sourced, timestamped),
                        joined to the ESPN depth chart by ESPN athlete id (no name matching) and ranked by recent
                        usage from nflverse pbp.  Changes vs the previous day's snapshot; Sleeper status
                        cross-check for skill players (disagreements flagged).
  4. Weather         — Open-Meteo hourly over the game window (kickoff → +3.5h) for outdoor/retractable venues,
                        ESPN's condition text as a second source (disagreements flagged), model rain/snow
                        adjustment (nfl_player_model.weather_shift) and the playbook wind rule.
  5. Creator intel   — configured YouTube channels (data/youtube_channels.json, sports-tagged): videos in the last
                        72h, transcripts with timestamps, every passage that names a slate player, shown next to
                        that player's official status.  Creator statements are claims, not facts.
  6. Headlines       — ESPN NFL news, last 36h.

Synthesis is done separately (Claude Code reads the raw report and writes reports/nfl_daily_<date>.md).
Outputs: backend/reports/nfl_daily_raw_<date>.md, data/nfl_daily/<date>.json, researcher_briefs(brief_type='nfl_raw').
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

logger = logging.getLogger(__name__)

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DATA = os.path.join(_ROOT, "data")
_OUT = os.path.join(_DATA, "nfl_daily")
_SNAP = os.path.join(_OUT, "injuries")
_TX = os.path.join(_OUT, "transcripts")
_REPORTS = os.path.join(_ROOT, "backend", "reports")
_CHANNELS = os.path.join(_DATA, "youtube_channels.json")
_CT = ZoneInfo("America/Chicago")
_UA = {"User-Agent": "Mozilla/5.0 (BetIQ daily report)"}
_ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
_ESPN_TO_NFLVERSE = {"LAR": "LA", "WSH": "WAS"}
_BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/120.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}

STATUS: dict = {"running": False}

_SKILL = {"QB", "RB", "WR", "TE", "FB"}
_ST_SLOTS = {"KR", "PR", "H", "LS"}
_BAD = {"Out", "Doubtful", "Injured Reserve", "Suspension", "Physically Unable to Perform"}
_INJ_WORDS = ["ruled out", "won't play", "will not play", "not playing", "doubtful", "questionable", "game-time",
              "game time", "limited", "did not practice", "didn't practice", "full participant", "practiced",
              "injured reserve", " ir ", "hamstring", "ankle", "knee", "concussion", "shoulder", "groin", "calf",
              "illness", "out for", "inactive", "return", "activated", "designated"]
_TAKE_WORDS = ["start", "sit", "bench", "fade", "over", "under", "lock", "smash", "avoid", "love", "hammer",
               "prop", "bet", "pick", "target", "volume", "snap", "workload", "carries", "targets", "role",
               "waiver", "pickup", "buy", "sell"]


# ───────────────────────────── helpers ─────────────────────────────
def _get(url: str, params: dict | None = None, tries: int = 3, timeout: int = 20):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=_UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:  # network
            last = str(e)
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        logger.warning("[nfl_daily] bad timestamp %r", s)
        return None


def _ct(dt: datetime | None, fmt: str = "%a %m/%d %I:%M %p") -> str:
    return dt.astimezone(_CT).strftime(fmt) + " CT" if dt else "?"


def _age(dt: datetime | None, now: datetime) -> str:
    if not dt:
        return "?"
    h = (now - dt).total_seconds() / 3600
    return f"{h:.0f}h ago" if h < 48 else f"{h / 24:.0f}d ago"


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z ]", "", (s or "").lower().replace("-", " "))
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


class Health:
    def __init__(self):
        self.rows: list[dict] = []

    def ok(self, name, n, latest=None, note="", required=True):
        self.rows.append({"source": name, "ok": True, "n": n, "latest": latest, "note": note, "required": required})

    def fail(self, name, err, required=True):
        logger.warning("[nfl_daily] source FAILED %s: %s", name, err)
        self.rows.append({"source": name, "ok": False, "n": 0, "latest": None, "note": str(err)[:200],
                          "required": required})

    @property
    def complete(self) -> bool:
        return all(r["ok"] for r in self.rows if r["required"])


# ───────────────────────────── 2. slate ─────────────────────────────
def fetch_slate(now: datetime, days: int = 8) -> list[dict]:
    # ESPN no longer accepts date ranges (HTTP 400): current scoreboard week + the following week.
    js = _get(f"{_ESPN}/scoreboard").json()
    events = list(js.get("events", []))
    wk, st_type, yr = (js.get("week") or {}).get("number"), (js.get("season") or {}).get("type"), (js.get("season") or {}).get("year")
    if wk and st_type and yr:
        nxt = (st_type, wk + 1) if not (st_type == 2 and wk >= 18) else (3, 1)
        try:
            js2 = _get(f"{_ESPN}/scoreboard", {"seasontype": nxt[0], "week": nxt[1], "dates": yr}).json()
            seen = {e["id"] for e in events}
            events += [e for e in js2.get("events", []) if e["id"] not in seen]
        except Exception as e:
            logger.warning("[nfl_daily] next-week scoreboard failed: %s", e)
    else:
        logger.warning("[nfl_daily] scoreboard missing week/season fields — next week not fetched")
    games = []
    for e in events:
        c = e["competitions"][0]
        st = e["status"]["type"]
        ko = _ts(e["date"])
        if st.get("completed") or st.get("state") == "post" or ko < now - timedelta(hours=4):
            continue
        if ko > now + timedelta(days=days):
            continue
        teams = {t["homeAway"]: t["team"] for t in c["competitors"]}
        o = (c.get("odds") or [{}])[0]
        games.append({
            "id": e["id"], "kickoff": e["date"], "short": e["shortName"], "week": (e.get("week") or {}).get("number"),
            "state": st.get("state"),
            "home": teams["home"]["abbreviation"], "away": teams["away"]["abbreviation"],
            "home_name": teams["home"]["displayName"], "away_name": teams["away"]["displayName"],
            "indoor": bool(c.get("venue", {}).get("indoor")), "venue": c.get("venue", {}).get("fullName"),
            "spread": o.get("details"), "total": o.get("overUnder"), "odds_src": (o.get("provider") or {}).get("name"),
            "espn_wx": (e.get("weather") or {}).get("displayValue"),
            "espn_wx_temp": (e.get("weather") or {}).get("temperature"),
        })
    games.sort(key=lambda g: g["kickoff"])
    return games


# ───────────────────────────── 3. injuries ─────────────────────────────
def fetch_injuries() -> tuple[list[dict], datetime | None]:
    js = _get(f"{_ESPN}/injuries").json()
    out, latest = [], None
    for t in js.get("injuries", []):
        for x in t.get("injuries", []):
            a = x.get("athlete", {})
            href = next((l.get("href", "") for l in a.get("links", []) if "/id/" in l.get("href", "")), "")
            m = re.search(r"/id/(\d+)", href)
            dt = _ts(x.get("date"))
            latest = max(latest, dt) if (dt and latest) else (dt or latest)
            det = x.get("details") or {}
            out.append({
                "espn_id": m.group(1) if m else None, "name": a.get("displayName"),
                "team": (a.get("team") or {}).get("abbreviation"), "pos": (a.get("position") or {}).get("abbreviation"),
                "status": x.get("status"), "date": x.get("date"),
                "short": x.get("shortComment"), "long": x.get("longComment"),
                "body": det.get("type"), "detail": det.get("detail"), "side": det.get("side"),
                "return": det.get("returnDate"), "fantasy": (det.get("fantasyStatus") or {}).get("description"),
            })
    return out, latest


def load_context(season: int) -> dict:
    """Depth chart (latest) keyed by ESPN id + recent usage shares from pbp (last 4 weeks played)."""
    import pandas as pd
    dep = pd.read_parquet(os.path.join(_DATA, "nfl_rush", f"depth_{season}.parquet"))
    dep["dt"] = pd.to_datetime(dep.dt, utc=True)
    dep = dep[dep.dt == dep.dt.max()]
    depth_asof = dep.dt.max().to_pydatetime()
    p = pd.read_parquet(os.path.join(_DATA, "nfl_pass", "pbp.parquet"),
                        columns=["season", "week", "season_type", "posteam", "pass_attempt", "qb_dropback", "sack",
                                 "passer_player_id", "receiver_player_id", "rusher_player_id", "rush_attempt",
                                 "two_point_attempt"])
    p = p[(p.season == season) & (p.season_type == "REG") & (p.two_point_attempt != 1)]
    pbp_week = int(p.week.max()) if len(p) else None
    use = {}
    for team, g in p.groupby("posteam"):
        wks = sorted(g.week.unique())[-4:]
        g = g[g.week.isin(wks)]
        tg = g[g.pass_attempt == 1].receiver_player_id.value_counts()
        ca = g[g.rush_attempt == 1].rusher_player_id.value_counts()
        db = g[g.qb_dropback == 1].passer_player_id.value_counts()
        opp_tot = tg.sum() + ca.sum()
        for pid in set(tg.index) | set(ca.index) | set(db.index):
            use[pid] = {"tgt_sh": float(tg.get(pid, 0) / max(tg.sum(), 1)),
                        "car_sh": float(ca.get(pid, 0) / max(ca.sum(), 1)),
                        "opp_sh": float((tg.get(pid, 0) + ca.get(pid, 0)) / max(opp_tot, 1)),
                        "db_sh": float(db.get(pid, 0) / max(db.sum(), 1)), "weeks": [int(w) for w in wks]}
    by_espn = {}
    for _, d in dep.iterrows():
        if not d.espn_id:
            continue
        k = str(d.espn_id)
        cur = by_espn.get(k)
        # prefer a player's real position over return/holder slots (KR/PR/H/LS), then the best rank
        key = (d.pos_abb in _ST_SLOTS, int(d.pos_rank))
        if cur is None or key < (cur["pos"] in _ST_SLOTS, cur["rank"]):
            by_espn[k] = {"team": d.team, "pos": d.pos_abb, "rank": int(d.pos_rank), "gsis": d.gsis_id,
                          "name": d.player_name}
    return {"dep": dep, "by_espn": by_espn, "use": use, "depth_asof": depth_asof, "pbp_week": pbp_week}


def _tier(inj: dict, ctx: dict) -> tuple[str, dict, dict]:
    """A = QB1 / skill player with ≥8% opportunity or ≥40% dropbacks / skill starter; B = other starter; C = rest."""
    d = ctx["by_espn"].get(inj.get("espn_id") or "", {})
    u = ctx["use"].get(d.get("gsis"), {}) if d else {}
    pos = d.get("pos") or inj.get("pos") or ""
    rank = d.get("rank", 99)
    if (pos == "QB" and (rank == 1 or u.get("db_sh", 0) >= 0.4)) or u.get("opp_sh", 0) >= 0.08 or \
            (pos in _SKILL and rank == 1):
        return "A", d, u
    if rank == 1:
        return "B", d, u
    return "C", d, u


def _next_up(d: dict, ctx: dict, injured_ids: set) -> list[str]:
    if not d:
        return []
    dep, use = ctx["dep"], ctx["use"]
    same = dep[(dep.team == d["team"]) & (dep.pos_abb == d["pos"])].sort_values("pos_rank")
    out = []
    for _, r in same.iterrows():
        if r.gsis_id == d["gsis"] or str(r.espn_id) in injured_ids:
            continue
        u = use.get(r.gsis_id, {})
        sh = f"{u['opp_sh']:.0%} opp" if u.get("opp_sh") else ("—" if d["pos"] not in _SKILL else "0% opp")
        if d["pos"] == "QB":
            sh = f"{u.get('db_sh', 0):.0%} dropbacks"
        out.append(f"{r.player_name} (#{int(r.pos_rank)}, {sh})")
        if len(out) == 2:
            break
    return out


def _snapshot_compare(cur: list[dict], now: datetime) -> tuple[dict, str | None]:
    """Compare with the latest snapshot from an earlier CT day.  Returns {espn_id: change} and that snapshot's time."""
    os.makedirs(_SNAP, exist_ok=True)
    today = now.astimezone(_CT).date()
    prev, prev_ts = None, None
    for f in sorted(glob.glob(os.path.join(_SNAP, "*.json")), reverse=True):
        ts = datetime.strptime(os.path.basename(f)[:-5], "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
        if ts.astimezone(_CT).date() < today:
            prev, prev_ts = json.load(open(f)), ts
            break
    with open(os.path.join(_SNAP, now.strftime("%Y%m%dT%H%MZ") + ".json"), "w") as fh:
        json.dump([{k: x[k] for k in ("espn_id", "name", "team", "status")} for x in cur], fh)
    if prev is None:
        return {}, None
    pm = {x["espn_id"]: x for x in prev if x.get("espn_id")}
    cm = {x["espn_id"]: x for x in cur if x.get("espn_id")}
    ch = {}
    for k, x in cm.items():
        if k not in pm:
            ch[k] = f"NEW ({x['status']})"
        elif pm[k]["status"] != x["status"]:
            ch[k] = f"{pm[k]['status']} → {x['status']}"
    for k, x in pm.items():
        if k not in cm:
            ch[k] = f"REMOVED from report (was {x['status']})"
    return ch, _ct(prev_ts)


def _sleeper() -> dict:
    from lab_props import _load_sleeper_injuries
    return {_norm(k): v for k, v in _load_sleeper_injuries().items()}


_SLEEPER_MAP = {"Out": "Out", "IR": "Injured Reserve", "Doubtful": "Doubtful", "Questionable": "Questionable",
                "PUP": "Physically Unable to Perform", "Sus": "Suspension", "NA": None}


# ───────────────────────────── 4. weather ─────────────────────────────
def game_weather(g: dict) -> dict:
    """Open-Meteo hourly over kickoff → +3.5h (°F, mph): mean temp, max sustained wind, max gust, max precip prob."""
    import weather as W
    info = W._find_stadium(g["home_name"], "nfl")
    if not info:
        raise RuntimeError(f"no stadium for {g['home_name']}")
    lat, lon, stadium = info
    if W._is_dome(stadium):
        return {"stadium": stadium, "dome": True}
    ko = _ts(g["kickoff"])
    days_out = (ko.date() - datetime.now(timezone.utc).date()).days
    if days_out > 15:
        return {"stadium": stadium, "dome": False, "note": "beyond forecast range"}
    r = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "timezone": "UTC", "forecast_days": max(2, days_out + 2),
        "hourly": "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation_probability,precipitation,snowfall",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch"}).json()
    h = r.get("hourly", {})
    t0, t1 = ko.replace(minute=0, second=0), ko + timedelta(hours=3, minutes=30)
    idx = [i for i, t in enumerate(h.get("time", []))
           if t0 <= datetime.fromisoformat(t).replace(tzinfo=timezone.utc) <= t1]
    if not idx:
        raise RuntimeError(f"no forecast hours for {g['short']}")
    pick = lambda k: [h[k][i] for i in idx if h[k][i] is not None]
    temps, wind, gust, pp = pick("temperature_2m"), pick("wind_speed_10m"), pick("wind_gusts_10m"), pick(
        "precipitation_probability")
    wind_mean = round(sum(wind) / len(wind)) if wind else None
    return {"stadium": stadium, "dome": False, "days_out": days_out,
            "temp_f": round(sum(temps) / len(temps)) if temps else None,
            "wind_mph": wind_mean, "wind_max_mph": round(max(wind)) if wind else None, "gust_mph": round(max(gust)) if gust else None,
            "precip_prob": max(pp) if pp else None,
            "precip_in": round(sum(pick("precipitation")), 2), "snow_in": round(sum(pick("snowfall")), 1)}


def _wx_effects(w: dict, g: dict) -> tuple[list[str], list[str]]:
    eff, flags = [], []
    if w.get("dome") or w.get("note"):
        return eff, flags
    try:
        import nfl_player_model as npm
        s = npm.weather_shift(w.get("precip_prob"), w.get("temp_f"))
    except Exception as e:
        logger.warning("[nfl_daily] weather_shift failed: %s", e)
        s = {}
    if s and s.get("p", 0) >= 0.2:
        eff.append(f"model {s['kind']} adj (P={s['p']:.0%}): pass att {s['att']:+.1f}, carries {s['car']:+.1f}, "
                   f"comp% {s['cr'] * 100:+.1f}pp, yds/tgt {s['ypt']:+.2f} per team")
    wind = w.get("wind_mph") or 0
    if wind >= 19:
        eff.append(f"wind {wind} mph sustained ≥19: ≈ −58 combined pass yds vs total-implied (playbook)")
    elif wind >= 15:
        eff.append(f"wind {wind} mph sustained 15–19: ≈ −44 combined pass yds (se 14) (playbook)")
    if (w.get("temp_f") or 99) <= 32:
        eff.append(f"temp {w['temp_f']}°F ≤32: ≈ −23 combined pass yds (playbook)")
    txt = (g.get("espn_wx") or "").lower()
    wet_txt = any(k in txt for k in ("rain", "shower", "snow", "storm", "sleet", "drizzle", "flurr"))
    pp = w.get("precip_prob")
    if pp is not None and wet_txt and pp < 30:
        flags.append(f"SOURCES DISAGREE: ESPN says '{g['espn_wx']}' but Open-Meteo max precip {pp}% in game window")
    if pp is not None and not wet_txt and pp >= 60 and txt:
        flags.append(f"SOURCES DISAGREE: Open-Meteo precip {pp}% but ESPN says '{g['espn_wx']}'")
    if (w.get("days_out") or 0) >= 4:
        flags.append(f"forecast {w['days_out']} days out — low confidence, re-check game day")
    return eff, flags


# ───────────────────────────── 5. creators ─────────────────────────────
def _channels(sport: str) -> list[dict]:
    try:
        ch = json.load(open(_CHANNELS))
    except Exception as e:
        logger.warning("[nfl_daily] channel config unreadable: %s", e)
        return []
    return [c for c in ch if sport in [s.lower() for s in c.get("sports", ["nfl"])]]


def _rss(channel_id: str) -> list[dict]:
    import xml.etree.ElementTree as ET
    r = _get("https://www.youtube.com/feeds/videos.xml", {"channel_id": channel_id}, tries=2)
    ns = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        out.append({"id": e.find("yt:videoId", ns).text, "title": e.find("a:title", ns).text or "",
                    "published": e.find("a:published", ns).text})
    return out


def _transcript(video_id: str) -> tuple[list[dict] | None, str | None]:
    os.makedirs(_TX, exist_ok=True)
    fp = os.path.join(_TX, f"{video_id}.json")
    if os.path.exists(fp):
        return json.load(open(fp)), None
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        tr = YouTubeTranscriptApi().fetch(video_id)
        sn = [{"t": round(s.start, 1), "x": s.text} for s in tr]
    except Exception as e:
        msg = type(e).__name__
        logger.warning("[nfl_daily] transcript unavailable %s: %s", video_id, msg)
        return None, msg
    json.dump(sn, open(fp, "w"))
    return sn, None


_DICT: set | None = None
# team / city words that are also surnames (DeeJay "Dallas", "Houston", "Denver"…) — full-name match only
_CITY_WORDS = {"arizona", "atlanta", "baltimore", "buffalo", "carolina", "chicago", "cincinnati", "cleveland", "dallas",
               "denver", "detroit", "green", "houston", "indianapolis", "jacksonville", "kansas", "vegas", "angeles",
               "miami", "minnesota", "england", "orleans", "york", "philadelphia", "pittsburgh", "francisco",
               "seattle", "tampa", "tennessee", "washington", "bay", "city", "charlotte", "jets", "giants", "rams",
               "chargers", "eagles", "bears", "lions", "packers", "vikings", "saints", "falcons", "panthers",
               "buccaneers", "cowboys", "commanders", "cardinals", "seahawks", "niners", "chiefs", "raiders",
               "broncos", "bills", "dolphins", "patriots", "ravens", "steelers", "browns", "bengals", "colts",
               "texans", "titans", "jaguars", "boston", "austin", "jordan", "carter", "james", "london"}


def _dict_words() -> set:
    """Lower-case English words (macOS /usr/share/dict/words).  A last name that is also a word ("Little",
    "Hall", "Love") is matched only via the full name — precision over recall."""
    global _DICT
    if _DICT is None:
        try:
            _DICT = {w.strip() for w in open("/usr/share/dict/words") if w.strip().islower()}
        except Exception as e:
            logger.warning("[nfl_daily] no system dictionary (%s) — last-name matching less strict", e)
            _DICT = set()
    return _DICT


def video_signals(video_id: str, published: str) -> dict:
    """yt-dlp metadata: views, duration, chapters, and the 'Most replayed' heatmap (YouTube publishes it only
    once a video passes a view threshold).  Cached; re-fetched while the video is <72h old and has no heatmap."""
    os.makedirs(_TX, exist_ok=True)
    fp = os.path.join(_TX, f"{video_id}.meta.json")
    if os.path.exists(fp):
        m = json.load(open(fp))
        age_h = (datetime.now(timezone.utc) - _ts(published)).total_seconds() / 3600 if _ts(published) else 99
        if m.get("heatmap") or age_h > 72 or (time.time() - m.get("fetched", 0)) < 3 * 3600:
            return m
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as y:
            i = y.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        m = {"views": i.get("view_count"), "duration": i.get("duration"),
             "chapters": [{"t": int(c["start_time"]), "title": c.get("title")} for c in (i.get("chapters") or [])],
             "heatmap": [{"s": h["start_time"], "e": h["end_time"], "v": h["value"]} for h in (i.get("heatmap") or [])],
             "fetched": time.time()}
    except Exception as e:
        logger.warning("[nfl_daily] video metadata unavailable %s: %s", video_id, str(e)[:120])
        return {"error": str(e)[:120]}
    json.dump(m, open(fp, "w"))
    return m


def heat_peaks(hm: list[dict], k: int = 5) -> list[dict]:
    """Local maxima of the replay heatmap above mean+1sd of the video's own curve (min 0.2), skipping the first 5%
    (intros are always scrubbed), ranked by value.  Returns [{s, e, v}] widened to ±1 bucket."""
    if not hm:
        return []
    n = len(hm)
    i0 = max(1, int(n * 0.05))
    body = [h["v"] for h in hm[i0:]]
    if not body:
        return []
    mu = sum(body) / len(body)
    sd = (sum((b - mu) ** 2 for b in body) / len(body)) ** 0.5
    thr = max(mu + sd, 0.2)          # relative to this video's own replay level
    out = []
    for i in range(i0, n):
        v = hm[i]["v"]
        if v >= thr and v >= hm[i - 1]["v"] and (i == n - 1 or v >= hm[i + 1]["v"]):
            out.append({"s": hm[max(0, i - 1)]["s"], "e": hm[min(n - 1, i + 1)]["e"], "v": round(v, 2)})
    return sorted(out, key=lambda x: -x["v"])[:k]


def _player_index(slate_teams: set, ctx: dict) -> tuple[dict, dict]:
    """full-name and unique-last-name → player for offensive skill players + K on slate teams."""
    dep = ctx["dep"]
    d = dep[dep.team.isin(slate_teams) & dep.pos_abb.isin(["QB", "RB", "WR", "TE", "FB", "K", "PK"])]
    d = d.sort_values("pos_rank").drop_duplicates("player_name")
    full, last = {}, defaultdict(list)
    for _, r in d.iterrows():
        p = {"name": r.player_name, "team": r.team, "pos": r.pos_abb, "rank": int(r.pos_rank),
             "espn_id": str(r.espn_id) if r.espn_id else None}
        n = _norm(r.player_name)
        full[n] = p
        parts = n.split()
        if len(parts) >= 2 and len(parts[-1]) >= 5:
            last[parts[-1]].append(p)
    common = {"brown", "smith", "johnson", "williams", "jones", "davis", "allen", "moore", "hill", "white", "young",
              "green", "jackson", "thomas", "harris", "wilson", "taylor", "walker", "robinson", "mitchell", "campbell",
              "carter", "evans", "watson", "henry", "rice", "love", "price", "waddle", "metcalf"}
    firsts = {n.split()[0] for n in full if n.split()}
    dw = _dict_words()
    common |= dw | _CITY_WORDS
    common |= {k for k in last if k.endswith("s") and k[:-1] in dw}      # "downs", "brooks", "jacobs"…
    # a last name that is also someone's first name ("Chase" Brown vs Ja'Marr "Chase") is ambiguous → full name only
    uniq = {k: v[0] for k, v in last.items() if len(v) == 1 and k not in common and k not in firsts}
    # ambiguous last names → need a first-name-like word right before them (captions garble first names:
    # "DeAndre Swift" for D'Andre Swift, "Matt Golden" for Matthew Golden)
    amb = defaultdict(list)
    for n, p in full.items():
        parts = n.split()
        if len(parts) >= 2 and parts[-1] not in uniq:
            amb[parts[-1]].append((parts[0], p))
    return full, uniq, dict(amb)


_STOP = {"and", "the", "a", "an", "to", "of", "in", "for", "on", "but", "or", "so", "if", "is", "was", "he", "his",
         "with", "that", "at", "by", "it", "be", "as", "from", "then", "than", "like", "just", "now", "get", "got",
         "uh", "um", "you", "your", "we", "our", "they", "their", "have", "had", "has", "do", "did", "not", "no",
         "yes", "yeah", "okay", "ok", "this", "these", "those", "what", "who", "when", "where", "why", "how",
         "all", "any", "more", "most", "very", "really", "big", "good", "great", "new", "old", "way", "out", "up"}


def _first_like(said: str, first: str) -> bool:
    import difflib
    if len(said) < 2 or said in _STOP:
        return False
    return said == first or (len(said) >= 3 and (first.startswith(said) or said.startswith(first))) or \
        difflib.SequenceMatcher(None, said, first).ratio() >= 0.75


def _windows(sn: list[dict], sec: float = 30.0) -> list[dict]:
    out, cur, t0 = [], [], None
    for s in sn:
        if t0 is None:
            t0 = s["t"]
        cur.append(s["x"].replace("\n", " "))
        if s["t"] - t0 >= sec:
            out.append({"t": t0, "x": " ".join(cur)})
            cur, t0 = [], None
    if cur:
        out.append({"t": t0 or 0, "x": " ".join(cur)})
    return out


def fetch_creators(now: datetime, slate_teams: set, ctx: dict, health: Health, max_age_h: int = 72) -> list[dict]:
    full, uniq, amb = _player_index(slate_teams, ctx)
    full_re = {n: re.compile(r"\b" + re.escape(n) + r"\b") for n in full}
    last_re = {n: re.compile(r"\b" + re.escape(n) + r"\b") for n in uniq}
    videos = []
    for ch in _channels("nfl"):
        name = ch.get("name")
        if not ch.get("channel_id"):
            if not ch.get("x_handle"):   # X-only creators are handled by fetch_x
                health.fail(f"YouTube: {name}", "no channel_id or x_handle configured", required=False)
            continue
        try:
            feed = _rss(ch["channel_id"])
        except Exception as e:
            health.fail(f"YouTube: {name}", f"feed unavailable ({e}) — check channel link", required=False)
            continue
        recent = [v for v in feed if _ts(v["published"]) >= now - timedelta(hours=max_age_h)]
        n_tx = 0
        latest = max((_ts(v["published"]) for v in feed), default=None)
        for v in recent:
            tl = v["title"].lower()
            if re.search(r"\b(nba|mlb|nhl|ncaa|college)\b", tl) and "nfl" not in tl:
                continue
            sn, err = _transcript(v["id"])
            vid = {"channel": name, "id": v["id"], "title": v["title"], "published": v["published"],
                   "url": f"https://www.youtube.com/watch?v={v['id']}", "transcript": bool(sn), "error": err,
                   "passages": [], "players": {}}
            if sn:
                n_tx += 1
                wins = _windows(sn)
                for w in wins:
                    txt = " " + _norm(w["x"]) + " "
                    hit = {}
                    for n, rx in full_re.items():
                        if rx.search(txt):
                            hit[full[n]["name"]] = full[n]
                    full_tokens = {t for nm in hit for t in _norm(nm).split()}
                    for n, rx in last_re.items():
                        if n not in full_tokens and rx.search(txt) and uniq[n]["name"] not in hit:
                            hit[uniq[n]["name"]] = uniq[n]
                    toks = txt.split()
                    for i in range(1, len(toks)):
                        for first, p in amb.get(toks[i], []):
                            if p["name"] not in hit and _first_like(toks[i - 1], first):
                                hit[p["name"]] = p
                    if not hit:
                        continue
                    low = " " + w["x"].lower() + " "
                    tags = [k.strip() for k in _INJ_WORDS if k in low][:4] + [k for k in _TAKE_WORDS if re.search(r"\b" + k + r"\b", low)][:4]
                    vid["passages"].append({"t": int(w["t"]), "quote": w["x"].strip()[:400], "tags": tags,
                                            "players": list(hit)})
                    for pn, p in hit.items():
                        vid["players"].setdefault(pn, dict(p, n=0))["n"] += 1
            if sn and not vid["passages"] and "nfl" not in tl:
                continue   # transcript has no slate player → not NFL content
            sig = video_signals(v["id"], v["published"])
            vid.update(views=sig.get("views"), duration=sig.get("duration"), chapters=sig.get("chapters", []),
                       heat=bool(sig.get("heatmap")), peaks=heat_peaks(sig.get("heatmap") or []),
                       meta_error=sig.get("error"))
            if sn:
                for x in vid["peaks"]:
                    x["text"] = " ".join(w["x"] for w in wins if w["t"] <= x["e"] and w["t"] + 30 >= x["s"])[:500]
            for ps in vid["passages"]:
                pk = [x for x in vid["peaks"] if ps["t"] <= x["e"] and ps["t"] + 30 >= x["s"]]
                ps["peak"] = max((x["v"] for x in pk), default=None)
                ch_ = [c for c in vid["chapters"] if c["t"] <= ps["t"]]
                ps["chapter"] = ch_[-1]["title"] if ch_ else None
            videos.append(vid)
        note = f"{len(recent)} videos ≤{max_age_h}h, {n_tx} transcripts"
        health.ok(f"YouTube: {name}", len(recent), latest.isoformat() if latest else None, note, required=False)
    return videos


# ───────────────────────────── 5b. X (Twitter) creators ─────────────────────────────
def fetch_x(now: datetime, slate_teams: set, ctx: dict, health: Health, max_age_h: int = 72) -> list[dict]:
    """Creators with an `x_handle` in youtube_channels.json, via X's public embed timeline
    (syndication.twitter.com — no key).  That feed can lag the live profile; newest-post age is reported."""
    full, uniq, amb = _player_index(slate_teams, ctx)
    out = []
    for ch in _channels("nfl"):
        hdl = ch.get("x_handle")
        if not hdl:
            continue
        src = f"X: @{hdl}"
        cache = os.path.join(_OUT, f"x_{hdl}.json")
        cached = json.load(open(cache)) if os.path.exists(cache) else None
        cache_note = ""
        if cached and time.time() - cached["fetched"] < 3 * 3600:      # X embed feed rate-limits (HTTP 429)
            ents = cached["entries"]
            cache_note = f" (cached {_age(datetime.fromtimestamp(cached['fetched'], timezone.utc), now)})"
        else:
            try:
                r = requests.get(f"https://syndication.twitter.com/srv/timeline-profile/screen-name/{hdl}",
                                 headers=_BROWSER_UA, timeout=20)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', r.text, re.S)
                if not m:
                    raise RuntimeError("embed page has no timeline data")
                ents = json.loads(m.group(1))["props"]["pageProps"]["timeline"]["entries"]
                os.makedirs(_OUT, exist_ok=True)
                json.dump({"fetched": time.time(), "entries": ents}, open(cache, "w"))
            except Exception as e:
                if not cached:
                    health.fail(src, f"timeline unavailable ({e})", required=False)
                    continue
                logger.warning("[nfl_daily] X %s refresh failed (%s) — using cache", hdl, e)
                ents = cached["entries"]
                cache_note = f" (refresh failed: {e}; using cache from {_age(datetime.fromtimestamp(cached['fetched'], timezone.utc), now)})"
        tw = [e["content"]["tweet"] for e in ents if e.get("content", {}).get("tweet")]
        for t in tw:
            t["_dt"] = datetime.strptime(t["created_at"], "%a %b %d %H:%M:%S %z %Y")
        tw.sort(key=lambda t: t["_dt"], reverse=True)
        newest = tw[0]["_dt"] if tw else None
        recent = [t for t in tw if t["_dt"] >= now - timedelta(hours=max_age_h)]
        for t in recent:
            txt = " " + _norm(t.get("full_text", "")) + " "
            names = [full[n]["name"] for n in full if re.search(r"\b" + re.escape(n) + r"\b", txt)]
            names += [uniq[n]["name"] for n in uniq if re.search(r"\b" + re.escape(n) + r"\b", txt) and uniq[n]["name"] not in names]
            out.append({"source": src, "text": t.get("full_text", ""), "created": t["_dt"].isoformat(),
                        "url": f"https://x.com/{hdl}/status/{t.get('id_str')}", "players": names})
        stale = newest is None or newest < now - timedelta(days=30)
        health.ok(src, len(recent), newest.isoformat() if newest else None,
                  f"{len(recent)} posts ≤{max_age_h}h; newest post {_age(newest, now)}"
                  + (" — account looks DORMANT (embed feed may lag)" if stale else "") + cache_note, required=False)
    return out


# ───────────────────────────── 6. headlines ─────────────────────────────
def fetch_headlines(now: datetime, hours: int = 36) -> list[dict]:
    js = _get(f"{_ESPN}/news", {"limit": 50}).json()
    out = []
    for a in js.get("articles", []):
        dt = _ts(a.get("published"))
        if dt and dt >= now - timedelta(hours=hours):
            out.append({"headline": a.get("headline"), "desc": a.get("description"), "published": a.get("published"),
                        "url": ((a.get("links") or {}).get("web") or {}).get("href")})
    return out


# ───────────────────────────── build ─────────────────────────────
def build(now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    H = Health()
    rep = {"generated": now.isoformat(), "date": now.astimezone(_CT).strftime("%Y-%m-%d")}
    try:
        slate = fetch_slate(now)
        H.ok("ESPN scoreboard (slate, spread/total)", len(slate), note=f"{len(slate)} games not final in next 8 days")
    except Exception as e:
        H.fail("ESPN scoreboard (slate, spread/total)", e)
        slate = []
    rep["slate"] = slate
    season = int(now.astimezone(_CT).year if now.astimezone(_CT).month >= 3 else now.astimezone(_CT).year - 1)
    ctx = None
    try:
        ctx = load_context(season)
        stale_h = (now - ctx["depth_asof"]).total_seconds() / 3600
        H.ok("ESPN depth chart (nflverse)", len(ctx["by_espn"]), ctx["depth_asof"].isoformat(),
             f"as of {_age(ctx['depth_asof'], now)}" + (" — STALE (>4 days)" if stale_h > 96 else ""),
             required=True)
        H.ok("nflverse pbp (usage shares)", ctx["pbp_week"] or 0, note=f"through {season} W{ctx['pbp_week']}")
        if stale_h > 96:
            H.rows[-2]["ok"] = False
    except Exception as e:
        H.fail("depth chart / pbp usage", e)
    try:
        inj, inj_latest = fetch_injuries()
        H.ok("ESPN injury feed", len(inj), inj_latest.isoformat() if inj_latest else None,
             f"latest update {_age(inj_latest, now)}")
    except Exception as e:
        H.fail("ESPN injury feed", e)
        inj = []
    try:
        slp = _sleeper()
        H.ok("Sleeper injury status (cross-check)", len(slp), required=False)
    except Exception as e:
        H.fail("Sleeper injury status (cross-check)", e, required=False)
        slp = {}
    changes, prev_ts = (_snapshot_compare(inj, now) if inj else ({}, None))
    rep["changes_since"] = prev_ts

    slate_teams_espn = {g["home"] for g in slate} | {g["away"] for g in slate}
    slate_teams = {_ESPN_TO_NFLVERSE.get(t, t) for t in slate_teams_espn}
    injured_ids = {x["espn_id"] for x in inj if x["status"] in _BAD | {"Questionable"}}
    by_team = defaultdict(list)
    for x in inj:
        if x["team"] not in slate_teams_espn:
            continue
        tier, d, u = _tier(x, ctx) if ctx else ("C", {}, {})
        dt = _ts(x["date"])
        recent = dt is not None and dt >= now - timedelta(hours=48)
        x = dict(x, tier=tier, depth=d, usage=u, change=changes.get(x["espn_id"]), recent=recent)
        # include rule: A/B non-active; A/B Active only if updated ≤48h (cleared); IR only if updated ≤7d or changed
        if x["status"] == "Active":
            x["show"] = tier in ("A", "B") and recent and bool(x.get("short"))
        elif x["status"] == "Injured Reserve":
            x["show"] = tier in ("A", "B") and (x["change"] is not None or (dt and dt >= now - timedelta(days=7)))
        else:
            x["show"] = tier in ("A", "B") or (tier == "C" and x["change"] is not None and x["status"] in _BAD)
        if x["show"] and x["status"] in _BAD | {"Questionable"} and ctx and tier == "A":
            x["next_up"] = _next_up(d, ctx, injured_ids)
        if (x.get("pos") in _SKILL) and slp:
            s = slp.get(_norm(x["name"]))
            ss = _SLEEPER_MAP.get(s["status"], s["status"]) if s else None
            espn_s = None if x["status"] == "Active" else x["status"]
            if ss != espn_s and not (ss is None and espn_s is None):
                x["sleeper"] = s["status"] if s else "no designation"
        by_team[x["team"]].append(x)
    rep["injuries"] = {t: sorted(v, key=lambda z: ({"A": 0, "B": 1, "C": 2}[z["tier"]],
                                                   ["Out", "Injured Reserve", "Doubtful", "Questionable"].index(z["status"])
                                                   if z["status"] in ("Out", "Injured Reserve", "Doubtful", "Questionable") else 9))
                       for t, v in by_team.items()}

    wx_ok, wx_fail = 0, []
    for g in slate:
        if g["indoor"]:
            g["wx"] = {"dome": True, "stadium": g.get("venue")}
            continue
        try:
            g["wx"] = game_weather(g)
            g["wx_effects"], g["wx_flags"] = _wx_effects(g["wx"], g)
            wx_ok += 1
        except Exception as e:
            logger.warning("[nfl_daily] weather failed %s: %s", g["short"], e)
            g["wx"] = {"error": str(e)}
            wx_fail.append(g["short"])
    if wx_fail:
        H.fail("Open-Meteo weather", f"failed for {', '.join(wx_fail)}")
    else:
        H.ok("Open-Meteo weather", wx_ok, note=f"{wx_ok} outdoor games, window kickoff→+3.5h")

    rep["creators"] = fetch_creators(now, slate_teams, ctx, H) if ctx else []
    rep["x_posts"] = fetch_x(now, slate_teams, ctx, H) if ctx else []
    try:
        rep["headlines"] = fetch_headlines(now)
        H.ok("ESPN NFL news", len(rep["headlines"]), required=False)
    except Exception as e:
        H.fail("ESPN NFL news", e, required=False)
        rep["headlines"] = []
    rep["health"] = H.rows
    rep["complete"] = H.complete
    return rep


# ───────────────────────────── markdown ─────────────────────────────
def _status_line(x: dict) -> str:
    u = x.get("usage") or {}
    d = x.get("depth") or {}
    use = ""
    if u:
        bits = []
        if u.get("db_sh", 0) >= 0.1:
            bits.append(f"{u['db_sh']:.0%} dropbacks")
        if u.get("tgt_sh", 0) >= 0.03:
            bits.append(f"{u['tgt_sh']:.0%} tgt")
        if u.get("car_sh", 0) >= 0.03:
            bits.append(f"{u['car_sh']:.0%} car")
        if bits:
            use = " · " + ", ".join(bits) + f" (W{u['weeks'][0]}–{u['weeks'][-1]})"
    dep = f" · depth {d['pos']}{d['rank']}" if d else ""
    parts = []
    for z in (x.get("side"), x.get("body"), x.get("detail")):
        if z and z != "Not Specified" and z not in parts:
            parts.append(z)
    inj = " ".join(parts)
    s = f"**{x['name']}** {x.get('pos') or ''} — **{x['status']}**" + (f" ({inj})" if inj else "") + dep + use
    if x.get("change"):
        s += f" · 🔺 {x['change']}"
    if x.get("return"):
        s += f" · est. return {x['return']}"
    return s


def _impact(x: dict) -> float:
    u = x.get("usage") or {}
    if (x.get("depth") or {}).get("pos") == "QB" or x.get("pos") == "QB":
        return 1.0 + u.get("db_sh", 0)
    return u.get("opp_sh", 0)


def _key_injuries(rep: dict) -> list[str]:
    """Tier-A (QB1 / ≥8% opportunity / skill starter) players on the slate who are Out/Doubtful/Questionable,
    or who changed status, plus tier-A players cleared in the last 48h.  Ordered by game, then impact."""
    game_of = {}
    for g in rep["slate"]:
        for t in (g["home"], g["away"]):
            game_of.setdefault(t, g)
    out, cleared = [], []
    for t, xs in rep["injuries"].items():
        g = game_of.get(t)
        if not g:
            continue
        for x in xs:
            if x["tier"] != "A":
                continue
            if x["status"] in ("Out", "Doubtful", "Questionable") or (x["status"] == "Injured Reserve" and x.get("change")):
                out.append((g["kickoff"], -_impact(x), g, x))
            elif x["status"] == "Active" and x.get("recent") and x.get("short"):
                cleared.append((g["kickoff"], -_impact(x), g, x))
    L = ["## Key injuries (QB1s, skill starters, ≥8% opportunity share)"]
    if not out:
        L.append("- none on the slate")
    for _, _, g, x in sorted(out, key=lambda z: (z[0], z[1])):
        nxt = f" · next up: {', '.join(x['next_up'])}" if x.get("next_up") else ""
        slp = f" · ⚠️ Sleeper: {x['sleeper']}" if x.get("sleeper") else ""
        L.append(f"- {g['away']}@{g['home']} · {x['team']} · {_status_line(x)}{nxt}{slp}")
    if cleared:
        L.append("\n**Cleared / no designation (updated ≤48h):**")
        for _, _, g, x in sorted(cleared, key=lambda z: (z[0], z[1])):
            L.append(f"- {g['away']}@{g['home']} · {x['team']} · {x['name']} {x.get('pos') or ''} — {x['short']}")
    L.append("")
    return L


def to_markdown(rep: dict) -> str:
    now = _ts(rep["generated"])
    L = [f"# NFL Daily Report — {rep['date']} (raw)",
         f"*Generated {_ct(now)} · {'COMPLETE' if rep['complete'] else '⚠️ INCOMPLETE — a required source failed (see Source health)'}*",
         "*Raw layer: facts from feeds + creator quotes. Creator statements are claims, attributed and timestamped — not verified facts.*",
         ""]
    L += ["## Source health", "| Source | Status | N | Note |", "|---|---|---|---|"]
    for h in rep["health"]:
        L.append(f"| {h['source']} | {'OK' if h['ok'] else ('**FAILED**' if h['required'] else 'failed (optional)')} | {h['n']} | {h['note']} |")
    L.append("")
    if rep.get("changes_since"):
        L.append(f"Injury changes (🔺) are vs the last snapshot from a prior day: {rep['changes_since']}.")
    else:
        L.append("Injury changes: no prior-day snapshot yet (first run) — 'updated ≤48h' marks recent news instead.")
    L.append("")
    L += _key_injuries(rep)
    for g in rep["slate"]:
        ko = _ts(g["kickoff"])
        L.append(f"---\n## {g['away']} @ {g['home']} — {_ct(ko)}")
        L.append(f"Line: {g.get('spread') or 'n/a'}, total {g.get('total') or 'n/a'} ({g.get('odds_src') or 'ESPN'}) · {g.get('venue') or ''}")
        w = g.get("wx") or {}
        if w.get("dome"):
            L.append("Weather: indoor / roof — no weather effect.")
        elif w.get("error"):
            L.append(f"Weather: **UNAVAILABLE** ({w['error']})")
        elif w.get("note"):
            L.append(f"Weather: {w['note']}")
        else:
            L.append(f"Weather (Open-Meteo, kickoff→+3.5h): {w.get('temp_f')}°F, wind {w.get('wind_mph')} mph avg, {w.get('wind_max_mph')} max "
                     f"(gusts {w.get('gust_mph')}), precip max {w.get('precip_prob')}%"
                     + (f", {w['precip_in']}\" rain" if w.get("precip_in") else "")
                     + (f", {w['snow_in']}\" snow" if w.get("snow_in") else "")
                     + f" · ESPN: {g.get('espn_wx') or 'n/a'}")
            for e in g.get("wx_effects", []):
                L.append(f"- ↳ {e}")
            for f_ in g.get("wx_flags", []):
                L.append(f"- ⚠️ {f_}")
        for side in ("away", "home"):
            t = g[side]
            rows = [x for x in rep["injuries"].get(t, []) if x["show"]]
            hidden = len([x for x in rep["injuries"].get(t, []) if not x["show"] and x["status"] != "Active"])
            L.append(f"\n**{t} injuries**" + (f" (+{hidden} depth/IR players not shown)" if hidden else ""))
            if not rows:
                L.append("- no starters / key players listed")
            for x in rows:
                dt = _ts(x["date"])
                L.append(f"- {_status_line(x)}")
                if x.get("short"):
                    L.append(f"  - {x['short']} *(ESPN/RotoWire, {_age(dt, now)})*")
                if x.get("next_up"):
                    L.append(f"  - next on depth chart: {', '.join(x['next_up'])}")
                if x.get("sleeper"):
                    L.append(f"  - ⚠️ Sleeper shows **{x['sleeper']}** (ESPN: {x['status']}) — sources disagree")
        L.append("")
    L.append("---\n## Creator intel (last 72h)")
    status_by_id = {x["espn_id"]: x["status"] for v in rep["injuries"].values() for x in v if x.get("espn_id")}

    def _off(p):
        return status_by_id.get(p.get("espn_id"), "no designation")
    if not rep["creators"]:
        L.append("No NFL videos from configured creators in the last 72h.")
    else:
        agg = defaultdict(lambda: {"n": 0, "ch": set()})
        for v in rep["creators"]:
            for pn, p in v.get("players", {}).items():
                agg[pn]["n"] += p["n"]
                agg[pn]["ch"].add(v["channel"])
                agg[pn]["p"] = p
        top = sorted(agg.items(), key=lambda kv: (-len(kv[1]["ch"]), -kv[1]["n"]))[:25]
        L.append("**Most-discussed slate players** (passages · creators · official status):")
        for pn, a_ in top:
            p = a_["p"]
            L.append(f"- {pn} ({p['team']} {p['pos']}{p['rank']}) — {a_['n']} · {', '.join(sorted(a_['ch']))} · official: {_off(p)}")
    for v in rep["creators"]:
        L.append(f"\n### {v['channel']}: [{v['title']}]({v['url']}) — {_ct(_ts(v['published']))}")
        dur = f"{v['duration'] // 60}:{v['duration'] % 60:02d}" if v.get("duration") else "?"
        hm = ("most-replayed heatmap: " + (f"{len(v['peaks'])} peaks" if v.get("heat") else
              "not published yet (YouTube shows it only above a view threshold)")) if not v.get("meta_error") \
            else f"metadata unavailable ({v['meta_error']})"
        L.append(f"*{v.get('views') or '?'} views · {dur} · {hm} · {len(v.get('chapters') or [])} chapters*")
        if v.get("chapters"):
            L.append("Chapters: " + " · ".join(f"[{c['t'] // 60}:{c['t'] % 60:02d}]({v['url']}&t={c['t']}s) {c['title']}"
                                               for c in v["chapters"]))
        for x in v.get("peaks", []):
            st = int(x["s"])
            L.append(f"- ★ **Replay peak** [{st // 60}:{st % 60:02d}]({v['url']}&t={st}s) (intensity {x['v']:.2f}): “{x.get('text', '')}”")
        if not v["transcript"]:
            L.append(f"- transcript unavailable ({v['error']}) — title only")
            continue
        if not v["passages"]:
            L.append("- no slate players named in transcript")
        for m in sorted(v["passages"], key=lambda m: (m.get("peak") is None, m["t"])):
            ts = f"{m['t'] // 60}:{m['t'] % 60:02d}"
            who = "; ".join(f"{pn} ({v['players'][pn]['team']}, {_off(v['players'][pn])})" for pn in m["players"])
            tag = f" [{', '.join(m['tags'])}]" if m["tags"] else ""
            star = f"★ peak {m['peak']:.2f} · " if m.get("peak") else ""
            chap = f" · §{m['chapter']}" if m.get("chapter") else ""
            L.append(f"- {star}[{ts}]({v['url']}&t={m['t']}s){chap} **{who}**{tag}\n  “{m['quote']}”")
    if rep.get("x_posts"):
        L.append("\n### X posts (last 72h)")
        for x in rep["x_posts"]:
            who = f" **{', '.join(x['players'])}**" if x["players"] else ""
            L.append(f"- [{x['source']} · {_ct(_ts(x['created']))}]({x['url']}){who}: “{x['text'][:400]}”")
    L.append("\n---\n## Headlines (ESPN, last 36h)")
    for h in rep["headlines"]:
        L.append(f"- [{h['headline']}]({h['url']}) — {_ct(_ts(h['published']))}")
    return "\n".join(L) + "\n"


# ───────────────────────────── run ─────────────────────────────
def run(now: datetime | None = None) -> dict:
    """Build, write files, save to researcher_briefs.  Returns summary; raises nothing (errors in summary)."""
    t0 = time.time()
    STATUS.update(running=True, started=datetime.now(timezone.utc).isoformat())
    try:
        rep = build(now)
        md = to_markdown(rep)
        os.makedirs(_OUT, exist_ok=True)
        os.makedirs(_REPORTS, exist_ok=True)
        d = rep["date"]
        with open(os.path.join(_OUT, f"{d}.json"), "w") as f:
            json.dump(rep, f, default=str)
        mdp = os.path.join(_REPORTS, f"nfl_daily_raw_{d}.md")
        with open(mdp, "w") as f:
            f.write(md)
        from researcher.storage import save_brief
        n_items = sum(len(v) for v in rep["injuries"].values()) + len(rep["creators"]) + len(rep["headlines"])
        save_brief(game_date=d, brief_type="nfl_raw", content=md, item_count=n_items)
        synth = os.path.join(_REPORTS, f"nfl_daily_{d}.md")
        if os.path.exists(synth):
            save_brief(game_date=d, brief_type="nfl_daily", content=open(synth).read(), item_count=n_items)
        failed = [h["source"] for h in rep["health"] if not h["ok"]]
        res = {"date": d, "complete": rep["complete"], "games": len(rep["slate"]), "items": n_items,
               "videos": len(rep["creators"]), "failed_sources": failed, "md_path": mdp,
               "seconds": round(time.time() - t0, 1)}
        if failed:
            logger.warning("[nfl_daily] report built with failed sources: %s", failed)
        STATUS.update(last=res)
        return res
    except Exception as e:
        logger.error("[nfl_daily] build failed: %s", e, exc_info=True)
        res = {"error": str(e), "complete": False}
        STATUS.update(last=res)
        return res
    finally:
        STATUS["running"] = False


def start_background():
    import threading
    if STATUS.get("running"):
        return {"error": "already running"}
    threading.Thread(target=run, daemon=True, name="NFLDailyReport").start()
    return {"started": True}
