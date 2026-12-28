"""
Week props review: main-line prop results at the LAST pre-kick snapshot (player_props, read-only) vs Sleeper actuals.
Main line per player×market = per-book most balanced point, median across books; best price at that point.
Reports UNDER/OVER hit rate and ROI at best price per market, with the validated rule
(main-line receptions UNDER at best book, NFL_PROP_PLAYBOOK §1) broken out.  DNP (no Sleeper stat line) dropped.
Usage: python analysis/nfl_week_props_review.py 16
"""
import os, sqlite3, sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_sched  # noqa
import nfl_data_py as nfl
import fantasy_projections as fp
from nfl_rush_model import _norm

SEASON, WEEK = 2026, int(sys.argv[1]) if len(sys.argv) > 1 else 16
MK = {"player_receptions": "receptions", "player_reception_yds": "rec_yds", "player_rush_yds": "rush_yds",
      "player_pass_yds": "pass_yds", "player_rush_attempts": "rush_att", "player_pass_tds": "pass_tds"}
FULL = {v: k for k, v in __import__("nfl_quarters")._FULL.items()}
FULL["LA"] = FULL["LAR"]


def kickoffs():
    s = nfl.import_schedules([SEASON])
    s = s[(s.week == WEEK) & (s.game_type == "REG")]
    out = {}
    for _, g in s.iterrows():
        ko = datetime.strptime(f"{g.gameday} {g.gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("America/New_York"))
        out[(FULL[g.home_team], FULL[g.away_team])] = (ko.astimezone(timezone.utc), g.home_score)
    return out


def main():
    ko = kickoffs()
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
    d0 = min(k[0] for k in ko.values()).strftime("%Y-%m-%d")
    d1 = (max(k[0] for k in ko.values()) + timedelta(days=1)).strftime("%Y-%m-%d")
    q = pd.read_sql(f"""SELECT fetched_at, home_team, away_team, bookmaker, market_key, player_name, description, price, point, over_under
                       FROM player_props WHERE sport_key='americanfootball_nfl' AND game_date BETWEEN ? AND ?
                       AND market_key IN ({','.join('?' * len(MK))})""", con, params=(d0, d1, *MK))
    con.close()
    q["ko"] = [ko.get((h, a), (None, None))[0] for h, a in zip(q.home_team, q.away_team)]
    q = q[q.ko.notna()]
    q["ft"] = pd.to_datetime(q.fetched_at, utc=True)
    q = q[q.ft < pd.to_datetime(q.ko, utc=True)]
    q = q[q.ft == q.groupby(["home_team", "away_team", "bookmaker", "market_key"]).ft.transform("max")]
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["nk"] = q.player_name.fillna(q.description).map(_norm)
    pv = q.pivot_table(index=["home_team", "away_team", "market_key", "nk", "bookmaker", "point"], columns="side",
                       values="price", aggfunc="first").reset_index().dropna(subset=["over", "under"])
    pv["p_over_nv"] = (1 / pv.over) / (1 / pv.over + 1 / pv.under)
    pv["d50"] = (pv.p_over_nv - 0.5).abs()
    pv = pv.sort_values("d50").groupby(["home_team", "away_team", "market_key", "nk", "bookmaker"]).head(1)
    med = pv.groupby(["home_team", "away_team", "market_key", "nk"]).point.median().rename("line").reset_index()
    pv = pv.merge(med, on=["home_team", "away_team", "market_key", "nk"])
    at = pv[pv.point == pv.line]
    L = at.groupby(["home_team", "away_team", "market_key", "nk", "line"]).agg(
        best_over=("over", "max"), best_under=("under", "max"), p_over_nv=("p_over_nv", "mean"),
        n_books=("bookmaker", "nunique")).reset_index()
    act = fp._fetch_sleeper_actuals(SEASON, WEEK)
    A = {_norm(k): v for k, v in act.items()}
    L["actual"] = [A.get(nk, {}).get(MK[m]) for nk, m in zip(L.nk, L.market_key)]
    L = L[L.actual.notna() & (L.actual != L.line)].copy()
    L["under_won"] = L.actual < L.line
    L["r_under"] = np.where(L.under_won, L.best_under - 1, -1.0)
    L["r_over"] = np.where(~L.under_won, L.best_over - 1, -1.0)
    print(f"{SEASON} W{WEEK}: {len(L)} graded main lines (DNP dropped), last pre-kick snapshot, best price across books")
    print(f"{'market':<22}{'N':>5}{'under%':>8}{'nv P(u)':>8}{'ROI under':>10}{'ROI over':>10}")
    for m, g in L.groupby("market_key"):
        print(f"{m:<22}{len(g):>5}{g.under_won.mean():>8.1%}{(1 - g.p_over_nv).mean():>8.1%}{g.r_under.mean():>+10.1%}{g.r_over.mean():>+10.1%}")
    rec = L[(L.market_key == "player_receptions") & (L.n_books >= 2)]
    se = rec.r_under.std() / np.sqrt(len(rec))
    print(f"\nVALIDATED RULE — receptions UNDER, main line, best book (≥2 books): N={len(rec)}  hit {rec.under_won.mean():.1%}  "
          f"ROI {rec.r_under.mean():+.1%} (se {se:.1%})")
    L.to_csv(os.path.join(ROOT, "data", f"nfl_week_props_review_{SEASON}_w{WEEK}.csv"), index=False)
    return L


if __name__ == "__main__":
    main()
