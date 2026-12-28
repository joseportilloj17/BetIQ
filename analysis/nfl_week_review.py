"""
Week review: GM1 game model (as live on Games & Edges) reproduced PRE-WEEK (fit on plays before the week) for
every game of a week, vs nflverse closing lines (spread_line/total_line/moneylines) and final scores.
GM1 is deterministic given prior plays + seed=hash(game_id) → same numbers Games & Edges showed (n_sims=500).
Usage: python analysis/nfl_week_review.py 16
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_sched  # noqa: F401  (patches import_schedules → nflverse/nfldata)
import nfl_data_py as nfl
import nfl_game_model as ngm

SEASON, WEEK = 2026, int(sys.argv[1]) if len(sys.argv) > 1 else 16


def ml_prob(ml):
    return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))


def main():
    sched = nfl.import_schedules([SEASON - 1, SEASON])
    sched = sched[sched.game_type == "REG"]
    wk = sched[(sched.season == SEASON) & (sched.week == WEEK)].copy()
    plays = ngm.load_plays([SEASON - 1, SEASON])
    prior = plays[plays["_order"] < SEASON * 100 + WEEK]
    off, dfn = ngm.build_inputs(prior)
    c, _ = ngm._calib_c(prior)
    hfa = ngm._hfa(sched[(sched.season * 100 + sched.week) < SEASON * 100 + WEEK].tail(600))
    rows = []
    for _, g in wk.iterrows():
        d = ngm.sim_game(g.home_team, g.away_team, off, dfn, c, hfa, n_sims=500, seed=hash(g.game_id) % 2**31)
        if d is None:
            continue
        m, t = d["margin"], d["total"]
        ph_m = (ml_prob(g.home_moneyline) / (ml_prob(g.home_moneyline) + ml_prob(g.away_moneyline))
                if pd.notna(g.home_moneyline) else np.nan)
        sl, tl = g.spread_line, g.total_line           # nflverse: spread_line = expected HOME margin (+ = home fav)
        r = {"game": f"{g.away_team}@{g.home_team}", "kickoff": f"{g.gameday} {g.gametime}",
             "p_home_model": float(np.mean(m > 0) + 0.5 * np.mean(m == 0)), "p_home_mkt": float(ph_m),
             "margin_model": float(np.median(m)), "margin_mkt": sl, "total_model": float(np.median(t)), "total_mkt": tl,
             "p_home_cover_model": float(np.mean(m > sl) / max(1e-9, 1 - np.mean(m == sl))) if pd.notna(sl) else np.nan,
             "p_over_model": float(np.mean(t > tl) / max(1e-9, 1 - np.mean(t == tl))) if pd.notna(tl) else np.nan,
             "home_score": g.home_score, "away_score": g.away_score}
        if pd.notna(g.home_score):
            am, at = g.home_score - g.away_score, g.home_score + g.away_score
            r.update(actual_margin=am, actual_total=at, home_won=float(am > 0) + 0.5 * (am == 0),
                     home_covered=(np.nan if am == sl else float(am > sl)), over=(np.nan if at == tl else float(at > tl)))
        rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    show = df.copy()
    for k in ("p_home_model", "p_home_mkt", "p_home_cover_model", "p_over_model"):
        show[k] = (show[k] * 100).round(0)
    for k in ("margin_model", "total_model"):
        show[k] = show[k].round(1)
    print(show.to_string(index=False))
    done = df[df.get("actual_margin").notna()] if "actual_margin" in df else df.iloc[0:0]
    if len(done):
        bm = ((done.p_home_model - done.home_won) ** 2).mean(); bk = ((done.p_home_mkt - done.home_won) ** 2).mean()
        print(f"\nN={len(done)} final.  ML Brier model {bm:.3f} vs market {bk:.3f}")
        print(f"Margin MAE model {abs(done.margin_model - done.actual_margin).mean():.1f} vs market {abs(done.margin_mkt - done.actual_margin).mean():.1f}")
        print(f"Total  MAE model {abs(done.total_model - done.actual_total).mean():.1f} vs market {abs(done.total_mkt - done.actual_total).mean():.1f}")
        sd = done.dropna(subset=["home_covered"])
        pick_home = sd.p_home_cover_model > 0.5
        hit = np.where(pick_home, sd.home_covered, 1 - sd.home_covered)
        print(f"ATS: model side vs close {hit.sum():.0f}-{len(hit) - hit.sum():.0f} ({hit.mean():.0%})")
        td = done.dropna(subset=["over"])
        hit_t = np.where(td.p_over_model > 0.5, td.over, 1 - td.over)
        print(f"Totals: model side vs close {hit_t.sum():.0f}-{len(hit_t) - hit_t.sum():.0f} ({hit_t.mean():.0%})")
    df.to_csv(os.path.join(ROOT, "data", f"nfl_week_review_{SEASON}_w{WEEK}.csv"), index=False)


if __name__ == "__main__":
    main()
