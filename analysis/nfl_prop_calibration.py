"""
Calibrated NFL prop distribution + alt-ladder consistency scan (2026-12-28).  PRE-REGISTERED — written before results.

PART 1 — calibration layer (per stat_type ∈ receptions, rec_yds, rush_yds, pass_yds, pass_tds)
  Rows: fantasy_forward_preds 2026, graded, pre-kick (created_at < kickoff_utc), dedup = latest pre-kick row per
  game×player×stat×depth×line; P_ours = shifted-gamma P for yardage else stored p_over; P_mkt = devigged_implied
  (rows with no market P dropped — coverage reported); pushes dropped.  depth ∈ {main (incl. stale_main), near_alt, deep_alt}.
  Model: P_cal = sigmoid(a + b·logit(P_ours) + c·logit(P_mkt) + d_near + d_deep + e·z),  z = (line − consensus_mean)/consensus_sd.
  Fit: 2026 weeks 2–10.  Test: weeks 11–15 (graded weeks available; W16 not graded at run time).
  GATE per stat (test weeks):
    (a) PASS-BEATS-MARKET iff Brier(P_cal) < Brier(P_mkt) with game-clustered bootstrap 95% CI of the difference < 0;
    (b) else PASS-CALIBRATED ('market-anchored, calibrated') iff every P_cal decile-style bucket with n ≥ 50 has
        |actual − pred| ≤ 5pp AND the Brier difference CI includes 0 or is below 0;
    (c) else FAIL.
  Reported: coefficients b (ours) vs c (market); if b ≈ 0 the conclusion is "the market is the calibrated
  distribution; ours adds nothing" — that is a valid result.
  SECONDARY / EXPLORATORY (not gated): ROI on test weeks of bets where P_cal × stored price > 1.03 (best side), by depth.

PART 2 — alt-ladder consistency scan (no projection model)
  Source: player_props (book-level), last snapshot before kickoff per book×game×player×market.  Stats: receptions,
  rec_yds, rush_yds, pass_yds.  Per book×game×player: main line = that book's most-balanced two-sided point in the main
  market; book's devig P(over) there.  Book-implied distribution: yardage → gamma with shape 1/cv² and scale solved so
  P(X > main) = book devig P; receptions → NegBin with var = m + (cv·m)² and mean m solved likewise.  cv per stat is
  estimated on weeks 3–10 ONLY (grid search minimising squared error between implied P and the vig-inclusive alt
  price 1/price, after subtracting each ladder's median (1/price − implied P) margin — i.e. shape fit only).
  Signal: alt rung (over side as posted; under side when posted) where implied P × BEST price across books ≥ 1.05
  (EV ≥ +5%, pre-registered).  Test weeks 11–15 (actuals: nflverse pbp; DNP = no offensive snap → dropped).
  GATE: per stat × side, ROI > 0 with game-clustered bootstrap 95% CI excluding 0.
"""
import json
import os
import sqlite3
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.special import expit, logit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
OUT = os.path.join(ROOT, "data", "nfl_calibration")
DB = f"file:{os.path.join(ROOT, 'data', 'historical.db')}?mode=ro"
STATS = ["receptions", "rec_yds", "rush_yds", "pass_yds", "pass_tds"]
TRAIN_W, TEST_W = range(2, 11), range(11, 16)
RNG = np.random.default_rng(0)


def boot_diff(d, a, b, B=2000):
    """game-clustered bootstrap of mean(a−b) where a,b are per-row losses."""
    g = (d[a] - d[b]).groupby(d.game_id).agg(["sum", "size"])
    idx = RNG.integers(0, len(g), (B, len(g)))
    s, n = g["sum"].values[idx].sum(1), g["size"].values[idx].sum(1)
    return float(g["sum"].sum() / g["size"].sum()), np.percentile(s / n, [2.5, 97.5]).tolist()


def boot_mean(d, col, B=2000):
    g = d.groupby("game_id")[col].agg(["sum", "size"])
    idx = RNG.integers(0, len(g), (B, len(g)))
    s, n = g["sum"].values[idx].sum(1), g["size"].values[idx].sum(1)
    return float(g["sum"].sum() / g["size"].sum()), np.percentile(s / n, [2.5, 97.5]).tolist()


# ───────────────────────────── PART 1 ─────────────────────────────
def load_preds():
    con = sqlite3.connect(DB, uri=True)
    q = pd.read_sql("""SELECT game_id, week, player_name, stat_type, line_depth, prop_line, prop_over_price, prop_under_price,
                              p_over, p_over_v12_gamma, devigged_implied, devig_method, consensus_mean, consensus_sd,
                              actual_value, created_at, kickoff_utc
                       FROM fantasy_forward_preds WHERE season=2026 AND actual_value IS NOT NULL AND prop_line IS NOT NULL""", con)
    con.close()
    q = q[pd.to_datetime(q.created_at, utc=True, format="mixed") < pd.to_datetime(q.kickoff_utc, utc=True, format="mixed")]
    q = q.sort_values("created_at").groupby(["game_id", "player_name", "stat_type", "line_depth", "prop_line"]).tail(1)
    q["P"] = q.p_over_v12_gamma.fillna(q.p_over)
    q = q[q.P.notna() & (q.actual_value != q.prop_line) & q.stat_type.isin(STATS)].copy()
    q["over"] = (q.actual_value > q.prop_line).astype(float)
    q["depth"] = q.line_depth.replace({"stale_main": "main"})
    return q


def part1():
    q = load_preds()
    n_all = q.groupby("stat_type").size().to_dict()
    q = q[q.devigged_implied.notna() & q.devigged_implied.between(0.001, 0.999)].copy()
    cov = {s: f"{q[q.stat_type == s].shape[0]}/{n_all.get(s, 0)}" for s in STATS}
    eps = 0.005
    q["lo"] = logit(q.P.clip(eps, 1 - eps))
    q["lm"] = logit(q.devigged_implied.clip(eps, 1 - eps))
    q["z"] = ((q.prop_line - q.consensus_mean) / q.consensus_sd.replace(0, np.nan)).clip(-5, 5).fillna(0)
    q["near"] = (q.depth == "near_alt").astype(float)
    q["deep"] = (q.depth == "deep_alt").astype(float)
    from sklearn.linear_model import LogisticRegression
    res = {"coverage_with_market_P": cov, "stats": {}}
    roi_rows = []
    for s in STATS:
        d = q[q.stat_type == s]
        tr, te = d[d.week.isin(TRAIN_W)], d[d.week.isin(TEST_W)].copy()
        if len(tr) < 200 or len(te) < 100:
            res["stats"][s] = {"verdict": "INSUFFICIENT", "n_train": len(tr), "n_test": len(te)}
            continue
        X = ["lo", "lm", "near", "deep", "z"]
        Xs = [c for c in X if tr[c].std() > 0]
        m = LogisticRegression(C=1e6, max_iter=2000).fit(tr[Xs], tr.over)
        coef = dict(zip(Xs, m.coef_[0].round(3).tolist()))
        te["Pc"] = m.predict_proba(te[Xs])[:, 1]
        te["l_cal"] = (te.Pc - te.over) ** 2
        te["l_mkt"] = (te.devigged_implied - te.over) ** 2
        te["l_ours"] = (te.P - te.over) ** 2
        diff, ci = boot_diff(te, "l_cal", "l_mkt")
        te["pb"] = pd.cut(te.Pc, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
        rel = te.groupby("pb", observed=True).agg(n=("over", "size"), pred=("Pc", "mean"), act=("over", "mean")).reset_index()
        rel["gap_pp"] = (rel.act - rel.pred) * 100
        big = rel[rel.n >= 50]
        calibrated = bool((big.gap_pp.abs() <= 5).all())
        if ci[1] < 0:
            verdict = "PASS-BEATS-MARKET"
        elif calibrated and ci[0] <= 0:
            verdict = "PASS-CALIBRATED (market-anchored)"
        else:
            verdict = "FAIL"
        # secondary: P_cal-selected bets
        te["ev_o"] = te.Pc * te.prop_over_price
        te["ev_u"] = (1 - te.Pc) * te.prop_under_price
        te["side"] = np.where(te.ev_o.fillna(0) >= te.ev_u.fillna(0), "over", "under")
        te["ev"] = np.where(te.side == "over", te.ev_o, te.ev_u)
        sel = te[te.ev > 1.03].copy()
        sel["r"] = np.where(sel.side == "over", np.where(sel.over == 1, sel.prop_over_price - 1, -1),
                            np.where(sel.over == 0, sel.prop_under_price - 1, -1))
        for dep, g in sel.groupby("depth"):
            if len(g) >= 30:
                r, c = boot_mean(g, "r")
                roi_rows.append({"stat": s, "depth": dep, "n": len(g), "roi": round(r, 3), "ci": [round(x, 3) for x in c],
                                 "share_over": round(float((g.side == "over").mean()), 2)})
        res["stats"][s] = {
            "n_train": len(tr), "n_test": len(te), "coef": coef,
            "brier_test": {"cal": round(te.l_cal.mean(), 4), "mkt": round(te.l_mkt.mean(), 4), "ours": round(te.l_ours.mean(), 4)},
            "cal_minus_mkt": round(diff, 5), "ci": [round(x, 5) for x in ci],
            "max_bucket_gap_pp_n50": round(float(big.gap_pp.abs().max()), 1) if len(big) else None,
            "reliability_test": rel.assign(pred=rel.pred.round(3), act=rel.act.round(3), gap_pp=rel.gap_pp.round(1),
                                           pb=rel.pb.astype(str)).to_dict(orient="records"),
            "verdict": verdict}
    res["roi_exploratory"] = roi_rows
    return res


# ───────────────────────────── PART 2 ─────────────────────────────
MK = {"player_receptions": "receptions", "player_reception_yds": "rec_yds", "player_rush_yds": "rush_yds", "player_pass_yds": "pass_yds"}


def kickoffs():
    import nfl_sched  # noqa: F401
    import nfl_data_py as nfl
    from nfl_quarters import _FULL
    full = {v: k for k, v in _FULL.items()}
    full["LA"] = full["LAR"]
    s = nfl.import_schedules([2026])
    s = s[s.game_type == "REG"]
    out = {}
    for _, g in s.iterrows():
        ko = datetime.strptime(f"{g.gameday} {g.gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("America/New_York"))
        out[(full[g.home_team], full[g.away_team])] = (pd.Timestamp(ko).tz_convert("UTC"), int(g.week), g.game_id)
    return out


def actuals():
    from nfl_rush_model import _norm
    p = pd.read_parquet(os.path.join(ROOT, "data", "nfl_pass", "pbp.parquet"))
    p = p[(p.season == 2026) & (p.season_type == "REG") & (p.two_point_attempt != 1)]
    pl = pd.read_parquet(os.path.join(ROOT, "data", "nfl_rush", "players.parquet"))[["gsis_id", "display_name"]]
    nm = pl.set_index("gsis_id").display_name.to_dict()
    rec = p[p.pass_attempt == 1].groupby(["game_id", "receiver_player_id"]).agg(
        receptions=("complete_pass", "sum"), rec_yds=("receiving_yards", lambda x: x.fillna(0).sum()))
    ru = p[(p.rush_attempt == 1)].groupby(["game_id", "rusher_player_id"]).rushing_yards.sum().rename("rush_yds")
    pa = p[(p.pass_attempt == 1) & (p.sack != 1)].groupby(["game_id", "passer_player_id"]).passing_yards.sum().rename("pass_yds")
    A = {}
    for df, cols in ((rec.reset_index(), ["receptions", "rec_yds"]), (ru.reset_index(), ["rush_yds"]), (pa.reset_index(), ["pass_yds"])):
        idc = df.columns[1]
        for _, r in df.iterrows():
            k = (r.game_id, _norm(nm.get(r[idc], "")))
            for c in cols:
                A.setdefault(k, {})[c] = float(r[c])
    sn = pd.read_parquet(os.path.join(ROOT, "data", "nfl_rush", "snaps.parquet"))
    sn = sn[(sn.season == 2026) & (sn.offense_snaps > 0)]
    played = set(zip(sn.game_id, sn.player.map(_norm)))
    return A, played


def implied_p(stat, main, p_main, cv, x):
    """Vectorised P(X > x) under the book-implied distribution anchored at (main, p_main)."""
    main, x = np.asarray(main, float), np.asarray(x, float)
    p_main = np.clip(np.asarray(p_main, float), 0.02, 0.98)
    if stat == "receptions":
        def pov(m, t):
            var = m + (cv * m) ** 2
            r_ = m * m / np.maximum(var - m, 1e-6)
            return 1 - sps.nbinom.cdf(np.floor(t), r_, r_ / (r_ + m))
        lo, hi = np.full_like(main, 0.05), np.full_like(main, 30.0)
        for _ in range(40):
            mid = (lo + hi) / 2
            up = pov(mid, main) < p_main
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return pov((lo + hi) / 2, x)
    a = 1.0 / cv ** 2
    q = sps.gamma.ppf(1 - p_main, a)
    sc = np.where(q > 0, main / np.maximum(q, 1e-9), main / a)
    return 1 - sps.gamma.cdf(x, a, scale=sc)


def part2():
    from nfl_rush_model import _norm
    ko = kickoffs()
    con = sqlite3.connect(DB, uri=True)
    mkts = list(MK) + [m + "_alternate" for m in MK]
    q = pd.read_sql(f"""SELECT fetched_at, home_team, away_team, bookmaker, market_key, player_name, description, price, point, over_under
                        FROM player_props WHERE sport_key='americanfootball_nfl' AND game_date >= '2026-09-01'
                        AND market_key IN ({','.join('?' * len(mkts))})""", con, params=mkts)
    con.close()
    q["k"] = [ko.get((h, a)) for h, a in zip(q.home_team, q.away_team)]
    q = q[q.k.notna()]
    q["kot"], q["week"], q["game_id"] = zip(*q.k)
    q["ft"] = pd.to_datetime(q.fetched_at, utc=True, format="mixed")
    q = q[q.ft < q.kot]
    q = q[q.ft == q.groupby(["game_id", "bookmaker", "market_key"]).ft.transform("max")]
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["nk"] = q.player_name.fillna(q.description).map(_norm)
    q["base"] = q.market_key.str.replace("_alternate", "", regex=False)
    q["stat"] = q.base.map(MK)
    q["alt"] = q.market_key.str.endswith("_alternate")
    # book main line: most balanced two-sided point in the main market
    mn = q[~q.alt].pivot_table(index=["game_id", "week", "bookmaker", "stat", "nk", "point"], columns="side", values="price",
                               aggfunc="first").reset_index().dropna(subset=["over", "under"])
    mn["pm"] = (1 / mn.over) / (1 / mn.over + 1 / mn.under)
    mn["d50"] = (mn.pm - 0.5).abs()
    mn = mn.sort_values("d50").groupby(["game_id", "bookmaker", "stat", "nk"]).head(1).rename(columns={"point": "main"})
    alt = q[q.alt][["game_id", "week", "bookmaker", "stat", "nk", "point", "side", "price"]]
    L = alt.merge(mn[["game_id", "bookmaker", "stat", "nk", "main", "pm"]], on=["game_id", "bookmaker", "stat", "nk"], how="inner")
    L = L[L.point != L.main]
    # cv per stat on weeks 3–10 (shape fit only, ladder-median margin removed)
    cvs = {}
    grid = np.round(np.arange(0.2, 1.61, 0.05), 2)
    for s, g in L[L.week.between(3, 10) & (L.side == "over")].groupby("stat"):
        g = g.sample(min(len(g), 20000), random_state=0)
        best = None
        for cv in grid:
            ip = implied_p(s, g.main.values, g.pm.values, cv, g.point.values)
            raw = 1 / g.price.values
            marg = pd.Series(raw - ip).groupby([g.game_id.values, g.bookmaker.values, g.nk.values]).transform("median").values
            err = float(np.mean((raw - marg - ip) ** 2))
            if best is None or err < best[0]:
                best = (err, cv)
        cvs[s] = best[1]
    T = L[L.week.isin(TEST_W)].copy()
    T["ip"] = np.nan
    for s_, ix in T.groupby("stat").groups.items():
        T.loc[ix, "ip"] = implied_p(s_, T.loc[ix, "main"].values, T.loc[ix, "pm"].values, cvs[s_], T.loc[ix, "point"].values)
    T["p_side"] = np.where(T.side == "over", T.ip, 1 - T.ip)
    best_px = T.groupby(["game_id", "stat", "nk", "point", "side"]).price.transform("max")
    T["best"] = best_px
    T["ev"] = T.p_side * T.best
    sig = T[T.ev >= 1.05].sort_values("price", ascending=False).drop_duplicates(["game_id", "stat", "nk", "point", "side"])
    A, played = actuals()
    sig = sig[[((g, n) in played) for g, n in zip(sig.game_id, sig.nk)]].copy()
    sig["act"] = [A.get((g, n), {}).get(s, 0.0) for g, n, s in zip(sig.game_id, sig.nk, sig.stat)]
    sig = sig[sig.act != sig.point]
    sig["won"] = np.where(sig.side == "over", sig.act > sig.point, sig.act < sig.point)
    sig["r"] = np.where(sig.won, sig.best - 1, -1.0)
    rows = []
    for (s, sd), g in sig.groupby(["stat", "side"]):
        r, c = boot_mean(g, "r") if len(g) >= 20 else (float(g.r.mean()), [np.nan, np.nan])
        rows.append({"stat": s, "side": sd, "n": len(g), "games": g.game_id.nunique(), "hit": round(float(g.won.mean()), 3),
                     "mean_implied_p": round(float(g.p_side.mean()), 3), "mean_be": round(float((1 / g.best).mean()), 3),
                     "roi": round(r, 3), "ci": [round(x, 3) if x == x else None for x in c],
                     "verdict": "PASS" if (len(g) >= 20 and c[0] > 0) else "FAIL"})
    return {"cv_by_stat_fit_W3_10": cvs, "n_alt_rungs_test": int(len(T)), "n_signals_graded": int(len(sig)), "results": rows}


def main():
    os.makedirs(OUT, exist_ok=True)
    r1 = part1()
    for s, v in r1["stats"].items():
        print(f"\n[{s}] {v.get('verdict')}  n_train {v.get('n_train')} n_test {v.get('n_test')}  coef {v.get('coef')}")
        if "brier_test" in v:
            print(f"    Brier test: cal {v['brier_test']['cal']} mkt {v['brier_test']['mkt']} ours {v['brier_test']['ours']}  "
                  f"cal−mkt {v['cal_minus_mkt']:+.5f} CI {v['ci']}  max bucket gap(n≥50) {v['max_bucket_gap_pp_n50']}pp")
    print("\ncoverage (rows with market P / all):", r1["coverage_with_market_P"])
    print("\nEXPLORATORY ROI (P_cal × price > 1.03):")
    for r in r1["roi_exploratory"]:
        print("   ", r)
    r2 = part2()
    print("\nPART 2 cv:", r2["cv_by_stat_fit_W3_10"], "| alt rungs W11–15:", r2["n_alt_rungs_test"], "| graded signals:", r2["n_signals_graded"])
    for r in r2["results"]:
        print("   ", r)
    json.dump({"part1": r1, "part2": r2}, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
