"""
PRE-REGISTERED Phase-1 test — situational play-calling tendencies → team pass / rush attempts (written 2026-12-28,
BEFORE running).

H1: a play-level situational volume model predicts TEAM pass attempts and rush attempts per game better (lower MAE)
    out-of-sample than (a) the current nfl_player_model team pass-attempt projection and (b) a team-EWMA baseline.

GATE (fixed in advance): PASS only if the new model beats the CURRENT model on team pass-attempt MAE in BOTH
holdouts (2025 W2–18, 2026 W2–15) with the paired game-clustered bootstrap 95% CI of the MAE difference
excluding 0.  Otherwise NULL.  Also reported (not gating): rush attempts vs baseline, and the incremental value of
the team-PROE term (same model with PROE forced to 0).

Definitions (matched to production):
  team pass attempts = pass_attempt==1 & sack!=1 & two_point_attempt!=1   (nfl_player_model.build; spikes included)
  team rush attempts = rush_attempt==1 & qb_scramble!=1 & qb_kneel!=1 & two_point_attempt!=1  (designed runs, all
                       rushers — nfl_rush_model models RB carries only, so there is no production comparator for rush;
                       rush is compared with the baseline only)
  offensive plays     = (pass_attempt | sack | rush_attempt) & not 2-pt  (kneels/spikes/scrambles included)

New model (all inputs strictly from plays before the target week; parameters fixed, not tuned on holdouts):
  plays      N = team off-plays EWMA × (opp def-plays-allowed EWMA / league), lagged, alpha 0.3, continuous across seasons.
  situations cell = down(1-4) × dist(short ≤3 / med 4-7 / long 8+) × score-diff [trail9+, trail1-8, tied, lead1-8,
             lead9+] × late(<15 min game time) × zone(own 81-99 / mid 21-80 / rz ≤20) = 360 cells.
  mix        share of plays in each cell conditional on the team's pre-game expected-margin bucket
             (≤-7, -7..-3, -3..0, 0..3, 3..7, ≥7), from all prior plays.  Expected margin from nflverse spread_line,
             which is the CLOSING line — used as a stand-in for the pre-game line (slight optimism for both models;
             the current model uses the same field).
  P(dropback|cell), P(kneel|cell): league tables from all prior plays.
  team PROE  = mean(dropback − league P(dropback|cell)), with the league table from seasons BEFORE each play's
             season (2021 uses its own season — history only).  Decayed sum (per-game decay 0.9, ×0.5 at a season
             change), empirical-Bayes shrink n/(n+160 plays).  Group-specific PROE for 1st down and 2nd/3rd-and-long
             cells (same shrink), overall PROE elsewhere.  P_team(drop|cell) = clip(P_lg + PROE_g, .02, .98).
  pass share r = team share of dropbacks that are pass attempts (not sack/scramble): decayed, shrunk to league n0=100.
  pass att   = N × Σ mix × P_team(drop) × r ;  rush att = N × Σ mix × (1 − P_team(drop) − P(kneel)).
Comparator: nfl_player_model.simulate_pass(feats, recs=[], …) mean team pass attempts, fit_through = holdout season − 1
(identical to analysis/nfl_player_backtest.py's TEAM MAE, which only covered 2026; 2025 is recomputed here).
Baseline: team attempts EWMA (alpha 0.25, lagged) — production's `team_rate` for pass; same construction for rush.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_player_model as m  # noqa: E402
import nfl_rush_model as nr  # noqa: E402

OUT = os.path.join(ROOT, "data", "nfl_pass", "situational_test.json")
HOLDOUTS = {2025: (2, 18), 2026: (2, 15)}
DIST = [0, 3, 7, 999]
SD = [-999, -9, -1, 0, 8, 999]
MB = [-999, -7, -3, 0, 3, 7, 999]
N0_PROE, N0_R, DECAY, ALPHA = 160.0, 100.0, 0.9, 0.3


def load():
    p = pd.read_parquet(os.path.join(ROOT, "data", "nfl_pass", "pbp.parquet"))
    p = p[(p.season_type == "REG") & p.posteam.notna() & p.down.notna() & (p.two_point_attempt != 1)]
    play = (p.pass_attempt == 1) | (p.sack == 1) | (p.rush_attempt == 1)
    p = p[play].copy()
    p["order"] = p.season * 100 + p.week
    p["dbk"] = (p.qb_dropback == 1).astype(float)
    p["kneel"] = (p.qb_kneel == 1).astype(float)
    p["patt"] = ((p.pass_attempt == 1) & (p.sack != 1)).astype(float)
    p["ratt"] = ((p.rush_attempt == 1) & (p.qb_scramble != 1) & (p.qb_kneel != 1)).astype(float)
    dist = np.digitize(p.ydstogo.values, DIST[1:-1], right=True)                # 0 short,1 med,2 long
    sd = np.digitize((p.posteam_score - p.defteam_score).fillna(0).values, SD[1:-1], right=True)   # 0..4
    late = (p.game_seconds_remaining.fillna(3600) < 900).astype(int).values
    zone = np.where(p.yardline_100 <= 20, 2, np.where(p.yardline_100 <= 80, 1, 0))
    dn = p.down.astype(int).values - 1
    p["cell"] = ((((dn * 3 + dist) * 5 + sd) * 2 + late) * 3 + zone).astype(int)
    p["grp"] = np.where(dn == 0, 1, np.where((dn >= 1) & (dn <= 2) & (dist == 2), 2, 0))   # 1st / 2nd-3rd long / other
    em = np.where(p.posteam == p.home_team, p.spread_line, -p.spread_line)
    p["mb"] = np.digitize(np.nan_to_num(em.astype(float)), MB[1:-1], right=False)
    return p.sort_values(["order", "game_id", "play_id"])


def team_games(p):
    tg = p.groupby(["game_id", "posteam"]).agg(season=("season", "first"), week=("week", "first"), order=("order", "first"),
                                               defteam=("defteam", "first"), mb=("mb", "first"), plays=("dbk", "size"),
                                               patt=("patt", "sum"), ratt=("ratt", "sum"), dbk=("dbk", "sum")).reset_index()
    return tg.sort_values(["order", "game_id"]).reset_index(drop=True)


def lagged_ewma(tg, key, col, alpha, init):
    """Pre-game EWMA by key over its own game sequence (continuous across seasons)."""
    out = np.empty(len(tg))
    st = {}
    for i, (k, v) in enumerate(zip(tg[key].values, tg[col].values)):
        out[i] = st.get(k, init)
        st[k] = (1 - alpha) * st.get(k, init) + alpha * v
    return out


def league_tables(p):
    """Per order (season-week): cumulative counts by cell and by (mb, cell) from plays strictly before that order."""
    orders = np.sort(p.order.unique())
    oi = {o: i for i, o in enumerate(orders)}
    n_o = len(orders)
    cnt = np.zeros((n_o, 360)); drp = np.zeros((n_o, 360)); knl = np.zeros((n_o, 360)); mix = np.zeros((n_o, 6, 360))
    idx = p.order.map(oi).values
    np.add.at(cnt, (idx, p.cell.values), 1)
    np.add.at(drp, (idx, p.cell.values), p.dbk.values)
    np.add.at(knl, (idx, p.cell.values), p.kneel.values)
    np.add.at(mix, (idx, p.mb.values, p.cell.values), 1)
    cum = lambda a: np.concatenate([np.zeros_like(a[:1]), np.cumsum(a, axis=0)[:-1]])   # strictly before
    return orders, oi, cum(cnt), cum(drp), cum(knl), cum(mix)


def xp_prior_season(p):
    """League P(dropback|cell) for each play from seasons BEFORE the play's season (2021 uses itself)."""
    xp = np.empty(len(p))
    for s in sorted(p.season.unique()):
        base = p[p.season < s] if s > p.season.min() else p[p.season == s]
        t = base.groupby("cell").dbk.agg(["sum", "size"])
        lg = base.dbk.mean()
        prob = ((t["sum"] + 20 * lg) / (t["size"] + 20)).reindex(range(360)).fillna(lg).values
        mask = (p.season == s).values
        xp[mask] = prob[p.cell.values[mask]]
    return xp


def team_states(p, tg):
    """Pre-game decayed/shrunk PROE (overall, 1st-down, 2nd/3rd-long) and pass-att share of dropbacks."""
    p = p.assign(res=p.dbk - p.xp)
    g = p.groupby(["game_id", "posteam", "grp"]).agg(rs=("res", "sum"), n=("res", "size")).unstack("grp", fill_value=0)
    g.columns = [f"{a}{b}" for a, b in g.columns]
    tg = tg.merge(g.reset_index(), on=["game_id", "posteam"], how="left").fillna(0)
    cols = {"proe_all": [], "proe_1": [], "proe_2": [], "r": []}
    lg_r = float(tg.patt.sum() / tg.dbk.sum())
    st = {}
    for row in tg.itertuples():
        s = st.get(row.posteam)
        if s is None:
            s = {"rs": np.zeros(3), "n": np.zeros(3), "pa": 0.0, "db": 0.0, "season": row.season}
        if s["season"] != row.season:            # season change: halve the history
            for k in ("rs", "n"):
                s[k] = s[k] * 0.5
            s["pa"] *= 0.5; s["db"] *= 0.5; s["season"] = row.season
        rs_all, n_all = s["rs"].sum(), s["n"].sum()
        cols["proe_all"].append(rs_all / (n_all + N0_PROE))                    # = mean × n/(n+n0)
        cols["proe_1"].append(s["rs"][1] / (s["n"][1] + N0_PROE))
        cols["proe_2"].append(s["rs"][2] / (s["n"][2] + N0_PROE))
        cols["r"].append((s["pa"] + N0_R * lg_r) / (s["db"] + N0_R))
        rs = np.array([row.rs0, row.rs1, row.rs2]); n = np.array([row.n0, row.n1, row.n2])
        s["rs"] = s["rs"] * DECAY + rs; s["n"] = s["n"] * DECAY + n
        s["pa"] = s["pa"] * DECAY + row.patt; s["db"] = s["db"] * DECAY + row.dbk
        st[row.posteam] = s
    for k, v in cols.items():
        tg[k] = v
    return tg


def predict(tg, tabs, use_proe=True):
    orders, oi, cnt, drp, knl, mix = tabs
    grp_of_cell = np.array([1 if c // 90 == 0 else (2 if (c // 90 in (1, 2) and (c // 30) % 3 == 2) else 0) for c in range(360)])
    pa, ra = np.empty(len(tg)), np.empty(len(tg))
    for i, row in enumerate(tg.itertuples()):
        j = oi[row.order]
        c, d, k = cnt[j], drp[j], knl[j]
        lgd = d.sum() / c.sum()
        pd_ = (d + 20 * lgd) / (c + 20)
        pk = k / np.maximum(c, 1)
        mx = mix[j, row.mb]
        mx = mx / mx.sum() if mx.sum() > 0 else c / c.sum()
        if use_proe:
            shift = np.where(grp_of_cell == 1, row.proe_1, np.where(grp_of_cell == 2, row.proe_2, row.proe_all))
            ptd = np.clip(pd_ + shift, 0.02, 0.98)
        else:
            ptd = pd_
        prun = np.clip(1 - ptd - pk, 0, 1)
        pa[i] = row.N * float((mx * ptd).sum()) * row.r
        ra[i] = row.N * float((mx * prun).sum())
    return pa, ra


def current_model(season, keys):
    """Production team pass-attempt mean (simulate_pass, no receivers) with fit_through = season-1."""
    nr._CACHE.clear(); m._CACHE.clear()
    nr.build(fit_through=season - 1)
    m.build(fit_through=season - 1)
    tg = m._CACHE["tg"]
    T = tg[(tg.season == season)].set_index(["game_id", "posteam"])
    out = {}
    for i, (gid, team) in enumerate(keys):
        if (gid, team) not in T.index:
            continue
        r = T.loc[(gid, team)]
        feats = {"team_rate": r.team_rate, "opp_allow": r.opp_allow, "exp_margin": r.exp_margin, "total": r.total,
                 "wind_hi": r.wind_hi}
        sim = m.simulate_pass(feats, [], None, k=2000, seed=i, max_season=season - 1)
        out[(gid, team)] = (sim["team_pass_att"]["mean"], r.team_rate, r.att)
    return out


def boot_diff(df, a, b, B=2000, seed=0):
    """Paired, game-clustered bootstrap of MAE(a) − MAE(b)."""
    d = (np.abs(df[a] - df.act) - np.abs(df[b] - df.act)).groupby(df.game_id).agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), (B, len(d)))
    s, n = d["sum"].values[ix].sum(1), d["size"].values[ix].sum(1)
    return float(d["sum"].sum() / d["size"].sum()), [float(x) for x in np.percentile(s / n, [2.5, 97.5])]


def main():
    t0 = time.time()
    p = load()
    p["xp"] = xp_prior_season(p)
    tg = team_games(p)
    lg_plays = float(tg.plays.mean())
    tg["off_pace"] = lagged_ewma(tg, "posteam", "plays", ALPHA, lg_plays)
    tg["def_pace"] = lagged_ewma(tg, "defteam", "plays", ALPHA, lg_plays)
    tg["N"] = tg.off_pace * tg.def_pace / lg_plays
    tg["base_pass"] = lagged_ewma(tg, "posteam", "patt", 0.25, float(tg.patt.mean()))
    tg["base_rush"] = lagged_ewma(tg, "posteam", "ratt", 0.25, float(tg.ratt.mean()))
    tg = team_states(p, tg)
    tabs = league_tables(p)
    res = {"gate": "PASS iff new < current on team pass-att MAE in BOTH 2025 and 2026 with 95% CI of diff excluding 0",
           "notes": ["spread_line is the closing line (stand-in for pre-game line; both models use it)",
                     "rush comparator = baseline only (production models RB carries, not team designed runs)",
                     "2021 PROE uses a same-season league table (history only; no holdout games affected)"],
           "seasons": {}}
    verdict = []
    for season, (w0, w1) in HOLDOUTS.items():
        H = tg[(tg.season == season) & (tg.week >= w0) & (tg.week <= w1)].copy()
        H["new_pass"], H["new_rush"] = predict(H, tabs, True)
        H["np_pass"], H["np_rush"] = predict(H, tabs, False)
        cur = current_model(season, list(zip(H.game_id, H.posteam)))
        H["cur_pass"] = [cur.get(k, (np.nan,) * 3)[0] for k in zip(H.game_id, H.posteam)]
        chk = [cur.get(k, (np.nan,) * 3)[2] for k in zip(H.game_id, H.posteam)]
        mism = int(np.nansum(np.abs(np.array(chk, dtype=float) - H.patt.values) > 0))
        H["patt_prod"] = np.array(chk, dtype=float)       # production's actual definition (incl. plays with no down)
        H = H[H.cur_pass.notna()]
        P = H.drop(columns=["patt"]).rename(columns={"patt_prod": "act"})
        R = H.rename(columns={"ratt": "act"})
        mae = lambda df, c: float(np.abs(df[c] - df.act).mean())
        d_cur = boot_diff(P, "new_pass", "cur_pass")
        d_base = boot_diff(P, "new_pass", "base_pass")
        d_proe = boot_diff(P, "new_pass", "np_pass")
        d_rush = boot_diff(R, "new_rush", "base_rush")
        d_rproe = boot_diff(R, "new_rush", "np_rush")
        passed = d_cur[0] < 0 and d_cur[1][1] < 0
        verdict.append(passed)
        res["seasons"][str(season)] = {
            "weeks": [w0, w1], "n_team_games": int(len(H)), "actual_def_mismatch_vs_production": mism,
            "pass_att": {"mae_new": mae(P, "new_pass"), "mae_current": mae(P, "cur_pass"), "mae_baseline": mae(P, "base_pass"),
                         "mae_new_no_proe": mae(P, "np_pass"),
                         "diff_new_minus_current": d_cur, "diff_new_minus_baseline": d_base, "diff_proe_on_minus_off": d_proe,
                         "mean_pred_new": float(P.new_pass.mean()), "mean_pred_cur": float(P.cur_pass.mean()), "mean_act": float(P.act.mean())},
            "rush_att": {"mae_new": mae(R, "new_rush"), "mae_baseline": mae(R, "base_rush"), "mae_new_no_proe": mae(R, "np_rush"),
                         "diff_new_minus_baseline": d_rush, "diff_proe_on_minus_off": d_rproe,
                         "mean_pred_new": float(R.new_rush.mean()), "mean_act": float(R.act.mean())},
            "gate_season_pass": bool(passed)}
        print(json.dumps({season: res["seasons"][str(season)]}, indent=1))
    res["verdict"] = "PASS" if all(verdict) else "NULL"
    res["runtime_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("VERDICT:", res["verdict"], "runtime", res["runtime_s"], "s")


if __name__ == "__main__":
    # build() rewrites data/nfl_pass/model.json and data/nfl_rush/model.json (write-only, informational) —
    # restore the production copies afterwards so this test leaves no side effects.
    import shutil
    bk = {f: f + ".bak_situational" for f in (os.path.join(ROOT, "data", "nfl_pass", "model.json"),
                                              os.path.join(ROOT, "data", "nfl_rush", "model.json")) if os.path.exists(f)}
    for f, b in bk.items():
        shutil.copy2(f, b)
    try:
        main()
    finally:
        for f, b in bk.items():
            shutil.move(b, f)
