"""
NFL defensive COVERAGE FORECASTER — pre-game forecast of a defense's game-level MAN rate
(share of labelled pass plays with defense_man_zone_type == MAN_COVERAGE).  User request 2026-12-28.

Why: player man/zone target-rate splits are real (reliability r≈0.44–0.52; with ORACLE coverage the game-level
slope is significant), but the baseline pre-game forecast (defense in-season EWMA) reaches only r≈0.43 / R²≈0.20
and with it the downstream slope is n.s. (+0.21 [−0.14,+0.55] for 2024→2025).

Models (all features strictly pre-game; team EWMAs alpha 0.3 over prior games in-season, week-1 = prior-season mean):
  B0  : defense in-season man-rate EWMA (league mean in week 1) — as forecast_test().
  B0' : defense prior-season man rate only.
  M1 'full' (in-season participation available, 2025-style): defense man EWMA (in-season, prior-season fill) +
        defense prior-season man + OFFENSE draws-man (EWMA of [man faced − that defense's pre-game EWMA]) + offense
        personnel mix EWMA (11/12/21 shares) + offense QB scramble rate EWMA + spread (defense view) / total / home +
        defense FTN pass-play EWMAs (blitz rate, avg rushers, avg box).
  M2 'live-2026-feasible' (no in-season participation): defense prior-season man + defense in-season FTN EWMAs
        (blitz, rushers, box, + prior-season FTN means) + offense prior-season draws-man + offense FTN EWMAs
        (2+-back backfield rate, motion rate, play-action rate) + spread / total / home.
  Ridge regression on the game man rate, weighted by labelled pass plays; alpha by GroupKFold (by week) CV inside
  the training seasons only; features standardised on training data.

PRE-REGISTERED GATES (written before running):
  G1 forecast quality — train 2023–24, test 2025 W2–18 (game × defense). For M1 and M2 report R² and MAE vs B0
     (and M2 vs B0'). PASS iff R² gain ≥ +0.05 absolute over B0 AND game-bootstrap 95% CI of the MSE difference
     (model − B0) excludes 0 (i.e. < 0).
  G2 downstream — forecast-coverage targets test on 2025 (prior-season 2024 player splits, k=50; residual =
     targets − on-field pass snaps × overall rate; shift from the forecast man rate). PASS iff slope 95% CI
     (game bootstrap) excludes 0.  (B0 reference: +0.21 [−0.14, +0.55].)
  G3 2026 live check — only if M2 passes G1: 2026 W2–15, player splits from 2025 (k=50), exposure = snap% ×
     team pass plays (no 2026 participation), residual = targets − exposure × player overall 2025 rate, shift from
     M2 forecast. PASS iff slope CI excludes 0.
Outputs: data/nfl_personnel/coverage_forecast.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nfl_coverage_matchup_heterogeneity as H  # noqa: E402

ALPHA = 0.3
OUT = os.path.join(D, "nfl_personnel", "coverage_forecast.json")


def _grp(s):
    if not isinstance(s, str):
        return None
    c = {}
    for part in s.split(","):
        part = part.strip().split(" ")
        if len(part) == 2:
            c[part[1]] = c.get(part[1], 0) + int(part[0])
    return f"{c.get('RB', 0) + c.get('FB', 0)}{c.get('TE', 0)}"


def pbp():
    p = pd.read_parquet(os.path.join(D, "nfl_pass", "pbp.parquet"),
                        columns=["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "home_team",
                                 "pass_attempt", "qb_dropback", "qb_scramble", "spread_line", "total_line", "receiver_player_id"])
    return p[(p.season_type == "REG") & p.posteam.notna()]


def game_tables(p):
    """Per (game, defense) labelled man rate + per-game offense/defense raw features, 2023–2026 (labels 2023–25)."""
    rows = []
    for s in (2023, 2024, 2025):
        pt = pd.read_parquet(os.path.join(D, "nfl_scheme", f"part_{s}.parquet"),
                             columns=["nflverse_game_id", "play_id", "defense_man_zone_type", "offense_personnel"])
        pt = pt.rename(columns={"nflverse_game_id": "game_id"})
        x = p[(p.season == s) & (p.qb_dropback == 1)].merge(pt, on=["game_id", "play_id"], how="inner")
        x["lab"] = x.defense_man_zone_type.isin(["MAN_COVERAGE", "ZONE_COVERAGE"])
        x["man"] = (x.defense_man_zone_type == "MAN_COVERAGE").astype(float)
        allp = p[p.season == s].merge(pt[["game_id", "play_id", "offense_personnel"]], on=["game_id", "play_id"], how="inner")
        allp["g"] = allp.offense_personnel.map(_grp)
        pers = allp.groupby(["game_id", "posteam"]).g.apply(
            lambda v: pd.Series({"p11": (v == "11").mean(), "p12": (v == "12").mean(), "p21": (v == "21").mean()})).unstack()
        lab = x[x.lab].groupby(["game_id", "defteam", "posteam"]).agg(man=("man", "mean"), n=("man", "size")).reset_index()
        lab = lab.merge(pers.reset_index(), on=["game_id", "posteam"], how="left")
        rows.append(lab)
    G = pd.concat(rows, ignore_index=True)
    meta = p.drop_duplicates(["game_id", "posteam"])[["game_id", "posteam", "defteam", "season", "week", "home_team",
                                                      "spread_line", "total_line"]]
    # all team-games 2023–2026 (2026 has no labels) as the frame for EWMAs
    F = meta.merge(G.drop(columns=["defteam"]), on=["game_id", "posteam"], how="left")
    scr = p[p.qb_dropback == 1].groupby(["game_id", "posteam"]).qb_scramble.mean().rename("scr").reset_index()
    F = F.merge(scr, on=["game_id", "posteam"], how="left")
    # FTN per game: defense (blitz rate, rushers, box on dropbacks), offense (2-back, motion, PA)
    ftn = pd.concat([pd.read_parquet(os.path.join(D, "nfl_scheme", f"ftn_{y}.parquet"),
                                     columns=["nflverse_game_id", "nflverse_play_id", "n_blitzers", "n_pass_rushers",
                                              "n_defense_box", "n_offense_backfield", "is_motion", "is_play_action"])
                     for y in (2023, 2024, 2025, 2026)]).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    fx = p[p.qb_dropback == 1][["game_id", "play_id", "posteam"]].merge(ftn, on=["game_id", "play_id"], how="inner")
    for c in ("is_motion", "is_play_action"):
        fx[c] = fx[c].astype(float)
    fx["blitz"] = (fx.n_blitzers > 0).astype(float)
    fx["two_back"] = (fx.n_offense_backfield >= 2).astype(float)
    fg = fx.groupby(["game_id", "posteam"]).agg(blitz=("blitz", "mean"), rush=("n_pass_rushers", "mean"),
                                                box=("n_defense_box", "mean"), two_back=("two_back", "mean"),
                                                motion=("is_motion", "mean"), pa=("is_play_action", "mean")).reset_index()
    F = F.merge(fg, on=["game_id", "posteam"], how="left")
    return F.sort_values(["season", "week", "game_id"]).reset_index(drop=True)


def ewma_pre(df, key, col, prev_mean):
    """Pre-game in-season EWMA of col per key (team); week-1 / no-history → prior-season mean (or NaN)."""
    out = np.full(len(df), np.nan)
    for (k, s), g in df.groupby([key, "season"]):
        v = g[col].values
        pre = pd.Series(v).shift().ewm(alpha=ALPHA, ignore_na=True).mean().values
        out[g.index] = pre
    fill = [prev_mean.get((k, s - 1), np.nan) for k, s in zip(df[key], df.season)]
    return np.where(np.isnan(out), fill, out)


def build_features(F):
    F = F.copy()
    F["home"] = (F.defteam == F.home_team).astype(float)
    # spread_line = expected HOME margin; defense view: expected margin of the defending team
    F["d_exp_margin"] = np.where(F.home == 1, F.spread_line, -F.spread_line)
    L = F[F.man.notna() & (F.n > 0)]
    lg = L.groupby("season").apply(lambda g: np.average(g.man, weights=g.n)).to_dict()
    lg[2026] = lg[2025]          # no 2026 labels; only used as week-1 fill (prior-season league mean)
    # season means (labelled seasons) for priors
    dman_season = F[F.man.notna()].groupby(["defteam", "season"]).apply(lambda g: np.average(g.man, weights=g.n)).to_dict()
    # LABEL DRIFT: league man rate 2023 .41 / 2024 .49 / 2025 .31 (NGS labelling change, not behaviour) → all man
    # features season-relative: in-season ones minus the pre-game league running mean of the same season,
    # prior-season ones minus that prior season's league mean.  Forecast = league running mean + predicted deviation.
    wk = F[F.man.notna()].groupby(["season", "week"]).apply(lambda g: pd.Series({"s": (g.man * g.n).sum(), "n": g.n.sum()}))
    run = {}
    for sea, g in wk.groupby(level=0):
        cs, cn = 0.0, 0.0
        for (_, w_), r in g.iterrows():
            run[(sea, w_)] = cs / cn if cn else lg.get(sea - 1, lg[sea])
            cs, cn = cs + r.s, cn + r.n
    F["lg_run"] = [run.get((sea, w_), lg.get(sea - 1, lg.get(sea))) for sea, w_ in zip(F.season, F.week)]
    F["d_man_prev"] = [dman_season.get((d, s - 1), np.nan) - lg.get(s - 1, np.nan) for d, s in zip(F.defteam, F.season)]
    dman_rel = {k: v - lg[k[1]] for k, v in dman_season.items()}
    F["man_rel"] = F.man - F.lg_run
    F["d_man_ewma"] = ewma_pre(F, "defteam", "man_rel", dman_rel)
    # B0 exactly as forecast_test: in-season EWMA, league mean (prior season's league mean available pre-game) if none
    b0 = np.full(len(F), np.nan)
    for (d, s), g in F.groupby(["defteam", "season"]):
        b0[g.index] = pd.Series(g.man.values).shift().ewm(alpha=ALPHA, ignore_na=True).mean().values
    F["B0"] = np.where(np.isnan(b0), [lg.get(s - 1, lg.get(s)) for s in F.season], b0)
    F["B0p"] = F.lg_run + F.d_man_prev.fillna(0.0)      # prior-season relative level on the current league running mean
    # offense draws-man: man faced minus the defense's pre-game EWMA
    F["draw"] = F.man - F.B0
    odraw_season = F[F.draw.notna()].groupby(["posteam", "season"]).draw.mean().to_dict()
    F["o_draw_ewma"] = ewma_pre(F, "posteam", "draw", odraw_season)
    F["o_draw_prev"] = [odraw_season.get((o, s - 1), np.nan) for o, s in zip(F.posteam, F.season)]
    for c in ("p11", "p12", "p21", "scr", "two_back", "motion", "pa"):
        sm = F[F[c].notna()].groupby(["posteam", "season"])[c].mean().to_dict()
        F[f"o_{c}"] = ewma_pre(F, "posteam", c, sm)
    # defense FTN (defense rows: the offense's plays carry the defense's blitz/rush/box)
    for c in ("blitz", "rush", "box"):
        sm = F[F[c].notna()].groupby(["defteam", "season"])[c].mean().to_dict()
        F[f"d_{c}"] = ewma_pre(F, "defteam", c, sm)
        F[f"d_{c}_prev"] = [sm.get((d, s - 1), np.nan) for d, s in zip(F.defteam, F.season)]
    return F, lg


M1 = ["d_man_ewma", "d_man_prev", "o_draw_ewma", "o_draw_prev", "o_p11", "o_p12", "o_p21", "o_scr",
      "d_exp_margin", "total_line", "home", "d_blitz", "d_rush", "d_box"]
M2 = ["d_man_prev", "d_blitz", "d_rush", "d_box", "d_blitz_prev", "d_rush_prev", "d_box_prev", "o_draw_prev",
      "o_two_back", "o_motion", "o_pa", "d_exp_margin", "total_line", "home"]


def fit(train, feats):
    X = train[feats].copy()
    med = X.median()
    X = X.fillna(med)
    mu, sd = X.mean(), X.std().replace(0, 1)
    Xs = ((X - mu) / sd).values
    y, w, grp = train.man_rel.values, train.n.values, (train.season * 100 + train.week).values
    best, ba = np.inf, None
    for a in (0.1, 1, 3, 10, 30, 100, 300, 1000):
        err = 0.0
        for tr, va in GroupKFold(5).split(Xs, y, grp):
            m = Ridge(alpha=a).fit(Xs[tr], y[tr], sample_weight=w[tr])
            err += np.sum(w[va] * (m.predict(Xs[va]) - y[va]) ** 2)
        if err < best:
            best, ba = err, a
    m = Ridge(alpha=ba).fit(Xs, y, sample_weight=w)
    return {"model": m, "med": med, "mu": mu, "sd": sd, "alpha": ba, "feats": feats}


def predict(M, df):
    X = df[M["feats"]].fillna(M["med"])
    return np.clip(df.lg_run.values + M["model"].predict(((X - M["mu"]) / M["sd"]).values), 0.0, 1.0)


def boot_mse_diff(df, a, b, B=2000, seed=0):
    w = df.n.values
    da, db = (w * (df[a] - df.man) ** 2).values, (w * (df[b] - df.man) ** 2).values
    g = df.game_id.values
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pk = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        out.append((da[pk].sum() - db[pk].sum()) / w[pk].sum())
    return float((da.sum() - db.sum()) / w.sum()), np.percentile(out, [2.5, 97.5])


def wr2(df, col):
    w = df.n.values
    ybar = np.average(df.man, weights=w)
    return 1 - np.sum(w * (df[col] - df.man) ** 2) / np.sum(w * (df.man - ybar) ** 2)


def slope_ci(x, y, gid, B=1000):
    ug = np.unique(gid)
    idx = {u: np.where(gid == u)[0] for u in ug}
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(B):
        pk = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        bs.append(np.polyfit(x[pk], y[pk], 1)[0])
    return float(np.polyfit(x, y, 1)[0]), np.percentile(bs, [2.5, 97.5])


def g2_test(F, fc_col, E24, E25):
    """forecast_test logic, 2024 splits (k=50) → 2025 player-games, shift from the given forecast."""
    S = H.splits(E24, 50.0)
    fc = {(g, d): v for g, d, v in zip(F.game_id, F.defteam, F[fc_col])}
    dmap = F.set_index(["game_id", "posteam"]).defteam.to_dict()
    g = E25.groupby(["game_id", "posteam", "pl"]).agg(n=("tgt", "size"), t=("tgt", "sum")).reset_index()
    g = g.merge(S, left_on="pl", right_index=True)
    g = g[(g.n_man + g.n_zone) >= 150]
    g["fc_man"] = [fc.get((gid, dmap.get((gid, t))), np.nan) for gid, t in zip(g.game_id, g.posteam)]
    g = g[g.fc_man.notna()]
    g["resid"] = g.t - g.n * g.r_all
    g["shift"] = g.n * (g.fc_man * (g.r_man - g.r_all) + (1 - g.fc_man) * (g.r_zone - g.r_all))
    sl, ci = slope_ci(g["shift"].values, g.resid.values, g.game_id.values)
    g["dec"] = pd.qcut(g["shift"].abs(), 10, labels=False, duplicates="drop")
    top = g[g.dec == g.dec.max()]
    return {"n": int(len(g)), "slope": round(sl, 3), "ci": [round(float(c), 3) for c in ci],
            "pass": bool(ci[0] > 0 or ci[1] < 0),
            "top_decile_resid_pos": round(float(top[top["shift"] > 0].resid.mean()), 3),
            "top_decile_resid_neg": round(float(top[top["shift"] < 0].resid.mean()), 3)}


def g3_test(F, p, E25, M2m):
    """2026 W2–15: splits from 2025 (k=50); exposure = snap% × team dropbacks; shift from M2 forecast."""
    S = H.splits(E25, 50.0)
    sn = pd.read_parquet(os.path.join(D, "nfl_rush", "snaps.parquet"))
    sn = sn[(sn.season == 2026) & (sn.game_type == "REG") & (sn.week.between(2, 15)) & (sn.offense_snaps > 0)]
    pl = pd.read_parquet(os.path.join(D, "nfl_rush", "players.parquet"))[["gsis_id", "pfr_id"]].dropna()
    sn = sn.merge(pl, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    db = p[(p.season == 2026) & (p.qb_dropback == 1)].groupby(["game_id", "posteam"]).size().rename("db").reset_index()
    tg = p[(p.season == 2026) & (p.pass_attempt == 1) & p.receiver_player_id.notna()].groupby(
        ["game_id", "posteam", "receiver_player_id"]).size().rename("t").reset_index()
    g = sn.merge(db, left_on=["game_id", "team"], right_on=["game_id", "posteam"], how="inner")
    g = g.merge(tg, left_on=["game_id", "posteam", "gsis_id"], right_on=["game_id", "posteam", "receiver_player_id"], how="left")
    g["t"] = g.t.fillna(0)
    g = g.merge(S, left_on="gsis_id", right_index=True, how="inner")
    g = g[(g.n_man + g.n_zone) >= 150]
    F26 = F[F.season == 2026].copy()
    F26["M2"] = predict(M2m, F26)
    fc = {(gg, o): v for gg, o, v in zip(F26.game_id, F26.posteam, F26.M2)}
    g["fc_man"] = [fc.get((gg, t), np.nan) for gg, t in zip(g.game_id, g.posteam)]
    g = g[g.fc_man.notna()]
    g["n"] = g.offense_pct * g.db
    g["resid"] = g.t - g.n * g.r_all
    g["shift"] = g.n * (g.fc_man * (g.r_man - g.r_all) + (1 - g.fc_man) * (g.r_zone - g.r_all))
    sl, ci = slope_ci(g["shift"].values, g.resid.values, g.game_id.values)
    return {"n": int(len(g)), "slope": round(sl, 3), "ci": [round(float(c), 3) for c in ci], "pass": bool(ci[0] > 0 or ci[1] < 0),
            "note": "exposure = snap% × team dropbacks (no 2026 participation); residual includes snap→route noise"}


def main():
    t0 = time.time()
    p = pbp()
    F = game_tables(p)
    F, lg = build_features(F)
    lab = F[F.man.notna() & (F.n >= 10)].copy()
    train = lab[lab.season.isin([2023, 2024])]
    test = lab[(lab.season == 2025) & (lab.week.between(2, 18))].copy()
    res = {"n_train": int(len(train)), "n_test": int(len(test)), "league_man_rate": {int(k): round(v, 3) for k, v in lg.items()}}
    m1, m2 = fit(train, M1), fit(train, M2)
    test["M1"], test["M2"] = predict(m1, test), predict(m2, test)
    out = {}
    for col in ("B0", "B0p", "M1", "M2"):
        out[col] = {"R2": round(wr2(test, col), 4), "MAE": round(float(np.average((test[col] - test.man).abs(), weights=test.n)), 4)}
    g1 = {}
    for m in ("M1", "M2"):
        d, ci = boot_mse_diff(test, m, "B0")
        gain = out[m]["R2"] - out["B0"]["R2"]
        g1[m] = {"R2_gain_vs_B0": round(gain, 4), "mse_diff_vs_B0": round(d, 5), "ci": [round(float(c), 5) for c in ci],
                 "pass": bool(gain >= 0.05 and ci[1] < 0)}
    d, ci = boot_mse_diff(test, "M2", "B0p")
    g1["M2_vs_B0p"] = {"R2_gain": round(out["M2"]["R2"] - out["B0p"]["R2"], 4), "mse_diff": round(d, 5),
                       "ci": [round(float(c), 5) for c in ci]}
    coefs = {m: dict(sorted(zip(M["feats"], np.round(M["model"].coef_, 4)), key=lambda kv: -abs(kv[1]))) for m, M in (("M1", m1), ("M2", m2))}
    res.update(models=out, G1=g1, alphas={"M1": m1["alpha"], "M2": m2["alpha"]}, coef_std=coefs)
    # G2
    E24, E25 = H.load(2024), H.load(2025)
    F2 = F.copy()
    F2.loc[test.index, "M1"] = test.M1
    F2.loc[test.index, "M2"] = test.M2
    F2["B0_"] = F2.B0
    res["G2"] = {m: g2_test(F2[F2.season == 2025], m if m != "B0" else "B0_", E24, E25) for m in ("B0", "M1", "M2")}
    # G3
    if g1["M2"]["pass"]:
        res["G3"] = g3_test(F, p, E25, m2)
    else:
        res["G3"] = {"skipped": "M2 did not pass G1"}
    res["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
