"""
NFL-SITUATIONAL Phase 2 — personnel-based "who gets the ball given the situation" usage model.

PRE-REGISTERED GATE (written before any result was seen, 2026-12-28):
  Metric: per player-game MAE of TARGETS (and separately CARRIES), where predicted = share × ACTUAL team pass attempts
  (team RB carries for carries) — isolates the share model.  Actives = players who actually played (offense snaps > 0),
  identical for every method.
  Comparator = current production share models, replicated pre-game:
     targets: nfl_player_model h_share EWMA (snap panel, prior 0.08, alpha 0.3, carry 0.5, w0 1; unseen → _POS_PRIOR),
              renormalised over actives × _TGT_FRAC 0.93
     carries: nfl_rush_model h_share EWMA (prior 0.25, alpha 0.3, carry 0.5, w0 1; unseen → 0.07 rank prior), renormalised
  A. 2025 holdout: personnel model uses participation (2023–24 + 2025 weeks before the game) — in-season participation is
     NOT available live, so A is an upper bound of the personnel approach.
  B. 2026 W2–15 "derived": no 2026 participation; 2025-end team personnel tendencies (shrunk to league, FTN 2026
     n_offense_backfield adjusts 2-back groupings), player personal per-grouping profiles from 2023–25 (any team),
     2026 snap share + 2026 targets/carries per on-field opportunity updated in-season, depth-slot prior for players
     with no 2026 snaps yet.
  PASS (targets) only if personnel model MAE < production MAE in BOTH A and B with the game-clustered bootstrap 95% CI
  of the difference excluding 0.  Carries: same rule, reported separately.  The coverage/package term (player target
  rate vs man/zone and base/nickel/dime × opponent mix) is reported as a separate increment (with vs without), not
  assumed — an earlier defence-matchup test was NULL (OPEN_ITEMS 2026-12-24).
Also reported: 'lined' players (top-3 receivers / top RB by production prior share per team-game).
Outputs: data/nfl_personnel/results.json, data/nfl_personnel/eval_rows.parquet
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "nfl_personnel")
GROUPS = ["11", "12", "21", "13", "22", "10", "oth"]
POS_PRIOR = {"WR": 0.12, "TE": 0.09, "RB": 0.06, "FB": 0.06}
TGT_FRAC = 0.93
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def _norm(s):
    s = (s or "").lower().replace(".", "").replace("'", "")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z ]", "", s).replace(" ", "")


def ew_seq(keys, seasons, num, den, prior, alpha, carry, w0):
    """Pre-game EWMA ratio by key over rows in chronological order (same recursion as production _ew).
    num/den: (n_rows, k) arrays; prior: (n_rows, k) array (prior may vary per row).  Returns (pregame (n,k), state)."""
    n, k = num.shape
    out = np.empty((n, k))
    st = {}
    for i in range(n):
        key, s = keys[i], seasons[i]
        m = st.get(key)
        pr = prior[i]
        if m is None:
            N, D = pr * w0, np.full(k, w0, float)
        else:
            N, D, ls = m
            if ls != s:
                N, D = N * carry + pr * w0 * (1 - carry), D * carry + w0 * (1 - carry)
        out[i] = N / D
        st[key] = (N * (1 - alpha) + num[i], D * (1 - alpha) + den[i], s)
    return out, st


def state_val(st, key, season, prior, carry, w0):
    m = st.get(key)
    if m is None:
        return prior
    N, D, ls = m
    if ls != season:
        N, D = N * carry + prior * w0 * (1 - carry), D * carry + w0 * (1 - carry)
    return N / D


def grouping(s):
    if not isinstance(s, str):
        return "oth"
    c = {}
    for part in s.split(","):
        part = part.strip()
        m = re.match(r"(\d+)\s+(\w+)", part)
        if m:
            c[m.group(2)] = c.get(m.group(2), 0) + int(m.group(1))
    code = f"{c.get('RB', 0) + c.get('FB', 0)}{c.get('TE', 0)}"
    return code if code in GROUPS else "oth"


def dpackage(s):
    if not isinstance(s, str):
        return None
    db = sum(int(m.group(1)) for m in re.finditer(r"(\d+)\s+(CB|FS|SS|DB|S)\b", s))
    return "base" if db <= 4 else ("nickel" if db == 5 else "dime")


# ───────────────────────── data ─────────────────────────
def load():
    p = pd.read_parquet(os.path.join(DATA, "nfl_pass", "pbp.parquet"))
    p = p[(p.season_type == "REG") & p.posteam.notna() & (p.season >= 2021)].copy()
    pl = pd.read_parquet(os.path.join(DATA, "nfl_rush", "players.parquet"))[["gsis_id", "pfr_id", "display_name", "position"]]
    pos = pl.set_index("gsis_id").position.to_dict()
    p["score"] = pd.cut(p.posteam_score - p.defteam_score, [-99, -9, -1, 0, 8, 99],
                        labels=["t9", "t1", "tie", "l1", "l9"]).astype(str)
    dd = np.where(p.down == 1, "1", np.where(p.down == 2, "2", "3"))
    dist = np.where(p.ydstogo <= 3, "s", np.where(p.ydstogo <= 7, "m", "l"))
    p["cell"] = p.score + "|" + dd + np.where(p.down == 1, "", dist)
    p["exp_margin"] = np.where(p.posteam == p.home_team, p.spread_line, -p.spread_line)
    p["sbk"] = pd.cut(p.exp_margin, [-99, -7, -3, 0, 3, 7, 99], labels=list("abcdef")).astype(str)
    # production definitions
    pa = p[(p.pass_attempt == 1) & (p.sack != 1) & (p.two_point_attempt != 1)].copy()
    pa["rpos"] = pa.receiver_player_id.map(pos)
    ru = p[(p.rush_attempt == 1) & (p.qb_scramble != 1) & (p.qb_kneel != 1) & (p.two_point_attempt != 1)
           & p.rusher_player_id.notna()].copy()
    ru["rpos"] = ru.rusher_player_id.map(pos)
    ru = ru[ru.rpos.isin(["RB", "FB"])]
    # participation
    part = pd.concat([pd.read_parquet(os.path.join(DATA, "nfl_scheme", f"part_{y}.parquet"),
                                      columns=["nflverse_game_id", "play_id", "offense_personnel", "offense_players",
                                               "defense_personnel", "defense_man_zone_type"]) for y in (2023, 2024, 2025)])
    part = part.rename(columns={"nflverse_game_id": "game_id"})
    part["grp"] = part.offense_personnel.map(grouping)
    part["pkg"] = part.defense_personnel.map(dpackage)
    part["mz"] = part.defense_man_zone_type.map({"MAN_COVERAGE": "man", "ZONE_COVERAGE": "zone"})
    pa = pa.merge(part[["game_id", "play_id", "grp", "pkg", "mz", "offense_players"]], on=["game_id", "play_id"], how="left")
    ru = ru.merge(part[["game_id", "play_id", "grp", "offense_players"]], on=["game_id", "play_id"], how="left")
    sn = pd.read_parquet(os.path.join(DATA, "nfl_rush", "snaps.parquet"))
    sn = sn[(sn.game_type == "REG") & sn.position.isin(["WR", "TE", "RB", "FB"]) & (sn.offense_snaps > 0)].copy()
    sn = sn.merge(pl[["pfr_id", "gsis_id"]], left_on="pfr_player_id", right_on="pfr_id", how="left")
    sn["nk"] = sn.player.map(_norm)
    return p, pa, ru, sn, pl


# ───────────────────────── production replicas ─────────────────────────
def production_panels(pa, ru, sn, pl):
    names = pl.set_index("gsis_id").display_name.to_dict()
    t = pa[pa.receiver_player_id.notna() & pa.rpos.isin(["WR", "TE", "RB", "FB"])].copy()
    t["nk"] = t.receiver_player_id.map(names).map(_norm)
    tgt = t.groupby(["game_id", "posteam", "nk"]).size().rename("tg").reset_index().rename(columns={"posteam": "team"})
    att = pa.groupby(["game_id", "posteam"]).size().rename("att").reset_index().rename(columns={"posteam": "team"})
    P = sn.merge(tgt, on=["game_id", "team", "nk"], how="left").merge(att, on=["game_id", "team"], how="left")
    P["tg"] = P.tg.fillna(0)
    P = P[P.att > 0].sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    P["share"] = P.tg / P.att
    P["key"] = P.nk + "|" + P.team
    h, _ = ew_seq(P.key.values, P.season.values, P[["share"]].values, np.ones((len(P), 1)),
                  np.full((len(P), 1), 0.08), 0.3, 0.5, 1.0)
    P["h_share"] = h[:, 0]
    P["n_prior"] = P.groupby("key").cumcount()
    P["raw"] = np.where(P.n_prior > 0, P.h_share, P.position.map(POS_PRIOR))
    P["prod_share"] = P.raw / P.groupby(["game_id", "team"]).raw.transform("sum") * TGT_FRAC
    # rush panel
    r = ru.copy()
    r["nk"] = r.rusher_player_id.map(names).map(_norm)
    car = r.groupby(["game_id", "posteam", "nk"]).size().rename("car").reset_index().rename(columns={"posteam": "team"})
    R = sn[sn.position.isin(["RB", "FB"])].merge(car, on=["game_id", "team", "nk"], how="left")
    R["car"] = R.car.fillna(0)
    R["team_car"] = R.groupby(["game_id", "team"]).car.transform("sum")
    R = R[R.team_car > 0].sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    R["share"] = R.car / R.team_car
    R["key"] = R.nk + "|" + R.team
    h, _ = ew_seq(R.key.values, R.season.values, R[["share"]].values, np.ones((len(R), 1)),
                  np.full((len(R), 1), 0.25), 0.3, 0.5, 1.0)
    R["h_share"] = h[:, 0]
    R["n_prior"] = R.groupby("key").cumcount()
    R["raw"] = np.where(R.n_prior > 0, R.h_share, 0.07)
    R["prod_share"] = R.raw / R.groupby(["game_id", "team"]).raw.transform("sum")
    return P, R


# ───────────────────────── personnel components (from participation) ─────────────────────────
def explode_onfield(plays, idcol_target):
    """rows: one per (play, offensive player on field).  idcol_target = receiver/rusher id column."""
    x = plays[plays.offense_players.notna()][["game_id", "play_id", "season", "week", "posteam", "defteam", "grp",
                                              "offense_players", idcol_target] + (["pkg", "mz"] if "pkg" in plays else [])].copy()
    x["pid"] = x.offense_players.str.split(";")
    x = x.explode("pid")
    x["hit"] = (x.pid == x[idcol_target]).astype(int)
    return x.drop(columns=["offense_players"])


def player_game_table(plays, onf, kind, pos):
    """Per (pid, team, game): team plays N_g, on-field O_g, hits H_g per grouping (+ package/man-zone hits & on)."""
    gp = plays[plays.grp.notna()].groupby(["game_id", "posteam", "grp"]).size().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    o = onf[onf.pid.map(pos).isin(["WR", "TE", "RB", "FB"] if kind == "tgt" else ["RB", "FB"])]
    O = o.groupby(["pid", "game_id", "posteam", "grp"]).size().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    H = o[o.hit == 1].groupby(["pid", "game_id", "posteam", "grp"]).size().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    H = H.reindex(O.index, fill_value=0)
    meta = plays.groupby("game_id")[["season", "week"]].first()
    T = O.reset_index()[["pid", "game_id", "posteam"]]
    T = T.join(meta, on="game_id")
    N = gp.reindex(pd.MultiIndex.from_frame(T[["game_id", "posteam"]])).fillna(0).values
    T[[f"N_{g}" for g in GROUPS]] = N
    T[[f"O_{g}" for g in GROUPS]] = O.values
    T[[f"H_{g}" for g in GROUPS]] = H.values
    if kind == "tgt":
        for col, vals in (("pkg", ["base", "nickel", "dime"]), ("mz", ["man", "zone"])):
            oo = o[o[col].notna()]
            Oc = oo.groupby(["pid", "game_id", "posteam", col]).size().unstack(fill_value=0).reindex(columns=vals, fill_value=0)
            Hc = oo[oo.hit == 1].groupby(["pid", "game_id", "posteam", col]).size().unstack(fill_value=0).reindex(columns=vals, fill_value=0)
            Oc = Oc.reindex(O.index, fill_value=0)
            Hc = Hc.reindex(O.index, fill_value=0)
            T[[f"O{col}_{v}" for v in vals]] = Oc.values
            T[[f"H{col}_{v}" for v in vals]] = Hc.values
    return T.sort_values(["season", "week", "game_id"]).reset_index(drop=True)


def league_tables(plays, seasons, pos, kind):
    """League P(g|cell) and P(g); cell mix given spread bucket; league per-position on-field & hit rates by grouping."""
    x = plays[plays.season.isin(seasons) & plays.grp.notna()]
    pg_cell = x.groupby(["cell", "grp"]).size().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    pg_cell = (pg_cell + 1).div((pg_cell + 1).sum(axis=1), axis=0)
    pg = x.grp.value_counts(normalize=True).reindex(GROUPS, fill_value=1e-3)
    y = plays[plays.season.isin(seasons)]
    mix = y.groupby(["sbk", "cell"]).size()
    mix = (mix / mix.groupby(level=0).transform("sum")).rename("w").reset_index()
    return pg_cell, pg, mix


def team_mix_states(plays, upto_order):
    """Team grouping mix (EWMA by game) up to (exclusive) a season*100+week order; returns per-row pregame arrays."""
    x = plays[plays.grp.notna()]
    g = x.groupby(["game_id", "posteam", "grp"]).size().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    meta = x.groupby("game_id")[["season", "week"]].first()
    g = g.reset_index().join(meta, on="game_id").sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    tot = g[GROUPS].sum(axis=1).values[:, None]
    lg = (g[GROUPS].sum() / g[GROUPS].sum().sum()).values
    pre, st = ew_seq(g.posteam.values, g.season.values, g[GROUPS].values, np.repeat(tot, len(GROUPS), axis=1),
                     np.tile(lg, (len(g), 1)), 0.25, 0.6, 60.0)
    g[[f"w_{c}" for c in GROUPS]] = pre
    return g, st, lg


# ───────────────────────── model ─────────────────────────
def player_states(T, pos_of, lg_on, lg_hit, kind):
    """Pre-game per-player (pid|team) on-field rate and hit-rate-when-on-field by grouping, hierarchical shrinkage:
    grouping rate → player pooled rate → league position×grouping rate."""
    pos = T.pid.map(pos_of).replace({"FB": "RB"}).fillna("WR").values
    N = T[[f"N_{g}" for g in GROUPS]].values
    O = T[[f"O_{g}" for g in GROUPS]].values
    H = T[[f"H_{g}" for g in GROUPS]].values
    key_t = (T.pid + "|" + T.posteam).values
    key_p = T.pid.values
    # pooled on-field (team-specific role) and pooled hit rate (personal, any team)
    on_pr = np.array([[lg_on[p].mean()] for p in pos])
    on_pool, _ = ew_seq(key_t, T.season.values, O.sum(1, keepdims=True), N.sum(1, keepdims=True), on_pr, 0.3, 0.5, 20.0)
    hit_pr = np.array([[lg_hit[p].mean()] for p in pos])
    hit_pool, _ = ew_seq(key_p, T.season.values, H.sum(1, keepdims=True), O.sum(1, keepdims=True), hit_pr, 0.1, 0.8, 60.0)
    rel_on = np.array([lg_on[p] / lg_on[p].mean() for p in pos])
    rel_hit = np.array([lg_hit[p] / lg_hit[p].mean() for p in pos])
    on_g, st_on = ew_seq(key_t, T.season.values, O, N, np.clip(on_pool * rel_on, 0, 1), 0.3, 0.5, 15.0)
    hit_g, st_hit = ew_seq(key_p, T.season.values, H, O, hit_pool * rel_hit, 0.1, 0.8, 40.0)
    out = {"on_g": on_g, "hit_g": hit_g, "on_pool": on_pool[:, 0], "hit_pool": hit_pool[:, 0]}
    if kind == "tgt":
        for col, vals in (("pkg", ["base", "nickel", "dime"]), ("mz", ["man", "zone"])):
            Oc = T[[f"O{col}_{v}" for v in vals]].values
            Hc = T[[f"H{col}_{v}" for v in vals]].values
            # multiplier vs player's own pooled rate, shrunk to 1
            r, _ = ew_seq(key_p, T.season.values, Hc, Oc, np.repeat(hit_pool, len(vals), axis=1), 0.1, 0.8, 80.0)
            out[f"mult_{col}"] = r / np.maximum(hit_pool, 1e-6)
    return out, st_on, st_hit


def defense_mix(pa, col, vals):
    x = pa[pa[col].notna()]
    g = x.groupby(["game_id", "defteam", col]).size().unstack(fill_value=0).reindex(columns=vals, fill_value=0)
    meta = x.groupby("game_id")[["season", "week"]].first()
    g = g.reset_index().join(meta, on="game_id").sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    tot = g[vals].sum(axis=1).values[:, None]
    lg = (g[vals].sum() / g[vals].sum().sum()).values
    pre, st = ew_seq(g.defteam.values, g.season.values, g[vals].values, np.repeat(tot, len(vals), axis=1),
                     np.tile(lg, (len(g), 1)), 0.2, 0.5, 100.0)
    g[[f"d_{v}" for v in vals]] = pre
    return g, st, lg


def script_ratio(pg_cell, pg, mix, sbk):
    m = mix[mix.sbk == sbk].set_index("cell").w
    m = m[m.index.isin(pg_cell.index)]
    m = m / m.sum()
    r = (pg_cell.loc[m.index].mul(m.values, axis=0).sum()) / pg
    return r.reindex(GROUPS).fillna(1.0).values


def combine(W, on_g, hit_g, cov=None):
    """expected per-player rate = Σ_g W_g on_g hit_g (× coverage multiplier)."""
    v = (W * on_g * hit_g).sum(axis=1)
    return v * (cov if cov is not None else 1.0)


# ───────────────────────── evaluation helpers ─────────────────────────
def boot_diff(df, col_a, col_b, B=1000, seed=0):
    d = (df[col_a] - df[col_b]).groupby(df.game_id).sum()
    per_game_n = df.groupby("game_id").size()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    dv, nv = d.values, per_game_n.reindex(d.index).values
    bs = dv[idx].sum(1) / nv[idx].sum(1)
    return float(dv.sum() / nv.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def evaluate(E, actual, base, label):
    res = {}
    E = E.copy()
    E["ae_prod"] = (E.pred_prod - E[actual]).abs()
    for m in [c for c in E.columns if c.startswith("pred_") and c != "pred_prod"]:
        E["ae_" + m[5:]] = (E[m] - E[actual]).abs()
    for sub, D in (("all", E), ("lined", E[E.lined])):
        r = {"n": int(len(D)), "games": int(D.game_id.nunique()), "mae_prod": round(float(D.ae_prod.mean()), 4)}
        for m in [c for c in D.columns if c.startswith("ae_") and c != "ae_prod"]:
            diff, ci = boot_diff(D, m, "ae_prod")
            r[f"mae_{m[3:]}"] = round(float(D[m].mean()), 4)
            r[f"diff_{m[3:]}_vs_prod"] = round(diff, 4)
            r[f"ci_{m[3:]}_vs_prod"] = [round(c, 4) for c in ci]
        if "ae_pers" in D and "ae_pers_cov" in D:
            diff, ci = boot_diff(D, "ae_pers_cov", "ae_pers")
            r["cov_increment"] = round(diff, 4)
            r["cov_increment_ci"] = [round(c, 4) for c in ci]
        res[sub] = r
    log(label, json.dumps(res["all"]))
    return res, E


# ───────────────────────── main ─────────────────────────
def main():
    os.makedirs(OUT, exist_ok=True)
    p, pa, ru, sn, pl = load()
    pos_of = pl.set_index("gsis_id").position.to_dict()
    log("loaded", len(pa), "pass plays", len(ru), "RB runs")
    P, R = production_panels(pa, ru, sn, pl)
    log("production panels", len(P), len(R))
    pa_p = pa[pa.season.between(2023, 2025)]
    ru_p = ru[ru.season.between(2023, 2025)]
    onf_pa = explode_onfield(pa_p, "receiver_player_id")
    onf_ru = explode_onfield(ru_p, "rusher_player_id")
    T_tgt = player_game_table(pa_p, onf_pa, "tgt", pos_of)
    T_car = player_game_table(ru_p, onf_ru, "car", pos_of)
    log("player-game tables", len(T_tgt), len(T_car))

    results = {}
    all_rows = []
    for kind, T, plays, Pp, act, base in (("targets", T_tgt, pa, P, "tg", "att"), ("carries", T_car, ru, R, "car", "team_car")):
        plays_p = plays[plays.season.between(2023, 2025)]
        # league position×grouping rates from 2023–24 (A) — used as hierarchical priors
        def lg_rates(seasons):
            x = T[T.season.isin(seasons)]
            ps = x.pid.map(pos_of).replace({"FB": "RB"})
            out_on, out_hit = {}, {}
            for ps_, g in x.groupby(ps):
                N = g[[f"N_{c}" for c in GROUPS]].sum().values + 1
                O = g[[f"O_{c}" for c in GROUPS]].sum().values + 0.3
                H = g[[f"H_{c}" for c in GROUPS]].sum().values + 0.05
                out_on[ps_], out_hit[ps_] = O / N, H / O
            for k in ("WR", "TE", "RB"):
                out_on.setdefault(k, np.full(len(GROUPS), 0.5))
                out_hit.setdefault(k, np.full(len(GROUPS), 0.1))
            return out_on, out_hit
        lg_on, lg_hit = lg_rates([2023, 2024])
        ps_out, st_on, st_hit = player_states(T, pos_of, lg_on, lg_hit, "tgt" if kind == "targets" else "car")
        T2 = T[["pid", "game_id", "posteam", "season", "week"]].copy()
        for j, g in enumerate(GROUPS):
            T2[f"on_{g}"] = ps_out["on_g"][:, j]
            T2[f"hit_{g}"] = ps_out["hit_g"][:, j]
        if kind == "targets":
            T2["m_base"], T2["m_nickel"], T2["m_dime"] = ps_out["mult_pkg"].T
            T2["m_man"], T2["m_zone"] = ps_out["mult_mz"].T
        tm, st_tm, lg_mix = team_mix_states(plays_p, None)
        pg_cell, pg, mix = league_tables(plays_p, [2023, 2024], pos_of, kind)
        dk, st_dk, lg_pkg = defense_mix(pa_p, "pkg", ["base", "nickel", "dime"])
        dm, st_dm, lg_mz = defense_mix(pa_p, "mz", ["man", "zone"])

        # ---------- A: 2025 ----------
        E = Pp[Pp.season == 2025].copy()
        E = E.merge(T2, left_on=["gsis_id", "game_id", "team"], right_on=["pid", "game_id", "posteam"], how="left",
                    suffixes=("", "_t"))
        gm = p.groupby(["game_id", "posteam"]).sbk.first()
        E["sbk"] = [gm.get((g_, t_), "c") for g_, t_ in zip(E.game_id, E.team)]
        tmi = tm.set_index(["game_id", "posteam"])
        W = np.array([tmi.loc[(g_, t_), [f"w_{c}" for c in GROUPS]].values.astype(float) if (g_, t_) in tmi.index
                      else lg_mix for g_, t_ in zip(E.game_id, E.team)])
        SR = {b: script_ratio(pg_cell, pg, mix, b) for b in "abcdef"}
        W = W * np.array([SR.get(b, np.ones(len(GROUPS))) for b in E.sbk])
        W = W / W.sum(1, keepdims=True)
        on = E[[f"on_{c}" for c in GROUPS]].values
        hit = E[[f"hit_{c}" for c in GROUPS]].values
        # players with no participation row for this game (rare) → position league rates
        miss = np.isnan(on).any(1)
        psn = E.position.replace({"FB": "RB"}).values
        on[miss] = np.array([lg_on.get(x, lg_on["WR"]) for x in psn[miss]]) * 0.5
        hit[miss] = np.array([lg_hit.get(x, lg_hit["WR"]) for x in psn[miss]])
        base_rate = combine(W, on, hit)
        E["pers_raw"] = base_rate
        frac = TGT_FRAC if kind == "targets" else 1.0
        E["pred_pers"] = E.pers_raw / E.groupby(["game_id", "team"]).pers_raw.transform("sum") * frac * E[base]
        if kind == "targets":
            opp = p.groupby(["game_id", "posteam"]).defteam.first()
            E["opp"] = [opp.get((g_, t_)) for g_, t_ in zip(E.game_id, E.team)]
            dki = dk.set_index(["game_id", "defteam"])
            dmi = dm.set_index(["game_id", "defteam"])
            pk = np.array([dki.loc[(g_, o_), ["d_base", "d_nickel", "d_dime"]].values.astype(float) if (g_, o_) in dki.index else lg_pkg
                           for g_, o_ in zip(E.game_id, E.opp)])
            mz = np.array([dmi.loc[(g_, o_), ["d_man", "d_zone"]].values.astype(float) if (g_, o_) in dmi.index else lg_mz
                           for g_, o_ in zip(E.game_id, E.opp)])
            mp = E[["m_base", "m_nickel", "m_dime"]].fillna(1.0).values
            mm = E[["m_man", "m_zone"]].fillna(1.0).values
            cov = (pk * mp).sum(1) * (mz * mm).sum(1)
            E["pers_cov_raw"] = base_rate * cov
            E["pred_pers_cov"] = E.pers_cov_raw / E.groupby(["game_id", "team"]).pers_cov_raw.transform("sum") * frac * E[base]
        E["pred_prod"] = E.prod_share * E[base]
        # DIAGNOSTIC ablation (not gated): snap% EWMA × hits per on-field opportunity EWMA, built from the production
        # panel across seasons (carry 0.5) — no participation, no personnel
        Pq = Pp.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
        Pq["k2"] = Pq.gsis_id.astype(str) + "|" + Pq.team
        sp, _ = ew_seq(Pq.k2.values, Pq.season.values, Pq[["offense_pct"]].values, np.ones((len(Pq), 1)),
                       np.full((len(Pq), 1), 0.4), 0.3, 0.5, 1.0)
        Pq["opp_pl"] = Pq.offense_pct * Pq[base]
        lgr = float(Pq[Pq.season <= 2024][act].sum() / Pq[Pq.season <= 2024].opp_pl.sum())
        hr, _ = ew_seq(Pq.gsis_id.astype(str).values, Pq.season.values, Pq[[act]].values.astype(float), Pq[["opp_pl"]].values,
                       np.full((len(Pq), 1), lgr), 0.3, 0.8, 20.0)
        Pq["ablate_raw"] = sp[:, 0] * hr[:, 0]
        E = E.merge(Pq[["game_id", "k2", "ablate_raw"]], left_on=["game_id", E.gsis_id.astype(str) + "|" + E.team],
                    right_on=["game_id", "k2"], how="left")
        E["pred_snaprate"] = E.ablate_raw / E.groupby(["game_id", "team"]).ablate_raw.transform("sum") * frac * E[base]
        rk = E.groupby(["game_id", "team"]).raw.rank(ascending=False, method="first")
        E["lined"] = rk <= (3 if kind == "targets" else 1)
        if kind == "targets":
            E["lined"] &= E.position.isin(["WR", "TE", "RB"])
        resA, EA = evaluate(E, act, base, f"A 2025 {kind}")
        EA["holdout"], EA["kind"] = "A_2025", kind
        all_rows.append(EA[["holdout", "kind", "game_id", "team", "gsis_id", "position", act, "pred_prod", "pred_pers"]
                           + (["pred_pers_cov"] if kind == "targets" else []) + ["lined"]].rename(columns={act: "actual"}))

        # ---------- B: 2026 derived ----------
        # end-of-2025 states, league tables from 2023–25
        lg_on25, lg_hit25 = lg_rates([2023, 2024, 2025])
        pg_cell25, pg25, mix25 = league_tables(plays_p, [2023, 2024, 2025], pos_of, kind)
        mix26 = plays[plays.season.between(2023, 2026)]
        y = mix26[mix26.season.isin([2023, 2024, 2025])]
        E = Pp[(Pp.season == 2026) & (Pp.week <= 15)].copy()     # all 2026 rows feed in-season EWMAs; eval W2–15
        gm26 = p[p.season == 2026].groupby(["game_id", "posteam"]).sbk.first()
        E["sbk"] = [gm26.get((g_, t_), "c") for g_, t_ in zip(E.game_id, E.team)]
        # team mix: 2025-end state shrunk 50% to league; FTN backfield adjustment for 2-back groupings
        ftn = pd.concat([pd.read_parquet(os.path.join(DATA, "nfl_scheme", f"ftn_{yy}.parquet"),
                                         columns=["nflverse_game_id", "nflverse_play_id", "season", "week", "n_offense_backfield"])
                         for yy in (2025, 2026)]).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        ftn = ftn.merge(plays[["game_id", "play_id", "posteam"]], on=["game_id", "play_id"], how="inner")
        ftn["two"] = (ftn.n_offense_backfield >= 2).astype(float)
        fg = ftn.groupby(["game_id", "posteam"]).agg(two=("two", "sum"), n=("two", "size"), season=("season", "first"),
                                                     week=("week", "first")).reset_index().sort_values(["season", "week", "game_id"])
        r25 = fg[fg.season == 2025].groupby("posteam").apply(lambda d: d.two.sum() / d.n.sum()).to_dict()
        f26 = fg[fg.season == 2026].reset_index(drop=True)
        pre, _ = ew_seq(f26.posteam.values, f26.season.values, f26[["two"]].values, f26[["n"]].values,
                        np.array([[r25.get(t_, 0.12)] for t_ in f26.posteam]), 0.3, 1.0, 150.0)
        f26["two26"] = pre[:, 0]
        f26i = f26.set_index(["game_id", "posteam"]).two26
        W = []
        for g_, t_, b in zip(E.game_id, E.team, E.sbk):
            w = state_val(st_tm, t_, 2026, lg_mix, 0.5, 60.0) if t_ in st_tm else lg_mix
            w = 0.5 * np.asarray(w) + 0.5 * lg_mix
            ratio = f26i.get((g_, t_), np.nan) / max(r25.get(t_, 0.12), 1e-3)
            if np.isfinite(ratio):
                ratio = float(np.clip(ratio, 0.5, 2.0))
                w = w.copy()
                for c in ("21", "22"):
                    w[GROUPS.index(c)] *= ratio
            w = w * script_ratio(pg_cell25, pg25, mix25, b)
            W.append(w / w.sum())
        W = np.array(W)
        # player profiles: personal (any team) relative grouping profile + 2026 snap level + 2026 in-season hit level
        Pcols = [c for c in E.columns]
        psn = E.position.replace({"FB": "RB"}).values
        relon, hitg = [], []
        latest_key = {}
        for k_, v_ in st_on.items():
            pid_ = k_.split("|")[0]
            if pid_ not in latest_key or v_[2] >= st_on[latest_key[pid_]][2]:
                latest_key[pid_] = k_
        for pid, team, ps_ in zip(E.gsis_id, E.team, psn):
            ln, lh = lg_on25.get(ps_, lg_on25["WR"]), lg_hit25.get(ps_, lg_hit25["WR"])
            # on-field profile: player's latest team-specific state (any team, most recent) else league position profile
            cand = [k for k in (f"{pid}|{team}",) if k in st_on]
            if not cand and pid in latest_key:
                cand = [latest_key[pid]]
            if cand:
                v = np.asarray(state_val(st_on, cand[0], 2026, ln, 0.5, 15.0), float)
                relon.append(v / max(v.mean(), 1e-6))
            else:
                relon.append(ln / ln.mean())
            hitg.append(np.asarray(state_val(st_hit, pid, 2026, lh, 0.8, 40.0) if pid in st_hit else lh, float))
        relon, hitg = np.array(relon), np.array(hitg)
        # 2026 in-season snap share (pre-game EWMA) and hit level correction
        S = sn[sn.season == 2026].sort_values(["season", "week", "game_id"]).reset_index(drop=True)
        S["key"] = S.gsis_id.astype(str) + "|" + S.team
        # depth-slot snap prior from 2025 (league average offense_pct by position for first appearance)
        pri_pct = sn[sn.season == 2025].groupby("position").offense_pct.median().to_dict()
        # depth-slot prior: 2025 median offense_pct by (position, median depth rank); 2026 player slot from depth_2026
        d25 = pd.read_parquet(os.path.join(DATA, "nfl_rush", "depth_2025.parquet"))
        d26 = pd.read_parquet(os.path.join(DATA, "nfl_rush", "depth_2026.parquet"))
        rk25 = d25.groupby(["gsis_id", "team"]).pos_rank.median().round().rename("rk").reset_index()
        s25 = sn[sn.season == 2025].merge(rk25, on=["gsis_id", "team"], how="left")
        slot_pct = s25.groupby(["position", "rk"]).offense_pct.median().to_dict()
        rk26 = d26.groupby(["gsis_id", "team"]).pos_rank.median().round().to_dict()
        def slot_prior(pid, team, pos_):
            r_ = rk26.get((pid, team))
            return slot_pct.get((pos_, r_), pri_pct.get(pos_, 0.4)) if r_ is not None else pri_pct.get(pos_, 0.4)
        pre, _ = ew_seq(S.key.values, S.season.values, S[["offense_pct"]].values, np.ones((len(S), 1)),
                        np.array([[slot_prior(g_, t_, x)] for g_, t_, x in zip(S.gsis_id, S.team, S.position)]), 0.3, 0.5, 1.0)
        S["snap_pre"] = pre[:, 0]
        snap = S.set_index(["game_id", "key"]).snap_pre
        lvl = np.array([snap.get((g_, f"{pid}|{t_}"), np.nan) for g_, pid, t_ in zip(E.game_id, E.gsis_id, E.team)])
        lvl = np.where(np.isnan(lvl), [slot_prior(g_, t_, x) for g_, t_, x in zip(E.gsis_id, E.team, E.position)], lvl)
        on = relon * lvl[:, None] / np.maximum((W * relon).sum(1, keepdims=True), 1e-6)
        on = np.clip(on, 0, 1)
        # in-season hit level: actual 2026 hits per on-field team play (≈ hits / (snap% × team plays)), EWMA pre-game,
        # prior = model-implied pooled rate; ratio applied to the personal grouping profile
        pooled = (W * on * hitg).sum(1) / np.maximum((W * on).sum(1), 1e-6)
        E["opp_plays"] = E.offense_pct * E[base]
        E["model_pool"] = pooled
        E = E.reset_index(drop=True)
        Es = E.sort_values(["season", "week", "game_id"])
        pre, _ = ew_seq((Es.gsis_id.astype(str) + "|x").values, Es.season.values, Es[[act]].values.astype(float),
                        Es[["opp_plays"]].values, Es[["model_pool"]].values, 0.3, 1.0, 20.0)
        E.loc[Es.index, "hit_lvl"] = pre[:, 0]
        scale = E.hit_lvl.values / np.maximum(pooled, 1e-6)
        rate = (W * on * hitg).sum(1) * scale
        E["pers_raw"] = rate
        E["pred_pers"] = E.pers_raw / E.groupby(["game_id", "team"]).pers_raw.transform("sum") * frac * E[base]
        if kind == "targets":
            opp = p[p.season == 2026].groupby(["game_id", "posteam"]).defteam.first()
            E["opp"] = [opp.get((g_, t_)) for g_, t_ in zip(E.game_id, E.team)]
            pk = np.array([np.asarray(state_val(st_dk, o_, 2026, lg_pkg, 0.5, 100.0), float) for o_ in E.opp])
            mz = np.array([np.asarray(state_val(st_dm, o_, 2026, lg_mz, 0.5, 100.0), float) for o_ in E.opp])
            # player multipliers: last state (from 2023–25) via T2 last row per pid
            last = T2.sort_values(["season", "week"]).groupby("pid").last()
            mp = np.array([[last.at[pid, c] if pid in last.index else 1.0 for c in ("m_base", "m_nickel", "m_dime")] for pid in E.gsis_id])
            mm = np.array([[last.at[pid, c] if pid in last.index else 1.0 for c in ("m_man", "m_zone")] for pid in E.gsis_id])
            cov = (pk * np.nan_to_num(mp, nan=1.0)).sum(1) * (mz * np.nan_to_num(mm, nan=1.0)).sum(1)
            E["pers_cov_raw"] = rate * cov
            E["pred_pers_cov"] = E.pers_cov_raw / E.groupby(["game_id", "team"]).pers_cov_raw.transform("sum") * frac * E[base]
        E["pred_prod"] = E.prod_share * E[base]
        # DIAGNOSTIC ablation (not gated): no personnel structure — pre-game snap% × in-season rate per on-field
        # opportunity (prior = position league rate), same EWMAs as B
        E["snap_pre"] = lvl
        E["ablate_raw"] = E.snap_pre * E.hit_lvl
        E["pred_snaprate"] = E.ablate_raw / E.groupby(["game_id", "team"]).ablate_raw.transform("sum") * frac * E[base]
        rk = E.groupby(["game_id", "team"]).raw.rank(ascending=False, method="first")
        E["lined"] = rk <= (3 if kind == "targets" else 1)
        if kind == "targets":
            E["lined"] &= E.position.isin(["WR", "TE", "RB"])
        E = E[E.week.between(2, 15)]
        resB, EB = evaluate(E, act, base, f"B 2026 {kind}")
        EB["holdout"], EB["kind"] = "B_2026", kind
        all_rows.append(EB[["holdout", "kind", "game_id", "team", "gsis_id", "position", act, "pred_prod", "pred_pers"]
                           + (["pred_pers_cov"] if kind == "targets" else []) + ["lined"]].rename(columns={act: "actual"}))

        def passes(r):
            d, ci = r["all"]["diff_pers_vs_prod"], r["all"]["ci_pers_vs_prod"]
            return d < 0 and ci[1] < 0
        results[kind] = {"A_2025": resA, "B_2026": resB,
                         "verdict": "PASS" if passes(resA) and passes(resB) else "NULL"}
        log(kind, "verdict", results[kind]["verdict"])

    results["runtime_s"] = round(time.time() - T0, 1)
    results["notes"] = [
        "A uses in-season 2025 participation (not available live) → upper bound of the personnel approach.",
        "Production replica: unseen players get _POS_PRIOR base (rank rule rank≤3 WR / ≤1 else ×0.25 not replicated: no "
        "historical depth rank in panel); rush unseen → 0.07.",
        "Actives = players with offense snaps > 0 in the game (oracle), same for every method; predicted = share × actual team volume.",
        "Situation mix: league P(grouping | score×down/distance cell) and cell mix given spread bucket from prior seasons; "
        "spread = nflverse spread_line (closing) as pre-game proxy.",
        "B: no 2026 participation — team mix = 2025-end state shrunk 50% to league, FTN 2026 2-back rate rescales 21/22; "
        "player grouping profile from 2023–25 (latest team state, any team); 2026 snap% EWMA sets on-field level; 2026 "
        "targets(carries) per on-field opportunity EWMA rescales the personal hit profile.",
        "Coverage/package term: player hit-rate multiplier vs base/nickel/dime and man/zone (shrunk), × opponent's EWMA mix.",
    ]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    pd.concat(all_rows).to_parquet(os.path.join(OUT, "eval_rows.parquet"))
    log("done")
    return results


if __name__ == "__main__":
    main()
