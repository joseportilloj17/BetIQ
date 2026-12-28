"""
Player × defensive coverage / package tendency term, INCREMENTAL on the production target-share base
(snap% × targets per on-field opportunity, live in backend/nfl_player_model.py since 7d4c315).

PRE-REGISTERED GATE (written before any result was seen, 2026-12-28):
  Term: per-player multiplier m_c = (targets per on-field snap vs c) / (player's overall targets per on-field snap),
        c ∈ {man, zone} and package {base, nickel, dime} (nflverse participation 2023–25).  Empirical-Bayes shrink
        toward 1: log m_c ← λ · n_c/(n_c + k) · log m_c_raw  (n_c = on-field snaps vs c).  k = ∞ or λ = 0 ⇒ neutral.
        Game multiplier = [Σ_c P(opp plays c) m_c]_man/zone × [Σ_p P(opp plays p) m_p]_package; opponent mix = pre-game
        EWMA (shrunk to league).  Applied to the base raw share, renormalised within team-game × 0.93 × actual team
        pass attempts.  Players with no coverage history → multiplier 1.
  Tuning: k ∈ {25,50,100,200,400,800,∞}, λ ∈ {0,.25,.5,.75,1} chosen ONLY on 2023 → 2024 (2024 W2–18 holdout,
        multipliers from 2023 + 2024 prior weeks).  Frozen thereafter.
  Holdouts: (A) 2025 W2–18 — multipliers from 2023–24 + 2025 prior weeks, opponent mix from 2025 prior weeks;
            (B) 2026 W2–15 derived — multipliers from 2023–25 totals, opponent mix = end-of-2025 EWMA state (NO 2026
            participation exists — approximation).
  Metric: targets MAE per player-game (actives = players with offense snaps > 0, same for all).
  PASS only if base+coverage MAE < base MAE in BOTH A and B with the game-clustered bootstrap 95% CI of the difference
  excluding 0.  If the CV optimum is k = ∞ or λ = 0, the data says 'no signal' → NULL by construction.
  Also reported: man/zone-only and package-only variants (same frozen k, λ), lined players (top-3 by base share).
Output: data/nfl_personnel/coverage_shrunk.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nfl_personnel_usage as U  # noqa: E402

OUT = os.path.join(U.DATA, "nfl_personnel", "coverage_shrunk.json")
KS = [25, 50, 100, 200, 400, 800, np.inf]
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
MZ, PK = ["man", "zone"], ["base", "nickel", "dime"]
A_SMOOTH = 5.0   # pseudo-snaps at the player's overall rate (avoid log 0)


def base_panel(pa, ru, sn, pl):
    P, _ = U.production_panels(pa, ru, sn, pl)
    P = P.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    P["k2"] = P.gsis_id.astype(str) + "|" + P.team
    sp, _ = U.ew_seq(P.k2.values, P.season.values, P[["offense_pct"]].values, np.ones((len(P), 1)),
                     np.full((len(P), 1), 0.4), 0.3, 0.5, 1.0)
    P["opp_pl"] = P.offense_pct * P.att
    lgr = float(P[P.season <= 2022].tg.sum() / P[P.season <= 2022].opp_pl.sum())
    hr, _ = U.ew_seq(P.gsis_id.astype(str).values, P.season.values, P[["tg"]].values.astype(float), P[["opp_pl"]].values,
                     np.full((len(P), 1), lgr), 0.3, 0.8, 20.0)
    P["base_raw"] = sp[:, 0] * hr[:, 0]
    return P


def player_cov_counts(pa):
    """Per (pid, game): on-field snaps and targets vs each man/zone and package value (pass plays, 2023–25)."""
    x = pa[pa.offense_players.notna() & pa.season.between(2023, 2025)][
        ["game_id", "season", "week", "offense_players", "receiver_player_id", "mz", "pkg"]].copy()
    x["pid"] = x.offense_players.str.split(";")
    x = x.explode("pid")
    x["hit"] = (x.pid == x.receiver_player_id).astype(int)
    cols = {}
    for col, vals in (("mz", MZ), ("pkg", PK)):
        y = x[x[col].notna()]
        O = y.groupby(["pid", "game_id", col]).size().unstack(fill_value=0).reindex(columns=vals, fill_value=0)
        H = y[y.hit == 1].groupby(["pid", "game_id", col]).size().unstack(fill_value=0).reindex(columns=vals, fill_value=0)
        H = H.reindex(O.index, fill_value=0)
        cols[col] = (O.add_prefix(f"O_"), H.add_prefix(f"H_"))
    T = pd.concat([cols["mz"][0], cols["mz"][1], cols["pkg"][0], cols["pkg"][1]], axis=1).fillna(0).reset_index()
    meta = x.groupby("game_id")[["season", "week"]].first()
    T = T.join(meta, on="game_id").sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    return T


def pregame_cum(T, seasons_from=2023):
    """Pre-game cumulative counts per pid (strictly earlier games), all participation seasons ≥ seasons_from."""
    T = T[T.season >= seasons_from].copy()
    num = [c for c in T.columns if c.startswith(("O_", "H_"))]
    C = T.groupby("pid")[num].cumsum() - T[num]
    C[["pid", "game_id"]] = T[["pid", "game_id"]]
    return C, num


def multipliers(row_counts, k, lam):
    """row_counts: DataFrame with O_*/H_* cumulative columns → (mz mult (n,2), pkg mult (n,3))."""
    out = {}
    for name, vals in (("mz", MZ), ("pkg", PK)):
        O = row_counts[[f"O_{v}" for v in vals]].values.astype(float)
        H = row_counts[[f"H_{v}" for v in vals]].values.astype(float)
        Ot, Ht = O.sum(1, keepdims=True), H.sum(1, keepdims=True)
        overall = np.where(Ot > 0, (Ht + 0.5) / (Ot + 5.0), np.nan)
        rate_c = (H + A_SMOOTH * overall) / (O + A_SMOOTH)
        with np.errstate(divide="ignore", invalid="ignore"):
            lm = np.log(rate_c / overall)
        w = O / (O + k) if np.isfinite(k) else np.zeros_like(O)
        lm = np.nan_to_num(lam * w * lm)
        out[name] = np.exp(lm)
    return out["mz"], out["pkg"]


def game_mult(mz_m, pk_m, mixmz, mixpk, which):
    a = (mixmz * mz_m).sum(1) if which in ("both", "mz") else 1.0
    b = (mixpk * pk_m).sum(1) if which in ("both", "pkg") else 1.0
    return a * b


def build_eval(P, season, wk_max, C, cnum, mixmz, mixpk, opp):
    E = P[(P.season == season) & (P.week >= 2) & (P.week <= wk_max)].copy()
    E["opp"] = [opp.get((g, t)) for g, t in zip(E.game_id, E.team)]
    E = E.merge(C, left_on=["gsis_id", "game_id"], right_on=["pid", "game_id"], how="left")
    E[cnum] = E[cnum].fillna(0)
    E["mixmz"] = [mixmz(g, o) for g, o in zip(E.game_id, E.opp)]
    E["mixpk"] = [mixpk(g, o) for g, o in zip(E.game_id, E.opp)]
    rk = E.groupby(["game_id", "team"]).base_raw.rank(ascending=False, method="first")
    E["lined"] = (rk <= 3) & E.position.isin(["WR", "TE", "RB"])
    return E


def score(E, k, lam, which="both"):
    mz_m, pk_m = multipliers(E, k, lam)
    gm = game_mult(mz_m, pk_m, np.vstack(E.mixmz.values), np.vstack(E.mixpk.values), which)
    raw = E.base_raw.values * gm
    tot = pd.Series(raw).groupby([E.game_id.values, E.team.values]).transform("sum").values
    return raw / tot * U.TGT_FRAC * E.att.values


def main():
    p, pa, ru, sn, pl = U.load()
    P = base_panel(pa, ru, sn, pl)
    U.log("base panel", len(P))
    T = player_cov_counts(pa)
    U.log("coverage counts", len(T))
    pa_p = pa[pa.season.between(2023, 2025)]
    dmz, st_mz, lg_mz = U.defense_mix(pa_p, "mz", MZ)
    dpk, st_pk, lg_pk = U.defense_mix(pa_p, "pkg", PK)
    dmzi = dmz.set_index(["game_id", "defteam"])[[f"d_{v}" for v in MZ]]
    dpki = dpk.set_index(["game_id", "defteam"])[[f"d_{v}" for v in PK]]
    opp = p.groupby(["game_id", "posteam"]).defteam.first().to_dict()

    def mix_pre(tbl, lg):
        def f(g, o):
            return tbl.loc[(g, o)].values.astype(float) if (g, o) in tbl.index else lg
        return f

    def mix_end(st, lg):
        def f(g, o):
            v = U.state_val(st, o, 2026, lg, 0.5, 100.0) if o in st else lg
            return np.asarray(v, float)
        return f

    C, cnum = pregame_cum(T)
    # ---- CV: 2023 → 2024 ----
    Ecv = build_eval(P, 2024, 18, C, cnum, mix_pre(dmzi, lg_mz), mix_pre(dpki, lg_pk), opp)
    y = Ecv.tg.values
    base_cv = np.abs(Ecv.base_raw / Ecv.groupby(["game_id", "team"]).base_raw.transform("sum") * U.TGT_FRAC * Ecv.att - y).mean()
    grid = []
    for k in KS:
        for lam in LAMS:
            mae = float(np.abs(score(Ecv, k, lam) - y).mean())
            grid.append({"k": None if not np.isfinite(k) else k, "lam": lam, "mae": round(mae, 5)})
    best = min(grid, key=lambda g: (g["mae"], -(g["k"] or 1e9), g["lam"]))
    k_star = np.inf if best["k"] is None else best["k"]
    lam_star = best["lam"]
    no_signal = (not np.isfinite(k_star)) or lam_star == 0.0
    U.log(f"CV 2024: base {base_cv:.4f}; best k={best['k']} λ={lam_star} mae={best['mae']} (no_signal={no_signal})")

    # ---- holdouts ----
    EA = build_eval(P, 2025, 18, C, cnum, mix_pre(dmzi, lg_mz), mix_pre(dpki, lg_pk), opp)
    Ctot = T.groupby("pid")[cnum].sum().reset_index()
    Ctot["game_id"] = None
    EB = P[(P.season == 2026) & (P.week >= 2) & (P.week <= 15)].copy()
    EB["opp"] = [opp.get((g, t)) for g, t in zip(EB.game_id, EB.team)]
    EB = EB.merge(Ctot.drop(columns="game_id"), left_on="gsis_id", right_on="pid", how="left")
    EB[cnum] = EB[cnum].fillna(0)
    fmz, fpk = mix_end(st_mz, lg_mz), mix_end(st_pk, lg_pk)
    EB["mixmz"] = [fmz(g, o) for g, o in zip(EB.game_id, EB.opp)]
    EB["mixpk"] = [fpk(g, o) for g, o in zip(EB.game_id, EB.opp)]
    rk = EB.groupby(["game_id", "team"]).base_raw.rank(ascending=False, method="first")
    EB["lined"] = (rk <= 3) & EB.position.isin(["WR", "TE", "RB"])

    res = {"gate": "PASS iff base+coverage < base in BOTH A (2025) and B (2026 W2–15 derived), game-clustered 95% CI excl 0",
           "cv_2024": {"base_mae": round(float(base_cv), 5), "grid": grid, "k": best["k"], "lam": lam_star,
                       "no_signal": no_signal},
           "holdouts": {}}
    passes = []
    for name, E in (("A_2025", EA), ("B_2026_derived", EB)):
        E = E.copy()
        E["pred_base"] = E.base_raw / E.groupby(["game_id", "team"]).base_raw.transform("sum") * U.TGT_FRAC * E.att
        for which in ("both", "mz", "pkg"):
            E[f"pred_{which}"] = score(E, k_star, lam_star, which)
        E["ae_base"] = (E.pred_base - E.tg).abs()
        out = {}
        for sub, D in (("all", E), ("lined", E[E.lined])):
            r = {"n": int(len(D)), "games": int(D.game_id.nunique()), "mae_base": round(float(D.ae_base.mean()), 4)}
            for which in ("both", "mz", "pkg"):
                D = D.assign(**{f"ae_{which}": (D[f"pred_{which}"] - D.tg).abs()})
                diff, ci = U.boot_diff(D, f"ae_{which}", "ae_base", B=2000)
                r[f"mae_{which}"] = round(float(D[f"ae_{which}"].mean()), 4)
                r[f"diff_{which}"] = round(diff, 4)
                r[f"ci_{which}"] = [round(c, 4) for c in ci]
            out[sub] = r
        res["holdouts"][name] = out
        passes.append(out["all"]["ci_both"][1] < 0)
        U.log(name, json.dumps(out["all"]))
    res["verdict"] = "PASS" if (all(passes) and not no_signal) else "NULL"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=float)
    U.log("verdict", res["verdict"])


if __name__ == "__main__":
    main()
