"""
nfl_player_model.py — BetIQ's own full-roster NFL player projections (QB / WR / TE / RB receiving),
joined with nfl_rush_model (RB carries / rush yds) into one coherent game simulation.

Per team, per simulated game (same margin draws as nfl_rush_model, so script is shared):
  1. Team pass attempts by quarter: pre-game features (team attempts EWMA, opponent attempts faced, expected
     margin, total, wind) + for Q2–Q4 the score margin entering the quarter (trailing teams throw more).
  2. Target shares: each receiver's EWMA share of team pass attempts on the SNAP panel (zero-target games
     included), renormalised over active receivers to the league targeted fraction (missing players' targets
     are redistributed pro-rata); Dirichlet share noise (wider when last game's top target is out).
  3. Catch rate and yards per target: player EWMA history + defence completion% / yards-per-target allowed
     (coefficients fit on ≤ fit_through seasons).  Per-reception yards drawn from the player's own receptions
     mixed with the positional league pool, shifted to the matchup mean → P(longest ≥ X).
  4. QB: attempts = team attempts; completions / yards / TDs = sums over receivers; INT ~ Binomial(att, rate);
     QB rushing = Poisson(QB rush-att EWMA) with own-pool yards.
  5. TDs: receiver TD/target and RB rush TD/carry EWMA, scaled by the team's implied points.

Tested and NOT used (no out-of-sample gain, see OPEN_ITEMS null-results 2026-12-24): receiver man-vs-zone
splits × defence man rate, QB vs-blitz split × defence blitz rate, defence blitz rate, defence yards allowed
by position, defence target mix by position, defence nickel/dime rate, defence light-box rate.  These are
returned as descriptive opponent scheme profiles only.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading

import numpy as np
import pandas as pd

import nfl_rush_model as nr
from nfl_rush_model import _ew, _state_val, _norm, _ols, _summ, _q_design

logger = logging.getLogger(__name__)

_ROOT = nr._ROOT
_DIR = os.path.join(_ROOT, "data", "nfl_pass")
_SCHEME = os.path.join(_ROOT, "data", "nfl_scheme")
_U = nr._U
_CACHE: dict = {}
_LOCK = threading.Lock()
_STATUS: dict = {"state": "idle"}
_PBP_COLS = ['game_id', 'play_id', 'season', 'week', 'season_type', 'posteam', 'defteam', 'home_team', 'away_team',
             'qtr', 'posteam_score', 'defteam_score', 'game_seconds_remaining', 'play_type', 'pass_attempt', 'sack',
             'qb_scramble', 'qb_dropback', 'qb_spike', 'passer_player_id', 'passer_player_name', 'receiver_player_id',
             'receiver_player_name', 'complete_pass', 'receiving_yards', 'passing_yards', 'air_yards',
             'yards_after_catch', 'pass_touchdown', 'interception', 'two_point_attempt', 'cpoe', 'rusher_player_id',
             'rusher_player_name', 'rushing_yards', 'rush_attempt', 'qb_kneel', 'rush_touchdown', 'td_player_id',
             'spread_line', 'total_line', 'roof', 'wind', 'temp', 'yardline_100', 'down', 'ydstogo']
_POS_PRIOR = {"WR": 0.12, "TE": 0.09, "RB": 0.06}
_TGT_FRAC = 0.93          # share of pass attempts with a credited target (league ~0.93)
_LG_PTS = 22.5
# Precipitation effects per team-game, conditional on market spread/total, team/opp EWMAs, wind (OLS, game-clustered,
# 2021-26 REG weeks 3+, 166 rain / 22 snow outdoor team-games, nflverse observed weather text).
# Applied as forecast precipitation probability x effect (observed-weather fit; forecast is what we serve).
RAIN = {"att": -1.55, "car": +1.21, "cr": -0.040, "ypt": -0.60}      # all p<0.025
SNOW = {"att": -3.76, "car": +1.01, "cr": -0.041, "ypt": -0.34}      # att p=0.008; others n.s. (N=22)
VALIDATION = ("2026 holdout (fit<=2025, W2-15, 416 team-games): receptions MAE 1.25 vs Sleeper 1.19, rec yds 16.7 vs 15.9, "
              "QB pass yds 54.8 vs 54.8 (blend 54.2); team pass att MAE 6.17 vs 6.69 baseline. P(over) vs market: Brier WORSE on "
              "receptions (0.260 vs 0.245), rec yds (0.265 vs 0.250), pass yds (0.259 vs 0.250), pass TDs (0.238 vs 0.236) - not a betting signal")


# ───────────────────────── data ─────────────────────────
def refresh_data(seasons=None) -> dict:
    import io
    import urllib.request
    import pyarrow.parquet as pq
    os.makedirs(_DIR, exist_ok=True)
    os.makedirs(_SCHEME, exist_ok=True)
    cur = nr._current_season()
    seasons = seasons or list(range(2021, cur + 1))
    fr = []
    for y in seasons:
        f = pq.ParquetFile(io.BytesIO(urllib.request.urlopen(f"{_U}pbp/play_by_play_{y}.parquet", timeout=300).read()))
        fr.append(f.read(columns=[c for c in _PBP_COLS if c in f.schema.names]).to_pandas())
    pd.concat(fr, ignore_index=True).to_parquet(os.path.join(_DIR, "pbp.parquet"))
    for y in seasons[-4:]:
        for kind, url in (("ftn", f"{_U}ftn_charting/ftn_charting_{y}.parquet"),
                          ("part", f"{_U}pbp_participation/pbp_participation_{y}.parquet")):
            try:
                pd.read_parquet(url).to_parquet(os.path.join(_SCHEME, f"{kind}_{y}.parquet"))
            except Exception as e:   # participation (coverage) is published with a lag; FTN weekly
                logger.warning("nfl_player: %s %s unavailable: %s", kind, y, e)
                print(f"[nfl_player] WARNING {kind} {y} unavailable: {e}")
    _CACHE.clear()
    return {"seasons": seasons}


# ───────────────────────── build ─────────────────────────
def build(fit_through: int | None = None) -> dict:
    cur = nr._current_season()
    fit_through = fit_through if fit_through is not None else cur - 1
    p = pd.read_parquet(os.path.join(_DIR, "pbp.parquet"))
    p = p[(p.season_type == "REG") & p.posteam.notna()].sort_values(["season", "week", "game_id", "play_id"])
    pl = pd.read_parquet(os.path.join(nr._DIR, "players.parquet"))[["gsis_id", "display_name", "position"]]
    pa = p[(p.pass_attempt == 1) & (p.sack != 1) & (p.two_point_attempt != 1)].copy()
    pa = pa.merge(pl.rename(columns={"gsis_id": "receiver_player_id", "position": "rpos", "display_name": "rname"}),
                  on="receiver_player_id", how="left")
    pa["ry"] = pa.receiving_yards.fillna(0.0)
    pa["one"] = 1.0
    pa["td"] = ((pa.pass_touchdown == 1) & (pa.td_player_id == pa.receiver_player_id)).astype(float)

    # ---- team-game pass attempts by quarter ----
    g = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), home=("home_team", "first"),
                                 away=("away_team", "first"), spread=("spread_line", "first"),
                                 total=("total_line", "first"), roof=("roof", "first"), wind=("wind", "first")).reset_index()
    tg = pd.concat([g.assign(posteam=g.home, defteam=g.away, home_f=1), g.assign(posteam=g.away, defteam=g.home, home_f=0)])
    q = pa.groupby(["game_id", "posteam", "qtr"]).size().unstack(fill_value=0).reindex(columns=[1, 2, 3, 4], fill_value=0)
    q.columns = ["q1", "q2", "q3", "q4"]
    tg = tg.merge(q.reset_index(), on=["game_id", "posteam"], how="left").fillna({"q1": 0, "q2": 0, "q3": 0, "q4": 0})
    tg["att"] = tg[["q1", "q2", "q3", "q4"]].sum(axis=1)
    tg["exp_margin"] = np.where(tg.home_f == 1, tg.spread, -tg.spread)
    tg["wind_hi"] = ((tg.wind.fillna(0) >= 15) & tg.roof.isin(["outdoors", "open"])).astype(int)
    tg = tg.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    tg["one"] = 1.0
    lg_att = float(tg[tg.season <= fit_through].att.mean())
    tg["team_rate"], st_team = _ew(tg, "posteam", "att", "one", lg_att, alpha=0.25, w0=1.0)
    tg["opp_allow"], st_opp = _ew(tg, "defteam", "att", "one", lg_att, alpha=0.25, w0=1.0)
    L = nr._CACHE.get("L") if nr._CACHE.get("model", {}).get("fit_through") == fit_through else None
    if L is None:
        nr.build(fit_through)
        L = nr._CACHE["L"]
    stq = L[["game_id", "posteam", "qtr", "m"]]
    Lp = tg.melt(id_vars=["game_id", "season", "posteam", "exp_margin", "total", "team_rate", "opp_allow", "wind_hi"],
                 value_vars=["q1", "q2", "q3", "q4"], var_name="q", value_name="att_q")
    Lp["qtr"] = Lp.q.str[1].astype(int)
    Lp = Lp.merge(stq, on=["game_id", "posteam", "qtr"], how="left")
    Lp["m"] = Lp.m.fillna(0)
    Lf = Lp[Lp.season <= fit_through]
    qmodels = {}
    for qq in (1, 2, 3, 4):
        a = Lf[Lf.qtr == qq]
        X = _q_design(a.team_rate.values, a.opp_allow.values, a.exp_margin.values, a.total.values,
                      a.wind_hi.values, a.m.values, qq)
        beta, sd = _ols(X, a.att_q.values.astype(float))
        qmodels[qq] = {"beta": beta.tolist(), "sd": sd}

    # ---- receiver efficiency ----
    t = pa[pa.receiver_player_id.notna() & pa.rpos.isin(["WR", "TE", "RB", "FB"])].copy().reset_index(drop=True)
    t["rpos"] = t.rpos.replace({"FB": "RB"})
    lgp = {pos: {"cr": float(x.complete_pass.mean()), "ypt": float(x.ry.mean()), "td": float(x.td.mean())}
           for pos, x in t[t.season <= fit_through].groupby("rpos")}
    t["p_cr"], t["p_ypt"], t["p_td"] = np.nan, np.nan, np.nan
    st_cr, st_ypt, st_td = {}, {}, {}
    for pos, pr in lgp.items():
        m = t.rpos == pos
        sub = t[m].reset_index()
        a1, s1 = _ew(sub, "receiver_player_id", "complete_pass", "one", pr["cr"], alpha=0.02, carry=0.9, w0=30)
        a2, s2 = _ew(sub, "receiver_player_id", "ry", "one", pr["ypt"], alpha=0.02, carry=0.9, w0=30)
        a3, s3 = _ew(sub, "receiver_player_id", "td", "one", pr["td"], alpha=0.02, carry=0.9, w0=60)
        t.loc[sub["index"], "p_cr"], t.loc[sub["index"], "p_ypt"], t.loc[sub["index"], "p_td"] = a1, a2, a3
        st_cr.update(s1); st_ypt.update(s2); st_td.update(s3)
    lg_cr, lg_ypt = float(t[t.season <= fit_through].complete_pass.mean()), float(t[t.season <= fit_through].ry.mean())
    dg = t.groupby(["game_id", "season", "week", "defteam"]).agg(c=("complete_pass", "sum"), y=("ry", "sum"),
                                                                  n=("one", "sum")).reset_index()
    dg = dg.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    dg["d_cr"], st_dcr = _ew(dg, "defteam", "c", "n", lg_cr, alpha=0.1, carry=0.5, w0=150)
    dg["d_ypt"], st_dypt = _ew(dg, "defteam", "y", "n", lg_ypt, alpha=0.1, carry=0.5, w0=150)
    t = t.merge(dg[["game_id", "defteam", "d_cr", "d_ypt"]], on=["game_id", "defteam"], how="left")
    rg = t.groupby(["game_id", "season", "receiver_player_id", "rpos"]).agg(
        n=("one", "sum"), c=("complete_pass", "sum"), y=("ry", "sum"), p_cr=("p_cr", "first"),
        p_ypt=("p_ypt", "first"), d_cr=("d_cr", "first"), d_ypt=("d_ypt", "first")).reset_index()
    f = rg[(rg.season <= fit_through) & (rg.n >= 3)]
    cb, csd = _ols(np.column_stack([np.ones(len(f)), f.p_cr, f.d_cr]), (f.c / f.n).values, w=f.n.values)
    yb, ysd = _ols(np.column_stack([np.ones(len(f)), f.p_ypt, f.d_ypt]), (f.y / f.n).values, w=f.n.values)

    # ---- QB interceptions / QB rushing ----
    qbp = pa[pa.passer_player_id.notna()].copy().reset_index(drop=True)
    lg_int = float(qbp[qbp.season <= fit_through].interception.mean())
    qbp["interception"] = qbp.interception.fillna(0)
    qbp["p_int"], st_int = _ew(qbp, "passer_player_id", "interception", "one", lg_int, alpha=0.005, carry=0.9, w0=300)
    di = qbp.groupby(["game_id", "season", "week", "defteam"]).agg(i=("interception", "sum"), n=("one", "sum")).reset_index()
    di = di.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    di["d_int"], st_dint = _ew(di, "defteam", "i", "n", lg_int, alpha=0.08, carry=0.5, w0=400)
    qr = p[(p.rush_attempt == 1) & (p.qb_kneel != 1) & (p.two_point_attempt != 1)].merge(
        pl.rename(columns={"gsis_id": "rusher_player_id"}), on="rusher_player_id", how="left")
    qr = qr[qr.position == "QB"]
    qrg = qr.groupby(["game_id", "season", "week", "rusher_player_id"]).agg(n=("rush_attempt", "size"),
                                                                           td=("rush_touchdown", "sum")).reset_index()
    qrg = qrg.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    qrg["one"] = 1.0
    qrg["p_ru"], st_qbru = _ew(qrg, "rusher_player_id", "n", "one", 3.0, alpha=0.2, carry=0.6, w0=2.0)
    qb_pool = {pid: x.rushing_yards.values.astype(float) for pid, x in qr[qr.season >= qr.season.max() - 1].groupby("rusher_player_id")}
    qb_pool["__league__"] = qr[qr.season >= qr.season.max() - 2].rushing_yards.values.astype(float)

    # ---- RB rush TD rate (per carry) ----
    rtd = p[(p.rush_attempt == 1) & (p.qb_scramble != 1) & (p.qb_kneel != 1) & (p.two_point_attempt != 1)
            & p.rusher_player_id.isin(nr._CACHE["r"].rusher_player_id.unique())].copy().reset_index(drop=True)
    rtd["one"] = 1.0
    rtd["rush_touchdown"] = rtd.rush_touchdown.fillna(0)
    lg_rtd = float(rtd[rtd.season <= fit_through].rush_touchdown.mean())
    rtd["p_rtd"], st_rtd = _ew(rtd, "rusher_player_id", "rush_touchdown", "one", lg_rtd, alpha=0.01, carry=0.8, w0=150)

    # ---- target-share snap panel (WR/TE/RB, zero-target games included) ----
    sn = pd.read_parquet(os.path.join(nr._DIR, "snaps.parquet"))
    sn = sn[(sn.game_type == "REG") & sn.position.isin(["WR", "TE", "RB", "FB"]) & (sn.offense_snaps > 0)].copy()
    sn["nk"] = sn.player.map(_norm)
    tgt = t.groupby(["game_id", "posteam", "rname"]).size().rename("tg").reset_index()
    tgt["nk"] = tgt.rname.map(_norm)
    att = tg[["game_id", "posteam", "att"]].rename(columns={"posteam": "team"})
    P = sn.merge(tgt.rename(columns={"posteam": "team"})[["game_id", "team", "nk", "tg"]], on=["game_id", "team", "nk"], how="left")
    P["tg"] = P.tg.fillna(0)
    P = P.merge(att, on=["game_id", "team"], how="left")
    P = P[P.att > 0].copy()
    P["share"] = P.tg / P.att
    P = P.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    P["one"] = 1.0
    P["key"] = P.nk + "|" + P.team
    P["h_share"], st_share = _ew(P, "key", "share", "one", 0.08, alpha=0.3, carry=0.5, w0=1.0)
    st_n = P.groupby("key").size().clip(upper=8).to_dict()
    # Snap% × targets-per-on-field-opportunity (validated 2026-12-28: beats h_share on targets MAE in 2024
    # [untouched, pre-registered] −0.031 [−0.039,−0.024], 2025 −0.031, 2026 −0.035; analysis/nfl_snaprate_2024_check.py).
    # snap EWMA keyed player|team (role on THIS team); rate EWMA keyed player (carries across teams → additions).
    P["opp_pl"] = P.offense_pct.fillna(0) * P.att
    lg_srate = float(P[P.season <= fit_through].tg.sum() / max(P[P.season <= fit_through].opp_pl.sum(), 1e-9))
    P["h_snap"], st_snap = _ew(P, "key", "offense_pct", "one", 0.4, alpha=0.3, carry=0.5, w0=1.0)
    P["h_srate"], st_srate = _ew(P, "nk", "tg", "opp_pl", lg_srate, alpha=0.3, carry=0.8, w0=20.0)

    rec_pool = {}
    tt = t[(t.complete_pass == 1)]
    for pid, x in tt[tt.season >= tt.season.max() - 1].groupby("receiver_player_id"):
        rec_pool[pid] = x.ry.values.astype(float)
    for pos, x in tt[tt.season >= tt.season.max() - 2].groupby("rpos"):
        rec_pool["__" + pos] = x.ry.values.astype(float)

    model = {"fit_through": fit_through, "lg_att": lg_att, "qmodels": qmodels, "lgp": lgp, "lg_cr": lg_cr,
             "lg_ypt": lg_ypt, "cr_beta": cb.tolist(), "cr_sd": csd, "ypt_beta": yb.tolist(), "ypt_sd": ysd,
             "lg_int": lg_int, "lg_rtd": lg_rtd, "n_train_team_games": int((tg.season <= fit_through).sum())}
    states = {"team": st_team, "opp": st_opp, "cr": st_cr, "ypt": st_ypt, "td": st_td, "d_cr": st_dcr,
              "d_ypt": st_dypt, "int": st_int, "d_int": st_dint, "qb_ru": st_qbru, "rtd": st_rtd,
              "share": st_share, "share_n": st_n, "snap": st_snap, "srate": st_srate, "lg_srate": lg_srate}
    _CACHE.update({"model": model, "states": states, "tg": tg, "P": P, "t": t, "rec_pool": rec_pool, "dg": dg,
                   "qbp": qbp[["game_id", "season", "week", "posteam", "passer_player_id", "p_int"]], "di": di, "qrg": qrg,
                   "rtd": rtd[["game_id", "season", "week", "rusher_player_id", "p_rtd"]], "pa": pa,
                   "qb_pool": qb_pool, "names": pl.set_index("gsis_id").display_name.to_dict(),
                   "pos": pl.set_index("gsis_id").position.to_dict()})
    with open(os.path.join(_DIR, "model.json"), "w") as fh:
        json.dump(model, fh, indent=1, default=float)
    return model


def _ensure():
    if "model" not in _CACHE:
        with _LOCK:
            if "model" not in _CACHE:
                build()
    nr._ensure()
    return _CACHE


# ───────────────────────── rosters ─────────────────────────
def active_receivers(team: str, season: int, week: int) -> tuple[list[dict], dict | None, list[str]]:
    """Active WR/TE/RB (depth chart minus Out/IR/Doubtful + recent target-getters) and QB1."""
    c = _ensure()
    notes = []
    dep = pd.read_parquet(os.path.join(nr._DIR, f"depth_{season}.parquet"))
    dep = dep[(dep.team == team) & dep.pos_abb.isin(["WR", "TE", "RB", "QB"])].copy()
    dep["dt"] = pd.to_datetime(dep.dt, utc=True)
    dep = dep[dep.dt == dep.dt.max()].sort_values(["pos_abb", "pos_rank"]).drop_duplicates("player_name")
    inj = nr._injuries()
    bad = {"Out", "IR", "Doubtful", "PUP", "Suspended", "NFI"}
    t = c["t"]
    recent = t[(t.posteam == team) & (t.season == season) & (t.week < week)]
    wks = sorted(recent.week.unique())[-3:]
    rc = recent[recent.week.isin(wks)].groupby("receiver_player_id").size().to_dict()
    qb = None
    out, seen = [], set(dep.gsis_id)
    for pos in ("QB", "WR", "TE", "RB"):
        rank = 0
        for _, d in dep[dep.pos_abb == pos].iterrows():
            st = nr._inj_status(inj, d.player_name, team)
            if st in bad:
                if pos != "QB" or qb is None:
                    notes.append(f"{d.player_name} {pos} ({st}) excluded")
                continue
            if st:
                notes.append(f"{d.player_name} {pos} listed {st}")
            rank += 1
            if pos == "QB":
                if qb is None:
                    qb = {"id": d.gsis_id, "name": d.player_name, "status": st}
                    if int(d.pos_rank) > 1:
                        notes.append(f"QB1 is depth #{int(d.pos_rank)} ({d.player_name}) — starter out")
                continue
            out.append({"id": d.gsis_id, "name": d.player_name, "pos": pos, "rank": rank, "status": st,
                        "recent_tg": rc.get(d.gsis_id, 0)})
    for pid, n in rc.items():
        if pid in seen or n < 2:
            continue
        nm = c["names"].get(pid, pid)
        pos = c["pos"].get(pid, "WR")
        pos = "RB" if pos == "FB" else pos
        if pos not in ("WR", "TE", "RB"):
            continue
        st = nr._inj_status(inj, nm, team)
        if st in bad:
            notes.append(f"{nm} ({st}) excluded")
            continue
        out.append({"id": pid, "name": nm, "pos": pos, "rank": 9, "status": st, "recent_tg": n})
        notes.append(f"{nm} not on ESPN depth chart — {n} targets last {len(wks)} wks, included")
    return out, qb, notes


def _target_shares(recs: list[dict], season: int, team: str) -> tuple[list[dict], bool]:
    c = _ensure()
    st = c["states"]
    P = c["P"]
    for r in recs:
        key = _norm(r["name"]) + "|" + team
        n = int(st["share_n"].get(key, 0))
        if n and key in st.get("snap", {}):
            # validated term: snap% (this team) × targets per on-field team attempt (player, any team)
            snap = _state_val(st["snap"], key, season, 0.4, carry=0.5, w0=1.0)
            rate = _state_val(st["srate"], _norm(r["name"]), season, st["lg_srate"], carry=0.8, w0=20.0)
            hs = snap * rate
            r["snap_pct"], r["tgt_per_snap_opp"] = round(snap, 3), round(rate, 3)
        elif n:
            hs = _state_val(st["share"], key, season, 0.08, carry=0.5, w0=1.0)
        else:
            base = _POS_PRIOR[r["pos"]]
            hs = base if r["rank"] <= (3 if r["pos"] == "WR" else 1) else base * 0.25
        r.update(hist_share=round(hs, 3) if n else None, hist_n=n, share_raw=hs)
    tot = sum(r["share_raw"] for r in recs) or 1.0
    for r in recs:
        r["share"] = r["share_raw"] / tot * _TGT_FRAC
    last = P[P.team == team].sort_values(["season", "week"])
    last = last[last.game_id == last.game_id.iloc[-1]] if len(last) else last
    top = last.sort_values("tg").key.iloc[-1] if len(last) else None
    role_change = top is not None and top not in {_norm(r["name"]) + "|" + team for r in recs}
    return recs, role_change


# ───────────────────────── simulation ─────────────────────────
def simulate_pass(feats: dict, recs: list[dict], qb: dict | None, k: int, seed: int, conc: float = 30.0,
                  max_season: int | None = None) -> dict:
    """Team pass attempts by quarter + per-receiver targets/rec/yds/TD + QB line.  Uses the SAME margin draws as
    nfl_rush_model.simulate_team for this seed (first rng call), so rushing and passing share the game script."""
    c = _ensure()
    mdl = c["model"]
    rng = np.random.default_rng(seed)
    ms, _ = nr.margin_samples(feats["exp_margin"], feats.get("total"), k, rng, max_season)
    rng = np.random.default_rng(seed + 7919)
    qatt = np.zeros((k, 4))
    for qq in (1, 2, 3, 4):
        qm = mdl["qmodels"].get(qq) or mdl["qmodels"][str(qq)]
        m = np.zeros(k) if qq == 1 else ms[:, qq - 2]
        X = _q_design(np.full(k, feats["team_rate"]), np.full(k, feats["opp_allow"]), np.full(k, feats["exp_margin"]),
                      np.full(k, feats["total"] or 44.0), np.full(k, feats.get("wind_hi", 0)), m, qq)
        qatt[:, qq - 1] = np.clip(np.round(rng.normal(X @ np.array(qm["beta"]) + feats.get("wx", {}).get("att", 0) / 4,
                                                      qm["sd"])), 0, None)
    A = qatt.sum(axis=1).astype(int)
    out = {"team_pass_att": _summ(A), "team_q_att": qatt.mean(axis=0).round(2).tolist(), "players": [], "_A": A}
    if not recs:
        return out
    sh = np.array([r["share"] for r in recs])
    S = rng.dirichlet(np.maximum(np.append(sh, 1 - sh.sum()) * conc, 0.05), size=k)
    T = np.zeros((k, len(recs)), dtype=int)
    rem, remp = A.copy(), np.ones(k)
    for j in range(len(recs)):
        pj = np.clip(S[:, j] / np.maximum(remp, 1e-9), 0, 1)
        T[:, j] = rng.binomial(rem, pj)
        rem -= T[:, j]
        remp -= S[:, j]
    cb, yb = np.array(mdl["cr_beta"]), np.array(mdl["ypt_beta"])
    qshare = qatt / np.maximum(A[:, None], 1)
    team_scale = feats["implied_pts"] / _LG_PTS if feats.get("implied_pts") else 1.0
    tot_c, tot_y, tot_td = np.zeros(k), np.zeros(k), np.zeros(k)
    for j, r in enumerate(recs):
        wx = feats.get("wx", {})
        cr = float(np.clip(cb[0] + cb[1] * r["p_cr"] + cb[2] * feats["d_cr"] + wx.get("cr", 0), 0.25, 0.92))
        ypt = float(max(yb[0] + yb[1] * r["p_ypt"] + yb[2] * feats["d_ypt"] + wx.get("ypt", 0), 2.0))
        ypr = ypt / cr
        Rj = rng.binomial(T[:, j], cr)
        own = c["rec_pool"].get(r["id"], np.array([]))
        lgpool = c["rec_pool"]["__" + r["pos"]]
        wown = len(own) / (len(own) + 80.0)
        cmax = max(int(Rj.max()), 1)
        use_own = (rng.random((k, cmax)) < wown) & (len(own) > 0)
        d_own = own[rng.integers(0, len(own), (k, cmax))] if len(own) else np.zeros((k, cmax))
        draws = np.where(use_own, d_own, lgpool[rng.integers(0, len(lgpool), (k, cmax))])
        base = wown * (own.mean() if len(own) else lgpool.mean()) + (1 - wown) * lgpool.mean()
        draws = draws * (ypr / max(base, 1.0))      # multiplicative shift keeps yards ≥ min and long tail scaled
        mask = np.arange(cmax)[None, :] < Rj[:, None]
        Y = np.where(mask, draws, 0).sum(axis=1)
        Lg = np.where(Rj > 0, np.where(mask, draws, -99).max(axis=1), 0)
        ptd = min(r["p_td"] / max(cr, 0.3) * team_scale, 0.5)     # TD per reception
        TD = rng.binomial(Rj, ptd)
        tot_c += Rj; tot_y += Y; tot_td += TD
        out["players"].append({
            "id": r["id"], "name": r["name"], "pos": r["pos"], "status": r.get("status"),
            "share": round(float(r["share"]), 3), "hist_share": r.get("hist_share"), "hist_n": r.get("hist_n"),
            "snap_pct": r.get("snap_pct"), "tgt_per_snap_opp": r.get("tgt_per_snap_opp"),
            "targets": _summ(T[:, j]), "receptions": _summ(Rj), "rec_yds": _summ(Y), "longest_rec": _summ(Lg),
            "rec_td_mean": round(float(TD.mean()), 3),
            "catch_rate": round(cr, 3), "ypt": round(ypt, 2), "p_cr_hist": round(r["p_cr"], 3),
            "p_ypt_hist": round(r["p_ypt"], 2), "own_rec_n": int(len(own)),
            "targets_by_q": (qshare * T[:, j][:, None]).mean(axis=0).round(2).tolist(),
            "rec_yds_by_q": (qshare * Y[:, None]).mean(axis=0).round(1).tolist(),
            "_T": T[:, j], "_R": Rj, "_Y": Y, "_L": Lg, "_TD": TD})
    if qb:
        ints = rng.binomial(A, float(np.clip(qb["int_rate"], 0.005, 0.06)))
        qn = rng.poisson(qb["rush_rate"], k)
        own = c["qb_pool"].get(qb["id"], np.array([]))
        pool = own if len(own) >= 40 else np.concatenate([own, c["qb_pool"]["__league__"]])
        nmax = max(int(qn.max()), 1)
        dr = pool[rng.integers(0, len(pool), (k, nmax))]
        QY = np.where(np.arange(nmax)[None, :] < qn[:, None], dr, 0).sum(axis=1)
        out["qb"] = {"id": qb["id"], "name": qb["name"], "status": qb.get("status"),
                     "pass_att": _summ(A), "completions": _summ(tot_c), "pass_yds": _summ(tot_y),
                     "pass_td": _summ(tot_td), "pass_td_mean": round(float(tot_td.mean()), 2),
                     "ints_mean": round(float(ints.mean()), 2), "rush_att": _summ(qn), "rush_yds": _summ(QY),
                     "pass_yds_by_q": (qshare * tot_y[:, None]).mean(axis=0).round(1).tolist(),
                     "int_rate": round(qb["int_rate"], 4), "rush_rate": round(qb["rush_rate"], 2),
                     "_A": A, "_C": tot_c, "_Y": tot_y, "_TD": tot_td, "_I": ints, "_RA": qn, "_RY": QY}
    return out


def scheme_profile(defteam: str, season: int) -> dict:
    """Descriptive opponent defensive profile (NOT used in projections — tested null)."""
    ck = ("scheme", defteam, season)
    if ck in _CACHE:
        return _CACHE[ck]
    out = _scheme_profile(defteam, season)
    _CACHE[ck] = out
    return out


def _scheme_profile(defteam: str, season: int) -> dict:
    out = {}
    try:
        f = pd.read_parquet(os.path.join(_SCHEME, f"ftn_{season}.parquet"))
        pb = pd.read_parquet(os.path.join(_DIR, "pbp.parquet"), columns=["game_id", "play_id", "defteam", "pass_attempt", "rush_attempt", "sack", "qb_scramble"])
        f = f.merge(pb, left_on=["nflverse_game_id", "nflverse_play_id"], right_on=["game_id", "play_id"])
        f = f[f.defteam.notna()]
        dbk = f[(f.pass_attempt == 1) | (f.sack == 1)]
        ru = f[(f.rush_attempt == 1) & (f.qb_scramble != 1)]
        me, lgd = dbk[dbk.defteam == defteam], dbk
        out.update(blitz_rate=round(float((me.n_blitzers >= 1).mean()), 3), blitz_lg=round(float((lgd.n_blitzers >= 1).mean()), 3),
                   avg_rushers=round(float(me.n_pass_rushers.mean()), 2),
                   light_box_vs_run=round(float((ru[ru.defteam == defteam].n_defense_box <= 6).mean()), 3),
                   light_box_lg=round(float((ru.n_defense_box <= 6).mean()), 3), ftn_season=season)
    except Exception as e:
        logger.warning("nfl_player: FTN scheme profile failed: %s", e)
    for y in (season, season - 1):
        fp = os.path.join(_SCHEME, f"part_{y}.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pt = pd.read_parquet(fp)
            pb = pd.read_parquet(os.path.join(_DIR, "pbp.parquet"), columns=["game_id", "play_id", "defteam", "pass_attempt"])
            pt = pt.merge(pb, left_on=["nflverse_game_id", "play_id"], right_on=["game_id", "play_id"])
            pt = pt[(pt.pass_attempt == 1) & pt.defense_coverage_type.notna()]
            me = pt[pt.defteam == defteam]
            cov = me.defense_coverage_type.value_counts(normalize=True).head(5).round(3).to_dict()
            ndb = me.defense_personnel.map(lambda s: sum(int(k) for k, p_ in re.findall(r"(\d+) (\w+)", s or "")
                                                         if p_ in ("CB", "FS", "SS", "S", "DB")) if isinstance(s, str) else np.nan)
            out.update(coverage_season=y, man_rate=round(float((me.defense_man_zone_type == "MAN_COVERAGE").mean()), 3),
                       man_lg=round(float((pt.defense_man_zone_type == "MAN_COVERAGE").mean()), 3), coverage_mix=cov,
                       nickel_plus_rate=round(float((ndb >= 5).mean()), 3), dime_rate=round(float((ndb >= 6).mean()), 3))
            break
        except Exception as e:
            logger.warning("nfl_player: coverage profile %s failed: %s", y, e)
    return out


def weather_shift(precip_prob: float | None, temp_f: float | None) -> dict:
    """Expected precipitation effect = P(precip) x effect; snow coefficients when temp <= 34F."""
    if not precip_prob:
        return {}
    # Always percent (Open-Meteo precipitation_probability 0–100).  The old "≤1 means fraction" branch read a
    # 1% forecast as 100% and applied the full rain/snow effect (bug found 2026-12-25).
    p = max(0.0, min(1.0, float(precip_prob) / 100.0))
    eff = SNOW if (temp_f is not None and temp_f <= 34) else RAIN
    return {k_: round(v * p, 3) for k_, v in eff.items()} | {"p": round(p, 2), "kind": "snow" if eff is SNOW else "rain"}


def project_game(home: str, away: str, spread: float, total: float | None, season: int, week: int,
                 wind_mph: float | None = None, k: int = 6000, with_scheme: bool = True,
                 precip_prob: float | None = None, temp_f: float | None = None) -> dict:
    """Full game: rush model + pass model per team, shared game-script draws. spread = expected HOME margin."""
    c = _ensure()
    st, mdl = c["states"], c["model"]
    wx = weather_shift(precip_prob, temp_f)
    rush = nr.project_game(home, away, spread, total, season, week, wind_mph=wind_mph, k=k,
                           rain_car_q=wx.get("car", 0.0) / 4)
    res = {"home": home, "away": away, "spread_home": spread, "total": total, "season": season, "week": week,
           "fit_through": mdl["fit_through"], "teams": {}, "weather_shift": wx}
    for team, opp, em in ((home, away, spread), (away, home, -spread)):
        seed = sum(map(ord, team)) * 100 + week       # == nfl_rush_model seed → same margin draws
        implied = ((total or 44.0) + em) / 2
        feats = {"team_rate": _state_val(st["team"], team, season, mdl["lg_att"], w0=1.0),
                 "opp_allow": _state_val(st["opp"], opp, season, mdl["lg_att"], w0=1.0),
                 "exp_margin": em, "total": total, "wind_hi": int((wind_mph or 0) >= 15),
                 "d_cr": _state_val(st["d_cr"], opp, season, mdl["lg_cr"], carry=0.5, w0=150),
                 "d_ypt": _state_val(st["d_ypt"], opp, season, mdl["lg_ypt"], carry=0.5, w0=150),
                 "implied_pts": implied, "wx": wx}
        recs, qb, notes = active_receivers(team, season, week)
        recs, role_change = _target_shares(recs, season, team)
        if role_change:
            notes.append("last game's top target is out → targets redistributed, wider share uncertainty")
        for r in recs:
            pr = mdl["lgp"][r["pos"]]
            r["p_cr"] = _state_val(st["cr"], r["id"], season, pr["cr"], carry=0.9, w0=30)
            r["p_ypt"] = _state_val(st["ypt"], r["id"], season, pr["ypt"], carry=0.9, w0=30)
            r["p_td"] = _state_val(st["td"], r["id"], season, pr["td"], carry=0.9, w0=60)
        recs = [r for r in recs if r["share"] >= 0.01]
        if qb:
            qb["int_rate"] = (_state_val(st["int"], qb["id"], season, mdl["lg_int"], carry=0.9, w0=300) *
                              _state_val(st["d_int"], opp, season, mdl["lg_int"], carry=0.5, w0=400) / mdl["lg_int"])
            qb["rush_rate"] = _state_val(st["qb_ru"], qb["id"], season, 3.0, carry=0.6, w0=2.0)
        ps = simulate_pass(feats, recs, qb, k, seed, conc=12.0 if role_change else 30.0)
        rt = rush["teams"][team]
        # RB rush TDs + merge receiving into RB rows
        rec_by = {_norm(p_["name"]): p_ for p_ in ps["players"]}
        rng = np.random.default_rng(seed + 31)
        for rb in rt["players"]:
            rtd = _state_val(st["rtd"], rb["id"], season, mdl["lg_rtd"], carry=0.8, w0=150) * implied / _LG_PTS
            rb["_RTD"] = rng.binomial(rb["_C"], min(rtd, 0.3))
            rb["rush_td_mean"] = round(float(rb["_RTD"].mean()), 3)
            pr_ = rec_by.get(_norm(rb["name"]))
            if pr_:
                pr_["rush"] = rb
        for p_ in ps["players"]:
            rb = p_.get("rush")
            tdsum = p_["_TD"] + (rb["_RTD"] if rb else 0)
            p_["p_anytime_td"] = round(float((tdsum > 0).mean()), 3)
            if rb:
                p_["_RRY"] = rb["_Y"] + p_["_Y"]
                p_["rush_rec_yds"] = _summ(p_["_RRY"])
        res["teams"][team] = {
            "opp": opp, "exp_margin": em, "implied_pts": round(implied, 1),
            "features": {k_: (round(float(v), 3) if isinstance(v, (int, float)) else v) for k_, v in feats.items()},
            "league": {"cr": round(mdl["lg_cr"], 3), "ypt": round(mdl["lg_ypt"], 2), "att": round(mdl["lg_att"], 1)},
            "notes": notes + rt["notes"], "pass": ps, "rush": rt,
            "scheme_vs": scheme_profile(opp, season) if with_scheme else None}
    return res


# ───────────────────────── market + ladders ─────────────────────────
_MKTS = ("player_pass_yds", "player_pass_tds", "player_receptions", "player_reception_yds", "player_rush_yds",
         "player_rush_attempts", "player_anytime_td", "player_rush_reception_yds", "player_pass_attempts",
         "player_pass_completions", "player_pass_interceptions", "player_reception_longest", "player_rush_longest")


def market_lines(home: str, away: str) -> dict:
    """Latest main line per player × market (median across books of the most-balanced point) + no-vig P(over)."""
    import sqlite3
    from nfl_quarters import _FULL
    inv = {v: k for k, v in _FULL.items()}
    inv["LA"] = inv["LAR"]   # nflverse 'LA' vs nfl_quarters 'LAR' — Rams games had NO market lines before (2026-12-28)
    con = sqlite3.connect(f"file:{os.path.join(_ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
    try:
        q = pd.read_sql(f"""SELECT fetched_at, bookmaker, market_key, player_name, description, price, point, over_under
                           FROM player_props WHERE sport_key='americanfootball_nfl' AND game_date >= date('now','-2 day')
                             AND home_team=? AND away_team=?
                             AND market_key IN ({','.join('?' * len(_MKTS))})""",
                        con, params=(inv.get(home, home), inv.get(away, away), *_MKTS))
    finally:
        con.close()
    if q.empty:
        return {}
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["nk"] = q.player_name.fillna(q.description).map(_norm)
    q = q[q.fetched_at == q.groupby(["bookmaker", "market_key"]).fetched_at.transform("max")]
    out: dict = {"_fetched_at": str(q.fetched_at.max())}
    atd = q[q.market_key == "player_anytime_td"]
    for nk, g in atd[atd.side.isin(["yes", "over"])].groupby("nk"):
        out.setdefault(nk, {})["anytime_td_price"] = float(g.price.max())
        out[nk]["anytime_td_p_imp"] = round(float((1 / g.price).median()), 3)
    q = q[q.market_key != "player_anytime_td"]
    pv = q.pivot_table(index=["nk", "market_key", "bookmaker", "point"], columns="side", values="price", aggfunc="first").reset_index()
    if not {"over", "under"} <= set(pv.columns):
        return out
    pv = pv.dropna(subset=["over", "under"])
    pv["p"] = (1 / pv.over) / (1 / pv.over + 1 / pv.under)
    pv["d"] = (pv.p - 0.5).abs()
    pv = pv.sort_values("d").groupby(["nk", "market_key", "bookmaker"]).head(1)
    for (nk, mk), g in pv.groupby(["nk", "market_key"]):
        key = mk.replace("player_", "")
        out.setdefault(nk, {})[key] = float(g.point.median())
        out[nk][key + "_p_mkt"] = round(float(g.p.mean()), 3)
        out[nk][key + "_best_over"] = float(g.over.max())
        out[nk][key + "_best_under"] = float(g.under.max())
    return out


def _po(a, line):
    return round(float((np.asarray(a) > line).mean()), 3)


def attach_lines(res: dict, lines: dict) -> dict:
    """Per player: our P(over) at the market main line next to the market's no-vig P(over), and ladders."""
    for t in res["teams"].values():
        ps = t["pass"]
        for p_ in ps["players"]:
            ln = lines.get(_norm(p_["name"]), {})
            p_["ladder"] = {"rec_ge": {x: _po(p_["_R"], x - 0.5) for x in (2, 3, 4, 5, 6, 7, 8)},
                            "yds_ge": {x: _po(p_["_Y"], x - 0.5) for x in (20, 30, 40, 50, 60, 70, 80, 100)},
                            "long_ge": {x: _po(p_["_L"], x - 0.5) for x in (15, 20, 25, 30, 40)}}
            mk = {}
            for key, arr in (("receptions", "_R"), ("reception_yds", "_Y"), ("rush_reception_yds", "_RRY")):
                if key in ln and arr in p_:
                    mk[key] = {"line": ln[key], "ours": _po(p_[arr], ln[key]), "mkt": ln.get(key + "_p_mkt"),
                               "best_over": ln.get(key + "_best_over"), "best_under": ln.get(key + "_best_under")}
            if "anytime_td_price" in ln:
                mk["anytime_td"] = {"ours": p_["p_anytime_td"], "mkt_implied_vig": ln["anytime_td_p_imp"],
                                    "best": ln["anytime_td_price"]}
            p_["market"] = mk
        qb = ps.get("qb")
        if qb:
            ln = lines.get(_norm(qb["name"]), {})
            mk = {}
            for key, arr in (("pass_yds", "_Y"), ("pass_tds", "_TD"), ("pass_attempts", "_A"), ("pass_completions", "_C"),
                             ("pass_interceptions", "_I"), ("rush_yds", "_RY"), ("rush_attempts", "_RA")):
                if key in ln:
                    mk[key] = {"line": ln[key], "ours": _po(qb[arr], ln[key]), "mkt": ln.get(key + "_p_mkt"),
                               "best_over": ln.get(key + "_best_over"), "best_under": ln.get(key + "_best_under")}
            qb["market"] = mk
            qb["ladder"] = {"pass_yds_ge": {x: _po(qb["_Y"], x - 0.5) for x in (150, 175, 200, 225, 250, 275, 300)},
                            "pass_td_ge": {x: _po(qb["_TD"], x - 0.5) for x in (1, 2, 3)}}
        nr.ladder({"teams": {"x": t["rush"]}}, {k_: {kk.replace("rush_attempts", "rush_attempts"): vv for kk, vv in v.items()}
                                               for k_, v in lines.items() if isinstance(v, dict)})
    return res


def _clean(o, path="", bad=None):
    """Replace NaN/inf with None (JSON-safe) and record where they occurred."""
    if isinstance(o, dict):
        return {k: _clean(v, f"{path}.{k}", bad) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, f"{path}[{i}]", bad) for i, v in enumerate(o)]
    if isinstance(o, (float, np.floating)) and not np.isfinite(o):
        if bad is not None:
            bad.append(path)
        return None
    return o


def strip(res: dict) -> dict:
    for t in res["teams"].values():
        t["pass"].pop("_A", None)
        for p_ in t["pass"]["players"]:
            p_.pop("rush", None)
            for kk in [x for x in p_ if x.startswith("_")]:
                p_.pop(kk)
        if t["pass"].get("qb"):
            for kk in [x for x in t["pass"]["qb"] if x.startswith("_")]:
                t["pass"]["qb"].pop(kk)
        for p_ in t["rush"]["players"]:
            for kk in [x for x in p_ if x.startswith("_")]:
                p_.pop(kk)
    bad: list = []
    res = _clean(res, "", bad)
    if bad:
        logger.warning("nfl_player: non-finite values nulled in %s@%s: %s", res.get("away"), res.get("home"), bad[:10])
        res["nan_fields"] = bad[:20]
    return res


def start_rebuild(refresh: bool = True):
    def _run():
        _STATUS.update(state="running", started=pd.Timestamp.utcnow().isoformat())
        try:
            if refresh:
                nr.refresh_data()
                refresh_data()
            nr.build()
            m = build()
            _STATUS.update(state="done", finished=pd.Timestamp.utcnow().isoformat(), fit_through=m["fit_through"])
        except Exception as e:
            logger.exception("nfl_player rebuild failed")
            print(f"[nfl_player] ERROR rebuild failed: {e}")
            _STATUS.update(state="error", error=str(e))
    threading.Thread(target=_run, daemon=True).start()
    return _STATUS


# ───────────────────────── weekly rebuild (scheduler) ─────────────────────────
def _pbp_max_week(path: str, season: int) -> int:
    try:
        d = pd.read_parquet(path, columns=["season", "week", "season_type"])
        d = d[(d.season == season) & (d.season_type == "REG")]
        return int(d.week.max()) if len(d) else 0
    except Exception as e:
        logger.warning("nfl_player: cannot read %s: %s", path, e)
        return 0


def weekly_rebuild() -> dict:
    """Refresh nflverse data and rebuild nfl_quarters → nfl_rush_model → nfl_player_model (synchronous).
    Called by the scheduler Tue/Wed.  Returns weeks before/after so the caller can alert when the
    data did not advance."""
    import nfl_quarters as nq
    season = nr._current_season()
    pbp = os.path.join(_DIR, "pbp.parquet")
    before = _pbp_max_week(pbp, season)
    out = {"season": season, "week_before": before, "steps": {}}
    t0 = pd.Timestamp.utcnow()
    nq.build_tables()
    nq._CACHE.clear()
    out["steps"]["quarters"] = "ok"
    nr.refresh_data()
    nr.build()
    out["steps"]["rush"] = "ok"
    refresh_data()
    m = build()
    out["steps"]["player"] = "ok"
    out["week_after"] = _pbp_max_week(pbp, season)
    out["fit_through"] = m["fit_through"]
    out["seconds"] = round((pd.Timestamp.utcnow() - t0).total_seconds())
    _STATUS.update(state="done", finished=pd.Timestamp.utcnow().isoformat(), last_weekly=out)
    return out
