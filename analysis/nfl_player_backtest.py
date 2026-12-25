"""
Holdout backtest for backend/nfl_player_model.py (passing / receiving).
Fit on <=2025, evaluate 2026 W2-15 with pre-game state only:
  - team pass attempts, player targets / receptions / rec yds, QB pass yds / TDs (MAE)
  - vs Sleeper projections (receptions, rec yds, pass yds)
  - P(over) vs devigged market main lines (receptions, reception_yds, pass_yds, pass_tds) — Brier + gap buckets
  - P(longest reception >= X) and P(anytime TD, receiving) calibration
Actives = players with offensive snaps that game (snap panel); QB = the game's leading passer.
Run: /Users/joseportillo/anaconda3/envs/betiq/bin/python analysis/nfl_player_backtest.py
"""
import json
import os
import sqlite3
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_player_model as m  # noqa: E402
import nfl_rush_model as nr   # noqa: E402

SEASON = 2026
OUT = os.path.join(ROOT, "data", "nfl_pass")
FULL = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
        "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
        "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
        "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
        "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
        "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
        "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
        "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}


def sleeper_proj(weeks):
    cache = os.path.join(OUT, f"sleeper_proj_{SEASON}.parquet")
    have = pd.read_parquet(cache) if os.path.exists(cache) else pd.DataFrame(columns=["week"])
    rows = [have]
    for w in weeks:
        if w in set(have.week):
            continue
        url = (f"https://api.sleeper.app/projections/nfl/{SEASON}/{w}?season_type=regular"
               "&position%5B%5D=QB&position%5B%5D=WR&position%5B%5D=TE&position%5B%5D=RB")
        d = json.loads(urllib.request.urlopen(url, timeout=60).read())
        rows.append(pd.DataFrame([{"week": w, "team": x.get("team"),
                                   "name": f"{x.get('player', {}).get('first_name', '')} {x.get('player', {}).get('last_name', '')}",
                                   **{f"s_{k}": x["stats"].get(k) for k in ("rec", "rec_yd", "rec_tgt", "pass_yd", "pass_td", "pass_att", "pass_cmp")}}
                                  for x in d]))
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(cache)
    df["nk"] = df.name.map(m._norm)
    return df


def market(mkts):
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
    q = pd.read_sql(f"""SELECT fetched_at, home_team, away_team, bookmaker, market_key, player_name, description, price, point, over_under
                       FROM player_props WHERE sport_key='americanfootball_nfl' AND game_date >= '2026-09-01'
                         AND market_key IN ({','.join('?' * len(mkts))})""", con, params=mkts)
    con.close()
    g = pd.read_parquet(os.path.join(ROOT, "data", "nfl_rush", "games.parquet"))
    g = g[g.season == SEASON]
    g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    q["fetched"] = pd.to_datetime(q.fetched_at, utc=True, format="mixed")
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["nk"] = q.player_name.fillna(q.description).map(m._norm)
    q["home"], q["away"] = q.home_team.map(FULL), q.away_team.map(FULL)
    q = q.merge(g[["game_id", "week", "home_team", "away_team", "kick"]].rename(columns={"home_team": "home", "away_team": "away"}),
                on=["home", "away"], how="inner")
    q = q[q.fetched < q.kick]
    q = q[q.fetched == q.groupby(["game_id", "bookmaker", "market_key"]).fetched.transform("max")]
    atd = q[(q.market_key == "player_anytime_td") & q.side.isin(["yes", "over"])]
    atd = atd.groupby(["game_id", "nk"]).agg(atd_price=("price", "max"), atd_imp=("price", lambda s: float((1 / s).median()))).reset_index()
    q = q[q.market_key != "player_anytime_td"]
    piv = q.pivot_table(index=["game_id", "week", "nk", "market_key", "bookmaker", "point"], columns="side", values="price", aggfunc="first").reset_index()
    piv = piv.dropna(subset=["over", "under"])
    piv["p_mkt"] = (1 / piv.over) / (1 / piv.over + 1 / piv.under)
    piv["d50"] = (piv.p_mkt - 0.5).abs()
    piv = piv.sort_values("d50").groupby(["game_id", "nk", "market_key", "bookmaker"]).head(1)
    agg = piv.groupby(["game_id", "week", "nk", "market_key"]).agg(
        line=("point", "median"), p_mkt=("p_mkt", "mean"), best_over=("over", "max"), best_under=("under", "max"),
        n_books=("bookmaker", "nunique")).reset_index()
    return agg, atd


def asof_fwd(tab, idcol, valcols, ids, keys):
    """pre-game value for (id, key): value at that id's first row with key >= query key (state is unchanged
    in games where the id has no rows); None if no later row."""
    out = {c: np.full(len(ids), np.nan) for c in valcols}
    grp = {k: v.sort_values("k") for k, v in tab.groupby(idcol)}
    for i, (pid, kk) in enumerate(zip(ids, keys)):
        g = grp.get(pid)
        if g is None:
            continue
        j = np.searchsorted(g.k.values, kk, side="left")
        if j < len(g):
            for c in valcols:
                out[c][i] = g[c].values[j]
    return out


def main():
    nr.build(fit_through=SEASON - 1)
    mdl = m.build(fit_through=SEASON - 1)
    c = m._CACHE
    tg, P, t, dg, qbp, qrg, pa = c["tg"], c["P"].copy(), c["t"], c["dg"], c["qbp"], c["qrg"], c["pa"]
    # first-target-of-game table for pre-game receiver efficiency
    ft = t.sort_values(["season", "week", "game_id", "play_id"]).groupby(["receiver_player_id", "game_id"]).first().reset_index()
    ft["k"] = ft.season * 100 + ft.week
    fq = qbp.groupby(["passer_player_id", "game_id"]).first().reset_index()
    fq["k"] = fq.season * 100 + fq.week
    qrg = qrg.copy()
    qrg["k"] = qrg.season * 100 + qrg.week
    name2id = t.assign(nk=t.rname.map(m._norm)).sort_values(["season", "week"]).groupby(["nk", "posteam"]).receiver_player_id.last().to_dict()
    pos_of = c["pos"]
    P["h_n"] = P.groupby("key").cumcount().clip(upper=8)
    T = tg[(tg.season == SEASON) & (tg.week >= 2) & (tg.week <= 15)]
    # previous game's top target (role-change flag)
    tops = P.loc[P.groupby(["game_id", "team"]).tg.idxmax()][["game_id", "team", "key", "season", "week"]].sort_values(["season", "week"])
    tops["prev_top"] = tops.groupby("team").key.shift(1)
    prev_top = dict(zip(zip(tops.game_id, tops.team), tops.prev_top))
    # actuals
    act = t.groupby(["game_id", "posteam", "receiver_player_id"]).agg(a_tg=("one", "sum"), a_rec=("complete_pass", "sum"),
                                                                       a_yds=("ry", "sum"), a_td=("td", "sum")).reset_index()
    lr = t[t.complete_pass == 1].groupby(["game_id", "receiver_player_id"]).ry.max().rename("a_long").reset_index()
    act = act.merge(lr, on=["game_id", "receiver_player_id"], how="left").fillna({"a_long": 0})
    qa = pa[pa.passer_player_id.notna()].groupby(["game_id", "posteam", "passer_player_id"]).agg(
        q_att=("one", "sum"), q_cmp=("complete_pass", "sum"), q_yds=("passing_yards", lambda s: s.fillna(0).sum()),
        q_td=("pass_touchdown", "sum"), q_int=("interception", "sum")).reset_index()
    pool_cache = {}
    rows, qrows, trows = [], [], []
    for i, r in enumerate(T.itertuples()):
        key = r.season * 100 + r.week
        if r.week not in pool_cache:
            tt = t[(t.complete_pass == 1) & ((t.season * 100 + t.week) < key) & (t.season >= SEASON - 1)]
            pool = {pid: x.ry.values.astype(float) for pid, x in tt.groupby("receiver_player_id")}
            for pos, x in t[(t.complete_pass == 1) & (t.season >= SEASON - 3) & ((t.season * 100 + t.week) < key)].groupby("rpos"):
                pool["__" + pos] = x.ry.values.astype(float)
            pool_cache[r.week] = pool
        c["rec_pool"] = pool_cache[r.week]
        pg = P[(P.game_id == r.game_id) & (P.team == r.posteam)]
        if pg.empty:
            continue
        recs = []
        for b in pg.itertuples():
            pos = "RB" if b.position == "FB" else b.position
            pid = name2id.get((b.nk, r.posteam))
            s = b.h_share if b.h_n > 0 else m._POS_PRIOR[pos] * 0.5
            recs.append({"id": pid or b.key, "name": b.player, "pos": pos, "share_raw": s, "nk": b.nk})
        tot = sum(x["share_raw"] for x in recs)
        for x in recs:
            x["share"] = x["share_raw"] / tot * m._TGT_FRAC
        v = asof_fwd(ft, "receiver_player_id", ["p_cr", "p_ypt", "p_td"], [x["id"] for x in recs], [key] * len(recs))
        for j, x in enumerate(recs):
            pr = mdl["lgp"][x["pos"]]
            x["p_cr"] = v["p_cr"][j] if not np.isnan(v["p_cr"][j]) else m._state_val(c["states"]["cr"], x["id"], SEASON, pr["cr"], carry=0.9, w0=30)
            x["p_ypt"] = v["p_ypt"][j] if not np.isnan(v["p_ypt"][j]) else m._state_val(c["states"]["ypt"], x["id"], SEASON, pr["ypt"], carry=0.9, w0=30)
            x["p_td"] = v["p_td"][j] if not np.isnan(v["p_td"][j]) else m._state_val(c["states"]["td"], x["id"], SEASON, pr["td"], carry=0.9, w0=60)
        recs = [x for x in recs if x["share"] >= 0.01]
        qg = qa[(qa.game_id == r.game_id) & (qa.posteam == r.posteam)].sort_values("q_att")
        qb = None
        if len(qg):
            q0 = qg.iloc[-1]
            vq = asof_fwd(fq, "passer_player_id", ["p_int"], [q0.passer_player_id], [key])
            vr = asof_fwd(qrg, "rusher_player_id", ["p_ru"], [q0.passer_player_id], [key])
            qb = {"id": q0.passer_player_id, "name": q0.passer_player_id,
                  "int_rate": (vq["p_int"][0] if not np.isnan(vq["p_int"][0]) else mdl["lg_int"]),
                  "rush_rate": (vr["p_ru"][0] if not np.isnan(vr["p_ru"][0]) else 3.0)}
        d0 = dg[(dg.game_id == r.game_id) & (dg.defteam == r.defteam)]
        feats = {"team_rate": r.team_rate, "opp_allow": r.opp_allow, "exp_margin": r.exp_margin, "total": r.total,
                 "wind_hi": r.wind_hi, "d_cr": float(d0.d_cr.iloc[0]) if len(d0) else mdl["lg_cr"],
                 "d_ypt": float(d0.d_ypt.iloc[0]) if len(d0) else mdl["lg_ypt"],
                 "implied_pts": ((r.total or 44) + r.exp_margin) / 2}
        rc = prev_top.get((r.game_id, r.posteam)) not in set(pg.key)
        sim = m.simulate_pass(feats, recs, qb, k=2000, seed=i, conc=12.0 if rc else 30.0, max_season=SEASON - 1)
        trows.append({"game_id": r.game_id, "team": r.posteam, "pred": sim["team_pass_att"]["mean"], "act": r.att, "base": r.team_rate})
        ag = act[(act.game_id == r.game_id) & (act.posteam == r.posteam)].set_index("receiver_player_id")
        for pl, x in zip(sim["players"], recs):
            a = ag.loc[x["id"]] if x["id"] in ag.index else None
            rows.append({"game_id": r.game_id, "week": r.week, "team": r.posteam, "nk": x["nk"], "pos": x["pos"], "rc": rc,
                         "tg_mean": pl["targets"]["mean"], "rec_mean": pl["receptions"]["mean"], "yds_mean": pl["rec_yds"]["mean"],
                         "a_tg": float(a.a_tg) if a is not None else 0.0, "a_rec": float(a.a_rec) if a is not None else 0.0,
                         "a_yds": float(a.a_yds) if a is not None else 0.0, "a_long": float(a.a_long) if a is not None else 0.0,
                         "a_td": float(a.a_td) if a is not None else 0.0,
                         "_R": pl["_R"], "_Y": pl["_Y"], "_L": pl["_L"], "_TD": pl["_TD"]})
        if qb and "qb" in sim:
            q0 = qg.iloc[-1]
            nm = c["names"].get(q0.passer_player_id, "")
            qrows.append({"game_id": r.game_id, "week": r.week, "team": r.posteam, "nk": m._norm(nm),
                          "yds_mean": sim["qb"]["pass_yds"]["mean"], "td_mean": sim["qb"]["pass_td_mean"],
                          "cmp_mean": sim["qb"]["completions"]["mean"], "a_yds": float(q0.q_yds), "a_td": float(q0.q_td),
                          "a_cmp": float(q0.q_cmp), "a_att": float(q0.q_att), "_Y": sim["qb"]["_Y"], "_TD": sim["qb"]["_TD"]})
    B, Q, TT = pd.DataFrame(rows), pd.DataFrame(qrows), pd.DataFrame(trows)
    print(f"team-games {len(TT)}  receiver-games {len(B)}  QB-games {len(Q)}")
    print(f"TEAM pass att MAE {np.abs(TT.pred - TT.act).mean():.2f} (team-EWMA baseline {np.abs(TT.base - TT.act).mean():.2f}); "
          f"mean pred {TT.pred.mean():.1f} act {TT.act.mean():.1f}")
    for pos, x in B.groupby("pos"):
        print(f"  {pos}: N={len(x)} targets MAE {np.abs(x.tg_mean - x.a_tg).mean():.2f} rec MAE {np.abs(x.rec_mean - x.a_rec).mean():.2f} "
              f"yds MAE {np.abs(x.yds_mean - x.a_yds).mean():.1f} | mean pred rec {x.rec_mean.mean():.2f} act {x.a_rec.mean():.2f}")
    print(f"  role-change team-games: receiver rec MAE {np.abs(B.rec_mean - B.a_rec)[B.rc].mean():.2f} (N={B.rc.sum()})")
    print(f"QB pass yds MAE {np.abs(Q.yds_mean - Q.a_yds).mean():.1f}  mean pred {Q.yds_mean.mean():.0f} act {Q.a_yds.mean():.0f}; "
          f"TD MAE {np.abs(Q.td_mean - Q.a_td).mean():.2f}")
    Bc = B   # unconditional (players with 0 catches have longest = 0); conditioning on a catch biased the check
    for x in (20, 30, 40):
        pr = np.array([(l >= x).mean() for l in Bc._L])
        ac = (Bc.a_long >= x).astype(float)
        print(f"P(longest rec >= {x}): pred {pr.mean():.3f} act {ac.mean():.3f} Brier {((pr - ac) ** 2).mean():.4f} base {((ac.mean() - ac) ** 2).mean():.4f}")
    Bw = B[B.pos.isin(["WR", "TE"])]
    ptd = np.array([(a > 0).mean() for a in Bw._TD])
    ytd = (Bw.a_td > 0).astype(float).values
    print(f"P(rec TD) WR/TE: pred {ptd.mean():.3f} act {ytd.mean():.3f} Brier {((ptd - ytd) ** 2).mean():.4f} base {((ytd.mean() - ytd) ** 2).mean():.4f}")
    # Sleeper
    sp = sleeper_proj(sorted(B.week.unique()))
    J = B.merge(sp[["week", "team", "nk", "s_rec", "s_rec_yd"]], on=["week", "team", "nk"], how="inner").dropna(subset=["s_rec"])
    print(f"vs Sleeper receivers N={len(J)}: rec MAE ours {np.abs(J.rec_mean - J.a_rec).mean():.2f} Sleeper {np.abs(J.s_rec - J.a_rec).mean():.2f} "
          f"blend {np.abs((J.rec_mean + J.s_rec) / 2 - J.a_rec).mean():.2f}; yds ours {np.abs(J.yds_mean - J.a_yds).mean():.1f} "
          f"Sleeper {np.abs(J.s_rec_yd.fillna(0) - J.a_yds).mean():.1f} blend {np.abs((J.yds_mean + J.s_rec_yd.fillna(0)) / 2 - J.a_yds).mean():.1f}")
    JQ = Q.merge(sp[["week", "team", "nk", "s_pass_yd", "s_pass_td"]], on=["week", "team", "nk"], how="inner").dropna(subset=["s_pass_yd"])
    print(f"vs Sleeper QBs N={len(JQ)}: pass yds MAE ours {np.abs(JQ.yds_mean - JQ.a_yds).mean():.1f} Sleeper {np.abs(JQ.s_pass_yd - JQ.a_yds).mean():.1f} "
          f"blend {np.abs((JQ.yds_mean + JQ.s_pass_yd) / 2 - JQ.a_yds).mean():.1f}; TD ours {np.abs(JQ.td_mean - JQ.a_td).mean():.2f} "
          f"Sleeper {np.abs(JQ.s_pass_td - JQ.a_td).mean():.2f}")
    # market
    mk, atd = market(("player_receptions", "player_reception_yds", "player_pass_yds", "player_pass_tds", "player_anytime_td"))
    summary = {}
    for mkey, D, arr, a in (("player_receptions", B, "_R", "a_rec"), ("player_reception_yds", B, "_Y", "a_yds"),
                            ("player_pass_yds", Q, "_Y", "a_yds"), ("player_pass_tds", Q, "_TD", "a_td")):
        X = D.merge(mk[mk.market_key == mkey], on=["game_id", "week", "nk"], how="inner")
        X["p_ours"] = [float((v > l).mean()) for v, l in zip(X[arr], X.line)]
        X["y"] = (X[a] > X.line).astype(float)
        X = X[X[a] != X.line]
        bo, bm = ((X.p_ours - X.y) ** 2).mean(), ((X.p_mkt - X.y) ** 2).mean()
        X["d"] = (X.p_mkt - X.y) ** 2 - (X.p_ours - X.y) ** 2
        gm = X.groupby("game_id").d.mean()
        line = (f"{mkey}: N={len(X)} games={X.game_id.nunique()} Brier ours {bo:.4f} mkt {bm:.4f} "
                f"(diff {gm.mean():+.4f} ± {1.96 * gm.std() / np.sqrt(len(gm)):.4f}) mean p_ours {X.p_ours.mean():.3f} p_mkt {X.p_mkt.mean():.3f} act {X.y.mean():.3f}")
        print(line)
        un_all = ((1 - X.y) * X.best_under - 1).mean()
        print(f"   all UNDERS at best price ROI {un_all:+.3f} | all OVERS {(X.y * X.best_over - 1).mean():+.3f}")
        for thr in (0.05, 0.10):
            ov, un = X[X.p_ours - X.p_mkt >= thr], X[X.p_mkt - X.p_ours >= thr]
            print(f"   gap>={thr:.0%}: OVER n={len(ov)} hit {ov.y.mean():.3f} ROI {(ov.y * ov.best_over - 1).mean():+.3f} | "
                  f"UNDER n={len(un)} hit {1 - un.y.mean():.3f} ROI {((1 - un.y) * un.best_under - 1).mean():+.3f}")
        summary[mkey] = {"n": len(X), "brier_ours": bo, "brier_mkt": bm}
        X.drop(columns=[c_ for c_ in X.columns if c_.startswith("_")]).to_parquet(os.path.join(OUT, f"bt_{mkey}.parquet"))
    A = Bw.merge(atd, on=["game_id", "nk"], how="inner")
    A["p_ours"] = [float((v > 0).mean()) for v in A._TD]
    A["y"] = (A.a_td > 0).astype(float)
    A["p_mkt"] = A.atd_imp / 1.08   # rough vig removal (one-sided market)
    print(f"anytime TD (receiving only, WR/TE) N={len(A)}: Brier ours {((A.p_ours - A.y) ** 2).mean():.4f} mkt~ {((A.p_mkt - A.y) ** 2).mean():.4f} "
          f"mean ours {A.p_ours.mean():.3f} mkt {A.p_mkt.mean():.3f} act {A.y.mean():.3f}")
    with open(os.path.join(OUT, "backtest_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
