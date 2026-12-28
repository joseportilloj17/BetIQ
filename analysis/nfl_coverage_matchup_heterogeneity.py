"""
Matchup-level (not average) test of player × coverage tendencies — user question 2026-12-28.
1. Reliability: player's man-vs-zone target-rate split in season s vs s+1 (and odd/even weeks within season).
2. Upper bound with ORACLE coverage: for each player-game, residual = actual targets − on-field pass snaps × player's
   prior-season overall rate; predicted coverage shift = snaps_vs_man × (rate_man−rate_all) + snaps_vs_zone ×
   (rate_zone−rate_all), splits from the PRIOR season (raw, and shrunk with k pseudo-snaps). Slope of residual on shift:
   1 = splits fully real & stable, 0 = noise.  Overall and by |shift| decile (tails = extreme matchups).
Pairs: 2023→2024, 2024→2025.  Participation-based; no lookahead in player splits.
"""
import os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")


def load(season):
    pt = pd.read_parquet(os.path.join(D, "nfl_scheme", f"part_{season}.parquet"),
                         columns=["nflverse_game_id", "play_id", "possession_team", "offense_players", "defense_man_zone_type"])
    pt = pt.rename(columns={"nflverse_game_id": "game_id"})
    pb = pd.read_parquet(os.path.join(D, "nfl_pass", "pbp.parquet"),
                         columns=["game_id", "play_id", "season", "week", "posteam", "pass_attempt", "receiver_player_id", "season_type"])
    pb = pb[(pb.season == season) & (pb.season_type == "REG") & (pb.pass_attempt == 1)]
    x = pb.merge(pt, on=["game_id", "play_id"], how="inner")
    x["cv"] = x.defense_man_zone_type.map({"MAN_COVERAGE": "man", "ZONE_COVERAGE": "zone"})
    x = x[x.cv.notna() & x.offense_players.notna()]
    x["pl"] = x.offense_players.str.split(";")
    e = x[["game_id", "week", "play_id", "posteam", "cv", "receiver_player_id", "pl"]].explode("pl")
    e["tgt"] = (e.pl == e.receiver_player_id).astype(int)
    return e


def splits(e, k=0.0):
    g = e.groupby(["pl", "cv"]).agg(n=("tgt", "size"), t=("tgt", "sum")).unstack(fill_value=0)
    n_m, n_z, t_m, t_z = g[("n", "man")], g[("n", "zone")], g[("t", "man")], g[("t", "zone")]
    allr = (t_m + t_z) / (n_m + n_z)
    rm = (t_m + k * allr) / (n_m + k)
    rz = (t_z + k * allr) / (n_z + k)
    return pd.DataFrame({"n_man": n_m, "n_zone": n_z, "r_all": allr, "r_man": rm, "r_zone": rz})


def main():
    E = {s: load(s) for s in (2023, 2024, 2025)}
    print("1) RELIABILITY of man−zone rate difference (players with ≥80 snaps vs each in both periods)")
    for a, b in ((2023, 2024), (2024, 2025)):
        A, B = splits(E[a]), splits(E[b])
        ix = A.index.intersection(B.index)
        ok = ix[(A.loc[ix, ["n_man", "n_zone"]].min(1) >= 80) & (B.loc[ix, ["n_man", "n_zone"]].min(1) >= 80)]
        r = np.corrcoef(A.loc[ok, "r_man"] - A.loc[ok, "r_zone"], B.loc[ok, "r_man"] - B.loc[ok, "r_zone"])[0, 1]
        print(f"   {a}→{b}: N players {len(ok)}, r = {r:+.3f}")
    for s in (2024, 2025):
        e = E[s]
        A, B = splits(e[e.week % 2 == 1]), splits(e[e.week % 2 == 0])
        ix = A.index.intersection(B.index)
        ok = ix[(A.loc[ix, ["n_man", "n_zone"]].min(1) >= 60) & (B.loc[ix, ["n_man", "n_zone"]].min(1) >= 60)]
        r = np.corrcoef(A.loc[ok, "r_man"] - A.loc[ok, "r_zone"], B.loc[ok, "r_man"] - B.loc[ok, "r_zone"])[0, 1]
        print(f"   {s} odd vs even weeks: N players {len(ok)}, r = {r:+.3f}")

    print("\n2) ORACLE-COVERAGE game-level test (prior-season splits → this season's player-games)")
    for a, b in ((2023, 2024), (2024, 2025)):
        for k in (0.0, 50.0):
            S = splits(E[a], k)
            g = E[b].groupby(["game_id", "posteam", "pl", "cv"]).agg(n=("tgt", "size"), t=("tgt", "sum")).unstack(fill_value=0)
            g.columns = [f"{x}_{y}" for x, y in g.columns]
            g = g.reset_index().merge(S, left_on="pl", right_index=True, how="inner")
            nm, nz = g["n_man_x"], g["n_zone_x"]
            g["tgts"] = g["t_man"] + g["t_zone"]
            g["exp"] = (nm + nz) * g.r_all
            g["resid"] = g.tgts - g["exp"]
            g["shift"] = nm * (g.r_man - g.r_all) + nz * (g.r_zone - g.r_all)
            g = g[(g.n_man_y + g.n_zone_y) >= 150]        # players with a real prior-season sample
            slope = np.polyfit(g["shift"], g.resid, 1)[0]
            # bootstrap by game
            gid = g.game_id.values; ug = np.unique(gid); rng = np.random.default_rng(0)
            idx = {u: np.where(gid == u)[0] for u in ug}
            bs = []
            for _ in range(500):
                pick = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
                bs.append(np.polyfit(g["shift"].values[pick], g.resid.values[pick], 1)[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            g["dec"] = pd.qcut(g["shift"].abs(), 10, labels=False, duplicates="drop")
            top = g[g.dec == g.dec.max()]
            st = np.polyfit(top["shift"], top.resid, 1)[0]
            agree = np.mean(np.sign(top["shift"]) == np.sign(top.resid))
            print(f"   {a}→{b} k={k:>4.0f}: N {len(g)} player-games  slope {slope:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
                  f"| top-decile |shift| (≥{top['shift'].abs().min():.2f} tgts): N {len(top)} slope {st:+.2f}, sign agreement {agree:.0%}, "
                  f"mean resid when shift>0 {top[top['shift'] > 0].resid.mean():+.2f} / shift<0 {top[top['shift'] < 0].resid.mean():+.2f}")


if __name__ == "__main__":
    main()


def forecast_test():
    """3) Same game-level test but with the PRE-GAME forecast of the defense's man rate (EWMA of its prior games this
    season, league mean in week 1) instead of the coverage actually faced — i.e. what is knowable before kickoff."""
    print("\n3) FORECAST-COVERAGE game-level test (defense man-rate EWMA of prior games → this game)")
    pb = pd.read_parquet(os.path.join(D, "nfl_pass", "pbp.parquet"), columns=["game_id", "play_id", "season", "week", "posteam", "defteam", "season_type"])
    E = {s: load(s) for s in (2023, 2024, 2025)}
    for a, b in ((2023, 2024), (2024, 2025)):
        S = splits(E[a], 50.0)
        e = E[b]
        dmap = pb[pb.season == b].drop_duplicates(["game_id", "posteam"]).set_index(["game_id", "posteam"]).defteam
        gm = e.drop_duplicates(["game_id", "play_id"]).assign(man=lambda d: (d.cv == "man").astype(float))
        gm["defteam"] = [dmap.get((g, t)) for g, t in zip(gm.game_id, gm.posteam)]
        dg = gm.groupby(["defteam", "week", "game_id"]).man.mean().reset_index().sort_values(["defteam", "week"])
        lg = float(E[a].drop_duplicates(["game_id", "play_id"]).cv.eq("man").mean())
        dg["fc"] = dg.groupby("defteam").man.transform(lambda v: v.shift().ewm(alpha=0.3).mean()).fillna(lg)
        fc = dg.set_index("game_id").fc
        g = e.groupby(["game_id", "posteam", "pl"]).agg(n=("tgt", "size"), t=("tgt", "sum")).reset_index().merge(S, left_on="pl", right_index=True)
        g = g[(g.n_man + g.n_zone) >= 150]
        # one defense per (game, posteam)
        g["fc_man"] = [dg[(dg.game_id == gid)].fc.iloc[0] if (dg.game_id == gid).any() else lg for gid in g.game_id] if False else g.game_id.map(
            dg.drop_duplicates("game_id").set_index("game_id").fc)  # placeholder; corrected below
        dfc = {}
        for _, r in dg.iterrows():
            dfc[(r.game_id, r.defteam)] = r.fc
        g["fc_man"] = [dfc.get((gid, dmap.get((gid, t))), lg) for gid, t in zip(g.game_id, g.posteam)]
        g["resid"] = g.t - g.n * g.r_all
        g["shift"] = g.n * (g.fc_man * (g.r_man - g.r_all) + (1 - g.fc_man) * (g.r_zone - g.r_all))
        slope = np.polyfit(g["shift"], g.resid, 1)[0]
        gid = g.game_id.values; ug = np.unique(gid); rng = np.random.default_rng(0)
        idx = {u: np.where(gid == u)[0] for u in ug}
        bs = [np.polyfit(g["shift"].values[p], g.resid.values[p], 1)[0]
              for p in (np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(500))]
        g["dec"] = pd.qcut(g["shift"].abs(), 10, labels=False, duplicates="drop")
        top = g[g.dec == g.dec.max()]
        print(f"   {a}→{b}: N {len(g)} slope {slope:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  | "
              f"shift sd {g['shift'].std():.3f} tgts | top decile (|shift|≥{top['shift'].abs().min():.2f}) N {len(top)}: resid shift>0 "
              f"{top[top['shift'] > 0].resid.mean():+.2f} / shift<0 {top[top['shift'] < 0].resid.mean():+.2f}")


if __name__ == "__main__" and os.environ.get("FORECAST"):
    forecast_test()
