"""
Untouched-holdout confirmation for the snap% × per-snap target-rate term (found as a diagnostic ablation in
analysis/nfl_personnel_usage.py, 2026-12-28).  PRE-REGISTERED (before running): holdout = 2024 regular season,
league rate fit on ≤2023, EWMAs strictly pre-game.  PASS iff targets MAE(snaprate) < MAE(production share) with
game-clustered bootstrap 95% CI of the difference excluding 0 (same metric as the Phase-2 gate: predicted share
× actual team targets, actual actives).  Carries reported, not gated.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nfl_personnel_usage as U


def main():
    p, pa, ru, sn, pl = U.load()
    P, R = U.production_panels(pa, ru, sn, pl)
    for kind, Pp, act, base in (("targets", P, "tg", "att"), ("carries", R, "car", "team_car")):
        Pq = Pp.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
        Pq["k2"] = Pq.gsis_id.astype(str) + "|" + Pq.team
        sp, _ = U.ew_seq(Pq.k2.values, Pq.season.values, Pq[["offense_pct"]].values, np.ones((len(Pq), 1)),
                         np.full((len(Pq), 1), 0.4), 0.3, 0.5, 1.0)
        Pq["opp_pl"] = Pq.offense_pct * Pq[base]
        lgr = float(Pq[Pq.season <= 2023][act].sum() / Pq[Pq.season <= 2023].opp_pl.sum())
        hr, _ = U.ew_seq(Pq.gsis_id.astype(str).values, Pq.season.values, Pq[[act]].values.astype(float), Pq[["opp_pl"]].values,
                         np.full((len(Pq), 1), lgr), 0.3, 0.8, 20.0)
        Pq["snaprate_raw"] = sp[:, 0] * hr[:, 0]
        E = Pq[(Pq.season == 2024) & (Pq.week >= 2)].copy()
        frac = U.TGT_FRAC if kind == "targets" else 1.0
        E["pred_snaprate"] = E.snaprate_raw / E.groupby(["game_id", "team"]).snaprate_raw.transform("sum") * frac * E[base]
        E["pred_prod"] = E.prod_share * E[base]
        E["ae_s"] = (E.pred_snaprate - E[act]).abs(); E["ae_p"] = (E.pred_prod - E[act]).abs()
        d = (E.ae_s - E.ae_p).groupby(E.game_id).mean()
        bs = [d.sample(len(d), replace=True, random_state=i).mean() for i in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rk = E.groupby(["game_id", "team"]).prod_share.rank(ascending=False, method="first")
        top = E[rk <= (3 if kind == "targets" else 1)]
        dt = (top.ae_s - top.ae_p).groupby(top.game_id).mean()
        bt = [dt.sample(len(dt), replace=True, random_state=i).mean() for i in range(2000)]
        verdict = "PASS" if (hi < 0) else "FAIL"
        print(f"{kind} 2024 N={len(E)}: snaprate {E.ae_s.mean():.3f} vs production {E.ae_p.mean():.3f}  "
              f"diff {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  → {verdict if kind == 'targets' else '(not gated)'}")
        print(f"    lined (top-{3 if kind == 'targets' else 1} by prod share): {top.ae_s.mean():.3f} vs {top.ae_p.mean():.3f}  "
              f"diff {dt.mean():+.3f} [{np.percentile(bt, 2.5):+.3f}, {np.percentile(bt, 97.5):+.3f}]")


if __name__ == "__main__":
    main()
