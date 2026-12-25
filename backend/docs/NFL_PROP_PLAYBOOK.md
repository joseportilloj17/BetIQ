# NFL Prop Playbook (living rules — last updated 2026-12-23)

Rules distilled from the 2026-12-23 session. Every rule cites its evidence; re-test conditions
live in `OPEN_ITEMS.md` (OPS-38, NFL-UND, NFL-ROOK-BYE, NFL-QTR, OPS-39, null-results table).
Apply to every slate; update this file when evidence changes.

## 0. Data hygiene (non-negotiable)
- **Count shut-outs.** Sleeper omits stat keys equal to 0. A player who played with 0 catches is a
  LOSS for the over, not missing. Fixed in the grader (OPS-38, a63f836). Any ad-hoc hit-rate must use
  pre-kickoff rows (`created_at < kickoff_utc`) and actuals where snaps>0 & no stat ⇒ 0.
  Before trusting any segment, compare graded vs ungraded residuals.
- **Validate new NFL ideas on the 2025 cache first** (`data/odds_history/nfl_props/`, 272 games,
  receptions + reception_yds main lines, ~2h pre-kick). Rush/pass props for 2025 not cached.
- Report game-clustered CIs; one season agreeing is a hint, two is evidence.

## 1. What is validated (bet these)
| Rule | Evidence | How to apply |
|---|---|---|
| **Main-line receptions UNDER** | 2025: +3.7pp vs devig [+2.1, +5.5], ROI **+3.7% at best book** (se 1.8), +0.7% at median book. 2026 corrected: +2.0pp; model-agree +7.0pp (se 2.3) | Leg P = no-vig under + 0.5×edge (≈+1.8pp unconditional, +3.5pp when projection < line). **Best-book price only** (≥2 books at that price). |
| rec_yds UNDER (weak) | 2025 +3.0pp vs devig but ROI +0.8% best book | Only at clearly best price; small size. |

## 2. What is NOT an edge (don't bet / don't boost)
- **Overs at main line**: receptions 0.0pp (2026), −3.7pp (2025); rec_yds −2.5pp; **rush_yds −10.1pp** (se 3.5).
- **Alt overs (conservative floors and ladders)**: every price band negative vs implied once shut-outs
  count (receptions −1 to −7pp; rec_yds −1 to −6pp; rush_yds −6 to −9.5pp). A higher P at a short price
  is not better EV — compare **P × price**, and remember the band penalty.
- **Rookies in general**: null in corrected 2026 and 2025. **Rookie in 1st game after bye**: candidate
  (+13.7pp receptions, both seasons) → 2027 at half weight. **W16–W18 rule:** do not apply the generic
  receptions-UNDER boost to rookies (rookies converge to ~+2.5pp vs vets after the bye).
- **Backup-QB "safe TE"** and backup-QB deep-WR fades: did not replicate in 2025.
- **Injury redistribution** (incl. week after a mid-game injury): real in usage (like-for-like
  replacement; low-share depth player gains most; existing 20%+ options gain ~0) but **priced** — books
  re-post lines after news. Edge would require betting before the line moves (needs pre/post-news snapshots).
- **Slot matchup** (slot WR vs slot-funnel D, short-middle proxy): null both seasons.
- **Run-scheme matchup** (zone/gap proxy via run_gap): untestable at current N. O-line yards-before-contact
  and O-line × D-line run-direction matchups add nothing to ypc (2021–26, p=0.43 / 0.37).
- **Our own rush model's P(over)** (NFL-RUSH): worse than the market on carries and rush yds in the 2026
  holdout. Use it to explain volume/game script and for longest-rush probabilities, not to bet against lines.
- **Trailing usage trend** (target/snap/carry share): priced.

## 3. Reading projections (Sleeper/ESPN consensus)
- **Receptions projections are Sleeper-only** (ESPN does not project catches) → flagged `1src`.
- **Decompose before trusting**: team targets × player share × catch rate. Sleeper often bakes a heavy
  game-script cut (e.g. HOU W16: 27.6 team targets vs 41/g last 4, 35.4 season). If projected team
  volume is >15% below recent/season, **do not use "model agrees with under" boosts**.
- Projections lag role changes by 1–3 weeks (Hutchinson: 2.3/1.8/2.5/2.3 projected vs 4/6/4 actual).
- **QB pass-yds model P(over) is uncalibrated** (OPS-39): 97% vs 50% market is not an edge.
- No slot/route/scheme inputs in the model; team-level tendency multipliers only.

## 3b. Rushing (our model, `GET /api/nfl/rush`)
- **Carries** = team RB carries (by quarter) × share. Share = recent carry share **including games a back
  played but got no carries**, renormalised over active backs. The best single input, even when the lead back
  is out (tested on 112 such games), but error doubles in those games → wider ranges.
- **Game script:** Q4 RB carries ≈3.5 when trailing by 10+ vs ≈8 when leading by 10+; Q1–Q2 barely move.
  The spread itself is worth only ~0.1 RB carries per point before kickoff.
- **YPC drivers:** back's own history (shrunk ~50%), defence yards before contact allowed (+0.22/yd),
  yards after contact allowed (+0.31/yd), defence results where this offence runs. Per-game ypc is mostly noise.
- **Longest rush:** P(≥10/20/30) is calibrated (2026 holdout) — fair price for longest-rush lines = 1/P.
- For a carries point estimate, **average ours with Sleeper** (MAE 2.93 vs 3.12/2.99).
- **Dead (2025 re-test, 2026-12-25):** rush-attempt unders (2025 ROI −0.4%, N=1,224) and rush-yds unders where
  our P is ≥10pp below market (2025 −1.3%, no better than other unders). Do not bet either.

## 4. Weather (player model applies rain/snow by forecast precip prob since 2026-12-24; wind still by hand at half weight)
2021–25 outdoor games vs total-implied passing (N=777):
rain −31 combined pass yds (se 16, N=50; points −3.6 vs total); temp ≤32°F −23; sustained wind
12–15 mph ≈ 0; 15–19 mph −44 (se 14); 19+ −58. Use **sustained** wind, not gusts.
Low market totals (e.g. 35.5) usually already price it — check before adding.

## 5. Same-player correlation (receptions + rec_yds)
- Within-player rank correlation: WR/TE 0.75, RB 0.64 (2,661 player-games). Product of marginals
  understates the joint by 8–10pp; Gaussian copula is within ~2pp (slightly conservative).
- FanDuel same-game parlays price same-player legs at ~the product (user-verified) → the correlation is
  a free boost **only if each leg is ≥ breakeven on its own** (§2 says most overs aren't).
- Fair SGP odds = 1 / copula joint. Never pair a player's floor with his own ladder rung.

## 6. Quarter panel (Games & Edges → "Quarters & player splits")
- Q1–Q4 columns in the player table = **season average per game** (history); "This week" = projection × share.
- Quarter win/tie/lose probabilities: holdout 2025–26 Brier beats base rate for Q2–Q4; **Q1 has no skill**.
- Quarter ties 14–23% — a −0.5 quarter bet needs P(win), not P(win)+P(tie).

## 7. Per-game checklist
1. Injuries final? Questionables with props → confirm active; teammate out → share bump (priced, but
   recompute volume before trusting the projection).
2. Weather at kickoff (sustained wind, rain, ≤32°F) → half-weight adjustment to pass/rec yds.
3. Decompose each projection (team volume × share × catch rate); flag 1src and volume cuts.
4. Candidate legs = main-line receptions unders at best book (§1); skip alt overs (§2).
5. Compare rungs by P × price; e.g. Hutchinson W16: O1.5 @1.22 ≈ −2% vs O2.5 @1.59 ≈ −7% (middle
   inputs) — both pass unless Tank Dell is out (then O2.5 +11%, O1.5 +7%).
6. SGP only from individually ≥breakeven legs; fair odds = 1/copula joint.
7. **Milestone vs alt line:** "X+ receptions/yards" milestone markets settle identically to Over (X−0.5)
   but are often priced slightly better (user-observed on FanDuel; the Odds API feed only shows the
   alt-line price). Always check both and take the better price — the P is the same, only breakeven moves.
   E.g. Hutchinson 2+ rec, P≈81%: breakeven price 1.24 (−420); +EV from ~1.25; at 1.30 it beats O2.5 @1.59.
