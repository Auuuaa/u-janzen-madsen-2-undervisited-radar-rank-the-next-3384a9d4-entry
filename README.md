# Undervisited Radar

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Auuuaa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Auuuaa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the **Undervisited Radar** bounty: pick the next Roblox breakout among games under 25,000 visits.

## How it works

`main.ts` (Node.js 22, standard library only, fully deterministic) reads a snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

The scorer is a logistic model fitted on the 12 public practice snapshots. For each eligible game it weighs:

- **Smooth growth** — the log-linear fit of daily visits over 14 days. A clean exponential rise (high R²) is the strongest breakout signal; a one-day spike that fades scores low.
- **Trusted slope** — the growth slope only counts when the fit is trustworthy (slope × R² interaction), and a high recent level amplifies it.
- **Headroom** — a projection of whether the shrunk growth rate can carry the game to 100,000 visits within 30 days.
- **Staying power** — favourite share and session length, which predict whether growth persists instead of fading.
- **Age and launch shape** — young launches and monotonic rises behave differently from old flat games.

Games with a breakout probability of at least 0.18 are picked, best first, at most 10.

**Week-type guard:** the platform-wide drift (second-half vs first-half daily visits) and the count of smooth growers are read from the snapshot. In a weak week with almost no smooth growers, the entry answers with an empty list — which scores 1 when nothing broke out, while any pick scores 0.

## Dev results (public examples, kit checker)

- ex1: score 1.000 (pass)
- Practice snapshots: 11 of 12 pass the 0.4 bar in leave-one-out validation (92/100 points in-sample)
- Two runs on the same snapshot are byte-identical; each case runs in well under 2 seconds.

Referral code: `j8zsssgk`
