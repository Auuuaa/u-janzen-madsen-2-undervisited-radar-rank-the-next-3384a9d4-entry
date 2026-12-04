// Undervisited Radar — find the next Roblox breakout before it happens.
//
// How a pick is made: every game under 25,000 visits is scored by a
// logistic model that was fitted on the twelve public practice weeks.
// The model reads a game's fourteen days of visits and asks whether
// they look like a smooth exponential take-off. A steady log-linear
// climb (high R-squared) matters far more than a single loud day.
// Around that core it weighs how high the recent level already is,
// whether the trusted growth rate could plausibly carry the game past
// 100,000 visits in the next thirty days, how much players favourite
// it and how long they stay, and how young the game is. The whole
// platform's drift decides the week type: when the platform is
// shrinking and almost no game is growing smoothly, the honest answer
// is an empty list, because in a no-breakout week any pick scores
// zero while an empty list scores one.
//
// The program takes one snapshot (JSON) and answers with a ranked
// list of at most ten game ids, likeliest breakout first. It uses
// only the Node standard library, never touches the network, and its
// output is a pure function of its input — run it twice and the
// bytes are identical.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// Logistic model fitted on the 12 public practice snapshots with
// L2-regularised logistic regression. Each of the 21 signals is
// standardised with its centre and spread before the coefficients
// are applied. The numbers below are the fitted constants.
const CENTRE = [
  0.014552141787320444, 0.3599005339177873, 0.015251570187278414,
  0.38477518617973894, 4.624822707388195, 4.712228743890272,
  0.08740603650209444, 0.5246721000601701, 1.3898709677419345,
  3.5727746340272803, 0.4556823487146062, 1.9606826542989897,
  0.16516129032258065, 0.9139170506912437, 1.369390730892297,
  -2.2309969849387334, 0.007482854701893148, 0.09887481298121928,
  1.9582023151942858, 0.008522775542712009, 0.007128863108069658,
];
const SPREAD = [
  0.14307307988585435, 0.31719073127252173, 0.08694059007768588,
  0.33525198298964953, 1.5022400161672886, 1.5461124289882395,
  0.39964902512538336, 0.298469750266367, 0.7748135717201968,
  1.5817431165028097, 0.193914970723175, 1.9049587018618377,
  0.3713260551647545, 0.21586788288188094, 1.1922852186762285,
  1.496173396139505, 0.06580225818769946, 0.5074155884824035,
  1.9138950948668936, 0.05191565839217601, 0.04655834317204219,
];
const COEF = [
  -0.7862569307316534, -0.1333620303618534, -0.3683761811206947,
  -0.4149606753968729, 0.4102553577624871, 0.5563220387491078,
  0.6101213515428114, 0.41849561469788493, 0.31908827690228586,
  -0.19772313031466562, 0.11069229536576142, -0.4628691596464435,
  -0.2946114506389424, -0.399027274455498, 0.4455394336017274,
  0.30636502839683344, 1.2669544160778061, 0.3061818331752041,
  0.7525758378851789, -0.026237059128380685, -0.2674231659806693,
];
const INTERCEPT = -5.3532595761894335;

// A game needs at least this breakout probability to be picked.
const MIN_PROB = 0.18;
// Week-type guard: platform drift under this value, together with at
// most this many smooth growers, means "answer with an empty list".
const DRIFT_FLOOR = 1.07;
const SMOOTH_LIMIT = 6;
// Only games under this many total visits may be picked.
const VISIT_CAP = 25000;

type SnapshotGame = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function average(values: number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

// Ordinary least squares of log(daily visits) on the day index, over
// the days that had any visits at all. A clean exponential rise gives
// a slope near its true daily rate and a fit near 1; a spike or a
// noisy series gives a fit near 0, however steep its slope looks.
function logLinearFit(series: number[]): { slope: number; fit: number } {
  const days: number[] = [];
  const logs: number[] = [];
  for (let i = 0; i < series.length; i++) {
    if (series[i] > 0) {
      days.push(i);
      logs.push(Math.log(series[i]));
    }
  }
  const count = days.length;
  if (count < 3) return { slope: 0, fit: 0 };
  const dayMean = average(days);
  const logMean = average(logs);
  let spread = 0;
  let cross = 0;
  for (let i = 0; i < count; i++) {
    const dx = days[i] - dayMean;
    spread += dx * dx;
    cross += dx * (logs[i] - logMean);
  }
  const slope = spread === 0 ? 0 : cross / spread;
  const atZero = logMean - slope * dayMean;
  let totalVar = 0;
  let residVar = 0;
  for (let i = 0; i < count; i++) {
    const dev = logs[i] - logMean;
    totalVar += dev * dev;
    const resid = logs[i] - (atZero + slope * days[i]);
    residVar += resid * resid;
  }
  return { slope, fit: totalVar > 0 ? 1 - residVar / totalVar : 0 };
}

// The 21 signals for one game, in exactly the order the fitted
// coefficients expect: 16 base signals, then 5 interactions.
function signalsOf(game: SnapshotGame): number[] {
  const daily = game.daily_visits;
  const span = daily.length;
  const recent3 = daily.slice(-3);
  const recent7 = daily.slice(-7);
  const level3 = average(recent3);
  const level7 = average(recent7);

  const full = logLinearFit(daily);
  const week = logLinearFit(recent7);

  let activeDays = 0;
  for (const v of recent7) if (v > 0) activeDays++;

  // How often the series steps up day over day, among the steps whose
  // previous day had any visits.
  let rises = 0;
  let steps = 0;
  for (let i = 1; i < span; i++) {
    if (daily[i - 1] > 0) {
      steps++;
      if (daily[i] > daily[i - 1]) rises++;
    }
  }
  const monotonic = rises / Math.max(steps, 1);

  const ordered = [...daily].sort((a, b) => a - b);
  const median = ordered[Math.floor(span / 2)];
  const peak = ordered[span - 1];
  const spikeShape = Math.log(peak / Math.max(median, 1) + 1);

  const favShare = game.favorites / Math.max(1, game.visits);
  const session = game.avg_session_min;
  const age = game.days_since_release;
  const accel = Math.log((level3 + 1) / (level7 + 1));

  // Headroom: if the recent growth rate, halved for caution and
  // capped, held for thirty days, would the game reach 100k visits?
  const trustedRate = Math.max(0, Math.min(week.slope, 0.25)) * 0.5;
  let projected = game.visits;
  let running = level3;
  for (let t = 0; t < 30; t++) {
    running *= 1 + trustedRate;
    projected += running;
  }
  const headroom = Math.log(Math.max(projected, 1) / 100000);
  const logLevel3 = Math.log(level3 + 1);

  const signals = [
    week.slope,
    week.fit,
    full.slope,
    full.fit,
    Math.log(level7 + 1),
    logLevel3,
    accel,
    favShare * 10,
    session / 10,
    Math.log(age),
    monotonic,
    spikeShape,
    age <= 7 ? 1 : 0,
    activeDays / 7,
    daily[span - 1] / Math.max(level7, 1),
    headroom,
  ];
  // Interactions: a slope only counts when its fit is trustworthy,
  // and a high recent level amplifies a trusted slope.
  signals.push(
    full.slope * full.fit,
    full.slope * logLevel3,
    full.fit * logLevel3,
    favShare * 10 * full.slope,
    full.slope * accel,
  );
  return signals;
}

// Breakout probability for one game from the fitted logistic model.
function breakoutChance(game: SnapshotGame): number {
  const signals = signalsOf(game);
  let logit = INTERCEPT;
  for (let i = 0; i < COEF.length; i++) {
    logit += ((signals[i] - CENTRE[i]) / SPREAD[i]) * COEF[i];
  }
  if (logit > 30) logit = 30;
  if (logit < -30) logit = -30;
  return 1 / (1 + Math.exp(-logit));
}

// The ranked list for one snapshot.
function chooseRanking(snapshot: { games: SnapshotGame[] }): string[] {
  const games = snapshot.games;
  if (!games || games.length === 0) return [];
  const span = games[0].daily_visits.length;

  // Platform drift: total daily visits in the second half of the
  // window against the first half, summed over every game.
  const dayTotals = new Array<number>(span).fill(0);
  for (const game of games) {
    for (let i = 0; i < span; i++) dayTotals[i] += game.daily_visits[i] || 0;
  }
  const firstHalf = Math.floor(span / 2);
  const secondHalf = Math.ceil(span / 2);
  const drift =
    average(dayTotals.slice(secondHalf)) /
    Math.max(1, average(dayTotals.slice(0, firstHalf)));

  // Smooth growers: eligible games whose last seven days fit a clean
  // exponential rise. A no-breakout week has almost none of these.
  const scored: Array<{ chance: number; id: string }> = [];
  let smoothGrowers = 0;
  for (const game of games) {
    if (game.visits >= VISIT_CAP) continue;
    const week = logLinearFit(game.daily_visits.slice(-7));
    if (week.fit > 0.8 && week.slope > 0.08) smoothGrowers++;
    scored.push({ chance: breakoutChance(game), id: game.id });
  }

  // Weak week, no plausible breakout: an empty list scores 1 when
  // truly nothing broke out, while any pick scores 0.
  if (drift < DRIFT_FLOOR && smoothGrowers <= SMOOTH_LIMIT) return [];

  scored.sort(
    (a, b) =>
      b.chance - a.chance || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
  );
  const picks: string[] = [];
  for (const entry of scored) {
    if (entry.chance < MIN_PROB) break;
    picks.push(entry.id);
    if (picks.length >= 10) break;
  }
  return picks;
}

function solveCase(inPath: string, outPath: string): void {
  const snapshot = JSON.parse(readFileSync(inPath, "utf8"));
  const ranked = chooseRanking(snapshot);
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

function entry(): void {
  // The grader hands the case in through /input and /output; the
  // local process driver instead names those directories through the
  // MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables.
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const args = process.argv.slice(2);
  if (args.length >= 1) {
    const inPath = args[0];
    const outPath = args[1]
      ? args[1]
      : join(outDir, basename(inPath).replace(/\.in$/, "") + ".out");
    if (!args[1]) mkdirSync(outDir, { recursive: true });
    solveCase(inPath, outPath);
    return;
  }
  // Batch mode: every case in the input directory, answers to the
  // output directory with the same name.
  mkdirSync(outDir, { recursive: true });
  const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  for (const f of files) {
    solveCase(join(inDir, f), join(outDir, f.replace(/\.in$/, ".out")));
  }
}

entry();
