// Undervisited Radar — rank the next Roblox breakout.
//
// Model: a logistic scorer fitted on the 12 public practice snapshots.
// Each eligible game gets a breakout probability from its 14-day visit
// history: the smoothness of its log-linear growth (a clean exponential
// rise is the strongest signal; a one-day spike that fades is not),
// its recent level, its favourite share and session length (staying
// power), its age, and a projection of whether its trusted growth rate
// can carry it to 100k visits in 30 days. The week type is read from
// the platform-wide drift: in a weak week with almost no smooth
// growers we answer with an empty list instead of guessing.
//
// Reads one snapshot from /input/<id>.in (or a path given on the
// command line) and writes {"ranked": [...]} to /output/<id>.out.
// Pure offline computation, standard library only, fully deterministic.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { basename, join } from "node:path";

// Fitted logistic weights (21 features: 16 base + 5 interactions),
// fitted on the 12 public practice snapshots with L2-regularised
// logistic regression. mu/sd standardise each feature first.
const MU = [0.014552141787320444, 0.3599005339177873, 0.015251570187278414, 0.38477518617973894, 4.624822707388195, 4.712228743890272, 0.08740603650209444, 0.5246721000601701, 1.3898709677419345, 3.5727746340272803, 0.4556823487146062, 1.9606826542989897, 0.16516129032258065, 0.9139170506912437, 1.369390730892297, -2.2309969849387334, 0.007482854701893148, 0.09887481298121928, 1.9582023151942858, 0.008522775542712009, 0.007128863108069658];
const SD = [0.14307307988585435, 0.31719073127252173, 0.08694059007768588, 0.33525198298964953, 1.5022400161672886, 1.5461124289882395, 0.39964902512538336, 0.298469750266367, 0.7748135717201968, 1.5817431165028097, 0.193914970723175, 1.9049587018618377, 0.3713260551647545, 0.21586788288188094, 1.1922852186762285, 1.496173396139505, 0.06580225818769946, 0.5074155884824035, 1.9138950948668936, 0.05191565839217601, 0.04655834317204219];
const W = [-0.7862569307316534, -0.1333620303618534, -0.3683761811206947, -0.4149606753968729, 0.4102553577624871, 0.5563220387491078, 0.6101213515428114, 0.41849561469788493, 0.31908827690228586, -0.19772313031466562, 0.11069229536576142, -0.4628691596464435, -0.2946114506389424, -0.399027274455498, 0.4455394336017274, 0.30636502839683344, 1.2669544160778061, 0.3061818331752041, 0.7525758378851789, -0.026237059128380685, -0.2674231659806693];
const B = -5.3532595761894335;

const PICK_BAR = 0.18; // only games at least this likely to break out are picked
const PLAT_BAR = 1.07; // platform drift below this + few smooth growers -> empty list
const SMOOTH_BAR = 6; // max smooth growers allowed in an empty-answer week

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Least-squares fit of log(daily) against day index over the days with
// visits > 0. Returns [daily log-slope, R^2 of the fit]. A smooth
// exponential rise scores near R^2 = 1; a spike or noisy series scores low.
function logFit(d: number[]): [number, number] {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) {
      xs.push(i);
      ys.push(Math.log(d[i]));
    }
  }
  if (xs.length < 3) return [0, 0];
  const n = xs.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let den = 0;
  let num = 0;
  for (let i = 0; i < n; i++) {
    den += (xs[i] - mx) * (xs[i] - mx);
    num += (xs[i] - mx) * (ys[i] - my);
  }
  const slope = den === 0 ? 0 : num / den;
  const a = my - slope * mx;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    ssTot += (ys[i] - my) * (ys[i] - my);
    const r = ys[i] - (a + slope * xs[i]);
    ssRes += r * r;
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  return [slope, r2];
}

function mean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length === 0 ? 0 : s / xs.length;
}

// The 21 features for one game, in the order the weights expect.
function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last3 = d.slice(-3);
  const last7 = d.slice(-7);
  const r3 = mean(last3);
  const r7 = mean(last7);
  const [s14, r2_14] = logFit(d);
  const [s7, r2_7] = logFit(last7);
  let nz7 = 0;
  for (const v of last7) if (v > 0) nz7++;
  let inc = 0;
  let tot = 0;
  for (let i = 1; i < n; i++) {
    if (d[i - 1] > 0) {
      tot++;
      if (d[i] > d[i - 1]) inc++;
    }
  }
  const mono = inc / Math.max(tot, 1);
  const sorted = [...d].sort((a, b) => a - b);
  const med = sorted[Math.floor(n / 2)];
  const mx = sorted[n - 1];
  const spike = Math.log(mx / Math.max(med, 1) + 1);
  const fav = g.favorites / Math.max(1, g.visits);
  const sess = g.avg_session_min;
  const age = g.days_since_release;
  const acc = Math.log((r3 + 1) / (r7 + 1));
  // Projected 30-day total if the recent growth rate (shrunk by half,
  // capped) held: does this game plausibly reach 100k visits?
  const ge = Math.max(0, Math.min(s7, 0.25)) * 0.5;
  let proj = g.visits;
  let lvl = r3;
  for (let t = 0; t < 30; t++) {
    lvl *= 1 + ge;
    proj += lvl;
  }
  const logProj = Math.log(Math.max(proj, 1) / 100000);
  const logR3 = Math.log(r3 + 1);
  const base = [
    s7, r2_7, s14, r2_14,
    Math.log(r7 + 1), logR3, acc,
    fav * 10, sess / 10, Math.log(age), mono, spike,
    age <= 7 ? 1 : 0, nz7 / 7,
    d[n - 1] / Math.max(r7, 1), logProj,
  ];
  // Interactions: the slope only counts when the fit is trustworthy,
  // and a high level amplifies a trusted slope.
  base.push(
    s14 * r2_14,
    s14 * logR3,
    r2_14 * logR3,
    fav * 10 * s14,
    s14 * acc,
  );
  return base;
}

// Breakout probability for one game.
function breakoutProb(g: Game): number {
  const x = features(g);
  let z = B;
  for (let i = 0; i < W.length; i++) {
    z += ((x[i] - MU[i]) / SD[i]) * W[i];
  }
  if (z > 30) z = 30;
  if (z < -30) z = -30;
  return 1 / (1 + Math.exp(-z));
}

// Decide the ranked list for one snapshot.
function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games;
  if (!games || games.length === 0) return [];
  const n = games[0].daily_visits.length;
  // Platform drift: total daily visits in the second half of the window
  // against the first half, over every game in the snapshot.
  const totals = new Array<number>(n).fill(0);
  for (const g of games) {
    for (let i = 0; i < n; i++) totals[i] += g.daily_visits[i] || 0;
  }
  const fh = Math.floor(n / 2);
  const sh = Math.ceil(n / 2);
  const plat = mean(totals.slice(sh)) / Math.max(1, mean(totals.slice(0, fh)));
  // Smooth growers: eligible games whose last 7 days fit a clean
  // exponential rise. A no-breakout week has almost none of these.
  const scored: Array<[number, string]> = [];
  let nSmooth = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const [s7, r2_7] = logFit(g.daily_visits.slice(-7));
    if (r2_7 > 0.8 && s7 > 0.08) nSmooth++;
    scored.push([breakoutProb(g), g.id]);
  }
  // Weak week, no plausible breakout: an empty list scores 1 if truly
  // nothing broke out, while any pick scores 0.
  if (plat < PLAT_BAR && nSmooth <= SMOOTH_BAR) return [];
  scored.sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  const picks: string[] = [];
  for (const [p, id] of scored) {
    if (p < PICK_BAR) break;
    picks.push(id);
    if (picks.length >= 10) break;
  }
  return picks;
}

function runOne(inPath: string, outPath: string): void {
  const snap = JSON.parse(readFileSync(inPath, "utf8"));
  const ranked = rankSnapshot(snap);
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

function main(): void {
  // The grader hands the case in through /input and /output; the local
  // process driver instead names those directories through the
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
    runOne(inPath, outPath);
    return;
  }
  // Batch mode: every case in the input directory, answers to the
  // output directory with the same name.
  mkdirSync(outDir, { recursive: true });
  const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  for (const f of files) {
    runOne(join(inDir, f), join(outDir, f.replace(/\.in$/, ".out")));
  }
}

main();
