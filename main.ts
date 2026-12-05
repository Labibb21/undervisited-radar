// Undervisited Radar — regime-gate forecaster v1.
// Offline, stdlib only, deterministic. Reads one snapshot JSON,
// ranks eligible games (visits < 25000) with a 17-feature logistic
// score, classifies the week's regime from snapshot aggregates,
// and emits an adaptive-length shortlist.
import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function clip(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

function log1p(v: number): number {
  return Math.log(1 + v);
}

function median(values: number[]): number {
  if (values.length === 0) return 1;
  const s = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  if (s.length % 2 === 1) return s[mid];
  return (s[mid - 1] + s[mid]) / 2;
}

// Ordinary-least-squares slope of daily visits against day index 0..13.
function olsSlope(daily: number[]): number {
  const n = daily.length;
  const meanX = (n - 1) / 2;
  let meanY = 0;
  for (const v of daily) meanY += v;
  meanY /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - meanX;
    num += dx * (daily[i] - meanY);
    den += dx * dx;
  }
  if (den === 0) return 0;
  return num / den;
}

// Logistic score for one eligible game. Weights are the pooled fit
// (lambda 0.25) from calibration; intercept does not affect ranking
// but is kept so the score is a genuine log-odds.
function scoreGame(g: Game): number {
  const daily = g.daily_visits;
  const age = g.days_since_release;
  const visits = g.visits;
  const fav = g.favorites;
  const last = daily.length > 0 ? daily[daily.length - 1] : 0;

  let tot14 = 0;
  let maxDay = 0;
  let nonzero = 0;
  let posSum = 0;
  for (const v of daily) {
    tot14 += v;
    if (v > maxDay) maxDay = v;
    if (v > 0) {
      nonzero++;
      posSum += v;
    }
  }
  const meanDaily = daily.length > 0 ? tot14 / daily.length : 0;

  // Averages of the first and last three days.
  let first3 = 0;
  for (let i = 0; i < 3 && i < daily.length; i++) first3 += daily[i];
  first3 = first3 / 3;
  let last3 = 0;
  for (let i = daily.length - 3; i < daily.length; i++) {
    if (i >= 0) last3 += daily[i];
  }
  last3 = last3 / 3;

  // Share of volume in the second half of the available series
  // (indices 7..13 for a full 14-day series; the latter half of
  // whatever length is present for shorter series such as ex1).
  let secondHalf = 0;
  const halfStart = Math.floor(daily.length / 2);
  for (let i = halfStart; i < daily.length; i++) secondHalf += daily[i];
  const share2nd = tot14 > 0 ? secondHalf / tot14 : 0.5;

  // Population standard deviation over the 14 days.
  let varSum = 0;
  for (const v of daily) varSum += (v - meanDaily) * (v - meanDaily);
  const std = daily.length > 0 ? Math.sqrt(varSum / daily.length) : 0;
  const cv = meanDaily > 0 ? clip(std / meanDaily, 0, 3) : 0;

  const slope = olsSlope(daily);
  const slopeRel = meanDaily > 0 ? clip(slope / meanDaily, -0.5, 1.5) : 0;

  // Spike measure: neutral (1) when too few nonzero days to judge.
  let spike2 = 1;
  if (nonzero >= 5 && posSum > 0) {
    spike2 = maxDay / (posSum / nonzero);
  }

  const rate = tot14 / Math.min(age, 14);
  const favRate = visits > 0 ? clip(fav / visits, 0, 0.25) : 0;
  const growthTot = visits > 0 ? clip(tot14 / visits, 0, 2) : 0;

  // The 17 features, in calibration order.
  const x1 = log1p(last);
  const x2 = log1p(rate);
  const x3 = Math.log(clip((last3 + 5) / (first3 + 5), 0.1, 50));
  const x4 = favRate;
  const x5 = Math.log(Math.max(g.avg_session_min, 0.5));
  const x6 = log1p(age);
  const x7 = log1p(tot14);
  const x8 = share2nd;
  const x9 = Math.log(clip(spike2, 1, 30));
  const x10 = slopeRel;
  const x11 = age <= 7 ? 1 : 0;
  const x12 = log1p(visits);
  const x13 = log1p(fav);
  const x14 = maxDay > 0 ? last3 / maxDay : 0;
  const x15 = Math.log(clip(last / Math.max(last3, 1), 0.2, 5));
  const x16 = cv;
  const x17 = growthTot;

  const s =
    -11.2654 +
    1.0193 * x1 +
    0.5387 * x2 +
    -0.5358 * x3 +
    0.6192 * x4 +
    0.7123 * x5 +
    -0.1928 * x6 +
    -0.2298 * x7 +
    4.2671 * x8 +
    -0.7474 * x9 +
    26.5638 * x10 +
    -3.1441 * x11 +
    -0.8478 * x12 +
    0.6404 * x13 +
    2.3266 * x14 +
    2.6234 * x15 +
    -3.5808 * x16 +
    -1.1342 * x17;
  return s;
}

// Slope (clipped, relative) used by the hard exclusion filter.
function slopeRelOf(g: Game): number {
  const daily = g.daily_visits;
  let tot = 0;
  for (const v of daily) tot += v;
  const mean = daily.length > 0 ? tot / daily.length : 0;
  if (mean <= 0) return 0;
  return clip(olsSlope(daily) / mean, -0.5, 1.5);
}

// Per-game recent-vs-early growth ratio for regime medians.
// A zero early window means "grew from nothing": treat as a large
// ratio when recent volume exists, 1 when both are zero.
function growthRatio(g: Game): number {
  const d = g.daily_visits;
  let first = 0;
  for (let i = 0; i < 3 && i < d.length; i++) first += d[i];
  first /= 3;
  let last = 0;
  for (let i = d.length - 3; i < d.length; i++) {
    if (i >= 0) last += d[i];
  }
  last /= 3;
  if (first <= 0) return last <= 0 ? 1 : 10;
  return last / first;
}

function main(): void {
  const inputDir = process.env.INPUT_DIR || "/input";
  const outputDir = process.env.OUTPUT_DIR || "/output";

  const entries = fs.readdirSync(inputDir);
  const inFile = entries.find((e) => e.endsWith(".in"));
  if (!inFile) {
    throw new Error("no .in file found in " + inputDir);
  }
  const raw = fs.readFileSync(path.join(inputDir, inFile), "utf-8");
  const snap = JSON.parse(raw) as { games: Game[] };
  const games: Game[] = Array.isArray(snap.games) ? snap.games : [];

  // ---- Regime classification from snapshot aggregates (all games). ----
  let platFirst = 0;
  let platLast = 0;
  const estRatios: number[] = [];
  const eligRatios: number[] = [];
  for (const g of games) {
    const d = g.daily_visits || [];
    let f = 0;
    for (let i = 0; i < 3 && i < d.length; i++) f += d[i];
    let l = 0;
    for (let i = d.length - 3; i < d.length; i++) {
      if (i >= 0) l += d[i];
    }
    platFirst += f;
    platLast += l;
    const r = growthRatio(g);
    if (g.visits >= 25000) estRatios.push(r);
    else eligRatios.push(r);
  }
  const platL3f3 = platFirst > 0 ? platLast / platFirst : 1;
  const estMed = median(estRatios);
  const eligMed = median(eligRatios);

  let regime: string;
  let limit: number;
  if (estMed < 0.84 && platL3f3 < 1.09) {
    regime = "nothing";
    limit = 0;
  } else if (estMed > 1.18) {
    regime = "viral";
    limit = 10;
  } else if (eligMed >= 1.19) {
    regime = "normal";
    limit = 6;
  } else {
    regime = "quiet";
    limit = 3;
  }
  void regime;

  // ---- Score eligible games, apply hard exclusions, rank. ----
  const scored: { id: string; s: number }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    if (g.days_since_release > 60) continue;
    if (slopeRelOf(g) < -0.05) continue;
    scored.push({ id: g.id, s: scoreGame(g) });
  }
  // Deterministic order: score desc, then id asc as tie-break.
  scored.sort((a, b) => {
    if (b.s !== a.s) return b.s - a.s;
    if (a.id < b.id) return -1;
    if (a.id > b.id) return 1;
    return 0;
  });

  const ranked = scored.slice(0, limit).map((e) => e.id);

  fs.mkdirSync(outputDir, { recursive: true });
  const outName = inFile.replace(/\.in$/, ".out");
  fs.writeFileSync(
    path.join(outputDir, outName),
    JSON.stringify({ ranked }) + "\n",
    "utf-8",
  );
}

main();
