#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked list of at most 10 eligible game ids (visits < 25,000) most likely to
reach 100,000 total visits within the 30 days after the snapshot.

How it runs (the grader's program/v1 harness): the entry reads the case from
/input/<id>.in and writes its answer to /output/<id>.out, with stdin closed.
For local runs it also accepts `main.py <input> <output>` or a snapshot on
stdin (answer on stdout).

Method
------
The hidden snapshots are simulated, so the forecaster is a small regression
model fitted (ordinary least squares, on log future 30-day visits) to the 12
public practice snapshots the kit ships, whose outcomes are known:

* Two models, by how much history a game has.  Games with >= 7 non-zero
  daily counts use the "established" model; games with fewer use the "new
  launch" model, which leans on the last day's level plus quality signals.
* Each model predicts log(future 30-day visits).  With the residual sigma of
  the fit, the chance a game breaks out is
  P = Phi((mu - log(100000 - visits)) / sigma), and games are ranked by P.
* Only games with P >= 0.12 are listed.  Listing extra weak picks dilutes
  the DCG-style score, and in quiet weeks fewer picks win, so the list is
  also capped by the week kind read off the drift: at most 10 picks in a
  viral week (drift > 0.08), 6 in a normal week (drift > -0.02) and 3 in a
  quiet week (drift > -0.115).
* Week-kind gate: the platform drift (median log ratio of second-half to
  first-half daily visits across the established games, visits >= 25,000)
  separates the week kinds in the practice data -- viral weeks drift up
  (+0.19..+0.22), normal weeks are flat, quiet weeks drift down (-0.03..-0.09)
  and no-breakout weeks drift down hardest (-0.15..-0.18).  When the drift is
  below -0.115 the snapshot is treated as a no-breakout week and the answer
  is the empty list, which is the only answer that scores on such a week.

Features (per game): log level of the last 3 / 7 days, log-linear growth
slope of daily visits, recent momentum, favorites share, average session
length, log age, log spike (max daily / median daily -- a one-day spike that
fades is a strong negative), growth consistency (R^2 of the log-linear fit),
surge of recent daily visits over the game's lifetime average, share of all
visits that came in the last 14 days, and daily variability.  The new-launch
model uses the last day's level, favorites share, session length and age.

The fitted weights below are plain numbers from that OLS fit (established:
n=1959, sigma=0.569; new launch: n=366, sigma=0.852).  The program is
stdlib-only, deterministic (ties broken by game id), and runs in well under
a second on a 340-game snapshot.
"""

import json
import math
import os
import sys

# --- fitted model (OLS on log future 30-day visits, 12 practice snapshots) ---
# Established model features, in order:
#   1, log(rec3+1), slope, momentum, favorites_share, session/20, log(age+1),
#   drift, log(spike), recent_slope, last3_ratio, slope^2, log(rec7+1),
#   r2, log(surge+1)/3, visits_share_14d*3, cv, up_days, slope*log(age+1)/5,
#   favorites_share*r2
EST_W = [3.0457, -0.6032, 11.035, -0.1403, 1.0711, 0.1171, -0.0442, 0.9819,
         -1.1339, 0.2962, 0.6527, 3.6044, 1.6908, -0.0006, 0.1323, 0.0462,
         0.6778, 0.709, -8.2467, 0.002]
EST_SIGMA = 0.5693
# New-launch model features, in order:
#   1, log(last+1), favorites_share, session/20, drift, log(age+1),
#   favorites_share*session/20, log(last+1)^2/50,
#   session/20*favorites_share*10, log(surge+1)/3
NEW_W = [2.0935, 1.5204, 9.4744, 0.9084, 1.9969, -1.2205, -0.0624, -3.1115,
         -0.6239, 6.183]
NEW_SIGMA = 0.8523

PICK_THRESHOLD = 0.12   # list only games at least this likely to break out
MAX_PICKS = 10
EMPTY_DRIFT = -0.115    # below this drift: a no-breakout week -> empty list
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def pick_cap(drift):
    """Max picks for the week kind the drift implies.

    Viral weeks (drift > 0.08) have 11-18 breakouts, so a full list of 10
    pays; normal weeks (drift > -0.02) have 4-8, so 6 picks; quiet weeks
    (drift > -0.115) have 2-4, so 3 picks -- extra picks past the breakout
    count only grow the score's denominator.  Calibrated on the 12 practice
    snapshots (leave-one-case-out: no change) and on 200 simulated snapshots
    (mean score 0.62 -> 0.68, quiet weeks 0.24 -> 0.39).
    """
    if drift > 0.08:
        return 10
    if drift > -0.02:
        return 6
    return 3


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _log_ratio(a, b):
    """log(a / b), 0 when either side is not positive."""
    if a > 0 and b > 0:
        return math.log(a / b)
    return 0.0


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _log_linear(daily):
    """Slope and R^2 of log(daily) against day index, over non-zero days."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 0.0, 0.0
    mx = _mean([p[0] for p in pts])
    my = _mean([p[1] for p in pts])
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in pts) / den
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in pts)
    ss_tot = sum((y - my) ** 2 for x, y in pts)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def game_features(g):
    """Per-game features; tolerant of short (7-day) and sparse histories."""
    daily = [float(v) for v in g.get("daily_visits") or []]
    n = len(daily)
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    age = float(g.get("days_since_release") or 1)
    if age < 1:
        age = 1.0
    nz = [v for v in daily if v > 0]
    slope, r2 = _log_linear(daily)
    half = max(1, n // 2)
    mom = _log_ratio(_mean(daily[half:]), _mean(daily[:half]))
    rec3 = _mean(daily[-3:])
    rec7 = _mean(daily[-7:])
    med = _median(daily)
    spike = (max(daily) / med) if med > 0 and daily else 1.0
    rslope = _log_ratio(_mean(daily[-5:]), _mean(daily[-10:-5]))
    l3 = _log_ratio(_mean(daily[-3:]), _mean(daily[-6:-3]))
    life_avg = visits / age
    surge = rec3 / life_avg if life_avg > 0 else rec3
    s14 = sum(daily) / visits if visits > 0 else 0.0
    if len(nz) >= 2 and _mean(nz) > 0:
        mu_nz = _mean(nz)
        cv = math.sqrt(_mean([(v - mu_nz) ** 2 for v in nz])) / mu_nz
    else:
        cv = 0.0
    ups = 0
    pairs = 0
    for a, b in zip(nz, nz[1:]):
        pairs += 1
        if b > a:
            ups += 1
    upd = (ups / pairs) if pairs else 0.0
    return {
        "slope": slope, "r2": r2, "mom": mom, "rec3": rec3, "rec7": rec7,
        "spike": spike, "rslope": rslope, "l3": l3, "surge": surge,
        "s14": s14, "cv": cv, "upd": upd,
        "favr": fav / visits if visits > 0 else 0.0,
        "sess": sess, "age": age, "visits": visits, "nz": len(nz),
        "last": daily[-1] if daily else 0.0,
    }


def platform_drift(games):
    """Median log growth of the established games (visits >= 25,000).

    This is the week-kind signal: viral weeks drift up, no-breakout weeks
    drift down hardest.  Uses a first-half / second-half split so it also
    works on the shorter 7-day public example.
    """
    ratios = []
    for g in games:
        if float(g.get("visits") or 0) < ELIGIBLE_VISITS:
            continue
        daily = [float(v) for v in g.get("daily_visits") or []]
        if len(daily) < 4:
            continue
        half = len(daily) // 2
        r = _log_ratio(_mean(daily[half:]), _mean(daily[:half]))
        if r != 0.0 or _mean(daily[:half]) > 0:
            ratios.append(r)
    return _median(ratios) if ratios else 0.0


def breakout_probability(f, drift):
    """P(game reaches 100,000 visits in the next 30 days)."""
    s = _clamp(f["slope"], -0.3, 0.5)
    need = max(BREAKOUT_VISITS - f["visits"], 1.0)
    if f["nz"] >= 7:
        x = [1.0,
             math.log(f["rec3"] + 1.0),
             s,
             _clamp(f["mom"], -1.0, 1.0),
             f["favr"],
             f["sess"] / 20.0,
             math.log(f["age"] + 1.0),
             drift,
             math.log(f["spike"]) if f["spike"] > 0 else 0.0,
             _clamp(f["rslope"], -1.0, 1.0),
             _clamp(f["l3"], -1.0, 1.0),
             s * s,
             math.log(f["rec7"] + 1.0),
             f["r2"],
             math.log(f["surge"] + 1.0) / 3.0,
             f["s14"] * 3.0,
             f["cv"],
             f["upd"],
             s * math.log(f["age"] + 1.0) / 5.0,
             f["favr"] * f["r2"]]
        mu = sum(w * v for w, v in zip(EST_W, x))
        sigma = EST_SIGMA
    else:
        lv = math.log(f["last"] + 1.0)
        x = [1.0,
             lv,
             f["favr"],
             f["sess"] / 20.0,
             drift,
             math.log(f["age"] + 1.0),
             f["favr"] * f["sess"] / 20.0,
             lv * lv / 50.0,
             f["sess"] / 20.0 * f["favr"] * 10.0,
             math.log(f["surge"] + 1.0) / 3.0]
        mu = sum(w * v for w, v in zip(NEW_W, x))
        sigma = NEW_SIGMA
    return _norm_cdf((mu - math.log(need)) / sigma)


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < EMPTY_DRIFT:
        return []  # no-breakout week: only the empty list scores
    scored = []
    for g in games:
        visits = float(g.get("visits") or 0)
        if visits >= ELIGIBLE_VISITS:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        f = game_features(g)
        p = breakout_probability(f, drift)
        if p >= PICK_THRESHOLD:
            scored.append((p, gid))
    # Most likely first; game id breaks ties so the output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:pick_cap(drift)]]


def _read_input(argv):
    """Return (snapshot, out_path or None).

    argv[1]/argv[2] are an explicit input/output pair (local runs);
    otherwise the grader layout /input/<id>.in -> /output/<id>.out;
    otherwise a snapshot on stdin, answer on stdout.
    """
    if len(argv) >= 2:
        with open(argv[1], "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        return snap, (argv[2] if len(argv) >= 3 else None)
    in_dir = "/input"
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        case_id = names[0][:-3]
        with open(os.path.join(in_dir, names[0]), "r",
                  encoding="utf-8") as fh:
            snap = json.load(fh)
        return snap, os.path.join("/output", case_id + ".out")
    text = sys.stdin.read()
    snap = json.loads(text) if text.strip() else {"games": []}
    return snap, None


def main(argv):
    try:
        snapshot, out_path = _read_input(argv)
        picks = rank(snapshot)
    except Exception:
        picks = []
        out_path = None
        try:
            if len(argv) >= 3:
                out_path = argv[2]
        except Exception:
            out_path = None
    text = json.dumps({"ranked": picks}, separators=(",", ":"))
    if out_path:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
