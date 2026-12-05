#!/usr/bin/env python3
"""Undervisited Radar: rank the games under 25,000 visits most likely to
pass 100,000 visits within 30 days of the snapshot.

For each eligible game a linear model over hand-built features estimates a
breakout score: recent level (spike-capped), growth across the two halves
of the window, the log-scale trend, flat and geometric coverage of the
visits still needed, favorites share and session length (staying power),
age, day-to-day consistency and the recent-vs-overall level ratio. The
score becomes a probability, shifted by the platform-wide drift of the
established games (the week's kind shows there: dead weeks drift down,
viral weeks up). The program then prints the number of picks that
maximises the expected contest score under a Poisson-binomial model of
how many breakouts the week holds, which yields an empty list exactly
when the week looks dead. Constants were fitted on the 12 public practice
snapshots shipped with the bounty kit. Deterministic: no randomness, no
clock reads. Python 3.13, standard library only.
"""

import json
import math
import os

# Fitted constants (feature order as in features()).
MU = (4.648500, 0.127457, 0.123526, 0.052467, 13.898710, 3.140818, 0.431957,
      -3.426810, -1.957676, 0.205903, 0.852258, 0.409165, 0.271766, 8.060291,
      0.007384)
SD = (1.477669, 0.239795, 0.204319, 0.029847, 7.748136, 1.105054, 0.676018,
      1.551312, 3.023429, 0.183199, 0.287697, 0.172539, 0.584978, 1.314990,
      0.014599)
W_MODEL = (0.9689, 0.0360, -0.4520, 0.3299, 0.1271, -0.3008, -0.3562, 0.5343,
           0.2389, 0.1559, -0.0224, 0.9550, 0.7074, -0.0047, 0.1328)
A_INT = -5.6172   # probability intercept
B_SCALE = 0.85    # probability scale on the model score
C_DRIFT = 2.25    # probability shift per unit of established-games drift

RANK_W = tuple(1.0 / math.log2(i + 1) for i in range(1, 11))
RANK_W_CUM = (0.0,) + tuple(sum(RANK_W[:i]) for i in range(1, 11))


def features(g):
    d = [float(v) for v in g.get("daily_visits", [])] or [0.0]
    n = len(d)
    sd_sorted = sorted(d)
    med = sd_sorted[n // 2] if n % 2 else 0.5 * (sd_sorted[n // 2 - 1] + sd_sorted[n // 2])
    cap = 4.0 * med if med > 0 else max(d)
    dc = [min(v, cap) for v in d]
    level3 = sum(dc[-3:]) / min(3, n)
    level_all = sum(dc) / n
    half = max(1, n // 2)
    first = sum(dc[:half]) / half
    second = sum(dc[-half:]) / half
    s_half = math.log((second + 2.0) / (first + 2.0)) / half
    ys = [math.log(v + 1.0) for v in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    slope = (sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den) if den else 0.0
    log_level = my + slope * ((n - 1) - mx)
    s_c = min(max(slope, -0.02), 0.20)
    geo = sum(math.exp(min(20.0, log_level + s_c * t)) for t in range(1, 31))
    visits = float(g.get("visits", 0))
    fav = float(g.get("favorites", 0)) / visits if visits > 0 else 0.0
    sess = float(g.get("avg_session_min", 0) or 0)
    age = float(g.get("days_since_release", 999) or 999)
    need = max(1.0, 100000.0 - visits)
    tot = sum(d)
    top_share = max(d) / tot if tot > 0 else 0.0
    act = sum(1 for v in d if v > 0) / n
    inc = sum(1 for i in range(1, n) if dc[i] > dc[i - 1]) / max(1, n - 1)
    return (
        math.log(level3 + 1.0),
        s_half,
        slope,
        fav,
        sess,
        math.log(min(age, 60.0)),
        max(0.0, math.log(age / 60.0)),
        math.log((30.0 * level3 + 1.0) / need),
        math.log((geo + 1.0) / need),
        top_share,
        act,
        inc,
        math.log((level3 + 1.0) / (level_all + 1.0)),
        math.log(visits + 1.0),
        fav * max(s_half, 0.0),
    )


def established_drift(games):
    pool = [g for g in games if float(g.get("visits", 0)) >= 25000.0]
    if len(pool) < 20:
        pool = games
    fa = 0.0
    fb = 0.0
    for g in pool:
        d = g.get("daily_visits", [])
        fa += sum(d[:7])
        fb += sum(d[-7:])
    return fb / fa if fa > 0 else 1.0


def choose_k(qs):
    """qs: breakout probabilities of all eligible games, sorted descending.
    Return the pick count maximising the expected contest score."""
    if not qs:
        return 0
    cap = 40
    dist = [0.0] * (cap + 1)
    dist[0] = 1.0
    for q in qs:
        nxt = [0.0] * (cap + 1)
        for t in range(cap + 1):
            if dist[t] == 0.0:
                continue
            nxt[t] += dist[t] * (1.0 - q)
            if t < cap:
                nxt[t + 1] += dist[t] * q
        dist = nxt
    best_k = 0
    best_e = dist[0]  # an empty list scores 1 exactly when nothing breaks out
    num = 0.0
    for k in range(1, 11):
        if k > len(qs):
            break
        num += RANK_W[k - 1] * qs[k - 1]
        den = 0.0
        for t in range(cap + 1):
            m = k if k > t else t
            if m > 10:
                m = 10
            den += dist[t] * RANK_W_CUM[m]
        e = num / den if den > 0 else 0.0
        if e > best_e + 1e-9:
            best_e = e
            best_k = k
    return best_k


def rank_snapshot(snap):
    games = snap.get("games", [])
    drift = established_drift(games)
    shift = C_DRIFT * (drift - 1.0)
    scored = []
    for g in games:
        visits = float(g.get("visits", 0))
        if visits >= 25000.0:
            continue
        x = features(g)
        s = 0.0
        for j in range(len(W_MODEL)):
            s += W_MODEL[j] * (x[j] - MU[j]) / SD[j]
        z = A_INT + B_SCALE * s + shift
        z = min(max(z, -30.0), 30.0)
        q = 1.0 / (1.0 + math.exp(-z))
        scored.append((g.get("id"), q))
    scored.sort(key=lambda t: (-t[1], t[0]))
    k = choose_k([q for _, q in scored])
    return [gid for gid, _ in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        answer = json.dumps({"ranked": ranked}, separators=(",", ":"))
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")


if __name__ == "__main__":
    main()
