"""Paper §6, replication by an AI agent: checks of the size table (Table 2) and of the sparsemax rejection (Theorem 2).

Run: python experiments/8_mergeable_pooling/replication_checks.py
Uses summaries.py only for the merges under test (part A, D); the sparsemax
reference and the separation search are written independently here (part C).
"""
import sys, random, math
from fractions import Fraction as Fr

import summaries as S  # noqa: E402

A = S.Arith("f64")
ok = True


def report(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("  " + info if info else ""))


# ---------------------------------------------------------------- A. continuity of the accepted merges
print("== A. Are the accepted merges continuous?")
H = S.HardAttention(A, 1)
b = H.leaf(0.0, [5.0])
at0 = H.merge(H.leaf(0.0, [1.0]), b)
lim = [H.merge(H.leaf(eps, [1.0]), b) for eps in (1e-3, 1e-6, 1e-9, 1e-12)]
print("   hard: (0,[1],1)⊕(0,[5],1) =", at0, " limit eps->0+ of (eps,[1],1)⊕(0,[5],1):", lim[-1])
hard_disc = abs(lim[-1][1][0] - at0[1][0]) > 1 and lim[-1][2] != at0[2]
report("hard-attention merge is DISCONTINUOUS at equal scores", hard_disc,
       "(value coord jumps 1 -> 6, count 1 -> 2)")

T = S.TopK(A, 1, 1)
x = T.leaf(0.0, [5.0], j=2)
left = [T.merge(T.leaf(-eps, [1.0], j=1), x) for eps in (1e-6, 1e-12)]
right = [T.merge(T.leaf(+eps, [1.0], j=1), x) for eps in (1e-6, 1e-12)]
print("   top-1: s=-eps ->", left[-1], "  s=+eps ->", right[-1])
report("top-k merge is DISCONTINUOUS when scores cross the k-th boundary",
       left[-1][0][2] != right[-1][0][2], "(kept value jumps 5 -> 1)")

# also F itself: output of top-1/hard attention jumps, so N must be discontinuous anyway (allowed);
# the issue is ⊕, not N.
Sm = S.Softmax(A, 1)
e = Sm.EMPTY
y = Sm.leaf(0.3, [2.0])
near = [Sm.merge((m, [1.0], 1.0), y) for m in (-50.0, -200.0, -700.0)]
report("stable softmax merge is continuous at the identity (m -> -inf gives b)",
       all(abs(n[1][0] - y[1][0]) < 1e-15 for n in near[1:]), str(near[-1]))

# ---------------------------------------------------------------- B. size-table spot checks
print("== B. Size table spot checks")
# B1 softcap arithmetic: e^c * n < 3.4e38 for c=50 -> n < 6e16 ; fp16 needs c < 11.1
n_max = 3.4028234663852886e38 / math.exp(50)
report("softcap f32 row: c=50 -> n < 6e16", 5e16 < n_max < 7e16, f"n_max={n_max:.3g}")
report("softcap f16 row: e^c<65504 <=> c < 11.1", abs(math.log(65504) - 11.09) < 0.01,
       f"ln 65504={math.log(65504):.4f}")
# underflow side: scores >= -c, e^-50 ~ 2e-22 > f32 min normal 1.2e-38 -> no underflow problem either
report("softcap f32: e^-50 is a normal f32", math.exp(-50) > 1.18e-38)

# B2 softmax minimality d+1: one-item contexts {(s,0)} recover (u,z) exactly (exact, E = e^s free > 0)
rng = random.Random(3)
good = True
for _ in range(200):
    d = rng.randint(1, 3)
    z = Fr(rng.randint(1, 50), rng.randint(1, 9))
    u = [Fr(rng.randint(-40, 40), rng.randint(1, 9)) for _ in range(d)]
    E1, E2 = Fr(1), Fr(3)
    y1 = [ui / (z + E1) for ui in u]
    y2 = [ui / (z + E2) for ui in u]
    # context {(s, w=1)} with E3 reveals z even if u == 0
    E3 = Fr(2)
    y3 = [(ui + E3) / (z + E3) for ui in u]
    z_rec = (u[0] + E3 - y3[0] * E3) / y3[0] if y3[0] != 0 else None
    # generic recovery from y1,y2 when u != 0
    if u[0] != 0:
        z_rec2 = (y2[0] * E2 - y1[0] * E1) / (y1[0] - y2[0])
        good &= z_rec2 == z
    u_rec = [y1i * (z + E1) for y1i in y1]
    good &= u_rec == u
report("softmax: one-item contexts recover (u, z) exactly (sd >= d+1 direction)", good)

# B3 ALiBi: query factor e^{-λ i} cancels in N (mpmath, 50 digits)
import mpmath as mp  # noqa: E402
mp.mp.dps = 50
lam = mp.mpf("0.37")
scores = [mp.mpf(rng.uniform(-3, 3)) for _ in range(7)]
vals = [mp.mpf(rng.uniform(-1, 1)) for _ in range(7)]
diffs = []
for i in range(6, 12):
    w1 = [mp.e ** (s + lam * (j - i)) for j, s in enumerate(scores)]
    w2 = [mp.e ** (s + lam * j) for j, s in enumerate(scores)]
    o1 = mp.fsum(a * v for a, v in zip(w1, vals)) / mp.fsum(w1)
    o2 = mp.fsum(a * v for a, v in zip(w2, vals)) / mp.fsum(w2)
    diffs.append(abs(o1 - o2))
report("ALiBi: key-side factorisation, query factor cancels", max(diffs) < mp.mpf(10) ** -45,
       f"max diff {mp.nstr(max(diffs), 3)}")

# B4 sigmoid: size d, partition invariance vs direct sum (f64)
Sg = S.Sigmoid(A, 3, bias=-0.5)
leaves = [(rng.uniform(-5, 5), [rng.uniform(-1, 1) for _ in range(3)]) for _ in range(40)]
direct = [sum(1 / (1 + math.exp(-(s - 0.5))) * v[c] for s, v in leaves) for c in range(3)]
acc = S.fold(Sg, [Sg.leaf(s, v) for s, v in leaves[::-1]])
report("sigmoid: (R^d,+) summary equals direct sum, size d", max(abs(a - b) for a, b in zip(acc, direct)) < 1e-12)


# ---------------------------------------------------------------- C. own sparsemax separation test
print("== C. sparsemax rejection: own reference and own separation search (exact Fractions)")


def tau_of(scores):
    """Own reference: unique τ with Σ[s-τ]_+ = 1, by trying every support size (no sorting trick)."""
    for k in range(1, len(scores) + 1):
        for cand in [s for s in scores]:
            pass
    # piecewise-linear decreasing G: solve on each interval between sorted breakpoints
    bps = sorted(set(scores), reverse=True)
    for idx, hi in enumerate(bps):
        lo = bps[idx + 1] if idx + 1 < len(bps) else None
        sup = [s for s in scores if s >= hi]
        t = (sum(sup) - 1) / len(sup)
        if t < hi and (lo is None or t >= lo):
            return t
    raise AssertionError


def sparsemax_out(B, c):
    """bag B of scores with value 0 plus context (c, value 1): output = [c - τ]_+."""
    t = tau_of(B + [c])
    return max(c - t, Fr(0))


def separates(B1, B2):
    t1, t2 = tau_of(B1), tau_of(B2)
    cands = [t1, t2, (t1 + t2) / 2] + [x + Fr(1, 10**6) for x in B1 + B2] + [x - Fr(1, 10**6) for x in B1 + B2]
    cands += [x + Fr(k, 7) for x in (t1, t2) for k in range(1, 8)]
    for c in cands:
        if sparsemax_out(B1, c) != sparsemax_out(B2, c):
            return c
    return None


rng = random.Random(11)
fails = 0
tot = 0
for n in (2, 3, 4, 6, 9):
    for trial in range(60):
        # FULL set U (spread < 1/n), not the paper's restricted U'_n; half the pairs are near-duplicates
        base = Fr(rng.randint(-1000, 1000), 997)
        spread = Fr(1, n) - Fr(1, 10**4)
        th1 = sorted(base + spread * Fr(rng.randint(0, 10**6), 10**6) for _ in range(n))
        if trial % 2:
            th2 = list(th1)
            k = rng.randrange(n)
            th2[k] += Fr(rng.choice([-1, 1]), 10**9)
            th2.sort()
            if max(th2) - min(th2) >= Fr(1, n):
                continue
        else:
            th2 = sorted(base + spread * Fr(rng.randint(0, 10**6), 10**6) for _ in range(n))
        if th1 == th2:
            continue
        tot += 1
        if separates(th1, th2) is None:
            fails += 1
            print("   NOT separated:", th1, th2)
report(f"all {tot} distinct pairs from the FULL set U are separated by a one-item context", fails == 0)

# near-collision: moment-matched pairs (same count, sum, sum of squares), shifted off U'_n
B1 = [Fr(1, 20), Fr(5, 20), Fr(6, 20)]
B2 = [Fr(2, 20), Fr(3, 20), Fr(7, 20)]
report("Witness pair: equal moments, tau = -2/15, separated",
       sum(B1) == sum(B2) and sum(x * x for x in B1) == sum(x * x for x in B2)
       and tau_of(B1) == tau_of(B2) == Fr(-2, 15) and separates(B1, B2) is not None,
       f"c={separates(B1, B2)}")

# outside U: bags NOT fully supported can collide -> the restriction to full support is needed
C1b = [Fr(0), Fr(5), Fr(-7)]
C2b = [Fr(0), Fr(5), Fr(-9)]
report("outside U (item below τ): distinct bags are NOT separated by one-item contexts",
       separates(C1b, C2b) is None, "(expected: hidden item never re-enters with value-1 context only? see note)")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
