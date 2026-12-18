"""Paper §6, Appendix C: tests of the mergeable summaries. Run: python experiments/8_mergeable_pooling/test_summaries.py   (also pytest-compatible)
Seeds fixed below. Covers known softmax merging results (Milakov & Gimelshein, arXiv:1805.02867;
Rabe & Staats, arXiv:2112.05682; FlashAttention, arXiv:2205.14135) plus the additions of the paper
(guarded identity, masked leaves, variant monoids, sparsemax rejection witness)."""
import math
import os
import random
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpmath  # noqa: E402
from summaries import (Arith, Softmax, NaiveSoftmax, Sigmoid, MaxPool, HardAttention, TopK,  # noqa: E402
                       softcap, alibi, sparsemax_attention, fold, tree_reduce)

mpmath.mp.dps = 60
MP, F64, F32 = Arith("mp"), Arith("f64"), Arith("f32")


# ------------------------------------------------------------------ helpers
def random_blocks(n, rng, n_blocks):
    """Random partition of range(n) into n_blocks blocks (some may be empty; unequal sizes)."""
    idx = list(range(n))
    rng.shuffle(idx)
    cuts = sorted(rng.randint(0, n) for _ in range(n_blocks - 1))
    bounds = [0] + cuts + [n]
    return [idx[bounds[b]:bounds[b + 1]] for b in range(n_blocks)]


def blockwise(V, scores, values, rng, n_blocks):
    blocks = random_blocks(len(scores), rng, n_blocks)
    summaries = []
    for blk in blocks:
        leaves = [V.leaf(scores[j], values[j], j) for j in blk]
        summaries.append(tree_reduce(V, leaves, rng))
    rng.shuffle(summaries)          # reduction order of blocks is arbitrary
    return tree_reduce(V, summaries, rng), blocks


def direct_softmax_mp(scores, values, smap=lambda s, j: s, d=None):
    d = d if d is not None else len(values[0])
    s =[smap(mpmath.mpf(x), j) for j, x in enumerate(scores)]
    s_ok = [(j, x) for j, x in enumerate(s) if x != mpmath.mpf("-inf")]
    if not s_ok:
        return [mpmath.mpf(0)] * d
    M = max(x for _, x in s_ok)
    w = {j: mpmath.exp(x - M) for j, x in s_ok}
    Z = sum(w.values())
    return [sum(w[j] * mpmath.mpf(values[j][c]) for j in w) / Z for c in range(d)]


def close(a, b, rel):
    scale = max(1e-300, max(abs(x) for x in b) if b else 1)
    return max(abs(x - y) for x, y in zip(a, b)) <= rel * scale


# ------------------------------------------------------------------ Test II (proposal §5)
def test_test_II():
    for A in (MP, F64, F32):
        V = Softmax(A, 1)
        b1 = fold(V, [V.leaf(0.0, [0.0])])
        b2 = fold(V, [V.leaf(0.0, [9.0]), V.leaf(0.0, [9.0])])
        avg_of_outputs = (V.final(b1)[0] + V.final(b2)[0]) / 2
        assert avg_of_outputs == 4.5
        assert V.final(V.merge(b1, b2))[0] == 6
        assert V.final(V.merge(b2, b1))[0] == 6
    # unnormalized (numerator, weight) form: (0,1)+(18,2)=(18,3)
    N = NaiveSoftmax(F64, 1)
    u = N.merge(N.leaf(0, [0]), N.merge(N.leaf(0, [9]), N.leaf(0, [9])))
    assert (u[0][0], u[1]) == (18, 3) and N.final(u)[0] == 6


# ------------------------------------------------------------------ identity / empty block
def test_identity_exact_all_variants():
    rng = random.Random(1)
    for A in (MP, F64, F32):
        variants = [Softmax(A, 3), Sigmoid(A, 3), MaxPool(A, 3), HardAttention(A, 3), TopK(A, 3, 2),
                    Softmax(A, 3, softcap(30.0, A)), Softmax(A, 3, alibi(0.25, 7, A))]
        for V in variants:
            for _ in range(20):
                leaves = [V.leaf(rng.uniform(-1000, 1000), [rng.gauss(0, 1) for _ in range(3)], j)
                          for j in range(rng.randint(1, 5))]
                a = fold(V, leaves)
                assert V.merge(V.EMPTY, a) == a       # bitwise, left identity
                assert V.merge(a, V.EMPTY) == a       # bitwise, right identity
            assert V.merge(V.EMPTY, V.EMPTY) == V.EMPTY


def test_unguarded_identity_is_nan():
    """Milakov & Gimelshein Eq.(4) taken literally: (-inf,0) (+) (-inf,0) evaluates exp(-inf - -inf) = NaN."""
    import numpy as np
    with np.errstate(invalid="ignore"):
        V = Softmax(F64, 1, guarded=False)
        m, u, z = V.merge(V.EMPTY, V.EMPTY)
    assert math.isnan(z) and math.isnan(u[0])


def test_masked_and_empty_rows():
    for A in (MP, F64, F32):
        V = Softmax(A, 2)
        ninf = float("-inf")
        # masked sender is the identity, not (-inf, v, 1)
        assert V.leaf(ninf, [5.0, 5.0]) == V.EMPTY
        all_masked = fold(V, [V.leaf(ninf, [5.0, 5.0]) for _ in range(4)])
        assert V.final(all_masked) == [0, 0]                 # empty-domain policy: 0
        mixed = fold(V, [V.leaf(ninf, [5.0, 5.0]), V.leaf(3.0, [1.0, 2.0])])
        assert V.final(mixed) == [1, 2]


# ------------------------------------------------------------------ monoid laws (high precision)
def test_monoid_laws_mp():
    rng = random.Random(2)
    V = Softmax(MP, 2)
    def rnd():
        k = rng.randint(0, 4)
        return fold(V, [V.leaf(rng.uniform(-1000, 1000), [rng.gauss(0, 1), rng.gauss(0, 1)]) for _ in range(k)])
    def psi(a):  # injective homomorphism into (max,+,+): (m, e^m u, e^m z)
        m, u, z = a
        if m == MP.ninf:
            return (m, [0, 0], 0)
        return (m, [mpmath.exp(m) * x for x in u], mpmath.exp(m) * z)
    def eq(a, b):
        pa, pb = psi(a), psi(b)
        if pa[0] != pb[0]:
            return False
        if pa[0] == MP.ninf:
            return True
        sc = mpmath.exp(pa[0])
        return all(abs(x - y) <= mpmath.mpf(10) ** -50 * sc for x, y in zip(pa[1] + [pa[2]], pb[1] + [pb[2]]))
    for _ in range(300):
        a, b, c = rnd(), rnd(), rnd()
        assert eq(V.merge(a, V.merge(b, c)), V.merge(V.merge(a, b), c))
        assert eq(V.merge(a, b), V.merge(b, a))
        # psi is a homomorphism
        pab, pa, pb = psi(V.merge(a, b)), psi(a), psi(b)
        assert pab[0] == max(pa[0], pb[0])


# ------------------------------------------------------------------ partitions and orders
def test_partitions_and_orders_softmax():
    rng = random.Random(3)
    for trial in range(60):
        n = rng.randint(0, 40)
        regime = trial % 4
        if regime == 0:
            scores = [rng.gauss(0, 3) for _ in range(n)]
        elif regime == 1:
            scores = [1000 + rng.gauss(0, 2) for _ in range(n)]
        elif regime == 2:
            scores = [-1000 + rng.gauss(0, 2) for _ in range(n)]
        else:
            scores = [rng.choice([-1000.0, 1000.0]) + rng.gauss(0, 2) for _ in range(n)]
        if n and rng.random() < 0.3:
            scores[rng.randrange(n)] = float("-inf")
        values = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(n)]
        ref = direct_softmax_mp(scores, values, d=3)
        for A, tol in ((MP, 1e-50), (F64, 1e-12), (F32, 1e-4)):
            V = Softmax(A, 3)
            out, _ = blockwise(V, scores, values, rng, rng.randint(1, 8))
            y = V.final(out)
            assert close([mpmath.mpf(float(t)) if A is not MP else t for t in y], ref, tol), (trial, A.kind)


def test_naive_overflows_stable_does_not():
    import numpy as np
    scores = [1000.0, 999.0, -1000.0]
    values = [[1.0], [2.0], [3.0]]
    ref = direct_softmax_mp(scores, values)
    for A in (F64, F32):
        with np.errstate(over="ignore", invalid="ignore"):
            Nv = NaiveSoftmax(A, 1)
            y = Nv.final(fold(Nv, [Nv.leaf(s, v) for s, v in zip(scores, values)]))
        assert not math.isfinite(y[0])
        V = Softmax(A, 1)
        y = V.final(fold(V, [V.leaf(s, v) for s, v in zip(scores, values)]))
        assert abs(float(y[0]) - float(ref[0])) < 1e-6


# ------------------------------------------------------------------ variants vs direct
def test_variants_vs_direct():
    rng = random.Random(4)
    for trial in range(40):
        n, d, i_q = rng.randint(0, 25), 2, 30
        scores = [rng.uniform(-60, 60) for _ in range(n)]
        values = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
        # softcap and ALiBi: pointwise score maps -> same softmax monoid (closure lemma)
        for smap_fac in (lambda A: softcap(20.0, A), lambda A: alibi(0.5, i_q, A)):
            V = Softmax(MP, d, smap_fac(MP))
            out, _ = blockwise(V, scores, values, rng, rng.randint(1, 6))
            assert close(V.final(out), direct_softmax_mp(scores, values, smap_fac(MP), d=d), 1e-45)
        # sigmoid
        V = Sigmoid(MP, d, bias=-math.log(max(n, 1)))
        out, _ = blockwise(V, scores, values, rng, rng.randint(1, 6))
        ref = [sum(V.leaf(scores[j], values[j])[c] for j in range(n)) for c in range(d)]
        assert close(out, ref, 1e-45) if n else out == V.EMPTY
        # max-pool
        V = MaxPool(MP, d)
        out, _ = blockwise(V, scores, values, rng, rng.randint(1, 6))
        assert V.final(out) == ([max(mpmath.mpf(values[j][c]) for j in range(n)) for c in range(d)] if n else [0, 0])
        # hard attention with ties (quantise scores to force ties)
        q = [float(round(s / 20)) for s in scores]
        V = HardAttention(MP, d)
        out, _ = blockwise(V, q, values, rng, rng.randint(1, 6))
        if n:
            M = max(q)
            tied = [values[j] for j in range(n) if q[j] == M]
            ref = [sum(mpmath.mpf(t[c]) for t in tied) / len(tied) for c in range(d)]
            assert close(V.final(out), ref, 1e-50)
        # top-k
        for k in (1, 3):
            V = TopK(MP, d, k)
            out, _ = blockwise(V, scores, values, rng, rng.randint(1, 6))
            top = sorted(range(n), key=lambda j: (-scores[j], j))[:k]
            ref = direct_softmax_mp([scores[j] for j in top], [values[j] for j in top], d=d) if n else [0, 0]
            assert close(V.final(out), ref, 1e-50)


def test_softmax_tropical_limit_is_hard_attention():
    """Softmax at temperature T -> 0 approaches HardAttention (tie-averaged)."""
    scores = [1.0, 3.0, 3.0, 2.0]
    values = [[1.0], [2.0], [4.0], [8.0]]
    y = direct_softmax_mp([s / 1e-3 for s in scores], values)
    assert abs(y[0] - 3) < 1e-100


# ------------------------------------------------------------------ complex scores (optional question)
def test_complex_scores_merge_ok_but_N_singular():
    """Over C the (u,z) sum monoid still merges, and a REAL running max m = max Re(s) still bounds
    |e^{s-m}| <= 1 (real m is central, so e^{s-m} = e^{-m} e^s also for quaternions).
    What fails is N: z = sum e^{s_j} can vanish, e.g. s = (0, i*pi) -> z = 0 exactly in reals."""
    s = [mpmath.mpc(1000, 0), mpmath.mpc(1000, mpmath.pi)]
    m = max(x.real for x in s)
    w = [mpmath.exp(x - m) for x in s]
    assert all(abs(t) <= 1 for t in w)
    z = mpmath.fsum(w)
    assert abs(z) < mpmath.mpf(10) ** -55        # cancellation: N(u,z)=u/z undefined/ill-conditioned
    # blockwise merge still equals direct for generic complex scores
    rng = random.Random(5)
    sc = [mpmath.mpc(rng.uniform(-900, 900), rng.uniform(-3, 3)) for _ in range(12)]
    vv = [mpmath.mpf(rng.gauss(0, 1)) for _ in range(12)]
    def summ(idx):
        if not idx:
            return (mpmath.mpf("-inf"), 0, 0)
        mm = max(sc[j].real for j in idx)
        return (mm, mpmath.fsum(mpmath.exp(sc[j] - mm) * vv[j] for j in idx), mpmath.fsum(mpmath.exp(sc[j] - mm) for j in idx))
    def mrg(a, b):
        if a[0] == mpmath.mpf("-inf"):
            return b
        if b[0] == mpmath.mpf("-inf"):
            return a
        M = max(a[0], b[0])
        return (M, a[1] * mpmath.exp(a[0] - M) + b[1] * mpmath.exp(b[0] - M), a[2] * mpmath.exp(a[0] - M) + b[2] * mpmath.exp(b[0] - M))
    whole = summ(list(range(12)))
    parts = mrg(mrg(summ([0, 5, 7]), summ([])), summ([1, 2, 3, 4, 6, 8, 9, 10, 11]))
    assert abs(whole[1] / whole[2] - parts[1] / parts[2]) < mpmath.mpf(10) ** -50


# ------------------------------------------------------------------ sparsemax rejection witness
def G(B, t):
    return sum(max(s - t, 0) for s in B)


def test_sparsemax_rejection_witness():
    """Two bags with equal count, sum and sum of squares (so any summary built from these moments
    and the values collides), both fully supported, separated by a one-item context (c, value 1).
    This instantiates the separation lemma (paper Appendix C)."""
    k = F(1, 20)
    B1 = [1 * k, 5 * k, 6 * k]
    B2 = [2 * k, 3 * k, 7 * k]
    assert len(B1) == len(B2) and sum(B1) == sum(B2) and sum(x * x for x in B1) == sum(x * x for x in B2)
    for B in (B1, B2):
        y, tau = sparsemax_attention(B, [[0]] * 3)
        assert all(s > tau for s in B)      # full support
    seps = []
    for num in range(0, 61):
        c = F(num, 40)
        y1, t1 = sparsemax_attention(B1 + [c], [[0]] * 3 + [[1]])
        y2, t2 = sparsemax_attention(B2 + [c], [[0]] * 3 + [[1]])
        # y solves y + G_B(c - y) = 1
        assert y1[0] + G(B1, c - y1[0]) == 1 and y2[0] + G(B2, c - y2[0]) == 1
        if y1 != y2:
            seps.append(c)
    assert seps, "no separating context found"
    # The witness pair satisfies the pair condition sup tau < inf theta_1
    t1 = sparsemax_attention(B1, [[0]] * 3)[1]
    t2 = sparsemax_attention(B2, [[0]] * 3)[1]
    assert max(t1, t2) < min(B1 + B2)
    return seps


def test_sparsemax_restricted_set_pairs_separated():
    """Restricted open set U'_n = {theta strictly increasing, |theta_j| < 1/(4n)}.
    On U'_n: tau_B = mean - 1/n < -3/(4n) < -1/(4n) < every theta_j of every member, so all kinks
    of both bags lie in the revealed range t > max(tau_B, tau_B'). Sample random pairs (exact
    Fractions), check the uniform bound, and exhibit a separating one-item context
    c = t + 1 - G_B(t) at a kink t where G_B and G_B' differ."""
    rng = random.Random(7)
    for n in (1, 2, 3, 5, 8):
        eps = F(1, 4 * n)
        for _ in range(40):
            def draw():
                th = sorted(F(rng.randrange(-999, 1000), 1000) * eps for _ in range(n))
                return th
            A, Bb = draw(), draw()
            if A == Bb or len(set(A)) < n or len(set(Bb)) < n:
                continue
            tA = sparsemax_attention(A, [[0]] * n)[1]
            tB = sparsemax_attention(Bb, [[0]] * n)[1]
            assert max(tA, tB) < -3 * eps < -eps < min(A + Bb)       # uniform bound on U'_n
            assert tA == sum(A) / n - F(1, n) and tB == sum(Bb) / n - F(1, n)
            # two PL functions with kinks in K, both 0 beyond max K, agree iff they agree on K and at tau*
            ts = sorted(set(A + Bb + [max(tA, tB)]))
            t = next(t for t in ts if G(A, t) != G(Bb, t))           # exists since A != Bb
            if t <= max(tA, tB):  # only possible if tA != tB: separate by onset instead
                c = (tA + tB) / 2
            else:
                c = t + 1 - G(A, t)
            yA = sparsemax_attention(A + [c], [[0]] * n + [[1]])[0][0]
            yB = sparsemax_attention(Bb + [c], [[0]] * n + [[1]])[0][0]
            assert yA != yB, (n, A, Bb, c)


# ------------------------------------------------------------------ regularity class
def test_hard_and_topk_merges_are_discontinuous():
    """Hard-attention and top-k merges are NOT continuous, so their sizes need the
    definable (o-minimal) regularity class (paper §6), not the continuous one."""
    H = HardAttention(F64, 1)
    b = H.leaf(0.0, [5.0])
    at0 = H.merge(H.leaf(0.0, [1.0]), b)
    near = H.merge(H.leaf(1e-12, [1.0]), b)
    assert at0 == (0.0, [6.0], 2.0) and near == (1e-12, [1.0], 1.0)  # jumps as eps -> 0+
    T = TopK(F64, 1, 1)
    x = T.leaf(0.0, [5.0], j=2)
    lo = T.merge(T.leaf(-1e-12, [1.0], j=1), x)
    hi = T.merge(T.leaf(+1e-12, [1.0], j=1), x)
    assert lo[0][2] == (5.0,) and hi[0][2] == (1.0,)  # kept value jumps 5 -> 1


def _sign_vector(xs):
    return tuple((a > b) - (a < b) for i, a in enumerate(xs) for b in xs[i + 1:])


def test_hard_and_topk_merges_are_semialgebraic():
    """Empirical check of the semialgebraic description: on each cell fixed by the sign
    vector of pairwise score comparisons (indices are fixed, so their comparisons are constant),
    every output coordinate is one FIXED 0/1-linear combination of input coordinates. Finitely
    many cells cut out by polynomial sign conditions, a polynomial map on each => semialgebraic."""
    rng = random.Random(31)
    H = HardAttention(F64, 1)
    T = TopK(F64, 1, 2)
    pat_h, pat_t = {}, {}
    combos = [(1, 0), (0, 1), (1, 1)]
    for _ in range(3000):
        sa, sb = rng.choice([0.0, 1.0, 2.0]), rng.choice([0.0, 1.0, 2.0])
        va, vb = rng.uniform(-1, 1), rng.uniform(-1, 1)
        out = H.merge(H.leaf(sa, [va]), H.leaf(sb, [vb]))
        cfs = [cf for cf in combos if abs(out[1][0] - (cf[0] * va + cf[1] * vb)) < 1e-12]
        assert len(cfs) == 1, (sa, sb, out)
        assert pat_h.setdefault(_sign_vector([sa, sb]), cfs[0]) == cfs[0]
        ss = [rng.choice([0.0, 1.0, 2.0]) for _ in range(4)]
        vs = [rng.uniform(-1, 1) for _ in range(4)]
        L = [T.leaf(s, [v], j=j) for j, (s, v) in enumerate(zip(ss, vs))]
        out = T.merge(T.merge(L[0], L[1]), T.merge(L[2], L[3]))
        sel = tuple(vs.index(v[0]) for _, _, v in out)  # which input slot each output slot copies
        assert pat_t.setdefault(_sign_vector(ss), sel) == sel
    assert len(pat_h) == 3 and len(pat_t) > 20  # finitely many cells, each visited consistently


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                r = fn()
                print("PASS", name, "" if r is None else f"-> {len(r)} separating contexts, first c={r[0]}")
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    print("failures:", fails)
    sys.exit(1 if fails else 0)
