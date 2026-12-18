"""Paper §6: per-query mergeable summaries written as (m, (+), N).

Each variant is a triple:
    leaf(s, v)    -> summary   (m: score s = score(x_i, x_j, e_ij) and value v of one sender)
    merge(a, b)   -> summary   (the binary operator (+); commutative monoid)
    EMPTY                      (identity element; summary of an empty block)
    final(a)      -> output    (N)
For a fixed query i, out = final(fold(merge, map(leaf, D_i), EMPTY)).

The arithmetic module `xp` is pluggable so the same code runs in numpy float32/float64
and in mpmath (high-precision reference).  Values v are lists of length d.
"""
import math

NEG_INF = float("-inf")


class Arith:
    """Scalar arithmetic backend. kind in {'f32','f64','mp'}."""

    def __init__(self, kind):
        self.kind = kind
        if kind == "mp":
            import mpmath
            self.mp = mpmath
            self.c = mpmath.mpf
            self.exp = mpmath.exp
            self.log = mpmath.log
            self.tanh = mpmath.tanh
        else:
            import numpy as np
            self.np = np
            t = np.float32 if kind == "f32" else np.float64
            self.c = t
            self.exp = lambda x: t(np.exp(t(x)))
            self.log = lambda x: t(np.log(t(x)))
            self.tanh = lambda x: t(np.tanh(t(x)))
        self.ninf = self.c(NEG_INF)

    def vec(self, v):
        return [self.c(x) for x in v]


# ---------------------------------------------------------------- softmax (stable)
class Softmax:
    """Stable softmax summary (m, u, z): running max m, scaled numerator u, scaled denominator z.
    Semantics: represents (e^m u, e^m z) = (sum e^{s_j} v_j, sum e^{s_j}).
    EMPTY = (-inf, 0, 0).  Merge is Milakov & Gimelshein Eq.(4) extended to the value numerator, with a GUARD
    for the identity (unguarded Eq.(4) gives exp(-inf - -inf) = NaN).
    score_map: pointwise score transform folded into m (softcap, ALiBi bias, scale)."""

    def __init__(self, A, d, score_map=None, guarded=True):
        self.A, self.d, self.guarded = A, d, guarded
        self.score_map = score_map or (lambda s, j: s)
        self.EMPTY = (A.ninf, [A.c(0)] * d, A.c(0))

    def leaf(self, s, v, j=0):
        A = self.A
        s = self.score_map(A.c(s), j)
        if s == A.ninf:          # masked sender -> identity, NOT (-inf, v, 1)
            return self.EMPTY
        return (s, A.vec(v), A.c(1))

    def merge(self, a, b):
        A = self.A
        ma, ua, za = a
        mb, ub, zb = b
        if self.guarded:
            if ma == A.ninf:
                return b
            if mb == A.ninf:
                return a
        M = ma if ma >= mb else mb
        ea, eb = A.exp(ma - M), A.exp(mb - M)
        return (M, [x * ea + y * eb for x, y in zip(ua, ub)], za * ea + zb * eb)

    def final(self, a, empty_policy=0):
        m, u, z = a
        if m == self.A.ninf:
            return [self.A.c(empty_policy)] * self.d
        return [x / z for x in u]


def softcap(c, A):
    return lambda s, j: A.c(c) * A.tanh(s / A.c(c))


def alibi(slope, i, A):
    # causal ALiBi bias slope*(j - i); j is the sender position
    return lambda s, j: s + A.c(slope) * A.c(j - i)


# ---------------------------------------------------------------- unstable softmax (for contrast)
class NaiveSoftmax:
    """(u, z) without running max: minimal real-arithmetic summary (size d+1), overflows in floats."""

    def __init__(self, A, d):
        self.A, self.d = A, d
        self.EMPTY = ([A.c(0)] * d, A.c(0))

    def leaf(self, s, v, j=0):
        e = self.A.exp(self.A.c(s))
        return ([e * x for x in self.A.vec(v)], e)

    def merge(self, a, b):
        return ([x + y for x, y in zip(a[0], b[0])], a[1] + b[1])

    def final(self, a):
        return [x / a[1] for x in a[0]]


# ---------------------------------------------------------------- sigmoid attention
class Sigmoid:
    """Sigmoid attention sum_j sigma(s_j + b) v_j: (R^d, +), size d, no max needed."""

    def __init__(self, A, d, bias=0.0):
        self.A, self.d, self.b = A, d, bias
        self.EMPTY = [A.c(0)] * d

    def leaf(self, s, v, j=0):
        A = self.A
        x = A.c(s) + A.c(self.b)
        # numerically safe logistic
        g = A.c(1) / (A.c(1) + A.exp(-x)) if x >= 0 else A.exp(x) / (A.c(1) + A.exp(x))
        return [g * t for t in A.vec(v)]

    def merge(self, a, b):
        return [x + y for x, y in zip(a, b)]

    def final(self, a):
        return a


# ---------------------------------------------------------------- max pooling of values
class MaxPool:
    """Componentwise max of values (score-independent): ((R u -inf)^d, max), identity -inf."""

    def __init__(self, A, d):
        self.A, self.d = A, d
        self.EMPTY = [A.ninf] * d

    def leaf(self, s, v, j=0):
        return self.A.vec(v)

    def merge(self, a, b):
        return [x if x >= y else y for x, y in zip(a, b)]

    def final(self, a, empty_policy=0):
        return [self.A.c(empty_policy) if x == self.A.ninf else x for x in a]


# ---------------------------------------------------------------- hard attention (tropical softmax)
class HardAttention:
    """Value(s) at the argmax score, ties averaged: (m, sum_{s=m} v, count). Tropical limit of Softmax."""

    def __init__(self, A, d):
        self.A, self.d = A, d
        self.EMPTY = (A.ninf, [A.c(0)] * d, A.c(0))

    def leaf(self, s, v, j=0):
        s = self.A.c(s)
        return self.EMPTY if s == self.A.ninf else (s, self.A.vec(v), self.A.c(1))

    def merge(self, a, b):
        if a[0] > b[0]:
            return a
        if b[0] > a[0]:
            return b
        return (a[0], [x + y for x, y in zip(a[1], b[1])], a[2] + b[2])

    def final(self, a, empty_policy=0):
        if a[0] == self.A.ninf:
            return [self.A.c(empty_policy)] * self.d
        return [x / a[2] for x in a[1]]


# ---------------------------------------------------------------- top-k softmax
class TopK:
    """Softmax over the k highest scores. Summary: tuple of <= k (s, j, v) sorted; size k(d+2) incl. index
    for a deterministic, commutative tie-break.  Merge = top-k of union; identity = ()."""

    def __init__(self, A, d, k):
        self.A, self.d, self.k = A, d, k
        self.EMPTY = ()

    def leaf(self, s, v, j=0):
        s = self.A.c(s)
        return () if s == self.A.ninf else ((s, j, tuple(self.A.vec(v))),)

    def merge(self, a, b):
        return tuple(sorted(a + b, key=lambda t: (-t[0], t[1]))[: self.k])

    def final(self, a, empty_policy=0):
        A = self.A
        if not a:
            return [A.c(empty_policy)] * self.d
        sm = Softmax(A, self.d)
        acc = sm.EMPTY
        for s, j, v in a:
            acc = sm.merge(acc, sm.leaf(s, list(v)))
        return sm.final(acc)


# ---------------------------------------------------------------- sparsemax (rejected: no fixed-size summary)
def sparsemax_attention(scores, values):
    """Direct (whole-bag) sparsemax attention, exact for Fraction/float inputs. Returns (y, tau)."""
    s = sorted(scores, reverse=True)
    cum, k_sup, tau = 0, 0, None
    for k, sk in enumerate(s, start=1):
        cum += sk
        t = (cum - 1) / k
        if sk > t:
            k_sup, tau = k, t
    d = len(values[0])
    y = [0] * d
    for sj, vj in zip(scores, values):
        w = sj - tau
        if w > 0:
            for c in range(d):
                y[c] += w * vj[c]
    return y, tau


# ---------------------------------------------------------------- generic helpers
def fold(V, leaves):
    acc = V.EMPTY
    for x in leaves:
        acc = V.merge(acc, x)
    return acc


def tree_reduce(V, items, rng):
    """Reduce a list of summaries with a random binary-tree shape (random reduction order)."""
    items = list(items)
    if not items:
        return V.EMPTY
    while len(items) > 1:
        i = rng.randrange(len(items) - 1)
        items[i:i + 2] = [V.merge(items[i], items[i + 1])]
    return items[0]
