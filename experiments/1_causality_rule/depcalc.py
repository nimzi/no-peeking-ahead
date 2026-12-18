"""The causality rule (paper §3): a static dependency rule for sequence-layer expressions,
with exact semantics and brute-force checks of soundness.

Run:  python experiments/1_causality_rule/depcalc.py      (exact Fractions, seed 0)

Abstract domain: a relation Dep ⊆ [n]x[n], (i,j) in Dep  <=>  output i MAY depend on input j.
  serial composition  -> Boolean relational product  G∘F = {(i,j): ∃k (i,k)∈G, (k,j)∈F}
  parallel / pointwise -> union
  residual x + f(x)   -> I ∪ Dep(f)   (just a pointwise node over two branches)
  five-part layer     -> I(query/self) ∪ Rval∘Dep(arg) ∪ Rsel∘Dep(sel)
       Rval = may-set of value senders (⊇ D_i(x) for every x),
       Rsel = positions R itself reads (query/selector/router/normalisation statistics).
  chunked scan        -> intra-chunk causal ∪ lift(inter-chunk carry relation read off the
                         decay support and the REDUCED axis of the inter-chunk einsum).
Semantic dependency: DepSem(f)(i,j) = 1 iff ∃x, v: f(x)_i != f(x[j:=v])_i  (x over a product domain).
Causal (prefix-invariant, Kim et al., arXiv:2608.22876, §2.1) iff DepSem ⊆ C = {(i,j): j<=i}.
"""
from fractions import Fraction as F
from itertools import product
import random

# ---------------------------------------------------------------- relations
def I(n): return frozenset((i, i) for i in range(n))
def full(n): return frozenset(product(range(n), repeat=2))
def C(n): return frozenset((i, j) for i in range(n) for j in range(n) if j <= i)
def win(n, w): return frozenset((i, j) for i in range(n) for j in range(n) if 0 <= i - j <= w)
def offs(n, A): return frozenset((i, j) for i in range(n) for j in range(n) if i - j in A)
def sym(n, w): return frozenset((i, j) for i in range(n) for j in range(n) if abs(i - j) <= w)
def comp(G, Fr):  # Boolean relational composition G∘F
    by_k = {}
    for k, j in Fr: by_k.setdefault(k, set()).add(j)
    return frozenset((i, j) for i, k in G for j in by_k.get(k, ()))
def causal(R): return all(j <= i for i, j in R)
def future_edges(R): return sorted((i, j) for i, j in R if j > i)

# ---------------------------------------------------------------- expressions
class E:
    def ev(self, x, cache=None):
        cache = {} if cache is None else cache
        if id(self) not in cache: cache[id(self)] = self._ev(x, cache)
        return cache[id(self)]

class Inp(E):
    def dep(self, n): return I(n)
    def _ev(self, x, c): return list(x)

class Pw(E):
    """positionwise combination of branches (parallel -> union)."""
    def __init__(self, fn, *args): self.fn, self.args = fn, args
    def dep(self, n): return frozenset().union(*(a.dep(n) for a in self.args))
    def _ev(self, x, c):
        vs = [a.ev(x, c) for a in self.args]
        return [self.fn(*(v[i] for v in vs)) for i in range(len(x))]

class Shift(E):
    """y_i = x_{i-k} (zero padding)."""
    def __init__(self, k, arg): self.k, self.arg = k, arg
    def dep(self, n):
        return comp(frozenset((i, i - self.k) for i in range(n) if 0 <= i - self.k < n), self.arg.dep(n))
    def _ev(self, x, c):
        a = self.arg.ev(x, c); n = len(a)
        return [a[i - self.k] if 0 <= i - self.k < n else 0 for i in range(n)]

class Mix(E):
    """five-part layer. phi(a, s, i) -> value; contract: reads a_i, s|Rsel(i), a|Rval(i) only."""
    def __init__(self, name, rval, rsel, phi, arg, sel=None, self_read=True):
        self.name, self.rval, self.rsel, self.phi = name, rval, rsel, phi
        self.arg, self.sel, self.self_read = arg, (sel or arg), self_read
    def dep(self, n):
        d = comp(self.rval(n), self.arg.dep(n)) | comp(self.rsel(n), self.sel.dep(n))
        return d | self.arg.dep(n) if self.self_read else d
    def _ev(self, x, c):
        a, s = self.arg.ev(x, c), self.sel.ev(x, c)
        return [self.phi(a, s, i) for i in range(len(a))]

class ChunkScan(E):
    """h_t = a h_{t-1} + x_t computed in chunks of length L (SSD-style schedule, Dao & Gu, arXiv:2405.21060, §6).
    Inter-chunk step: carry[o] = sum over the reduced axis of M[o, i] * S[i], M[o,i] != 0 iff i < o.
    reduce='in'  : reference (sum over input-chunk axis i)            -> chunk o reads chunks i < o
    reduce='out' : Zamba2/Nemotron-H bug (Kim et al., arXiv:2608.22876, §3.8.4, sum over o) -> chunk c reads chunks o > c
    The static rule reads only the support of M and which axis is reduced (no values)."""
    def __init__(self, L, reduce, arg, a=F(1, 2)): self.L, self.reduce, self.arg, self.a = L, reduce, arg, a
    def chunk_rel(self, nc):
        M = {(o, i) for o in range(nc) for i in range(nc) if i < o}       # decay support
        return M if self.reduce == 'in' else {(i, o) for (o, i) in M}     # output index = kept axis
    def dep(self, n):
        L = self.L; nc = (n + L - 1) // L
        K = self.chunk_rel(nc)
        R = frozenset((t, s) for t in range(n) for s in range(n)
                      if (t // L == s // L and s <= t) or (t // L, s // L) in K)
        return comp(R, self.arg.dep(n))
    def _ev(self, x, c):
        a, L, xs = self.a, self.L, self.arg.ev(x, c); n = len(xs); nc = (n + L - 1) // L
        end = lambda ch: min(n, (ch + 1) * L) - 1
        S = [sum((a ** (end(ch) - s) * xs[s] for s in range(ch * L, end(ch) + 1)), F(0)) for ch in range(nc)]
        M = lambda o, i: a ** (L * (o - i)) if i < o else 0
        if self.reduce == 'in': carry = [sum((M(o, i) * S[i] for i in range(nc)), F(0)) for o in range(nc)]
        else: carry = [sum((M(o, ch) * S[o] for o in range(nc)), F(0)) for ch in range(nc)]
        out = []
        for t in range(n):
            ch = t // L
            intra = sum((a ** (t - s) * xs[s] for s in range(ch * L, t + 1)), F(0))
            out.append(intra + a ** (t - ch * L + 1) * carry[ch])
        return out

# ------------------------------------------- input-dependent scan (paper Appendix A, scan lemma)
def P(a, r1, r2):  # prod_{r=r1}^{r2} a_r, empty product = 1
    out = F(1)
    for r in range(r1, r2 + 1): out *= a[r]
    return out

def chunked_scan(a, b, L, reduce):
    """h_t = a_t h_{t-1} + b_t (h_{-1}=0) with input-dependent a, SSD-style chunk schedule.
    S[i] = sum_{s in chunk i} P(s+1, end i) b_s ; M(o,i) = P(start(i+1), end(o-1)) for i<o.
    'in' : carry[o] = sum_{i<o} M(o,i) S[i]  (reference; carry[o] = h_{start(o)-1})
    'out': carry[c] = sum_{o>c} M(o,c) S[o]  (reduction over the output axis: the bug)."""
    n = len(b); nc = (n + L - 1) // L
    st = lambda ch: ch * L; en = lambda ch: min(n, (ch + 1) * L) - 1
    S = [sum((P(a, s + 1, en(ch)) * b[s] for s in range(st(ch), en(ch) + 1)), F(0)) for ch in range(nc)]
    M = lambda o, i: P(a, st(i + 1), en(o - 1)) if i < o else F(0)
    if reduce == 'in': carry = [sum((M(o, i) * S[i] for i in range(nc)), F(0)) for o in range(nc)]
    else: carry = [sum((M(o, c) * S[o] for o in range(nc)), F(0)) for c in range(nc)]
    out = []
    for t in range(n):
        ch = t // L
        intra = sum((P(a, s + 1, t) * b[s] for s in range(st(ch), t + 1)), F(0))
        out.append(intra + P(a, st(ch), t) * carry[ch])
    return out

def sequential_scan(a, b):
    h, out = F(0), []
    for t in range(len(b)): h = a[t] * h + b[t]; out.append(h)
    return out

def scan_rel(L, reduce):
    def R(n):
        nc = (n + L - 1) // L
        K = {(o, i) for o in range(nc) for i in range(nc) if i < o}
        if reduce == 'out': K = {(i, o) for (o, i) in K}
        return frozenset((t, s) for t in range(n) for s in range(n)
                         if (t // L == s // L and s <= t) or (t // L, s // L) in K)
    return R

coef = lambda v: F(1, 2 + v * v)        # a_t = g(sel_t): positive, input-dependent (stand-in for exp(dt_t A))

def idscan(L, reduce, arg, sel=None):
    """Lemma Scan': input-dependent chunked scan as a five-part layer with b = arg, a = coef(sel),
    R_val = R_sel = Intra_L ∪ lift(K_axis)."""
    cache = {}
    def phi(b, s, i):
        key = (tuple(b), tuple(s))
        if key not in cache: cache[key] = chunked_scan([coef(v) for v in s], [F(v) for v in b], L, reduce)
        return cache[key][i]
    R = scan_rel(L, reduce)
    return Mix(f'idscan_{reduce}', R, R, phi, arg, sel)

def check_mix_contract(m, n=4, alphabet=(0, 1, 2)):
    """two-input contract test: arg and sel vary independently, so the receiver's own sel_i read is
    NOT hidden by the I-term on arg. Checks: out_i reads arg_j only for j ∈ {i} ∪ R_val(i),
    sel_j only for j ∈ R_sel(i). Returns the set of violating (kind, i, j)."""
    Rv, Rs = m.rval(n), m.rsel(n); bad = set()
    for a in product(alphabet, repeat=n):
        for s in product(alphabet, repeat=n):
            base = [m.phi(a, s, i) for i in range(n)]
            for j in range(n):
                for v in alphabet:
                    if v == a[j]: continue
                    a2 = list(a); a2[j] = v
                    bad |= {('arg', i, j) for i in range(n)
                            if i != j and (i, j) not in Rv and m.phi(a2, s, i) != base[i]}
                for v in alphabet:
                    if v == s[j]: continue
                    s2 = list(s); s2[j] = v
                    bad |= {('sel', i, j) for i in range(n)
                            if (i, j) not in Rs and m.phi(a, s2, i) != base[i]}
    return bad

def test_idscan():
    # (a) the chunked schedule is the recurrence (reference layout), exhaustively on small inputs
    for n in range(1, 6):
        for L in (1, 2, 3):
            for bs in product((0, 1, 2), repeat=n):
                for ss in product((-1, 0, 2), repeat=n):
                    a = [coef(v) for v in ss]
                    assert chunked_scan(a, list(map(F, bs)), L, 'in') == sequential_scan(a, list(map(F, bs)))
    # (b) contract of Lemma Scan' (b- AND a-reads within Intra ∪ lift(K)), both layouts, two-input test
    for L in (1, 2, 3):
        for red in ('in', 'out'):
            assert not check_mix_contract(idscan(L, red, x), n=4, alphabet=(0, 1, 2)), (L, red)
    # (c) soundness + verdicts inside expressions, with a and b from different subexpressions
    n, al = 5, (0, 1, 2)
    sels = [("a=x", x), ("a=Shift1 x", Shift(1, x)), ("a=attn x", attn(x, CAUSAL)),
            ("a=Shift-2 x", Shift(-2, x))]
    for L in (2, 3):
        for red in ('in', 'out'):
            for nm, sel in sels:
                e = Res(x, lambda h: idscan(L, red, h, sel))
                Da, Ds = e.dep(n), dep_sem(e, n, al)
                assert Ds <= Da, (L, red, nm, Ds - Da)
                expect = red == 'out' or nm == "a=Shift-2 x"
                assert (not causal(Da)) == expect and (not causal(Ds)) == expect, (L, red, nm)
    # (d) the old Lemma Scan (bounds only b's reads) misses a real leak through the coefficients
    e = idscan(2, 'in', Pw(lambda v: 1, x), Shift(-2, x))        # b constant, a_t = g(x_{t+2})
    old = comp(scan_rel(2, 'in')(n), I(n))
    assert causal(old) and not causal(dep_sem(e, n, al)) and not causal(e.dep(n))
    print("Input-dependent scan: chunked = sequential (n<=5, L<=3); contract a,b reads ⊆ Intra∪lift(K) "
          "for 'in' and 'out' (L=1..3, n=4); DepSem ⊆ Dep and verdicts exact for 16 expressions; "
          "b-only rule misses coefficient leak: OK")

def test_query_read():
    """When sel != arg the receiver's own query sel_i must be in R_sel(i)."""
    n, al = 4, (0, 1, 2)
    strict = lambda n: frozenset((i, j) for i in range(n) for j in range(n) if j < i)
    def phi(a, s, i):   # y_i = sum_{j<i} [s_i == s_j] a_j   (query s_i, keys s_j, values a_j)
        return sum((F(a[j]) for j in range(i) if s[i] == s[j]), F(0))
    sel = Shift(-1, x)                                   # query/key stream s_t = x_{t+1}
    bad = Mix('strict_past_contract', strict, strict, phi, x, sel)          # omits (i,i) from R_sel
    good = Mix('query_in_contract', strict, CAUSAL, phi, x, sel)
    assert causal(bad.dep(n)) and not causal(dep_sem(bad, n, al))           # rule unsound here
    assert not causal(good.dep(n)) and dep_sem(good, n, al) <= good.dep(n)  # correct contract flags it
    viol = check_mix_contract(bad, n, al)
    assert viol and all(k == 'sel' and i == j for k, i, j in viol)          # two-input test catches it
    assert not check_mix_contract(good, n, al)
    assert check_contract(lambda e: Mix('b', strict, strict, phi, e))        # one-input test is BLIND
    print("Query read: strict-past contract omitting sel_i -> rule says causal, function leaks "
          f"(witness edges {sorted(dep_sem(bad, n, al) - C(n))[:3]}); two-input contract test catches it, "
          "one-input test does not: OK")

# ---------------------------------------------------------------- primitive layers
def attn(arg, R, name='attn'):
    """normalised positive-weight attention: m=(w v, w), ⊕=+, N=u/z, w_ij = 1+[q_i==k_j] (exact)."""
    def phi(a, s, i):
        D = [j for (ii, j) in R(len(a)) if ii == i]
        if not D: return F(0)
        w = {j: 1 + (a[i] == a[j]) for j in D}
        return F(sum(w[j] * a[j] for j in D), sum(w.values()))
    return Mix(name, R, lambda n: frozenset(), phi, arg)

def mean_all(arg):
    return Mix('mean_all', full, lambda n: frozenset(), lambda a, s, i: F(sum(a), len(a)), arg, self_read=False)

def seq_norm(arg, stat_rel):
    """x_i / (1 + sum_{j in stat(i)} |x_j|): R_val = I, statistics read through R_sel."""
    def phi(a, s, i):
        return F(a[i]) / (1 + sum(abs(s[j]) for (ii, j) in stat_rel(len(a)) if ii == i))
    return Mix('seq_norm', I, stat_rel, phi, arg)

def selector(arg, peek, thr=0):
    """Selector leak (paper §2): return x_0 if x_{i+peek} > thr else x_i. Values from {0,i} (causal); R reads i+peek."""
    def phi(a, s, i):
        look = s[i + peek] if 0 <= i + peek < len(a) else 0
        return a[0] if look > thr else a[i]
    rsel = lambda n: frozenset((i, i + peek) for i in range(n) if 0 <= i + peek < n)
    rval = lambda n: frozenset((i, j) for i in range(n) for j in (0, i))
    return Mix('selector', rval, rsel, phi, arg)

def expert_choice(arg, k):
    """expert picks the k highest router scores (score = x_j, ties -> lower index) over the whole
    sequence; selected tokens get expert(x)=2x, others pass through. Leaks the future."""
    def phi(a, s, i):
        top = sorted(range(len(s)), key=lambda j: (-s[j], j))[:k]
        return 2 * a[i] if i in top else a[i]
    return Mix('expert_choice', I, full, phi, arg)

def threshold_route(arg, tau=1):
    """token-choice / expert-threshold routing (Sun et al., arXiv:2603.11535): per-token decision, R_sel = I."""
    return Mix('threshold', I, I, lambda a, s, i: 2 * a[i] if s[i] >= tau else a[i], arg)

add = lambda p, q: p + q
Res = lambda e, f: Pw(add, e, f(e))                       # residual: x + f(x)

def dep_sem(expr, n, alphabet):
    """brute force over the product domain alphabet^n."""
    D = set()
    for x in product(alphabet, repeat=n):
        base = expr.ev(x)
        for j in range(n):
            for v in alphabet:
                if v == x[j]: continue
                y = list(x); y[j] = v
                out = expr.ev(y)
                D |= {(i, j) for i in range(n) if out[i] != base[i]}
    return frozenset(D)

# ---------------------------------------------------------------- checks
def test_I(nmax=10):
    for n in range(1, nmax + 1):
        for a in range(n + 1):
            for b in range(n + 1):
                assert comp(win(n, a), win(n, b)) == win(n, a + b), (n, a, b)
        assert comp(C(n), C(n)) == C(n)
    # general offset sets on a contiguous index range: R_A∘R_B = R_{A+B} for A,B ⊆ N
    subsets = [frozenset(s for s in range(4) if m >> s & 1) for m in range(16)]
    for n in range(1, 8):
        for A in subsets:
            for B in subsets:
                assert comp(offs(n, A), offs(n, B)) == offs(n, {p + q for p in A for q in B}), (n, A, B)
    # mixed signs fail at the boundary; strict lags lose offsets; residual restores them
    n = 5
    assert comp(offs(n, {-1}), offs(n, {1})) != offs(n, {0})            # (n-1, n-1) missing
    assert comp(offs(n, {1}), offs(n, {1})) == offs(n, {2})
    assert comp(offs(n, {0, 1}), offs(n, {0, 1})) == win(n, 2)
    print(f"Test I: C_a∘C_b = C_(a+b) for all n<=10, 0<=a,b<=n; C∘C=C; offset-set law n<=7; "
          f"mixed-sign boundary counterexample; residual restores lag 0,1: OK")

x = Inp()
CAUSAL = lambda n: C(n)
def stack(mid):           # residual causal attention before and after the layer under test
    h = Res(x, lambda e: attn(e, CAUSAL))
    return Res(mid(h), lambda e: attn(e, CAUSAL))

CASES = [  # (name, faulty expression, fixed expression, n, L-alphabet)
    ("doubled shift", stack(lambda h: Shift(-1, Shift(-1, Shift(1, h)))),
                      stack(lambda h: Shift(-1, Shift(1, h)))),
    ("off-by-one window (peek1)", stack(lambda h: attn(h, lambda n: offs(n, {-1, 0, 1, 2}))),
                      stack(lambda h: attn(h, lambda n: win(n, 2)))),
    ("symmetric 'causal' neighbourhood", stack(lambda h: attn(h, lambda n: sym(n, 1))),
                      stack(lambda h: attn(h, lambda n: win(n, 1)))),
    ("aggregation after mixing (diff-attn)",
        stack(lambda h: Pw(lambda p, q: p - q / 2, attn(h, CAUSAL), mean_all(attn(h, lambda n: win(n, 1))))),
        stack(lambda h: Pw(lambda p, q: p - q / 2, attn(h, CAUSAL), attn(h, lambda n: win(n, 1))))),
    ("chunked scan, inter-chunk axis error", Res(x, lambda e: ChunkScan(2, 'out', e)),
                      Res(x, lambda e: ChunkScan(2, 'in', e))),
    ("full-sequence normalisation", stack(lambda h: seq_norm(h, full)),
                      stack(lambda h: seq_norm(h, CAUSAL))),
    ("expert-choice top-k (k=1)", stack(lambda h: expert_choice(h, 1)),
                      stack(lambda h: threshold_route(h))),
    ("selector reads future (values past)", stack(lambda h: selector(h, +1, thr=1)),
                      stack(lambda h: selector(h, -1, thr=1))),
]

def test_faults(n=5, alphabet=(0, 1, 2)):
    for name, bad, good in CASES:
        for tag, e, expect in (("fault", bad, True), ("fixed", good, False)):
            Da, Ds = e.dep(n), dep_sem(e, n, alphabet)
            assert Ds <= Da, (name, tag, Ds - Da)                       # soundness
            flagged, leaks = not causal(Da), not causal(Ds)
            assert flagged == expect and leaks == expect, (name, tag, flagged, leaks)
        fe = future_edges(bad.dep(n))
        print(f"  flagged  {name:40s} first future edge {fe[0]}  (fixed version passes, both verified)")
    print(f"Faults: 8 fault/fix pairs, n={n}, alphabet {alphabet}: rule flags exactly the leaking ones; DepSem ⊆ Dep: OK")

def test_false_positives():
    n, al = 4, (0, 1, 2)
    # FP1 cancellation: x_i + x_{i+1} - x_{i+1}
    e = Pw(lambda p, q, r: p + q - r, x, Shift(-1, x), Shift(-1, x))
    assert not causal(e.dep(n)) and causal(dep_sem(e, n, al))
    # FP1' relation-level (verdict still causal): (x_i + x_{i-1}) then first difference = x_i - x_{i-2}
    h = Pw(add, x, Shift(1, x)); e2 = Pw(lambda p, q: p - q, h, Shift(1, h))
    assert (2, 1) in e2.dep(n) and (2, 1) not in dep_sem(e2, n, al)
    # FP2 realistic: global scale statistic then per-position scale-invariant norm (L1 on 2-vectors)
    vec = [(F(a), F(b)) for a in (-1, 0, 2) for b in (0, 1)]
    l1 = lambda v: abs(v[0]) + abs(v[1])
    def gscale(a, s, i):
        tot = sum(l1(u) for u in s)
        return (a[i][0] / tot, a[i][1] / tot) if tot else (F(0), F(0))
    g = Mix('global_scale', I, full, gscale, x)
    e3 = Pw(lambda v: (v[0] / l1(v), v[1] / l1(v)) if l1(v) else (F(0), F(0)), g)
    assert not causal(e3.dep(3)) and causal(dep_sem(e3, 3, vec))
    # FP3 realistic: expert choice with capacity k >= n selects every token
    e4 = expert_choice(x, n)
    assert not causal(e4.dep(n)) and causal(dep_sem(e4, n, al))
    # FP4 found by accident: the same selector with threshold 0 inside the residual stack. Inputs are
    # >= 0, so h_(i+1) > 0 whenever x_0..x_i are not all 0, and when they are all 0 both branches return 0.
    e5 = stack(lambda h: selector(h, +1, thr=0))
    assert not causal(e5.dep(5)) and causal(dep_sem(e5, 5, al))
    assert not causal(dep_sem(e5, 5, (-1, 0, 1, 2)))       # the leak returns once negative inputs are allowed
    print("False positives: cancellation, x_i-x_(i-2) relation FP, global-scale+scale-invariant norm, "
          "expert choice with k>=n, range-dependent selector: flagged by rule, semantically causal: OK")

def random_expr(rng, depth):
    if depth == 0: return x
    sub = lambda: random_expr(rng, depth - 1)
    R = rng.choice([CAUSAL, lambda n: win(n, 1), lambda n: sym(n, 1), lambda n: offs(n, {-1, 0}),
                    lambda n: offs(n, {1, 2}), full])
    k = rng.randrange(7)
    if k == 0: return Shift(rng.choice([-1, 1, 2]), sub())
    if k == 1: return attn(sub(), R)
    if k == 2: return Pw(rng.choice([add, lambda p, q: p * q, lambda p, q: p - q, max]), sub(), sub())
    if k == 3: return seq_norm(sub(), R)
    if k == 4: return selector(sub(), rng.choice([-1, 1, 2]))
    if k == 5: return ChunkScan(2, rng.choice(['in', 'out']), sub())
    return rng.choice([lambda e: expert_choice(e, 1), threshold_route])(sub())

def fuzz(trials=300, n=4, alphabet=(0, 1, 2), seed=0):
    rng = random.Random(seed); fp_verdict = fp_edges = tot_edges = 0
    for _ in range(trials):
        e = random_expr(rng, rng.randint(1, 3))
        Da, Ds = e.dep(n), dep_sem(e, n, alphabet)
        assert Ds <= Da, "SOUNDNESS VIOLATION"
        fp_verdict += (not causal(Da)) and causal(Ds)
        fp_edges += len(Da - Ds); tot_edges += len(Da)
    print(f"Fuzz: {trials} random expressions (depth<=3, n={n}, seed {seed}): 0 soundness violations; "
          f"verdict FPs {fp_verdict}; spurious edges {fp_edges}/{tot_edges}")

def check_contract(prim, n=4, alphabet=(0, 1, 2)):
    """a primitive's declared (Rval, Rsel) must cover its real reads: DepSem(prim(x)) ⊆ I ∪ Rval ∪ Rsel."""
    return dep_sem(prim(x), n, alphabet) <= prim(x).dep(n)

def test_falsification():
    # (1) the theorem needs every primitive to honour its declared reads. A normalisation layer that
    #     forgets to declare its statistic read (Rsel = ∅) makes the rule unsound, and the brute-force
    #     contract check at small n catches it.
    def undeclared(arg):
        return Mix('bad_norm', I, lambda n: frozenset(),
                   lambda a, s, i: F(a[i]) / (1 + sum(abs(v) for v in a)), arg)
    e = stack(undeclared)
    assert causal(e.dep(4)) and not causal(dep_sem(e, 4, (0, 1, 2)))          # rule wrong here
    assert not check_contract(undeclared)
    for prim in [lambda e: attn(e, CAUSAL), lambda e: attn(e, lambda n: sym(n, 1)), mean_all,
                 lambda e: seq_norm(e, full), lambda e: seq_norm(e, CAUSAL), lambda e: selector(e, 1),
                 lambda e: selector(e, -1), lambda e: expert_choice(e, 1), threshold_route,
                 lambda e: ChunkScan(2, 'in', e), lambda e: ChunkScan(2, 'out', e)]:
        assert check_contract(prim)
    # (2) length dependence: y_i = n * x_i is causal at every fixed n, so the rule accepts it, but the
    #     output at a fixed position changes when the sequence grows (streaming inconsistency).
    #     Kim et al., arXiv:2608.22876, §2.1 fixes T, so this is outside both definitions; the rule would need a
    #     'length' pseudo-input read by every position.
    def len_scaled(xs): return [len(xs) * v for v in xs]
    assert len_scaled([1, 2])[0] != len_scaled([1, 2, 0])[0]
    # (3) fuzz with negative inputs as well
    fuzz(trials=100, n=4, alphabet=(-1, 0, 1, 2), seed=1)
    print("Falsification: undeclared statistic read breaks the rule and fails the contract check; "
          "11 primitives pass it; length dependence lies outside fixed-n semantics: OK")

if __name__ == "__main__":
    test_I()
    test_faults()
    test_false_positives()
    fuzz()
    test_falsification()
    test_idscan()
    test_query_read()
    print("ALL CHECKS PASSED")
