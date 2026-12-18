"""Brute-force contract checks for the abstract interpreter.

For each tiny module we export it, run the abstract interpreter, and then perturb, in float64,
  - each input position j (several random trials): every output ELEMENT that changes must carry bit j;
  - all parameters/buffers: every output element that changes must carry the P bit.
A failure means some per-op read contract under-approximates (unsound). We also record whether the module was
handled precisely (no fallback) and, where the true relation is known, that the verdict is exact."""
import sys, os
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from causalcheck import absint, frontend  # noqa: E402

N, D = 6, 4


class M(torch.nn.Module):
    def __init__(self, f, params=True):
        super().__init__()
        self.f = f
        g = torch.Generator().manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(D, D, generator=g, dtype=torch.float64))
        self.b = torch.nn.Parameter(torch.randn(D, generator=g, dtype=torch.float64))

    def forward(self, inputs_embeds, use_cache=False):
        return (self.f(self, inputs_embeds),)


def causal_softmax_attn(s, x):
    q, k = x @ s.w, x
    sc = q @ k.transpose(-1, -2)
    mask = torch.ones(N, N, dtype=torch.bool).tril()
    return torch.softmax(sc.masked_fill(~mask, float("-inf")), -1) @ x


def segsum_scan(s, x):  # Mamba-2 style: L = exp(segsum(a)) masked lower-triangular, y = L @ x
    a = -F.softplus(x[..., 0])  # (1, N)
    cs = torch.cumsum(a, -1)
    seg = cs[..., :, None] - cs[..., None, :]
    seg = seg.masked_fill(~torch.ones(N, N, dtype=torch.bool).tril(), float("-inf"))
    return torch.exp(seg) @ x


def causal_conv(s, x):
    h = F.pad(x.transpose(1, 2), (2, 0))
    return F.conv1d(h, s.w[:, :, None].expand(D, D, 3).contiguous()).transpose(1, 2)


def topk_gather(s, x):  # token-choice routing: per-token top-1 over features, gather weights
    idx = (x @ s.w).argmax(-1)                      # (1, N) data-dependent index
    return s.w[idx] * x


def argsort_seq(s, x):  # priority routing: rank tokens by importance over the whole sequence
    order = torch.argsort(x[..., 0], dim=1)
    return torch.gather(x, 1, order[..., None].expand(-1, -1, D))


def gather_seq_past(s, x):  # data index restricted to the past: i - (0 or 1), clamped
    i = torch.arange(N)[None, :]
    back = (x[..., 0] > 0).long()
    idx = (i - back).clamp_min(0)
    # truly causal, but the gather contract only knows "somewhere on the seq axis" (no index value-range
    # reasoning) -> KNOWN FALSE ALARM, same class as NLLB frac=1.0. Expected verdict: flagged.
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, D))


def scatter_seq(s, x):  # write to a data-dependent position along the sequence
    idx = (x[..., :1] > 0).long().expand(-1, -1, D) * (N - 1)
    return torch.zeros_like(x).scatter(1, idx, x)


def index_put_seq(s, x):
    out = x.clone()
    out[:, 0] = x[:, N - 1]
    return out


def finfo_mask_attn(s, x):  # HF-style additive mask with finfo.min instead of -inf
    sc = x @ s.w @ x.transpose(-1, -2)
    m = torch.zeros(N, N, dtype=x.dtype).masked_fill(~torch.ones(N, N, dtype=torch.bool).tril(),
                                                     torch.finfo(x.dtype).min)
    return torch.softmax(sc + m, -1) @ x


def capacity_offset(s, x):  # GShard/NLLB top-2: 2nd-choice slot offset by TOTAL top-1 count (anticausal)
    logits = x @ s.w                                  # (1, N, D) experts = D
    top1 = F.one_hot(logits.argmax(-1), D)            # (1, N, D)
    l2 = logits.masked_fill(top1.bool(), float("-inf"))
    top2 = F.one_hot(l2.argmax(-1), D)
    loc2 = torch.cumsum(top2, 1) - 1 + top1.sum(1, keepdim=True)
    keep = top2 * (loc2 < 3)
    return x * (1 + keep.sum(-1, keepdim=True))


CASES = {
    # name: (fn, exactly_causal_expected, future_expected)
    "pointwise_linear": (lambda s, x: torch.tanh(x @ s.w + s.b), True, False),
    "cumsum_seq": (lambda s, x: torch.cumsum(x, 1), True, False),
    "cumsum_seq_reversed": (lambda s, x: torch.flip(torch.cumsum(torch.flip(x, [1]), 1), [1]), False, True),
    "mean_seq": (lambda s, x: x - x.mean(1, keepdim=True), False, True),
    "softmax_seq_nomask": (lambda s, x: torch.softmax(x, 1), False, True),
    "causal_attention": (causal_softmax_attn, True, False),
    "segsum_scan": (segsum_scan, True, False),
    "roll_seq": (lambda s, x: torch.roll(x, 1, 1), False, True),     # wraps around: x_{N-1} -> position 0
    "shift_pad": (lambda s, x: F.pad(x, (0, 0, 1, 0))[:, :N], True, False),
    "causal_conv1d": (causal_conv, True, False),
    "conv1d_centered": (lambda s, x: F.conv1d(x.transpose(1, 2), s.w[:, :, None].expand(D, D, 3).contiguous(),
                                              padding=1).transpose(1, 2), False, True),
    "topk_seq": (lambda s, x: torch.topk(x, 2, dim=1).values.sum(1, keepdim=True) + x, False, True),
    "topk_feature": (lambda s, x: torch.topk(x, 2, dim=-1).values.sum(-1, keepdim=True) + x, True, False),
    "token_choice_gather": (topk_gather, True, False),
    "layer_norm": (lambda s, x: F.layer_norm(x, (D,), s.b, s.b), True, False),
    "einsum_mix": (lambda s, x: torch.einsum("bld,de->ble", x, s.w), True, False),
    "index_future": (lambda s, x: x[:, [1, 2, 3, 4, 5, 5]], False, True),
    "max_seq_cummax": (lambda s, x: torch.cummax(x, 1).values, True, False),
    # ---- remaining families in absint (scatter/index_put/sort/argsort/where/masks/scans/sdpa)
    "argsort_seq_gather": (argsort_seq, False, True),
    "sort_feature": (lambda s, x: torch.sort(x, -1).values * 2, True, False),
    "gather_seq_dataidx_past": (gather_seq_past, True, True),   # false alarm by design (see fn)
    "scatter_seq_dataidx": (scatter_seq, False, True),
    "index_put_seq": (index_put_seq, False, True),
    "where_data_cond": (lambda s, x: torch.where(x > 0, x @ s.w, -x), True, False),
    "finfo_min_additive_mask": (finfo_mask_attn, True, False),
    "cumprod_logcumsumexp": (lambda s, x: torch.cumprod(torch.sigmoid(x), 1) + torch.logcumsumexp(x, 1), True, False),
    "logsumexp_seq": (lambda s, x: x - torch.logsumexp(x, 1, keepdim=True), False, True),
    "var_feature": (lambda s, x: x / (1 + x.var(-1, keepdim=True)), True, False),
    "unfold_window": (lambda s, x: F.pad(x, (0, 0, 2, 0)).unfold(1, 3, 1).sum(-1), True, False),
    "repeat_interleave_feat": (lambda s, x: x.repeat_interleave(2, -1)[..., :D] + 1, True, False),
    "sdpa_causal": (lambda s, x: F.scaled_dot_product_attention(x[:, None], x[:, None], x[:, None],
                                                                 is_causal=True)[:, 0], True, False),
    "capacity_offset_top2": (capacity_offset, False, True),
    "where_equal_const_branches": (lambda s, x: x + torch.where(x.sum(1, keepdim=True) > 0, 1.0, 1.0), True, False),
    "where_unequal_const_branches": (lambda s, x: x + torch.where(x.sum(1, keepdim=True) > 0, 1.0, 2.0), False, True),
}


def _abstract(mod):
    ep, x = frontend.export_model(mod, N, D)
    user = [sp for sp in ep.graph_signature.input_specs if sp.kind.name == "USER_INPUT"]
    inputs = {sp.arg.name: ((x, True) if "embeds" in sp.arg.name else (None, False)) for sp in user}
    absint.FALLBACK_LOG.clear()
    out, _ = absint.interpret(ep, inputs, N)
    o = [a for a in (out if isinstance(out, (list, tuple)) else [out]) if isinstance(a, absint.AV)][0]
    return o, x, dict(absint.FALLBACK_LOG)


@pytest.mark.parametrize("name", list(CASES))
def test_contract_sound(name):
    fn, exact_causal, future = CASES[name]
    mod = M(fn)
    o, x, fb = _abstract(mod)
    dep = o.dep
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        base = mod(x)[0]
        for j in range(N):
            for _ in range(3):
                y = x.clone()
                y[:, j] += torch.randn(y[:, j].shape, generator=g, dtype=torch.float64)
                ch = (mod(y)[0] - base).abs() > 0
                assert not (ch & ~dep[..., j]).any(), f"{name}: unsound for input position {j}"
        saved = [p.detach().clone() for p in mod.parameters()]
        for p in mod.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=torch.float64))
        ch = (mod(x)[0] - base).abs() > 0
        for p, s0 in zip(mod.parameters(), saved):
            p.copy_(s0)
        assert not (ch & ~dep[..., N]).any(), f"{name}: unsound for parameters"
    R = absint.position_relation(o, N)
    fut = bool(absint.future_edges(R))
    assert fut == future, f"{name}: verdict future={fut} (expected {future}), fallback={fb}"


def test_llama_certified_and_bug_flagged():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "2_survey"))
    import survey
    from causalcheck import models, patches
    m, d = survey.build("llama")
    assert frontend.check_static(m, survey.N, d)["certified"]
    m, d, modname = models.build("zamba2", big_dt=True)
    assert frontend.check_static(m, models.N, d)["certified"]
    with patches.inter_chunk_bug(modname):
        assert frontend.check_static(m, models.N, d)["future"]


# ---------------------------------------------------------------- regression: data-derived scalars (paper §5.4)
# Same module as `item` in experiments/5_checker_replication/adversarial_modules.py.
class _Toy(torch.nn.Module):
    def __init__(self, f, D=4):
        super().__init__()
        self.f = f
        self.lin = torch.nn.Linear(D, D, dtype=torch.float64)

    def forward(self, inputs_embeds=None, use_cache=False):
        return (self.f(self, inputs_embeds),)


def _f_item(m, x):            # data-dependent python scalar from the LAST position: leaks to every i < n-1
    s = x[:, -1, 0].sum().item()
    return x * 2.0 + s


def _f_plain(m, x):           # same shape, causal, no scalar: must still be certified
    return x * 2.0 + x.cumsum(1)


def _future_leaks(m, x, n):
    with torch.no_grad():
        y0 = m(inputs_embeds=x)[0]
        out = set()
        for j in range(n):
            x2 = x.clone()
            x2[:, j] += 1.0
            y = m(inputs_embeds=x2)[0]
            for i in range(j):
                if (y[:, i] - y0[:, i]).abs().max() > 1e-12:
                    out.add((i, j))
    return out


def test_item_scalar_not_certified():
    n = 6
    m = _Toy(_f_item).eval()
    r = frontend.check_static(m, n, 4)
    assert len(_future_leaks(m, r["x"], n)) == 5          # the toy really leaks (5 of 5 edges)
    assert not r["certified"]                              # was certified before the fix
    assert any("_local_scalar_dense" in u for u in r["unsound"])


def test_plain_toy_still_certified():
    m = _Toy(_f_plain).eval()
    r = frontend.check_static(m, 6, 4)
    assert r["certified"] and not r["unsound"]
