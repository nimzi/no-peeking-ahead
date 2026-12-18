"""Paper §5.3, replication by an AI agent: NLLB-MoE decoder leak with the ORIGINAL transformers expert dispatch
(no dense rewrite, no router dtype patch, no export). Builders imported from moe_capacity.py (nllb()/Dec only; dense_experts() never called).
Own perturbation test: perturb future position j, measure change at i < j. Also an adversarial random search for
frac=1.0 (default) trying to make locations2 >= capacity, by instrumenting route_tokens' masks.
Run: python experiments/4_nllb_moe/original_dispatch.py"""
import sys, json, torch
import moe_capacity as MC
from transformers.models.nllb_moe import modeling_nllb_moe as A

N = 12
assert A.NllbMoeExperts.forward.__name__ == "forward", "dense rewrite active?"


def model(frac, train=False, bpr=False, cap=3):
    dec, d = MC.nllb(bpr, "train" if train else "eval", frac=frac, cap=cap)
    m = MC.Dec(dec, d)
    return (m.train() if train else m.eval()), d


def leak_matrix(m, d, trials=6, scales=(1.0, 3.0, 10.0), seed=11):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, N, d, dtype=torch.float64, generator=g)
    with torch.no_grad():
        y0 = m(inputs_embeds=x)[0]
        M = torch.zeros(N, N, dtype=torch.float64)
        for j in range(N):
            for s in scales:
                for _ in range(trials):
                    x2 = x.clone()
                    x2[:, j] += s * torch.randn(x2[:, j].shape, generator=g, dtype=x.dtype)
                    dd = (m(inputs_embeds=x2)[0] - y0).abs()[0].amax(-1)
                    M[:, j] = torch.maximum(M[:, j], dd)
    ed = [(i, j) for i in range(N) for j in range(N) if j > i and M[i, j] > 1e-12]
    return ed, float(max((M[e] for e in ed), default=0.0))


rows = []
for name, kw in [("eval_frac0.25", dict(frac=0.25)), ("train_cap3", dict(frac=0.0, train=True)),
                 ("bpr_eval_frac0.25", dict(frac=0.25, bpr=True)), ("eval_frac1.0", dict(frac=1.0)),
                 ("eval_frac0.5", dict(frac=0.5))]:
    torch.manual_seed(0)
    m, d = model(**kw)
    ed, mx = leak_matrix(m, d)
    print(json.dumps(dict(variant=name, original_dispatch=True, n_future_dyn=len(ed), max=mx, first=ed[:5])), flush=True)

# adversarial search at frac=1.0: record max(locations2 - capacity + 1) over many random / extreme inputs
seen = dict(max_slack=-10 ** 9, drops=0, calls=0)
orig_lt = torch.lt


def spy_route(self, router_logits, input_dtype, padding_mask=None):
    r = ORIG_ROUTE(self, router_logits, input_dtype, padding_mask)
    return r


ORIG_ROUTE = A.NllbMoeTop2Router.route_tokens


def lt_spy(a, b, *args, **kw):
    if isinstance(b, int) and a.dtype in (torch.int64, torch.int32) and a.dim() == 2:
        seen["calls"] += 1
        seen["max_slack"] = max(seen["max_slack"], int(a.max()) - b + 1)
        seen["drops"] += int((a >= b).sum())
    return orig_lt(a, b, *args, **kw)


torch.lt = lt_spy
try:
    m, d = model(frac=1.0)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for t in range(300):
            sc = [0.1, 1.0, 100.0, 1e4][t % 4]
            x = sc * torch.randn(1 + t % 3, N, d, dtype=torch.float64, generator=g)
            if t % 5 == 0:
                x[:] = x[:, :1]          # all tokens identical -> all pick the same experts
            m(inputs_embeds=x)
finally:
    torch.lt = orig_lt
print(json.dumps(dict(adversarial_frac1=seen)))
