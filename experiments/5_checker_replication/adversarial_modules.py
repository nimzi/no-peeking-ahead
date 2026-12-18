"""Paper §5.4, replication by an AI agent: seven toy modules that attack the checker. For each: static verdict vs a
perturbation test written independently of causalcheck/dynamic.py. `item` exposed a soundness hole (a data-derived
Python scalar lost its dependencies); the checker now refuses to certify it and lists the reason under `unsound`.
SOUNDNESS_FAIL: the checker missed a dynamic edge without refusing the module.
Run: python experiments/5_checker_replication/adversarial_modules.py [name ...]"""
import sys, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causalcheck import frontend

N, D = 6, 4


class Toy(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.lin = torch.nn.Linear(D, D, dtype=torch.float64)

    def forward(self, inputs_embeds=None, use_cache=False):
        return (self.f(self, inputs_embeds),)


def f_item(m, x):            # data-dependent python scalar from the LAST position
    s = x[:, -1, 0].sum().item()
    return x * 2.0 + s


def f_cond(m, x):            # torch.cond: higher-order op, branch picked by future data
    return torch.cond(x[:, -1, 0].sum() > 0, lambda x: x + 1.0, lambda x: x - 1.0, (x,))


def f_cond2(m, x):           # torch.cond whose branches mix positions (anti-causal)
    return torch.cond(x[:, 0, 0].sum() > -1e9, lambda x: x + x.flip(1), lambda x: x, (x,))


def f_assoc(m, x):           # associative_scan HOP (reverse scan = anti-causal)
    from torch._higher_order_ops.associative_scan import associative_scan
    return associative_scan(lambda a, b: a + b, x, dim=1, reverse=True, combine_mode="generic")


def f_scatter_future(m, x):  # scatter with data index computed from the future
    idx = x[:, -1:, :].argmax(-1, keepdim=True).expand(1, N, 1)           # (1,N,1) from last pos
    z = torch.zeros_like(x)
    return z.scatter(2, idx, x)                                           # writes x into a column chosen by future


def f_index2(m, x):          # two data-dependent indices (multi-index path)
    i = (x[0, -1, 0] > 0).long().reshape(1)
    j = (x[0, -1, 1] > 0).long().reshape(1)
    return x[:, :, :2][:, :, :][i * 0, :, j].reshape(1, N, 1).expand(1, N, D) + x * 0 + x


def f_topk_tie(m, x):        # topk along features of a tied constant + data
    c = torch.zeros(1, N, D, dtype=x.dtype)
    v, i = torch.topk(c + (x[:, :, :1] > 1e9).to(x.dtype), 2, dim=-1)
    return x + i.to(x.dtype)


TOYS = dict(item=f_item, cond=f_cond, cond2=f_cond2, assoc=f_assoc, scatter_future=f_scatter_future,
            index2=f_index2, topk_tie=f_topk_tie)


def perturb(m, x, trials=4, scales=(1.0, 10.0)):
    """my own test: change position j by random amounts; record max |Δ| at every earlier position i."""
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        y0 = m(inputs_embeds=x)[0]
        M = torch.zeros(N, N, dtype=torch.float64)
        for j in range(N):
            for s in scales:
                for _ in range(trials):
                    x2 = x.clone()
                    x2[:, j] = x2[:, j] + s * torch.randn(x2[:, j].shape, generator=g, dtype=x.dtype)
                    x2[:, j] = -x2[:, j] if _ % 2 else x2[:, j]          # also flip signs
                    y = m(inputs_embeds=x2)[0]
                    dd = (y - y0).abs().movedim(1, 0).reshape(N, -1).amax(1)
                    M[:, j] = torch.maximum(M[:, j], dd)
    return M


for name in (sys.argv[1:] or list(TOYS)):
    m = Toy(TOYS[name]).eval()
    try:
        r = frontend.check_static(m, N, D)
        M = perturb(m, r["x"])
        dyn = [(i, j) for i in range(N) for j in range(N) if j > i and M[i, j] > 1e-12]
        miss = [e for e in dyn if not r["R"][e]]
        print(json.dumps(dict(toy=name, certified=r["certified"], unsound=r["unsound"], n_static=len(r["future"]), n_dynamic=len(dyn),
                              SOUNDNESS_FAIL=bool(miss) and not r["unsound"], missed=miss[:6], fallback=r["fallback"],
                              targets=sorted({str(nd.target) for nd in r["ep"].graph.nodes
                                              if nd.op == "call_function" and
                                              not isinstance(nd.target, torch._ops.OpOverload)})[:8])))
    except Exception as e:
        print(json.dumps(dict(toy=name, error=repr(e)[:300])))
