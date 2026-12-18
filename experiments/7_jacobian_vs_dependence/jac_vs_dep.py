"""Paper Appendix D: Jacobian (differentiable) dependence vs. causality for a capacity router.
Toy: n=6 tokens, 2 experts, top-2 routing with capacity C, and the NLLB-MoE-style offset
`loc2 = cumsum(mask2) - 1 + sum(mask1)` (sum over ALL tokens, incl. future ones).
(a) autograd Jacobian d out_i / d x_j for j > i  (expected: all zero; routing is piecewise constant)
(b) finite perturbation of future tokens changes an earlier output
(c) the static checker flags future edges.
Run: python experiments/7_jacobian_vs_dependence/jac_vs_dep.py
"""
import sys, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causalcheck import frontend

N, D, E, C = 6, 4, 2, 3
torch.manual_seed(0)


class Router(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wg = torch.nn.Linear(D, E, bias=False, dtype=torch.float64)
        self.we = torch.nn.Parameter(torch.randn(E, D, D, dtype=torch.float64))

    def forward(self, inputs_embeds=None, use_cache=False):
        x = inputs_embeds                                    # (1, N, D)
        p = self.wg(x).softmax(-1)                           # (1, N, E)
        e1 = p.argmax(-1)
        m1 = torch.nn.functional.one_hot(e1, E).to(x.dtype)  # top-1 mask
        e2 = (p - 2.0 * m1).argmax(-1)
        m2 = torch.nn.functional.one_hot(e2, E).to(x.dtype)  # top-2 mask
        loc1 = m1.cumsum(1) - 1.0
        loc2 = m2.cumsum(1) - 1.0 + m1.sum(1, keepdim=True)  # NLLB-style offset: counts future tokens
        keep1 = m1 * (loc1 < C).to(x.dtype)
        keep2 = m2 * (loc2 < C).to(x.dtype)
        gate = (keep1 + keep2) * p                           # (1, N, E)
        ex = torch.einsum("bnd,edf->bnef", x, self.we)       # (1, N, E, D)
        return ((gate.unsqueeze(-1) * ex).sum(2),)


m = Router().eval()
r = frontend.check_static(m, N, D)
x = r["x"]
f = lambda z: m(inputs_embeds=z)[0]

# (a) Jacobian
J = torch.func.jacrev(f)(x)                                  # (1,N,D,1,N,D)
Jpos = J.abs().sum(dim=(0, 2, 3, 5))                         # (N_out, N_in)
jac_future = [(i, j) for i in range(N) for j in range(N) if j > i and Jpos[i, j] > 0]

# (b) finite perturbations of each future position
g = torch.Generator().manual_seed(123)
dyn = set()
with torch.no_grad():
    y0 = f(x)
    for j in range(N):
        for t in range(20):
            x2 = x.clone()
            x2[:, j] = 5.0 * torch.randn(D, generator=g, dtype=x.dtype)
            dy = (f(x2) - y0).abs().amax(-1)[0]
            dyn |= {(i, j) for i in range(j) if dy[i] > 1e-12}

print(json.dumps(dict(
    n=N, capacity=C, seed=0,
    jacobian_future_edges=jac_future,
    perturbation_future_edges=sorted(dyn),
    static_future_edges=[tuple(e) for e in r["future"]],
    static_certified=r["certified"],
    dyn_subset_of_static=set(dyn) <= {tuple(e) for e in r["future"]})))
