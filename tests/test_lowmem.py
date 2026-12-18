"""causalcheck/lowmem.py must compute the same matrix-product dependencies as causalcheck/absint.py."""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from causalcheck import absint, lowmem  # noqa: E402


def test_products_match_reference():
    try:
        aten = torch.ops.aten
        g = torch.Generator().manual_seed(0)
        K = 7
        def av(*s, p):
            val = torch.randn(s, generator=g, dtype=torch.float64) * (torch.rand(s, generator=g) < .4)
            return absint.AV(val, torch.rand(s + (K,), generator=g) < p)
        n = some = 0
        for t in range(200):
            p = (0., .01, .05, .3)[t % 4]
            q = (0., .02, .1)[t % 3]
            for op, shp in ((aten.mm.default, ((3, 5), (5, 4))), (aten.bmm.default, ((2, 3, 5), (2, 5, 4))),
                            (aten.addmm.default, ((3, 4), (3, 5), (5, 4))), (aten.baddbmm.default, ((2, 3, 4), (2, 3, 5), (2, 5, 4)))):
                args = tuple(av(*s, p=(p, q, p)[i]) for i, s in enumerate(shp))
                out = op(*[a.val for a in args])
                lowmem.uninstall(); x = absint.contraction(op, args, {}, out, K).dep
                lowmem.install();   y = absint.contraction(op, args, {}, out, K).dep
                assert torch.equal(x, y), (op, t)
                n += 1; some += bool(x.any() and not x.all())
        assert n == 800 and some > 400        # enough cases with a non-trivial relation
    finally:
        lowmem.uninstall()
