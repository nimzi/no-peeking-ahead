"""Low-memory evaluation of the checker (same abstract semantics; absint.py is the reference implementation).
1. mm/bmm dependencies are computed one source bit at a time, instead of one float64 tensor for all K bits.
2. Dependency tensors are dropped after their last use in the graph (a premature drop would crash, not mis-certify).
Checked against absint.py by tests/test_lowmem.py and experiments/6_larger_shapes/compare_lowmem.py."""
import torch
from torch.utils import _pytree as pytree
from . import absint

aten = torch.ops.aten
_contraction, _interpret = absint.contraction, absint.interpret


def contraction(op, args, kwargs, out, K):
    if op not in (aten.mm.default, aten.bmm.default):
        return _contraction(op, args, kwargs, out, K)   # addmm/baddbmm call back into this function
    A, B = args
    LA, LB = absint._live(A), absint._live(B)
    d = torch.zeros(tuple(out.shape) + (K,), dtype=torch.bool)
    for k in range(K):
        a, b = A.dep[..., k], B.dep[..., k]
        if a.any():
            d[..., k] |= torch.matmul(a.to(torch.float64), LB) > 0
        if b.any():
            d[..., k] |= torch.matmul(LA, b.to(torch.float64)) > 0
    return absint.AV(out, d)


def _avs(v):
    return [a for a in pytree.tree_leaves(v, is_leaf=lambda t: isinstance(t, absint.AV)) if isinstance(a, absint.AV)]


def interpret(ep, user_inputs, n, seq_dim=1, record=None):
    """as absint.interpret, but `record` is ignored and intermediate values are freed"""
    last = {}
    for node in ep.graph.nodes:
        last[node] = node
        for a in node.all_input_nodes:
            last[a] = node
    dies = {}
    for a, u in last.items():
        dies.setdefault(u, []).append(a)
    live = {}

    def free(node, v):
        live[node] = v
        dead = [live.pop(a) for a in dies.get(node, []) if a in live]
        if dead:
            keep = {id(x) for w in live.values() for x in _avs(w)}
            for x in (x for w in dead for x in _avs(w)):
                if id(x) not in keep:
                    x.dep = x.val = None
    return _interpret(ep, user_inputs, n, seq_dim, record=free)


def install(free=True):
    absint.contraction = contraction
    if free:
        absint.interpret = interpret


def uninstall():
    absint.contraction, absint.interpret = _contraction, _interpret
