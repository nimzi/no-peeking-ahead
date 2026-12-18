"""Front end: build a tiny random-weight HF model, export with torch.export, run the abstract interpreter."""
import time
import torch
from . import absint


def export_model(model, n, d_model, seed=0, extra_kwargs=None):
    torch.manual_seed(seed)
    x = torch.randn(1, n, d_model, dtype=torch.float64)
    kw = dict(inputs_embeds=x, use_cache=False)
    kw.update(extra_kwargs or {})
    ep = torch.export.export(model, args=(), kwargs=kw, strict=False)
    ep = ep.run_decompositions()
    return ep, x


def check_static(model, n, d_model, seed=0, extra_kwargs=None, output_index=0):
    """returns dict with relation R (n x n bool), future edges, fallback ops, timings, per-node records."""
    absint.FALLBACK_LOG.clear()
    absint.UNSOUND_LOG.clear()
    t0 = time.time()
    ep, x = export_model(model, n, d_model, seed, extra_kwargs)
    t1 = time.time()
    user = [s for s in ep.graph_signature.input_specs if s.kind.name == "USER_INPUT"]
    inputs = {}
    for s in user:
        nm = s.arg.name
        inputs[nm] = (x, True) if "embeds" in (s.target or nm) or nm.startswith("inputs_embeds") else (None, False)
    records = []
    out, env = absint.interpret(ep, inputs, n, record=lambda node, v: records.append((node, v)))
    t2 = time.time()
    outs = out if isinstance(out, (list, tuple)) else [out]
    o = [a for a in outs if isinstance(a, absint.AV)][output_index]
    R = absint.position_relation(o, n)
    fut = absint.future_edges(R)
    unsound = sorted(set(absint.UNSOUND_LOG))
    # certified only if no future edge AND the tensor-only hypothesis held (no data-derived scalars, no
    # contract-less non-ATen calls on data); otherwise the relation R is not a sound over-approximation.
    return dict(R=R, future=fut, unsound=unsound, certified=not fut and not unsound,
                fallback=dict(absint.FALLBACK_LOG), ep=ep,
                t_export=t1 - t0, t_interp=t2 - t1, records=records, n_nodes=len(ep.graph.nodes), x=x)


def module_outputs(records, n, depth=2):
    """last node (in graph order) of each module path of the given depth (e.g. 'layers.0' or 'layers.0.mamba')
    whose output has shape (1, n, ...); returns {path: position relation}."""
    last = {}
    for node, v in records:
        if not isinstance(v, absint.AV) or v.val.dim() < 2 or v.val.shape[0] != 1 or v.val.shape[1] != n:
            continue
        stack = node.meta.get("nn_module_stack", {})
        paths = [p[0] for p in stack.values()]
        for p in paths:
            if p.count(".") == depth - 1:
                last[p] = v
    return {p: absint.position_relation(v, n) for p, v in last.items()}


def provenance(records, n, chunk=None):
    """heuristic (does not affect the verdict): first node with an axis of size n (or n/chunk) whose slice k
    depends on a position later than k (resp. later than the end of chunk k)."""
    for node, v in records:
        if not isinstance(v, absint.AV) or v.val.dim() == 0:
            continue
        d = v.dep[..., :n]
        if list(v.val.shape).count(n) > 1:
            continue   # score-like tensors (query x key): a key-axis slice legitimately reads all queries
        for ax, sz in enumerate(v.val.shape):
            for (m, lim) in ([(n, lambda k: k)] + ([(n // chunk, lambda k: (k + 1) * chunk - 1)] if chunk and
                                                    n % chunk == 0 and n // chunk > 1 else [])):
                if sz != m:
                    continue
                dd = d.movedim(ax, 0).reshape(sz, -1, n).any(1)
                for k in range(sz):
                    bad = [j for j in range(n) if dd[k, j] and j > lim(k)]
                    if bad:
                        stack = node.meta.get("nn_module_stack", {})
                        mod = list(stack.values())[-1][0] if stack else "?"
                        st = node.meta.get("stack_trace", "") or ""
                        line = [l.strip() for l in st.strip().splitlines() if l.strip().startswith("File")
                                and "transformers/models" in l]
                        return dict(node=node.name, op=str(node.target), module=mod, axis=ax,
                                    axis_kind="seq" if m == n else "chunk", index=k, future=bad,
                                    src=line[-1] if line else "")
    return None
