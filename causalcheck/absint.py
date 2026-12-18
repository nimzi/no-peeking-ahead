"""Element-level dependency abstract interpreter over a torch.export ATen graph.

Abstract value of a tensor t: (val, dep)
  val : the concrete tensor computed alongside (dummy input, random weights)
  dep : bool tensor of shape t.shape + (K,), K = n + 1. dep[..., j] (j < n) = "this element MAY depend on
        input position j"; dep[..., n] = "MAY depend on parameters/buffers" (pseudo-input P).
An element with no bit set is independent of the input AND of the weights (soundly), so its concrete value
is exact for every input/weight -> used for structural-zero reasoning (causal masks, segsum masks).
This is the paper's Dep (§3) at element granularity; positions are recovered at the end by OR over features.

Soundness assumption (beyond per-op contracts): all data-dependent values are finite (the mul-by-constant-
zero and add-constant-(-inf) absorption rules are wrong for inf/nan operands).
"""
import operator
import torch
import torch.utils._pytree as pytree

aten = torch.ops.aten
FALLBACK_LOG = {}
UNSOUND_LOG = []   # reasons the tensor-only hypothesis failed; non-empty => check_static refuses to certify


class AV:
    __slots__ = ("val", "dep")

    def __init__(self, val, dep):
        self.val, self.dep = val, dep

    @property
    def const(self):  # element-wise: no dependency at all
        return ~self.dep.any(-1)


def const_av(val, K):
    return AV(val, torch.zeros(tuple(val.shape) + (K,), dtype=torch.bool))


# ------------------------------------------------------------------ helpers
def _bcast_dep(av, shape):
    d = av.dep
    while d.dim() - 1 < len(shape):
        d = d.unsqueeze(0)
    return d.expand(tuple(shape) + (d.shape[-1],))


def _tensors_in(x):
    return [a for a in pytree.tree_leaves(x) if isinstance(a, AV)]


def _concrete(x):
    return pytree.tree_map(lambda a: a.val if isinstance(a, AV) else a, x)


def _full_union(args, kwargs, K):
    """conservative fallback: everything depends on everything that went in."""
    d = torch.zeros(K, dtype=torch.bool)
    for a in _tensors_in((args, kwargs)):
        d |= a.dep.reshape(-1, K).any(0)
    return d


# ------------------------------------------------------------------ op families
FACTORY = {aten.arange.default, aten.arange.start, aten.arange.start_step, aten.full.default, aten.zeros.default,
           aten.ones.default, aten.empty.memory_format, aten.scalar_tensor.default, aten.zeros_like.default,
           aten.ones_like.default, aten.full_like.default, aten.empty_like.default, aten.empty_strided.default,
           aten.eye.default, aten.new_zeros.default, aten.new_ones.default, aten.new_full.default,
           aten.new_empty.default, aten.lift_fresh_copy.default, aten._assert_tensor_metadata.default,
           aten.sym_constrain_range_for_size.default}

ELEMENTWISE = set()
for _name in ["add.Tensor", "add.Scalar", "sub.Tensor", "sub.Scalar", "rsub.Scalar", "rsub.Tensor", "mul.Tensor",
              "mul.Scalar", "div.Tensor", "div.Scalar", "div.Tensor_mode", "neg.default", "exp.default",
              "log.default", "log1p.default", "expm1.default", "sqrt.default", "rsqrt.default", "pow.Tensor_Scalar",
              "pow.Tensor_Tensor", "pow.Scalar", "tanh.default", "sigmoid.default", "relu.default", "gelu.default",
              "silu.default", "abs.default", "sin.default", "cos.default", "clamp.default", "clamp.Tensor",
              "clamp_min.default", "clamp_max.default", "softplus.default", "erf.default", "reciprocal.default",
              "sign.default", "floor.default", "ceil.default", "round.default", "trunc.default", "logical_not.default",
              "bitwise_not.default", "eq.Tensor", "eq.Scalar", "ne.Tensor", "ne.Scalar", "lt.Tensor", "lt.Scalar",
              "le.Tensor", "le.Scalar", "gt.Tensor", "gt.Scalar", "ge.Tensor", "ge.Scalar", "maximum.default",
              "minimum.default", "logical_and.default", "logical_or.default", "bitwise_and.Tensor",
              "bitwise_or.Tensor", "bitwise_and.Scalar", "bitwise_or.Scalar", "where.self", "where.ScalarSelf",
              "where.ScalarOther", "masked_fill.Scalar", "masked_fill.Tensor", "isnan.default", "isinf.default",
              "_to_copy.default", "to.dtype", "lerp.Scalar", "fmod.Scalar", "remainder.Scalar", "remainder.Tensor",
              "floor_divide.default", "hardtanh.default", "leaky_relu.default", "elu.default", "atan.default",
              "exp2.default", "log2.default", "square.default", "copy.default", "logical_xor.default",
              "bitwise_xor.Tensor", "sgn.default", "nan_to_num.default", "clone.default", "alias.default",
              "detach.default", "lift_fresh.default", "addcmul.default", "addcdiv.default", "mish.default",
              "_softmax_backward_data.default", "fill.Scalar", "fill.Tensor", "pow.Scalar"]:
    _pkt, _ov = _name.split(".")
    if hasattr(aten, _pkt) and hasattr(getattr(aten, _pkt), _ov):
        ELEMENTWISE.add(getattr(getattr(aten, _pkt), _ov))

ZERO_ABSORB = {aten.mul.Tensor, aten.logical_and.default, aten.bitwise_and.Tensor}


def elementwise(op, args, kwargs, out, K):
    shape = out.shape
    ins = _tensors_in((args, kwargs))
    if op in (aten.fill.Scalar,):
        return const_av(out, K)
    if op in (aten.fill.Tensor,):
        return AV(out, _bcast_dep(args[1], shape).clone())
    if op in (aten.where.self, aten.where.ScalarSelf, aten.where.ScalarOther, aten.masked_fill.Scalar,
              aten.masked_fill.Tensor):
        if op in (aten.masked_fill.Scalar, aten.masked_fill.Tensor):
            cond, a, b = args[1], args[2], args[0]          # where(mask, value, self)
        else:
            cond, a, b = args
        dc = _bcast_dep(cond, shape) if isinstance(cond, AV) else torch.zeros(tuple(shape) + (K,), dtype=torch.bool)
        da = _bcast_dep(a, shape) if isinstance(a, AV) else torch.zeros_like(dc)
        db = _bcast_dep(b, shape) if isinstance(b, AV) else torch.zeros_like(dc)
        cval = cond.val.expand(shape).bool() if isinstance(cond, AV) else torch.full(tuple(shape), bool(cond))
        cconst = ~dc.any(-1)
        pick = torch.where(cval[..., None], da, db)
        both = da | db
        # both branches constant and equal at an element -> output is that constant whatever cond is (derived
        # here; needed for SDPA's `where(row_fully_masked, 0, softmax)` guard). nan never compares equal: safe.
        av_ = (a.val if isinstance(a, AV) else torch.as_tensor(a)).expand(shape)
        bv_ = (b.val if isinstance(b, AV) else torch.as_tensor(b)).expand(shape)
        same = (~da.any(-1)) & (~db.any(-1)) & (av_ == bv_)
        if av_.is_floating_point() and bv_.is_floating_point():
            same = same & (torch.signbit(av_) == torch.signbit(bv_))   # -0.0 vs +0.0 are distinguishable
        dcond = dc & ~same[..., None]
        return AV(out, dcond | torch.where(cconst[..., None], pick, both))
    dep = torch.zeros(tuple(shape) + (K,), dtype=torch.bool)
    for a in ins:
        dep = dep | _bcast_dep(a, shape)
    if op in ZERO_ABSORB:
        # a constant-zero (or constant-False) factor makes the product constant (finite-values assumption)
        for a in ins:
            z = ((a.val == 0) & a.const).expand(shape)
            dep = dep & ~z[..., None]
        if op is aten.mul.Tensor:
            for s in args:
                if not isinstance(s, AV) and s == 0:
                    dep[:] = False
    if op in (aten.mul.Scalar,) and args[1] == 0:
        dep[:] = False
    if op in (aten.add.Tensor, aten.sub.Tensor):
        # constant +-inf absorbs any finite operand. A constant of magnitude >= finfo.max/2 (HF's
        # torch.finfo(dtype).min additive masks) absorbs it too *in floating point*: x + c rounds to c exactly
        # when |x| < ulp(c)/2 (~1e292 in float64, ~1e31 in float32). Assumption BOUNDED: data-dependent
        # values stay below that bound. (In real arithmetic this is a leak of weight ~exp(-1e308).)
        big = torch.finfo(out.dtype).max / 2 if out.is_floating_point() else float("inf")
        for a in ins:
            z = ((torch.isinf(a.val) | (a.val.abs() >= big)) & a.const).expand(shape)
            dep = dep & ~z[..., None]
    if op in (aten.logical_or.default, aten.bitwise_or.Tensor):
        for a in ins:
            z = ((a.val != 0) & a.const).expand(shape)
            dep = dep & ~z[..., None]
    return AV(out, dep)


MOVEMENT = set()
for _name in ["view.default", "_unsafe_view.default", "reshape.default", "permute.default", "transpose.int",
              "t.default", "expand.default", "slice.Tensor", "select.int", "unsqueeze.default", "squeeze.dim",
              "squeeze.dims", "squeeze.default", "flip.default", "roll.default", "repeat.default", "cat.default",
              "stack.default", "constant_pad_nd.default", "split.Tensor", "split_with_sizes.default",
              "chunk.default", "unbind.int", "diagonal.default", "narrow.default", "unfold.default",
              "index_select.default", "slice_scatter.default", "select_scatter.default", "as_strided.default",
              "tril.default", "triu.default", "repeat_interleave.self_int", "view_as.default", "expand_as.default",
              "contiguous.default", "unsafe_split.Tensor", "movedim.int", "flatten.using_ints",
              "unflatten.int", "diagonal_scatter.default", "pad.default", "index.Tensor", "gather.default",
              "index_put.default", "scatter.src", "scatter.value", "masked_scatter.default"]:
    _pkt, _ov = _name.split(".")
    if hasattr(aten, _pkt) and hasattr(getattr(aten, _pkt), _ov):
        MOVEMENT.add(getattr(getattr(aten, _pkt), _ov))
INDEX_ARGS = {aten.index.Tensor: 1, aten.gather.default: 2, aten.index_select.default: 2,
              aten.index_put.default: 1, aten.scatter.src: 2, aten.scatter.value: 2,
              aten.masked_scatter.default: 1}


def _single_index_read(op, args, out, K):
    """Precise contract for a data-dependent index used by ONE indexing argument (derived here):
      index.Tensor(src, [None]*k + [I]):   out[a, p, b] = src[a, I[p], b]
      index_select(src, k, I):             same with 1-d I
      gather(src, k, I):                   out[q] = src[q with coord k replaced by I[q]]
    dep(out elem) = dep(index elem that selects it) ∪ (OR of src deps along axis k at the same other coords).
    Sound for every value of I: whichever row is read, it lies on that axis line. Returns None if not applicable."""
    src = args[0]
    if not isinstance(src, AV):
        return None
    if op is aten.index.Tensor:
        idxs = list(args[1])
        live = [i for i, t in enumerate(idxs) if t is not None]
        if len(live) != 1 or not isinstance(idxs[live[0]], AV) or any(t is not None for t in idxs[:live[0]]):
            return None
        k, I = live[0], idxs[live[0]]
    elif op is aten.index_select.default:
        k, I = args[1] % src.val.dim(), args[2]
    elif op is aten.gather.default:
        k, I = args[1] % src.val.dim(), args[2]
    else:
        return None
    if not isinstance(I, AV):
        return None
    line = src.dep.any(k, keepdim=True)                     # src deps OR-ed along the indexed axis
    if op is aten.gather.default:
        sl = [slice(0, s) for s in I.val.shape] + [slice(None)]
        d = line.expand(*[max(a, b) for a, b in zip(line.shape[:-1], I.val.shape)], K)[tuple(sl)] | I.dep
        return AV(out, d.clone())
    nI = I.val.dim()
    before, after = src.val.shape[:k], src.val.shape[k + 1:]
    ln = line.squeeze(k)                                     # shape before + after + (K,)
    ln = ln.reshape(tuple(before) + (1,) * nI + tuple(after) + (K,))
    Id = I.dep.reshape((1,) * len(before) + tuple(I.val.shape) + (1,) * len(after) + (K,))
    d = (ln | Id).expand(tuple(out.shape) + (K,)).clone()
    return AV(out, d)


def movement(op, args, kwargs, out, K):
    """data-movement ops: run the op on element-index tensors (1-based; 0 = constant fill) and gather deps.
    Index-like arguments (index/gather/scatter positions) that are data-dependent add their dependency to
    every output element and make the value read conservative (selector read, R_sel)."""
    if op in (aten.index_put.default,) and (len(args) > 3 and args[3]):
        return None  # accumulate -> fallback
    if op in (aten.index.Tensor, aten.index_select.default, aten.gather.default):
        ii = args[1] if op is aten.index.Tensor else args[2]
        data_idx = any(isinstance(t, AV) and t.dep.any() for t in (ii if isinstance(ii, (list, tuple)) else [ii]))
        if data_idx:
            r = _single_index_read(op, args, out, K)
            if r is not None:
                return r
    srcs, offset = [], 1
    data_dep_index = torch.zeros(K, dtype=torch.bool)

    def to_idx(a, is_index):
        nonlocal offset, data_dep_index
        if not isinstance(a, AV):
            return a
        if is_index:  # keep concrete index; record if data-dependent
            data_dep_index |= a.dep.reshape(-1, K).any(0)
            return a.val
        idx = torch.arange(offset, offset + a.val.numel(), dtype=torch.int64).reshape(a.val.shape)
        srcs.append(a.dep.reshape(-1, K))
        offset += a.val.numel()
        return idx

    ipos = INDEX_ARGS.get(op)
    new_args = []
    for p, a in enumerate(args):
        isidx = (p == ipos) or (op is aten.masked_scatter.default and p == 1)
        new_args.append(pytree.tree_map(lambda t: to_idx(t, isidx), a, is_leaf=lambda t: isinstance(t, AV)))
    if op is aten.constant_pad_nd.default:
        new_args = new_args[:2] + [0]
    if op is aten.scatter.value:
        new_args[3] = 0
    if op is aten.masked_scatter.default and isinstance(args[1], AV) and not args[1].const.all():
        return None
    res = op(*new_args, **kwargs)
    table = torch.cat([torch.zeros(1, K, dtype=torch.bool)] + srcs, 0)

    def mk(o, iv):
        d = table[iv.long()]
        if data_dep_index.any():
            d = d | data_dep_index
            # which source element is read depends on data: conservatively the whole source
            d = d | table.any(0)
        return AV(o, d)

    if isinstance(res, (list, tuple)):
        return type(res)(mk(o, iv) for o, iv in zip(out, res))
    return mk(out, res)


REDUCE = {aten.sum.dim_IntList: "red", aten.sum.default: "all", aten.mean.dim: "red", aten.mean.default: "all",
          aten.amax.default: "red", aten.amin.default: "red", aten.max.dim: "red2", aten.min.dim: "red2",
          aten.max.default: "all", aten.min.default: "all", aten.prod.dim_int: "red", aten.any.dim: "red",
          aten.any.dims: "red", aten.all.dim: "red", aten.any.default: "all", aten.argmax.default: "red",
          aten.argmin.default: "red", aten.var.correction: "red", aten.var_mean.correction: "red2",
          aten.logsumexp.default: "red", aten.linalg_vector_norm.default: "red", aten.std.correction: "red",
          aten._softmax.default: "along", aten._log_softmax.default: "along", aten.sort.default: "along2",
          aten.sort.stable: "along2", aten.topk.default: "along2", aten.cumsum.default: "scan",
          aten.cumprod.default: "scan", aten.cummax.default: "scan2", aten.cummin.default: "scan2",
          aten.logcumsumexp.default: "scan", aten.softmax.int: "along", aten.argsort.default: "along",
          aten.argsort.stable: "along"}


def _dims(d, nd):
    if d is None:
        return list(range(nd))
    if isinstance(d, int):
        d = [d]
    return [x % nd if nd else 0 for x in d] or list(range(nd))


def reduction(op, args, kwargs, out, K):
    kind = REDUCE[op]
    a = args[0]
    nd = a.val.dim()
    dep = a.dep
    if kind == "all":
        return AV(out, dep.reshape(-1, K).any(0).expand(tuple(out.shape) + (K,)).clone())
    if kind in ("red", "red2"):
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        if op in (aten.var.correction, aten.var_mean.correction, aten.std.correction):
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
        if op is aten.linalg_vector_norm.default:
            dim = args[2] if len(args) > 2 else kwargs.get("dim")
        if op in (aten.argmax.default, aten.argmin.default) and dim is None:
            return AV(out, dep.reshape(-1, K).any(0).expand(tuple(out.shape) + (K,)).clone())
        dims = _dims(dim, nd)
        r = dep
        for dd in sorted(dims, reverse=True):
            r = r.any(dd, keepdim=True)
        outs = out if isinstance(out, (tuple, list)) else [out]
        res = [AV(o, r.reshape(tuple(o.shape) + (K,)).clone() if r.numel() == o.numel() * K
                  else r.expand(tuple(o.shape) + (K,)).clone()) for o in outs]
        if r.numel() // K != outs[0].numel():  # keepdim=False with size-1 dims elsewhere: squeeze reduced dims
            sq = r
            for dd in sorted(dims, reverse=True):
                sq = sq.squeeze(dd)
            res = [AV(o, sq.reshape(tuple(o.shape) + (K,)).clone()) for o in outs]
        return tuple(res) if isinstance(out, (tuple, list)) else res[0]
    if op is aten.topk.default:          # topk(self, k, dim=-1, largest, sorted): args[1] is k, not dim
        dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
    elif op is aten.sort.stable:         # sort.stable(self, *, stable, dim=-1, descending)
        dim = kwargs.get("dim", -1)
    else:
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
    dim = dim % max(nd, 1)
    if kind.startswith("along"):
        r = dep.any(dim, keepdim=True)
        outs = out if isinstance(out, (tuple, list)) else [out]
        res = [AV(o, r.expand(tuple(o.shape) + (K,)).clone()) for o in outs]
        if op in (aten._softmax.default, aten.softmax.int) and a.val.is_floating_point():
            # masked entry: constant <= -finfo.max/2 (or -inf) in a row that has a non-masked entry ->
            # exp(c - rowmax) underflows to exactly 0 in floating point (assumption BOUNDED) -> constant 0.
            big = torch.finfo(a.val.dtype).max / 2
            masked = a.const & (a.val <= -big)
            row_has_live = (~masked).any(dim, keepdim=True)
            z = masked & row_has_live
            res[0].dep[z] = False
        return tuple(res) if isinstance(out, (tuple, list)) else res[0]
    r = dep.to(torch.int64).cumsum(dim) > 0
    if kind == "scan2":
        return tuple(AV(o, r.clone()) for o in out)
    return AV(out, r)


def _live(a):
    return ((a.val != 0) | a.dep.any(-1)).to(torch.float64)


def contraction(op, args, kwargs, out, K):
    """bilinear ops: out elem depends on dep of every product term whose factors are not both... — a term is
    dropped only if one factor is a constant zero (finite-values assumption)."""
    if op in (aten.mm.default, aten.bmm.default):
        A, B = args
        DA, DB = A.dep.to(torch.float64), B.dep.to(torch.float64)
        eq = "ij,jlk->ilk" if op is aten.mm.default else "bij,bjlk->bilk"
        eqa = "ijk,jl->ilk" if op is aten.mm.default else "bijk,bjl->bilk"
        d = (torch.einsum(eqa, DA, _live(B)) + torch.einsum(eq, _live(A), DB)) > 0
        return AV(out, d)
    if op in (aten.addmm.default, aten.baddbmm.default):
        bias, A, B = args[:3]
        inner = contraction(aten.mm.default if op is aten.addmm.default else aten.bmm.default, (A, B), {},
                            out, K)
        beta = kwargs.get("beta", 1)
        if isinstance(bias, AV) and beta != 0:
            inner.dep = inner.dep | _bcast_dep(bias, out.shape)
        return inner
    if op is aten.convolution.default:
        x, w, b = args[:3]
        rest = args[3:]
        ds = []
        Wl, Xl = _live(w), _live(x)
        for k in range(K):
            t = torch.convolution(x.dep[..., k].to(torch.float64), Wl, None, *rest)
            t = t + torch.convolution(Xl, w.dep[..., k].to(torch.float64), None, *rest)
            ds.append(t > 0)
        d = torch.stack(ds, -1)
        if isinstance(b, AV):
            bd = b.dep.reshape((1, -1) + (1,) * (out.dim() - 2) + (K,))
            d = d | bd
        return AV(out, d)
    return None


CONTRACT = {aten.mm.default, aten.bmm.default, aten.addmm.default, aten.baddbmm.default,
            aten.convolution.default}


def layer_norm(op, args, kwargs, out, K):
    """native_layer_norm(x, normalized_shape, w, b, eps) -> (y, mean, rstd). Contract (derived here):
    y[r, c] reads x[r, :] (all normalized coords of its row) and w[c], b[c]; mean/rstd[r] read x[r, :]."""
    x, ns, w, b = args[0], args[1], args[2], args[3]
    k = len(ns)
    r = x.dep
    for dd in range(x.val.dim() - k, x.val.dim()):
        r = r.any(dd, keepdim=True)
    y = r.expand(tuple(out[0].shape) + (K,)).clone()
    for p in (w, b):
        if isinstance(p, AV):
            y = y | _bcast_dep(p, out[0].shape)
    stats = [AV(o, r.reshape(tuple(o.shape) + (K,)).clone()) for o in out[1:]]
    return (AV(out[0], y), *stats)


def apply(op, args, kwargs, K):
    """abstract transfer for one ATen call. Returns AV / tuple of AV / non-tensor."""
    out = op(*_concrete(args), **_concrete(kwargs))
    if not isinstance(out, (torch.Tensor, tuple, list)):
        if _tensors_in((args, kwargs)) and any(a.dep.any() for a in _tensors_in((args, kwargs))):
            FALLBACK_LOG.setdefault("SCALAR_FROM_DATA:" + str(op), 0)
            FALLBACK_LOG["SCALAR_FROM_DATA:" + str(op)] += 1
            if out is not None:
                # a data-derived Python scalar (e.g. .item() -> _local_scalar_dense) would re-enter the graph
                # as a constant with no deps: the tensor-only hypothesis fails, so no certificate.
                # Ops returning None (asserts such as _assert_async / _assert_scalar) produce no value.
                UNSOUND_LOG.append("SCALAR_FROM_DATA:" + str(op))
        return out
    res = None
    if op in FACTORY:
        res = pytree.tree_map(lambda o: const_av(o, K) if isinstance(o, torch.Tensor) else o, out)
    elif op in ELEMENTWISE:
        res = elementwise(op, args, kwargs, out, K)
    elif op in MOVEMENT:
        res = movement(op, args, kwargs, out, K)
    elif op in REDUCE:
        res = reduction(op, args, kwargs, out, K)
    elif op in CONTRACT:
        res = contraction(op, args, kwargs, out, K)
    elif op is aten.native_layer_norm.default and isinstance(args[0], AV):
        res = layer_norm(op, args, kwargs, out, K)
    if res is None:  # conservative fallback
        FALLBACK_LOG[str(op)] = FALLBACK_LOG.get(str(op), 0) + 1
        d = _full_union(args, kwargs, K)
        res = pytree.tree_map(lambda o: AV(o, d.expand(tuple(o.shape) + (K,)).clone())
                              if isinstance(o, torch.Tensor) else o, out)
    return res


# ------------------------------------------------------------------ graph driver
def interpret(ep, user_inputs, n, seq_dim=1, record=None):
    """ep: ExportedProgram. user_inputs: dict placeholder-name -> (tensor, has_seq_axis).
    Input tensors with has_seq_axis get bit j on slice j of `seq_dim`; params/buffers get the P bit."""
    K = n + 1
    sig = ep.graph_signature
    env = {}
    p2param = dict(sig.inputs_to_parameters)
    p2buf = dict(sig.inputs_to_buffers)
    p2const = dict(getattr(sig, "inputs_to_lifted_tensor_constants", {}))
    sd = ep.state_dict
    for node in ep.graph.nodes:
        if node.op == "placeholder":
            name = node.name
            if name in p2param or name in p2buf:
                t = sd[p2param.get(name) or p2buf.get(name)] if (p2param.get(name) or p2buf.get(name)) in sd \
                    else ep.constants[p2buf[name]]
                d = torch.zeros(tuple(t.shape) + (K,), dtype=torch.bool)
                d[..., n] = True
                env[node] = AV(t, d)
            elif name in p2const:
                env[node] = const_av(ep.constants[p2const[name]], K)
            else:
                t, has_seq = user_inputs[name]
                if isinstance(t, torch.Tensor):
                    d = torch.zeros(tuple(t.shape) + (K,), dtype=torch.bool)
                    if has_seq:
                        for j in range(n):
                            idx = [slice(None)] * t.dim()
                            idx[seq_dim] = j
                            d[tuple(idx) + (j,)] = True
                    env[node] = AV(t, d)
                else:
                    env[node] = t
        elif node.op == "call_function":
            args = pytree.tree_map(lambda a: env[a] if isinstance(a, torch.fx.Node) else a, node.args)
            kwargs = pytree.tree_map(lambda a: env[a] if isinstance(a, torch.fx.Node) else a, node.kwargs)
            if node.target is operator.getitem:
                env[node] = args[0][args[1]]
            elif isinstance(node.target, torch._ops.OpOverload):
                env[node] = apply(node.target, args, kwargs, K)
            else:  # python-level sym ops etc.
                if any(isinstance(a, AV) and a.dep.any() for a in pytree.tree_leaves((args, kwargs))):
                    # non-ATen call (HOP, python op) on dependency-carrying tensors: no contract -> no certificate
                    UNSOUND_LOG.append("NON_OPOVERLOAD_ON_DATA:" + str(node.target))
                env[node] = node.target(*_concrete(args), **_concrete(kwargs))
            if record is not None:
                record(node, env[node])
        elif node.op == "output":
            return pytree.tree_map(lambda a: env[a] if isinstance(a, torch.fx.Node) else a, node.args[0]), env
    raise RuntimeError("no output")


def position_relation(av, n, seq_dim=1):
    """R[i, j] = output position i may depend on input position j (OR over all other axes)."""
    d = av.dep[..., :n].movedim(seq_dim, 0)
    return d.reshape(d.shape[0], -1, n).any(1)


def future_edges(R):
    return [(i, j) for i in range(R.shape[0]) for j in range(R.shape[1]) if j > i and R[i, j]]
