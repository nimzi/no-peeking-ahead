"""Dynamic ground truth (a perturbation audit in the style of Kim et al., arXiv:2608.22876 and Liu & Wu, arXiv:2610.31522): perturb input position j, measure the change at
positions i < j, float64, same tiny random-weight model."""
import inspect
import torch


@torch.no_grad()
def full_forward(model, x, **kw):
    out = model(inputs_embeds=x, use_cache=False, **kw)
    return out[0] if isinstance(out, (tuple, list)) else (out.last_hidden_state if hasattr(out, "last_hidden_state")
                                                           and out.last_hidden_state is not None else out.logits)


@torch.no_grad()
def perturb_relation(model, x, trials=2, scale=1.0, tol=1e-12, fwd=full_forward, seed=1):
    """returns (D, maxdiff): D[i,j] = output i changed by more than tol*|base| when x_j perturbed;
    maxdiff[i,j] = largest absolute change observed."""
    g = torch.Generator().manual_seed(seed)
    n = x.shape[1]
    base = fwd(model, x)
    D = torch.zeros(n, n, dtype=torch.bool)
    M = torch.zeros(n, n, dtype=torch.float64)
    for j in range(n):
        for _ in range(trials):
            y = x.clone()
            y[:, j] = y[:, j] + scale * torch.randn(y[:, j].shape, generator=g, dtype=x.dtype)
            o = fwd(model, y)
            diff = (o - base).abs().reshape(o.shape[0], n, -1).amax(dim=(0, 2)).double()
            M[:, j] = torch.maximum(M[:, j], diff)
            ref = base.abs().reshape(base.shape[0], n, -1).amax(dim=(0, 2)).double().clamp_min(1e-300)
            D[:, j] |= diff > tol * ref
    return D, M


def leaks(D):
    n = D.shape[0]
    return [(i, j) for i in range(n) for j in range(n) if j > i and D[i, j]]


@torch.no_grad()
def cached_vs_full(model, x, prefix):
    """decode path: run prefix with cache, then feed tokens one by one; compare with the full-sequence forward.
    Returns max abs difference per position (a mismatch means the two paths compute different functions)."""
    full = model(inputs_embeds=x, use_cache=False)
    full = full.last_hidden_state if hasattr(full, "last_hidden_state") else full[0]
    out = model(inputs_embeds=x[:, :prefix], use_cache=True)
    pkv = getattr(out, "past_key_values", None) or getattr(out, "cache_params", None)
    hs = [out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]]
    n = x.shape[1]
    for t in range(prefix, n):
        kw = dict(inputs_embeds=x[:, t:t + 1], use_cache=True)
        # in transformers 5.27.1 every output exposes the deprecated alias `cache_params`; testing for it would send
        # attention models down the SSM branch without position_ids (RoPE position 0 for every new token).
        if "position_ids" in inspect.signature(model.forward).parameters:
            kw.update(past_key_values=pkv, position_ids=torch.tensor([[t]]))
        else:
            kw.update(cache_params=pkv, cache_position=torch.tensor([t]))
        out = model(**kw)
        pkv = getattr(out, "past_key_values", None) or getattr(out, "cache_params", None)
        hs.append(out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])
    inc = torch.cat(hs, 1)
    return (inc - full).abs().reshape(n, -1).amax(1)
