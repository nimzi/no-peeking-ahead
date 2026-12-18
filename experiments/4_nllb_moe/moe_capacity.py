"""Paper §5.3 (NLLB-MoE) and §5.1 (Switch). Capacity-based MoE routing in a causal decoder: NLLB-MoE (GShard-style top-2 router) and SwitchTransformers
(top-1 router). The decoder stack is wrapped so the checker sees inputs_embeds -> decoder hidden states, with a
FIXED constant encoder memory (cross-attention reads no decoder position).
usage: python experiments/4_nllb_moe/moe_capacity.py [variant ...]   (one JSON row per variant)"""
import sys, json, time, traceback, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import transformers as T
from causalcheck import frontend, dynamic

N = 12


class Dec(torch.nn.Module):
    def __init__(self, decoder, d, n_enc=5):
        super().__init__()
        self.decoder = decoder
        g = torch.Generator().manual_seed(7)
        self.register_buffer("enc", torch.randn(1, n_enc, d, generator=g))

    def forward(self, inputs_embeds, use_cache=False, **kw):
        out = self.decoder(inputs_embeds=inputs_embeds, encoder_hidden_states=self.enc.to(inputs_embeds.dtype),
                           use_cache=False)
        return (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0],)


def _dense_nllb(self, hidden_states, router_mask, router_probs):
    """same function as NllbMoeExperts.forward (5.27.1, moe_token_dropout=0) without the data-dependent loop:
    original: for each class c of one_hot(router_mask) and each (t, e) with router_mask[t,e]==c,
    out[t] += expert_c(h_t) * router_probs[t, e]."""
    oh = torch.nn.functional.one_hot(router_mask, num_classes=self.num_experts).to(hidden_states.dtype)  # t,e,c
    w = (oh * router_probs[:, :, None]).sum(1)                                                          # t,c
    return sum(self[f"expert_{c}"](hidden_states) * w[:, c:c + 1] for c in range(self.num_experts))


def _dense_switch(self, hidden_states, selected_experts, routing_weights):
    """same function as SwitchTransformersExperts.forward: out[t] = sum_e sel[t,0,e] * w[t] * expert_e(h_t)."""
    sel = selected_experts[:, 0, :].to(hidden_states.dtype)
    return sum(self[f"expert_{e}"](hidden_states) * (sel[:, e:e + 1] * routing_weights)
               for e in range(self.num_experts))


ORIG = {}


def dense_experts(on=True):
    """experiment-only monkeypatch (never edits site-packages)."""
    from transformers.models.nllb_moe import modeling_nllb_moe as A
    from transformers.models.switch_transformers import modeling_switch_transformers as B
    if not ORIG:
        ORIG.update(nllb=A.NllbMoeExperts.forward, switch=B.SwitchTransformersExperts.forward)
    A.NllbMoeExperts.forward = _dense_nllb if on else ORIG["nllb"]
    B.SwitchTransformersExperts.forward = _dense_switch if on else ORIG["switch"]


def nllb(bpr, mode, frac=0.25, cap=3):
    cfg = T.NllbMoeConfig(vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=2, encoder_ffn_dim=48,
                          decoder_ffn_dim=48, encoder_attention_heads=2, decoder_attention_heads=2, num_experts=4,
                          expert_capacity=cap, encoder_sparse_step=1, decoder_sparse_step=1,
                          batch_prioritized_routing=bpr, second_expert_policy="all",
                          moe_eval_capacity_token_fraction=frac, moe_token_dropout=0.0, dropout=0.0,
                          attention_dropout=0.0, activation_dropout=0.0, max_position_embeddings=64,
                          attn_implementation="eager", decoder_layerdrop=0.0, encoder_layerdrop=0.0)
    torch.manual_seed(0)
    m = T.NllbMoeModel(cfg).double()   # cast the whole model: tied embeddings block casting the decoder alone
    return m.decoder, cfg.d_model


def switch(mode, cap=3):
    cfg = T.SwitchTransformersConfig(vocab_size=64, d_model=32, d_kv=8, d_ff=48, num_layers=1, num_decoder_layers=2,
                                     num_heads=4, num_experts=4, expert_capacity=cap, encoder_sparse_step=1,
                                     decoder_sparse_step=1, dropout_rate=0.0, router_jitter_noise=0.0)
    torch.manual_seed(0)
    m = T.SwitchTransformersModel(cfg).double()
    return m.decoder, cfg.d_model


VARIANTS = {
    "nllb_moe_dec_eval_frac0.25": lambda: nllb(False, "eval"),
    "nllb_moe_dec_eval_frac1.0": lambda: nllb(False, "eval", frac=1.0),
    "nllb_moe_dec_train_cap3": lambda: nllb(False, "train", frac=0.0),
    "nllb_moe_dec_bpr_eval_frac0.25": lambda: nllb(True, "eval"),
    "switch_dec_cap3": lambda: switch("eval"),
}


def run(name):
    dec, d = VARIANTS[name]()
    for mod in dec.modules():  # routers cast their classifier to router_dtype (float32) inside forward, which
        if hasattr(mod, "classifier") and hasattr(mod, "dtype") and not isinstance(mod.dtype, property):
            mod.dtype = torch.float64   # breaks export (parameter swap); keep the whole router in float64
            cl = mod.classifier
            cl.to = (lambda c: (lambda *a, **k: c))(cl)   # experiment-only monkeypatch: .to() is a no-op
    m = Dec(dec, d)        # decoder already float64 (cast at build time)
    m.train() if "train" in name else m.eval()
    row = dict(model=name, mode="train" if m.training else "eval")
    x0 = torch.randn(1, N, d, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        dense_experts(False); a = m(inputs_embeds=x0)[0]
        dense_experts(True); b = m(inputs_embeds=x0)[0]
    row["dense_rewrite_maxdiff"] = float((a - b).abs().max())     # must be ~1e-16: rewrite == original
    r = frontend.check_static(m, N, d)
    row.update(n_static=len(r['future']), static_edges=r['future'][:20], fallback=r['fallback'],
               t_export=round(r['t_export'], 2), t_interp=round(r['t_interp'], 3), nodes=r['n_nodes'])
    if r['future']:
        row["provenance"] = frontend.provenance(r['records'], N)
    fwd = lambda mm, x: mm(inputs_embeds=x)[0]
    t0 = time.time()
    with torch.no_grad():
        D, M = dynamic.perturb_relation(m, r['x'], trials=4, scale=3.0, fwd=fwd)
    dl = dynamic.leaks(D)
    row.update(n_dynamic=len(dl), dynamic_edges=dl[:20], t_dynamic=round(time.time() - t0, 2),
               max_leak=float(max((M[i, j] for i, j in dl), default=0.0)),
               static_covers_dynamic=all(bool(r['R'][i, j]) for (i, j) in dl))
    row["verdict"] = ("certified" if r['certified'] else "flagged" if r['future'] else "not analysable (unsound: %s)" % r['unsound'])
    return row


if __name__ == "__main__":
    for name in sys.argv[1:] or list(VARIANTS):
        try:
            row = run(name)
        except Exception as e:
            row = dict(model=name, verdict="not analysable", error=repr(e)[:300],
                       where=traceback.format_exc().strip().splitlines()[-4:])
        print(json.dumps(row, default=str), flush=True)
