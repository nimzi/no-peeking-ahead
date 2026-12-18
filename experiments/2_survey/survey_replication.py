"""Paper §5.1, replication by an AI agent: further transformers models vs the static checker, with a perturbation test
written independently of causalcheck/dynamic.py.
In scope (n=12, batch 1, inputs_embeds, no mask): models NOT in survey.py + Gemma2 with explicit softcaps.
Outside the checker's scope (labelled so; paper §8): n=7, batch=2, attention_mask with left padding.
Run: python experiments/2_survey/survey_replication.py [name ...] [--scope=out]"""
import sys, json, time
from pathlib import Path
import torch
import transformers as T
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causalcheck import frontend, absint

C = dict(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
         max_position_embeddings=64, attn_implementation="eager", num_hidden_layers=2)
SPECS = {
    "gpt2": lambda: T.GPT2Config(n_embd=32, n_layer=2, n_head=4, vocab_size=64, n_positions=64,
                                 attn_implementation="eager"),
    "bloom": lambda: T.BloomConfig(hidden_size=32, n_layer=2, n_head=4, vocab_size=64, attn_implementation="eager"),
    "phi3": lambda: T.Phi3Config(**C, pad_token_id=0),
    "olmo2": lambda: T.Olmo2Config(**C),
    "gpt_neox": lambda: T.GPTNeoXConfig(**{**C, "num_key_value_heads": 4}),
    "falcon": lambda: T.FalconConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, vocab_size=64,
                                     attn_implementation="eager", new_decoder_architecture=False, alibi=True),
    "gemma2_softcap": lambda: T.Gemma2Config(**{**C, "head_dim": 8, "sliding_window": 3,
                                                "attn_logit_softcapping": 2.0, "final_logit_softcapping": 3.0}),
    "recurrent_gemma": lambda: T.RecurrentGemmaConfig(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                                                      num_key_value_heads=1, vocab_size=64, num_hidden_layers=3,
                                                      lru_width=32, attention_window_size=4, conv1d_width=4,
                                                      head_dim=8, block_types=["recurrent", "attention"]),
}


def build(name):
    torch.manual_seed(0)
    cfg = SPECS[name]()
    return T.AutoModel.from_config(cfg).double().eval(), (getattr(cfg, "hidden_size", None) or cfg.n_embd)


def perturb(fwd, x, n, trials=3, scales=(1.0, 30.0)):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        y0 = fwd(x)
        M = torch.zeros(n, n, dtype=torch.float64)
        for j in range(n):
            for s in scales:
                for t in range(trials):
                    x2 = x.clone()
                    x2[:, j] += s * torch.randn(x2[:, j].shape, generator=g, dtype=x.dtype)
                    d = (fwd(x2) - y0).abs().movedim(1, 0).reshape(n, -1).amax(1)
                    M[:, j] = torch.maximum(M[:, j], d)
    return M


def static_general(m, x, extra):
    """like frontend.check_static but any batch / n, and extra tensor inputs (e.g. attention_mask) treated as
    constants (so a certificate is for that specific mask)."""
    absint.FALLBACK_LOG.clear()
    kw = dict(inputs_embeds=x, use_cache=False, **extra)
    ep = torch.export.export(m, args=(), kwargs=kw, strict=False).run_decompositions()
    inputs = {}
    for s in ep.graph_signature.input_specs:
        if s.kind.name != "USER_INPUT":
            continue
        nm = s.arg.name
        if "embeds" in nm:
            inputs[nm] = (x, True)
        else:
            key = [k for k in extra if k in nm]
            inputs[nm] = (extra[key[0]], False) if key else (None, False)
    out, _ = absint.interpret(ep, inputs, x.shape[1])
    o = [a for a in (out if isinstance(out, (list, tuple)) else [out]) if isinstance(a, absint.AV)][0]
    return absint.position_relation(o, x.shape[1]), dict(absint.FALLBACK_LOG)


def run(name, n=12, batch=1, pad=0, label="in-scope"):
    m, d = build(name)
    torch.manual_seed(0)
    x = torch.randn(batch, n, d, dtype=torch.float64)
    extra = {}
    if pad:
        am = torch.ones(batch, n, dtype=torch.long)
        am[0, :pad] = 0
        extra["attention_mask"] = am
    t0 = time.time()
    R, fb = static_general(m, x, extra)
    fwd = lambda z: m(inputs_embeds=z, use_cache=False, **extra)[0]
    M = perturb(fwd, x, n)
    dyn = [(i, j) for i in range(n) for j in range(n) if j > i and M[i, j] > 1e-12]
    stat = absint.future_edges(R)
    miss = [e for e in dyn if not R[e]]
    return dict(model=name, scope=label, n=n, batch=batch, pad=pad, certified=not stat, n_static=len(stat),
                n_dynamic=len(dyn), SOUNDNESS_FAIL=bool(miss), missed=miss[:6],
                max_future_dyn=float(max((M[e] for e in dyn), default=0.0)),
                fallback={k: v for k, v in fb.items()}, secs=round(time.time() - t0, 1))


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SPECS)
    out_scope = "--scope=out" in sys.argv
    for nm in names:
        cases = [dict()] if not out_scope else [dict(n=7, label="OUT:n=7"), dict(batch=2, label="OUT:batch2"),
                                                 dict(pad=3, label="OUT:leftpad3")]
        for c in cases:
            try:
                print(json.dumps(run(nm, **c)), flush=True)
            except Exception as e:
                print(json.dumps(dict(model=nm, case=c, error=repr(e)[:250])), flush=True)
