"""Paper §5.1, Table 1: survey of causal sequence models in transformers. Static verdict + dynamic ground truth.
usage: python experiments/2_survey/survey.py [model ...]   (one JSON row per model; default: all 13)"""
import sys, json, time, traceback, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import transformers as T
from causalcheck import frontend, dynamic, models

N = models.N
C = models.CHUNK
COMMON = dict(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
              max_position_embeddings=64, attn_implementation="eager")
SPECS = {
    "llama": (T.LlamaConfig, dict(num_hidden_layers=2)),
    "mistral_sw": (T.MistralConfig, dict(num_hidden_layers=2, sliding_window=3)),
    "qwen2": (T.Qwen2Config, dict(num_hidden_layers=2)),
    "gemma2": (T.Gemma2Config, dict(num_hidden_layers=2, head_dim=8, sliding_window=3)),
    "mamba": (T.MambaConfig, dict(num_hidden_layers=2, state_size=4, expand=2, conv_kernel=4, use_mambapy=False,
                                  attn_implementation=None, num_attention_heads=None, num_key_value_heads=None)),
    "mamba2": (T.Mamba2Config, dict(num_hidden_layers=2, num_heads=8, head_dim=8, state_size=4, n_groups=1,
                                    chunk_size=C, expand=2, attn_implementation=None, num_attention_heads=None,
                                    num_key_value_heads=None)),
    "jamba": (T.JambaConfig, dict(num_hidden_layers=4, attn_layer_period=2, attn_layer_offset=1, expert_layer_period=2,
                                  expert_layer_offset=1, num_experts=4, num_experts_per_tok=2, mamba_d_state=4,
                                  mamba_d_conv=4, mamba_expand=2, mamba_dt_rank=4, use_mamba_kernels=False)),
    "bamba": (T.BambaConfig, dict(num_hidden_layers=3, attn_layer_indices=[1], mamba_n_heads=8, mamba_d_head=8,
                                  mamba_d_state=4, mamba_n_groups=1, mamba_chunk_size=C, mamba_expand=2)),
    "falcon_h1": (T.FalconH1Config, dict(num_hidden_layers=2, head_dim=8, mamba_n_heads=8, mamba_d_head=8,
                                         mamba_d_ssm=64, mamba_d_state=4, mamba_n_groups=1, mamba_chunk_size=C,
                                         mamba_expand=2)),
    "mixtral": (T.MixtralConfig, dict(num_hidden_layers=2, num_local_experts=4, num_experts_per_tok=2)),
    "qwen2_moe": (T.Qwen2MoeConfig, dict(num_hidden_layers=2, num_experts=4, num_experts_per_tok=2,
                                         moe_intermediate_size=16, shared_expert_intermediate_size=16)),
}


def build(name):
    if name in models.BUILDERS:
        return models.build(name, big_dt=True)[:2]
    cls, over = SPECS[name]
    kw = {k: v for k, v in {**COMMON, **over}.items() if v is not None}
    cfg = cls(**kw)
    cfg._experts_implementation = "batched_mm"  # grouped_mm rejects float64; eager loop is data-dependent (export fails)
    torch.manual_seed(0)
    m = T.AutoModel.from_config(cfg)
    with torch.no_grad():                      # same weight regime as models.build(big_dt=True)
        for nm, p in m.named_parameters():
            if nm.endswith("dt_bias"):
                p.fill_(1.0)
            if nm.endswith("A_log") and p.dim() == 1:
                p.fill_(-3.0)
    return m.double().eval(), cfg.hidden_size


def run(name):
    row = dict(model=name)
    m, d = build(name)
    r = frontend.check_static(m, N, d)
    row.update(n_static=len(r['future']), static_edges=r['future'][:20], fallback=r['fallback'],
               t_export=round(r['t_export'], 2), t_interp=round(r['t_interp'], 3), nodes=r['n_nodes'])
    nonc = sum(1 for i in range(N) for j in range(i + 1) if not r['R'][i, j])
    row["static_missing_causal_edges"] = nonc            # informative: precision below the diagonal
    if r['future']:
        row["provenance"] = frontend.provenance(r['records'], N, chunk=C)
    t0 = time.time()
    D, M = dynamic.perturb_relation(m, r['x'], scale=1.0)
    dl = dynamic.leaks(D)
    row.update(n_dynamic=len(dl), dynamic_edges=dl[:20], t_dynamic=round(time.time() - t0, 2),
               max_leak=float(max((M[i, j] for i, j in dl), default=0.0)),
               static_covers_dynamic=all(bool(r['R'][i, j]) for (i, j) in dl))
    try:
        row["cached_vs_full_maxdiff"] = float(dynamic.cached_vs_full(m, r['x'], prefix=5).max())
    except Exception as e:
        row["cached_vs_full_maxdiff"] = "error: " + repr(e)[:200]
    row["verdict"] = ("certified" if r['certified'] else "flagged" if r['future'] else "not analysable (unsound: %s)" % r['unsound'])
    return row


if __name__ == "__main__":
    names = sys.argv[1:] or list(SPECS) + list(models.BUILDERS)
    for name in names:
        try:
            row = run(name)
        except Exception as e:
            row = dict(model=name, verdict="not analysable", error=repr(e)[:300],
                       where=traceback.format_exc().strip().splitlines()[-3:])
        print(json.dumps(row, default=str), flush=True)
