"""Paper §5.1 "Larger shapes" and Appendix E: static + dynamic check of one model at a chosen length and width.
usage: python experiments/6_larger_shapes/scale_one.py MODEL N [WIDTH] [CHUNK] [buggy] [nodyn] [lowmem] [wideexp]
  MODEL    a model of 2_survey/survey.py or survey_replication.py, or zamba2 / nemotron_h
  N        sequence length
  WIDTH    tiny (hidden size 32, default) or mid (512); CHUNK: chunk size of the chunked scans (default 4)
  buggy    re-introduce the chunk-scan bug (zamba2, nemotron_h); nodyn: skip the dynamic cross-check
  lowmem   memory-saving evaluation (causalcheck/lowmem.py)
  wideexp  qwen2_moe experts as wide as the MLP of WIDTH (default: 16)
Prints one JSON row."""
import sys, json, time, resource, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "2_survey")]
import transformers as T
from causalcheck import frontend, dynamic, models, patches, lowmem
import survey, survey_replication

FLAGS = ("buggy", "nodyn", "lowmem", "wideexp")
# realistic per-layer widths (layer counts stay small: verdicts are per-layer compositional)
WIDE = {
    "tiny": {},
    "mid": dict(hidden_size=512, intermediate_size=1376, num_attention_heads=8, num_key_value_heads=2),
}


def parse(args):
    flags = {a for a in args if a in FLAGS}
    pos = [a for a in args if a not in FLAGS]
    return (pos[0], int(pos[1]), pos[2] if len(pos) > 2 else "tiny",
            int(pos[3]) if len(pos) > 3 else models.CHUNK, flags)


def build(name, n, width, chunk, flags):
    """returns (model, hidden size, modelling module or None)"""
    models.CHUNK = chunk
    if name in models.BUILDERS:
        assert width == "tiny", "hub-shrunk hybrids only at tiny width"
        return models.build(name, big_dt=True)
    if name in survey_replication.SPECS:
        assert width == "tiny"
        cfg = survey_replication.SPECS[name]()
        for k in ("max_position_embeddings", "n_positions"):
            if hasattr(cfg, k): setattr(cfg, k, max(getattr(cfg, k) or 0, 2 * n))
        torch.manual_seed(0)
        m = T.AutoModel.from_config(cfg).double().eval()
        return m, (getattr(cfg, "hidden_size", None) or cfg.n_embd), None
    cls, over = survey.SPECS[name]
    over = dict(over)
    for k in ("chunk_size", "mamba_chunk_size"):
        if k in over:
            over[k] = chunk
    kw = {k: v for k, v in {**survey.COMMON, **over, **WIDE[width]}.items() if v is not None}
    if over.get("num_attention_heads", 0) is None:
        for k in ("num_attention_heads", "num_key_value_heads", "intermediate_size"):
            if k in WIDE[width]: kw.pop(k, None)
    if "wideexp" in flags:
        assert name == "qwen2_moe" and width != "tiny"
        kw["moe_intermediate_size"] = kw["shared_expert_intermediate_size"] = kw["intermediate_size"]
    kw["max_position_embeddings"] = max(kw.get("max_position_embeddings", 64), 2 * n)
    if width != "tiny":
        if "head_dim" in kw and "num_attention_heads" in kw:
            kw["head_dim"] = kw["hidden_size"] // kw["num_attention_heads"]
        if name == "mamba2":   # SSD heads must tile expand * hidden
            kw["num_heads"] = kw["expand"] * kw["hidden_size"] // kw["head_dim"]
        if name == "bamba":
            kw["mamba_n_heads"] = kw["mamba_expand"] * kw["hidden_size"] // kw["mamba_d_head"]
    cfg = cls(**kw)
    cfg._experts_implementation = "batched_mm"
    torch.manual_seed(0)
    m = T.AutoModel.from_config(cfg)
    with torch.no_grad():
        for nm, p in m.named_parameters():
            if nm.endswith("dt_bias"): p.fill_(1.0)
            if nm.endswith("A_log") and p.dim() == 1: p.fill_(-3.0)
    return m.double().eval(), cfg.hidden_size, None


def main(args):
    name, n, width, chunk, flags = parse(args)
    m, d, modname = build(name, n, width, chunk, flags)
    row = dict(model=name, n=n, width=width, d=d, chunk=chunk, variant="buggy" if "buggy" in flags else "installed",
               params=sum(p.numel() for p in m.parameters()))
    for f in ("lowmem", "wideexp"):
        if f in flags: row[f] = True
    if "lowmem" in flags:
        lowmem.install()
    ctx = patches.inter_chunk_bug(modname) if "buggy" in flags else torch.no_grad()
    with ctx:
        r = frontend.check_static(m, n, d)
        row.update(verdict="certified" if r['certified'] else "flagged" if r['future'] else "unsound:%s" % r['unsound'],
                   n_static=len(r['future']), t_export=round(r['t_export'], 2), t_interp=round(r['t_interp'], 2),
                   nodes=r['n_nodes'], fallback=r['fallback'])
        del r['records']
        if "nodyn" not in flags:
            t0 = time.time()
            D, M = dynamic.perturb_relation(m, r['x'], scale=1e4 if "buggy" in flags else 1.0)
            dl = dynamic.leaks(D)
            row.update(n_dynamic=len(dl), static_covers_dynamic=all(bool(r['R'][i, j]) for (i, j) in dl),
                       t_dynamic=round(time.time() - t0, 2))
    row["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    print(json.dumps(row, default=str), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
