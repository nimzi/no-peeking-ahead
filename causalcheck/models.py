"""Tiny random-weight builders for the survey. Hub configs are shrunk (configs only, no weights)."""
import torch
import transformers as T
from transformers import AutoConfig

CHUNK = 4          # chunk_size for SSD models
N = 12             # traced sequence length (3 chunks)


def _shrink(repo, **over):
    d = AutoConfig.from_pretrained(repo).to_dict()
    d.update(over)
    return type(AutoConfig.from_pretrained(repo)).from_dict(d)


def zamba2():
    cfg = _shrink("Zyphra/Zamba2-1.2B", num_hidden_layers=3,
                  layers_block_type=["linear_attention", "hybrid", "linear_attention"], hybrid_layer_ids=[1],
                  hidden_size=32, num_attention_heads=2, num_key_value_heads=2, num_query_groups=2,
                  attention_head_dim=32, attention_hidden_size=64, kv_channels=16, ffn_hidden_size=48,
                  use_shared_mlp_adapter=False, mamba_d_state=4, mamba_headdim=8, n_mamba_heads=8, mamba_ngroups=1,
                  chunk_size=CHUNK, intermediate_size=48, vocab_size=64, use_mem_rope=True,
                  adapter_rank=4, num_mem_blocks=1, attn_implementation="eager", use_shared_attention_adapter=False)
    return T.Zamba2Model(cfg), cfg.hidden_size, "transformers.models.zamba2.modeling_zamba2"


def nemotron_h():
    cfg = _shrink("nvidia/Nemotron-H-8B-Base-8K", num_hidden_layers=4,
                  layers_block_type=["linear_attention", "mlp", "full_attention", "linear_attention"],
                  hybrid_override_pattern="M-*M",
                  hidden_size=32, num_attention_heads=2, num_key_value_heads=1, head_dim=16, mamba_num_heads=4,
                  mamba_head_dim=16, ssm_state_size=4, n_groups=1, chunk_size=CHUNK, intermediate_size=48,
                  vocab_size=64, attn_implementation="eager")
    return T.NemotronHModel(cfg), cfg.hidden_size, "transformers.models.nemotron_h.modeling_nemotron_h"


BUILDERS = {"zamba2": zamba2, "nemotron_h": nemotron_h}


def build(name, seed=0, big_dt=False):
    """big_dt: set every SSM dt_bias to +1 (softplus ~1.3) so state updates are O(1); the random HF init gives
    dt ~1e-3, which pushes inter-chunk leaks below the float32 resolution of the scan."""
    torch.manual_seed(seed)
    m, d, modname = BUILDERS[name]()
    if big_dt:
        with torch.no_grad():
            for nm, p in m.named_parameters():
                if nm.endswith("dt_bias"):
                    p.fill_(1.0)
                if nm.endswith("A_log"):      # A = -exp(-3) ~ -0.05: slow decay, so inter-chunk terms stay O(1)
                    p.fill_(-3.0)
    return m.double().eval(), d, modname
