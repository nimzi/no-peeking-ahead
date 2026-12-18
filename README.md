# No Peeking Ahead: code

This repository holds the code for the paper

> **No Peeking Ahead: Weight-Free Static Certification of Causality in Sequence Models**

The paper is in preparation and is not included here. A link will be added when it is public. Section (§), table and
appendix numbers below refer to it.

## What this is about

A causal sequence model must not let the output at position `i` depend on an input at a later position `j > i`.
Causal masks alone do not guarantee this: routers, top-k selection, statistics over the whole sequence and chunked
scans can all read the future.

`causalcheck` tests this **statically**. It exports a PyTorch model with `torch.export`, follows every tensor element
through the graph, and records which input positions each element *may* depend on. No trained weights are needed, and
the verdict does not depend on the weights. There are three verdicts:

| Verdict | Meaning |
|---|---|
| **certified** | no output position depends on a later input position, at the traced shape and under the assumptions below |
| **flagged** | a future dependency is possible; the checker names the module and source line where it first appears. This can be a false alarm. |
| **not analysable** | an input-dependent value left the tensor graph (for example through `.item()`), so no certificate is given |

Most experiments compare the static verdict with a **dynamic cross-check**: perturb the input at position `j` in
float64 and see whether any earlier output changes. Every leak found that way must appear in the static result.

## Install

You need Python 3.12. `requirements.txt` pins the exact versions used for the paper (torch 2.16.0 CPU, transformers
5.27.1). No GPU is needed.

```bash
git clone https://github.com/nimzi/no-peeking-ahead.git
cd no-peeking-ahead
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Zamba2 and Nemotron-H experiments download two small configuration files from the Hugging Face Hub on first use.
No model weights are downloaded: all models are tiny and randomly initialized.

Run all commands below from the repository root.

## Quick start

```bash
pytest tests                                                 # the checker's own tests
python experiments/2_survey/survey.py llama mamba2           # certify two models
python experiments/3_chunk_scan_bug/run_bug.py zamba2        # catch a re-introduced bug
```

To check a model of your own, it must accept `inputs_embeds` of shape `(1, n, d)` and `use_cache`, run in float64, and
return a tensor of shape `(1, n, ...)` first:

```python
from causalcheck import frontend

r = frontend.check_static(model.double().eval(), n=12, d_model=32)
print(r["certified"])   # True only if no future edge was found and the model was analysable
print(r["future"])      # list of (i, j), j > i: output i may depend on input j
print(r["unsound"])     # reasons why no certificate can be given, if any
print(frontend.provenance(r["records"], n=12))   # for a flagged model: where the first future read appears
```

## Layout

The experiments are numbered in the order of the paper's argument: state the rule, apply it to real models, show that
it catches real bugs, try to break it, scale it up, and compare it with related ideas.

```
causalcheck/                       the checker (§4)
tests/                             tests of the checker
experiments/
  1_causality_rule/                is the rule itself sound?                        §3
  2_survey/                        which real models are causal?                    §5.1
  3_chunk_scan_bug/                does it catch a known bug?                       §5.2
  4_nllb_moe/                      does it find a leak in a real router?            §5.3
  5_checker_replication/           can the checker be fooled?                       §5.4
  6_larger_shapes/                 does it hold up at larger sizes?                 §5.1, App. E
  7_jacobian_vs_dependence/        why are derivatives not enough?                  §7, App. D
  8_mergeable_pooling/             a second law, about pooling                      §6, App. C
```

### `causalcheck/`: the checker

| File | What it does |
|---|---|
| `absint.py` | The core: one read contract per family of ATen operators, and the interpreter that walks the exported graph |
| `frontend.py` | Exports a model, runs the interpreter, and returns the verdict, the future edges and their origin |
| `dynamic.py` | The perturbation test used as ground truth, and a comparison of cached decoding with the full forward pass |
| `models.py` | Builds tiny random versions of Zamba2 and Nemotron-H |
| `patches.py` | Temporarily re-introduces the chunk-scan bug in transformers (nothing on disk is modified) |
| `lowmem.py` | An optional evaluation that gives the same result with much less memory for wide mixture-of-experts models |

### `tests/`

| File | What it does |
|---|---|
| `test_contracts.py` | Checks the operator contracts by brute force on small modules: every output element that changes under a perturbation must be marked as dependent. Also holds regression tests. |
| `test_lowmem.py` | Checks that `lowmem.py` agrees with `absint.py` on 800 random matrix products |

## Experiments

Scripts print their results, mostly as one JSON object per line. In that output, `n_static` and `n_dynamic` count the
future edges found by the checker and by perturbation, and `static_covers_dynamic` says whether the checker caught
everything perturbation did.

### 1. The causality rule (§3)

| Command | What it does | Expected |
|---|---|---|
| `python experiments/1_causality_rule/depcalc.py` | Implements the rule on small exact expressions and compares it with the true dependencies by brute force: eight fault classes, random expressions, input-dependent scans | ends with `ALL CHECKS PASSED` |

### 2. Survey of real architectures (§5.1, Table 1)

| Command | What it does | Expected |
|---|---|---|
| `python experiments/2_survey/survey.py [model ...]` | Checks 13 causal language models from transformers, statically and dynamically | 13 certified, no dynamic leak |
| `python experiments/2_survey/survey_replication.py [model ...]` | Replication by an AI agent on further models, with its own perturbation test | 7 certified; `recurrent_gemma` fails with an error and gets no certificate |
| `python experiments/2_survey/survey_replication.py --scope=out` | The same models outside the paper's main setting: another length, batch size 2, left padding (§8) | flagged with left padding: a real leak in GPT-2, false alarms in others |

### 3. A re-introduced chunk-scan bug (§5.2)

Older versions of transformers had a bug in the chunked scan of Zamba2 and Nemotron-H that let a chunk read later
chunks. It is fixed in the version used here, so the script puts it back temporarily and compares both variants.

| Command | What it does | Expected for the buggy variant |
|---|---|---|
| `python experiments/3_chunk_scan_bug/run_bug.py` | Default random weights, perturbation scale 1 | static 66 of 66 future edges; dynamic 53 (Zamba2) and 63 (Nemotron-H) |
| `python experiments/3_chunk_scan_bug/run_bug.py 10000` | Perturbation scale 10,000 | static 66; dynamic 57 and 65 |
| `python experiments/3_chunk_scan_bug/run_bug.py 10000 bigdt` | Also sets weights that make the leak large | static 66; dynamic 66 and 66 |

The installed (fixed) variant is certified in every case.

### 4. The capacity leak in NLLB-MoE (§5.3)

When an expert is full, NLLB-MoE drops tokens. Whether a token is dropped can depend on later tokens.

| Command | What it does | Expected |
|---|---|---|
| `python experiments/4_nllb_moe/moe_capacity.py` | Checks the NLLB-MoE decoder in four settings and a Switch Transformers decoder. Uses a dense rewrite of the expert dispatch, because the original cannot be exported, and reports its difference from the original. | NLLB-MoE flagged in all four settings (66 edges); Switch certified |
| `python experiments/4_nllb_moe/original_dispatch.py` | Replication by an AI agent: confirms the leak by perturbation on the original, unmodified code, and searches for a counterexample to the proof that the default evaluation setting is causal | 49, 49, 57 and 19 leaking edges in the leaking settings; 0 at capacity fraction 1.0, with no dropped token in 300 adversarial inputs |

The default setting (capacity fraction 1.0) is causal, so flagging it is a false alarm: the checker does not reason
about value ranges.

### 5. Trying to fool the checker (§5.4)

| Command | What it does | Expected |
|---|---|---|
| `python experiments/5_checker_replication/adversarial_modules.py [name ...]` | Runs seven small modules that an AI agent designed to break the checker | no module is wrongly certified: three are flagged, one is refused (`item`), and three stop with an error, so they get no certificate |

The module `item` exposed a real hole: a value passed through `.item()` lost its dependencies, and a leaking module was
certified. The checker here includes the fix. It finds no edge for `item` but refuses the certificate and gives the
reason under `unsound`.

### 6. Larger shapes (§5.1, Appendix E)

| File | What it does |
|---|---|
| `scale_one.py MODEL N [WIDTH] [CHUNK] [flags]` | One static and dynamic check at a chosen sequence length, width and chunk size. The flags are described at the top of the file. |
| `run_sweep.sh [OUT] [JOBS]` | Runs all jobs in `jobs.txt` and writes one JSON row per job to `results_new.jsonl` |
| `jobs.txt` | The 88 jobs of the sweep |
| `results.jsonl` | The results reported in the paper |
| `compare_lowmem.py MODEL N WIDTH CHUNK [buggy]` | Compares the low-memory evaluation with the reference at every node of a model's graph |

```bash
python experiments/6_larger_shapes/scale_one.py zamba2 256 tiny 64 buggy    # one job
PARALLEL=2 experiments/6_larger_shapes/run_sweep.sh                         # the whole sweep
```

In `results.jsonl`, 85 jobs have the expected verdict: every installed model is certified and every buggy one flagged.
The other 3 are `recurrent_gemma`, which fails at each length.

The three widest mixture-of-experts jobs need about 25 GB of memory each, and a few jobs at length 256 take 10 to 20
minutes. `run_sweep.sh` limits each job to 120 GB of address space (`MEM_GB`) and one hour. The recorded times are only
indicative, because most jobs shared the CPU with others.

### 7. Derivatives versus dependence (§7, Appendix D)

| Command | What it does | Expected |
|---|---|---|
| `python experiments/7_jacobian_vs_dependence/jac_vs_dep.py` | A small router that leaks the future although its Jacobian shows nothing, because routing decisions are piecewise constant | Jacobian: 0 future edges; perturbation: 3; checker: all 15 |

### 8. Mergeable pooling (§6, Appendix C)

This part is separate from the checker. It asks how much a block of inputs must remember so that attention-like pooling
can be computed block by block.

| File | What it does | Expected |
|---|---|---|
| `summaries.py` | The mergeable summaries: softmax, sigmoid, max-pooling, hard attention, top-k and others. Imported by the two scripts below. | |
| `test_summaries.py` | Tests the summaries, and checks examples behind the proof that exact sparsemax has no fixed-size summary | all tests pass |
| `replication_checks.py` | Replication by an AI agent of the size table and the sparsemax result | ends with `ALL CHECKS PASSED` |

```bash
python experiments/8_mergeable_pooling/test_summaries.py
python experiments/8_mergeable_pooling/replication_checks.py
```

## Use of AI

AI agents implemented the code in this repository under the author's direction. The scripts described above as a replication
were written by an AI agent that was told to look for errors in the checker and the results. It was the same AI model
that implemented the checker, working in separate sessions with access to the code, so the two may share blind spots.
This was not an independent human replication.

## What a certificate does not cover

- It holds only for the traced shape (batch size 1 and the chosen length) and for the full forward pass. Cached decoding
  is tested only dynamically.
- It assumes finite values of bounded size, so that masked attention scores become exactly zero.
- The operator contracts are tested, not proved.
- The models are small: 2 to 4 layers, hidden size 32 or 512, random weights. No released checkpoint was traced.

## License

Copyright (C) 2026 Paul Agron

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License, version 3, as published by the Free Software Foundation. It comes with no warranty. See [LICENSE](LICENSE) for
the full text.

SPDX-License-Identifier: GPL-3.0-only
