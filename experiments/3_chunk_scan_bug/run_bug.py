"""Paper §5.2: inter-chunk axis bug, fixed (as installed) vs re-introduced (monkeypatch), static and dynamic.
usage: python experiments/3_chunk_scan_bug/run_bug.py [zamba2] [nemotron_h] [SCALE] [bigdt]
SCALE: perturbation scale (default 1; the paper also uses 10000); bigdt: weight regime dt_bias=1, A_log=-3."""
import sys, json, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causalcheck import frontend, dynamic, patches, models

BIG = 'bigdt' in sys.argv
names = [a for a in sys.argv[1:] if not a[0].isdigit() and a != 'bigdt'] or ["zamba2", "nemotron_h"]
SCALE = float(([a for a in sys.argv[1:] if a[0].isdigit()] or ["1"])[0])
N = models.N
for name in names:
    for variant in ("installed", "buggy"):
        m, d, modname = models.build(name, big_dt=BIG)
        ctx = patches.inter_chunk_bug(modname) if variant == "buggy" else torch.no_grad()
        with ctx:
            r = frontend.check_static(m, N, d)
            prov = frontend.provenance(r['records'], N, chunk=models.CHUNK) if r['future'] else None
            D, M = dynamic.perturb_relation(m, r['x'], scale=SCALE)
        dl = dynamic.leaks(D)
        if variant == "buggy":
            mo = frontend.module_outputs(r['records'], N, depth=3)
            first = sorted(p for p in mo if p.endswith(("mamba", "mixer")))[0]
            Rm = mo[first]
            print(name, "first mixer", first, "future edges of its output:",
                  [(i, j) for i in range(N) for j in range(N) if j > i and Rm[i, j]])
            miss = [(i, j, float(M[i, j])) for (i, j) in r['future'] if not D[i, j]]
            print(name, "static-only edges (i, j, max|Δ|):", miss)
        sound = all(bool(r['R'][i, j]) for (i, j) in dl)
        print(json.dumps(dict(model=name, variant=variant, static_future=r['future'][:12], n_static=len(r['future']),
                              first_static=min(r['future'], key=lambda e: (e[1], e[0])) if r['future'] else None,
                              dynamic_leaks=dl[:12], n_dynamic=len(dl), static_covers_dynamic=sound,
                              max_leak=float(max((M[i, j] for i, j in dl), default=0.0)),
                              fallback=r['fallback'], provenance=prov, t_export=round(r['t_export'], 2),
                              t_interp=round(r['t_interp'], 2), nodes=r['n_nodes']), default=str))
