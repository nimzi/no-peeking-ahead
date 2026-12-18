"""Paper Appendix E: the low-memory evaluation gives the same dependency relation as the reference at every graph node.
usage: python experiments/6_larger_shapes/compare_lowmem.py MODEL N WIDTH CHUNK [buggy]
The paper's four cases: mixtral 12 mid 4 | jamba 12 mid 4 | qwen2 12 tiny 4 | zamba2 12 tiny 4 buggy"""
import sys, torch
import scale_one                      # also puts the repository root on sys.path
from causalcheck import frontend, lowmem, patches

argv = sys.argv[1:]
name, n, width, chunk, flags = scale_one.parse(argv)
m, d, modname = scale_one.build(name, n, width, chunk, flags)


def run():
    with (patches.inter_chunk_bug(modname) if "buggy" in flags else torch.no_grad()):
        return frontend.check_static(m, n, d)

a = run()
lowmem.install(free=False); b = run()
assert len(a["records"]) == len(b["records"])
cnt = 0
for (p, u), (q, v) in zip(a["records"], b["records"]):
    assert str(p.target) == str(q.target)
    us, vs = lowmem._avs(u), lowmem._avs(v)
    assert len(us) == len(vs)
    for x, y in zip(us, vs):
        assert torch.equal(x.dep, y.dep), p.name
        cnt += 1
lowmem.install(free=True); c = run()
for r in (b, c):
    assert torch.equal(a["R"], r["R"])
    assert all(a[k] == r[k] for k in ("future", "unsound", "certified", "fallback"))
print(f"OK {' '.join(argv)}: {cnt} node relations equal, certified={a['certified']}, future={len(a['future'])}")
