"""Monkeypatches that re-introduce the inter-chunk axis error of Kim et al., arXiv:2608.22876, §3.8 (never edits site-packages)."""
import contextlib
import importlib
import inspect
import textwrap

FIXED = ".transpose(1, 3)"
BUGGY = ".permute(0, 2, 3, 1)"   # decay_chunk laid out (b, target, source, h) but einsum labels it "bzch":
                                 # the einsum then sums over the TARGET chunk -> chunk c reads c' > c


def buggy_chunk_scan(modname):
    mod = importlib.import_module(modname)
    # mamba2_chunk_scan is wrapped in a kernel-hub nn.Module ("Func"); take the plain source from the file
    full = inspect.getsource(mod)
    start = full.index("\ndef mamba2_chunk_scan(") + 1
    end = min(i for i in (full.find("\n@", start), full.find("\ndef ", start), full.find("\nclass ", start))
              if i > 0)
    src = textwrap.dedent(full[start:end])
    line = [l for l in src.splitlines() if "decay_chunk = " in l]
    assert len(line) == 1 and FIXED in line[0], line
    src = src.replace(line[0], line[0].replace(FIXED, BUGGY))
    ns = dict(vars(mod))
    exec(compile(src, f"<buggy {modname}.mamba2_chunk_scan>", "exec"), ns)
    return ns["mamba2_chunk_scan"]


@contextlib.contextmanager
def inter_chunk_bug(modname):
    mod = importlib.import_module(modname)
    old = mod.mamba2_chunk_scan
    mod.mamba2_chunk_scan = buggy_chunk_scan(modname)
    try:
        yield
    finally:
        mod.mamba2_chunk_scan = old
