"""Build `scripts/sol_attn_fixtures.ipynb`: a Colab notebook that runs `scripts/sol_attn_fixtures.py` unchanged.

usage: uv run python scripts/build_sol_attn_notebook.py

The notebook carries the script's text (one `%%writefile` cell) and checks its sha256 (trailing newlines aside)
before running, so what runs on the GPU is what is committed here. Installs are checked after they happen, in a fresh
interpreter, with a small finite launch of the kernel; the fixture run goes to a fresh file, in a fresh interpreter,
and the file is downloaded only after its own manifest says every required result is in.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "sol_attn_fixtures.py"
OUT = HERE / "sol_attn_fixtures.ipynb"
PIN = "9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


source = SCRIPT.read_text()
digest = hashlib.sha256(source.rstrip("\n").encode()).hexdigest()  # %%writefile may drop the last newline

PREFLIGHT = r'''
import torch, triton, sol_attn
from sol_attn import interface
from sol_attn.triton_ref import sol_attn as triton_sol_attn
cap = tuple(torch.cuda.get_device_capability())
cuda = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
assert cuda >= (12, 8), f"torch is built for CUDA {torch.version.cuda}; Sol-Attn needs 12.8+"
q, k, v = (torch.randn(1, 200, 1, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
out = triton_sol_attn(q, k, v, tau=1.0)
torch.cuda.synchronize()
assert torch.isfinite(out.float()).all(), "Triton Sol-Attn gave non-finite output"
try:  # probing imports the optional CuTe stack; any failure there only switches the optional backend off
    backend = interface._backend_for_arch(cap)
except Exception as e:
    backend = "probe failed: " + repr(e)[:150]
optional_ok = backend == "triton"  # nothing optional to check
if backend != "triton" and not backend.startswith("probe failed"):
    try:
        out = sol_attn.sol_attn(q, k, v, tau=1.0)
        torch.cuda.synchronize()
        optional_ok = bool(torch.isfinite(out.float()).all())
        print("optional", backend, "finite:", optional_ok)
    except Exception as e:
        print("optional", backend, "failed (fixtures will hold Triton only):", repr(e)[:200])
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__, "capability", cap,
      "public backend", backend, "| Triton preflight OK")
print("OPTIONAL_OK=" + ("1" if optional_ok else "0"))
'''

cells = [
    md(f"""
# Sol-Attn fixtures for h3mlx

Runs NVIDIA's Sol-Attn kernel (NVlabs/Sana `techniques/sparse_backends` at `{PIN[:9]}`) on random tensors and saves
inputs, outputs and the kernel's preprocessing, so the MLX port can be tested against it on a Mac.

1. **Runtime → Change runtime type → a GPU: L4, A100 or H100** (not T4: the kernel needs compute capability 8.0+).
2. **Runtime → Run all.** A few minutes; the last cell downloads `sol_attn_fixtures-<time>.npz` (tens of MB) only if
   every required result is in. If a cell fails, it stops there and nothing is downloaded.
"""),
    code("""
!nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
import torch, sys
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> L4, A100 or H100"
cap = torch.cuda.get_device_capability()
assert cap[0] >= 8, f"compute capability {cap}: pick an L4, A100 or H100 (not T4)"
"""),
    md("""
Sol-Attn asks for PyTorch 2.10+, CUDA 12.8+ and Triton 3.6+. This upgrades torch and Triton only if the runtime's are
older, installs Sol-Attn at the pinned commit, and (on H100-class GPUs only, optional) the CuTe DSL backend. Then a
fresh interpreter checks the versions and runs the kernel once; everything after runs in fresh processes, so no
runtime restart is needed.
"""),
    code(f"""
import subprocess, sys
from importlib.metadata import version
def at_least(pkg, want):
    try:
        have = tuple(int(x) for x in version(pkg).split("+")[0].split(".")[:2])
    except Exception:
        return False
    return have >= want
pip = [sys.executable, "-m", "pip", "install", "-q"]
if not (at_least("torch", (2, 10)) and at_least("triton", (3, 6))):
    subprocess.run(pip + ["-U", "torch>=2.10", "triton>=3.6"], check=True)
subprocess.run(pip + ["git+https://github.com/NVlabs/Sana.git@{PIN}#subdirectory=techniques/sparse_backends"],
               check=True)
import torch
if torch.cuda.get_device_capability() in ((9, 0), (10, 0), (12, 0)):
    # optional: the CuTe DSL backend (with TVM FFI, which its launch uses), so both of NVIDIA's implementations are
    # recorded; the fixtures hold Triton only if this fails
    r = subprocess.run(pip + ["nvidia-cutlass-dsl>=4.5", "cuda-python", "apache-tvm-ffi"])
    print("CuTe DSL install", "ok" if r.returncode == 0 else "failed: Triton only")
PREFLIGHT = {PREFLIGHT!r}
check = subprocess.run([sys.executable, "-c", PREFLIGHT], capture_output=True, text=True)
print(check.stdout, check.stderr[-3000:])
assert check.returncode == 0, "preflight failed: see above"
import os
if "OPTIONAL_OK=1" not in check.stdout:  # a failed optional launch must not run beside the required ones
    os.environ["SOL_ATTN_TRITON_ONLY"] = "1"
    print("optional backend off: fixtures will hold Triton only")
"""),
    code("%%writefile sol_attn_fixtures.py\n" + source),
    code(f"""
import hashlib, json, subprocess, sys, time
import numpy as np
got = hashlib.sha256(open("sol_attn_fixtures.py", "rb").read().rstrip(b"\\n")).hexdigest()
assert got == "{digest}", f"script changed: {{got}}"
out = time.strftime("sol_attn_fixtures-%Y%m%d-%H%M%S.npz")
subprocess.run([sys.executable, "sol_attn_fixtures.py", out], check=True)
with np.load(out) as z:
    meta = json.loads(z["meta.json"].tobytes())
assert meta["complete"] and not meta["problems"], meta["problems"]
print("complete:", out, "|", meta["gpu"], "| dispatch", meta["dispatch_backend"], "| triton only:",
      meta["triton_only"], "| triton on", meta["triton_forward_preprocessing"])
from google.colab import files
files.download(out)
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(OUT, digest)
