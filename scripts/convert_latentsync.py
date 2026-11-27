"""Convert LatentSync 1.6's UNet to MLX using the official module to check its schema."""

import argparse
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mlx.core as mx  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from h3mlx.latentsync.weights import checkpoint_state, convert_state, normalize_model_config, sha256  # noqa: E402


DEFAULT_REFERENCE = ROOT / "tests/data/release/latentsync"
DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


def reference_unet(root: Path, config_path: Path | None = None):
    """Build the original model on meta. No parameter storage is allocated."""
    root = root.resolve()
    if not (root / "latentsync/models/unet.py").is_file():
        raise FileNotFoundError(f"pinned LatentSync UNet sources not found in {root}; pass --reference")
    path = config_path or root / "configs/unet/stage2_512.yaml"
    config = normalize_model_config(yaml.safe_load(path.read_text())["model"])
    sys.path.insert(0, str(root))
    # Only the rank-zero logger is needed from the upstream training/IO helpers.
    key = "latentsync.utils.util"
    prior = sys.modules.get(key)
    util = ModuleType(key)
    util.zero_rank_log = lambda logger, message: logger.info(message)
    sys.modules[key] = util
    try:
        module = importlib.import_module("latentsync.models.unet")
        if Path(module.__file__).resolve() != root / "latentsync/models/unet.py":
            raise ValueError(f"imported {module.__file__} instead of the pinned LatentSync sources in {root}")
        with torch.device("meta"):
            model = module.UNet3DConditionModel(**config).eval()
    finally:
        sys.path.remove(str(root))
        if prior is None:
            del sys.modules[key]
        else:
            sys.modules[key] = prior
    return model, config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="pinned ByteDance source root")
    parser.add_argument("--config", type=Path, help="upstream UNet YAML, defaults to stage2_512.yaml")
    parser.add_argument("--dtype", choices=DTYPES, default="float32")
    args = parser.parse_args(argv)
    if args.checkpoint.resolve() == args.output.resolve() or args.output.exists():
        parser.error("choose a fresh output file")
    model, config = reference_unet(args.reference, args.config)
    expected = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    digest = sha256(args.checkpoint)
    state = checkpoint_state(args.checkpoint)
    params = convert_state(state, expected, dtype=DTYPES[args.dtype])
    metadata = {
        "latentsync_unet": "1.6", "conv_layout": "OHWI", "dtype": args.dtype,
        "checkpoint_sha256": digest, "model_config": json.dumps(config, sort_keys=True),
    }
    fd, path = tempfile.mkstemp(prefix=".latentsync-", suffix=".safetensors", dir=args.output.parent)
    os.close(fd)
    try:
        mx.save_safetensors(path, params, metadata=metadata)
        os.link(path, args.output)
    finally:
        Path(path).unlink()
    print(json.dumps({"output": str(args.output), "tensors": len(params), "dtype": args.dtype,
                      "checkpoint_sha256": digest, "bytes": args.output.stat().st_size}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
