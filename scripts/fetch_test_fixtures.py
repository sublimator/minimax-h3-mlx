"""Fetch the release metadata some tests need. No weights are downloaded.

    uv run python scripts/fetch_test_fixtures.py            # writes tests/data/release/ (git-ignored)
    uv run python scripts/fetch_test_fixtures.py --out DIR   # then: H3MLX_FIXTURES=DIR uv run pytest

What it writes, all from Hugging Face at pinned revisions:
  MiniMax-H3/                             MiniMaxAI/MiniMax-H3 @ 42ed227: model_index.json, the transformer_ref and
                                          text_encoder configs, the transformer_ref weight index, the tokenizer and
                                          the processor
  transformer_ref.dtypes.json             every transformer_ref tensor's dtype, read from the 14 shard headers
  transformer_ref.lfs-42ed227-vs-83db0c0.json
                                          transformer_ref's file ids at 42ed227 and at 83db0c0 (HyperFlow's base)
  hyperflow_v1.0.header.json              the HyperFlow v1.0 adapter's safetensors header (VideoRebirthAI/hyperflow)
  hyperflow.manifest-5bde94d7.json        that repo's hyperflow.json
  P-H3-Image/                             PrunaAI/P-H3-Image @ 7f98ace: modular_model_index.json, the transformer, vae,
                                          text_connector, text_encoder and scheduler configs, the transformer's weight
                                          index, the tokenizer and the processor; the prompt upsampler's configs and
                                          processor
  p_h3_image_training_adapter_v1.header.json
                                          the safetensors header (keys, shapes, dtypes; no tensor data) of the public
                                          P-H3-Image training adapter, ostris/minimax_h3_training_adapter @ e4e119c
  MiniMax-H3-docs/                        MiniMaxAI/MiniMax-H3 @ 1225329: the two prompt-writing guides and the three
                                          reproducible 768p requests (their prompts are complete Context-IR texts),
                                          for the h3mlx.context_ir checker's tests
  pai/minimax_h3_pdd.py                   alibaba-pai/MiniMax-H3-Acc-LoRAs @ 335001f: the PDD inference module PAI ships
                                          beside its 8-step LoRAs, the oracle of tests/test_pdd.py
  modeltc/                                github.com/ModelTC/Minimax-H3-Turbo @ 02e26d5: the Turbo LoRAs' inference
                                          script (its LoRA loader), its resolution helper and its Ref2VA pipeline
                                          (the `match` reference sizing), the oracles of tests/test_turbo.py
  latentsync/                             github.com/bytedance/LatentSync @ a229c39: the UNet source, the
                                          inference configs, the license, and the Whisper package (no model weights)

These files belong to MiniMax, Video Rebirth, Pruna, ByteDance and the adapter's publisher and come under their
licences (the training adapter's repository states none); they are not part of this repository. Without them the
tests that need them are skipped.
"""

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

H3 = "MiniMaxAI/MiniMax-H3"
H3_REV = "42ed227ee7df40d41602854ae760620d6eb651fe"
H3_BASE = "83db0c0efe6ef9824e0e194be110346c0a9542ed"  # the revision HyperFlow v1.0 was trained on
HYPERFLOW = "VideoRebirthAI/hyperflow"
HYPERFLOW_REV = "5bde94d7de3e78dafa2abc43ee2f280a1cb244e8"
ADAPTER = "minimax_h3_hyperflow_8step_v1.0.safetensors"
P_H3_IMAGE = "PrunaAI/P-H3-Image"
P_H3_IMAGE_REV = "7f98acef503cf2bcfba821a78cb1cf1a9928b2df"
TRAINING_ADAPTER = "ostris/minimax_h3_training_adapter"
TRAINING_ADAPTER_REV = "e4e119caa391053286145e48ebbaf0e0c00293d3"
TRAINING_ADAPTER_FILE = "p_h3_image_training_adapter_v1.safetensors"
PAI = "alibaba-pai/MiniMax-H3-Acc-LoRAs"
PAI_REV = "335001fb9e5455d68a0caa18ec2e319072150328"
MODELTC_REV = "02e26d591f7a04d5d1a074c9566d5dd4f22f6225"  # github.com/ModelTC/Minimax-H3-Turbo
MODELTC_FILES = ("inference_minimax_h3.py", "resolution_util.py", "minimax_h3_ref2va_pipeline.py")
LATENTSYNC_REV = "a229c3948406bc2cf6eaf4873e662e70c6a04746"  # github.com/bytedance/LatentSync
LATENTSYNC_FILES = (
    "LICENSE", "configs/unet/stage2_512.yaml", "configs/scheduler_config.json",
    *(f"latentsync/models/{name}.py" for name in
      ("attention", "motion_module", "resnet", "unet", "unet_blocks", "utils")),
    *(f"latentsync/utils/{name}.py" for name in ("affine_transform", "face_detector", "image_processor")),
    "latentsync/utils/mask.png",
    "latentsync/whisper/whisper/assets/mel_filters.npz",
    "latentsync/whisper/audio2feature.py",
    "latentsync/whisper/whisper/__init__.py",
    "latentsync/whisper/whisper/__main__.py",
    "latentsync/whisper/whisper/audio.py",
    "latentsync/whisper/whisper/decoding.py",
    "latentsync/whisper/whisper/model.py",
    "latentsync/whisper/whisper/tokenizer.py",
    "latentsync/whisper/whisper/transcribe.py",
    "latentsync/whisper/whisper/utils.py",
    "latentsync/whisper/whisper/normalizers/__init__.py",
    "latentsync/whisper/whisper/normalizers/basic.py",
    "latentsync/whisper/whisper/normalizers/english.py",
)
H3_DOCS_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"  # the prompt guides as h3mlx.context_ir read them
H3_DOCS = ["docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md", "docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md",
           "scripts/readme/reproducible-768p-t2va-request.sh", "scripts/readme/reproducible-768p-fl2va-request.sh",
           "scripts/readme/reproducible-768p-ref2va-request.sh"]


def tree(api: HfApi, revision: str) -> dict:
    out = {}
    for f in api.list_repo_tree(H3, path_in_repo="transformer_ref", revision=revision, expand=True):
        if hasattr(f, "size"):
            out[f.path.split("/", 1)[1]] = {
                "lfs_sha256": f.lfs.sha256 if f.lfs else None, "oid": f.blob_id, "size": f.size}
    return dict(sorted(out.items()))


def safetensors_header(api: HfApi, repo: str, filename: str, revision: str) -> dict:
    """A remote .safetensors file's header as the file stores it: `__metadata__` and each tensor's dtype, shape and
    offsets. Read with an HTTP range request; no tensor data is fetched."""
    meta = api.parse_safetensors_file_metadata(repo, filename, revision=revision)
    header = {"__metadata__": meta.metadata}
    header.update({name: {"data_offsets": list(t.data_offsets), "dtype": t.dtype, "shape": list(t.shape)}
                   for name, t in sorted(meta.tensors.items())})
    return header


def training_adapter_header(api: HfApi, out: Path) -> None:
    header = safetensors_header(api, TRAINING_ADAPTER, TRAINING_ADAPTER_FILE, TRAINING_ADAPTER_REV)
    (out / "p_h3_image_training_adapter_v1.header.json").write_text(json.dumps(header, indent=1))


def fetch_latentsync(out: Path) -> None:
    for name in LATENTSYNC_FILES:
        url = f"https://raw.githubusercontent.com/bytedance/LatentSync/{LATENTSYNC_REV}/{name}"
        # Whisper stays beside the fixture root (the audio tests). The UNet tree keeps its package path.
        rel = name.removeprefix("latentsync/") if name.startswith("latentsync/whisper/") else name
        dest = out / "latentsync" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:  # noqa: S310 (a pinned https URL)
            dest.write_bytes(r.read())
    (out / "latentsync" / "PIN").write_text(LATENTSYNC_REV + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "tests" / "data" / "release")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    snapshot_download(H3, revision=H3_REV, local_dir=out / "MiniMax-H3", allow_patterns=[
        "model_index.json", "transformer_ref/config.json", "transformer_ref/*.index.json", "text_encoder/config.json",
        "tokenizer/*", "processor/*"])
    shutil.rmtree(out / "MiniMax-H3" / ".cache", ignore_errors=True)

    index = json.loads((out / "MiniMax-H3" / "transformer_ref" / "diffusion_pytorch_model.safetensors.index.json")
                       .read_text())
    dtypes = {}
    for shard in sorted(set(index["weight_map"].values())):
        meta = api.parse_safetensors_file_metadata(H3, f"transformer_ref/{shard}", revision=H3_REV)
        dtypes.update({name: t.dtype for name, t in meta.tensors.items()})
    (out / "transformer_ref.dtypes.json").write_text(json.dumps(dict(sorted(dtypes.items()))))

    revs = {rev: tree(api, rev) for rev in (H3_REV, H3_BASE)}
    (out / "transformer_ref.lfs-42ed227-vs-83db0c0.json").write_text(json.dumps({
        "identical": revs[H3_REV] == revs[H3_BASE], "revisions": revs,
        "source": f"https://huggingface.co/api/models/{H3}/tree/<revision>/transformer_ref"}, indent=1))

    header = safetensors_header(api, HYPERFLOW, ADAPTER, HYPERFLOW_REV)
    (out / "hyperflow_v1.0.header.json").write_text(json.dumps(header, indent=1))

    shutil.copyfile(hf_hub_download(HYPERFLOW, "hyperflow.json", revision=HYPERFLOW_REV),
                    out / "hyperflow.manifest-5bde94d7.json")

    snapshot_download(P_H3_IMAGE, revision=P_H3_IMAGE_REV, local_dir=out / "P-H3-Image", allow_patterns=[
        "modular_model_index.json", "transformer/config.json", "transformer/*.index.json", "vae/config.json",
        "text_connector/config.json", "text_encoder/config.json", "scheduler/*", "audio_scheduler/*", "tokenizer/*",
        "processor/*", "prompt_upsampler/config.json", "prompt_upsampler/generation_config.json",
        "prompt_upsampler_processor/*"])
    shutil.rmtree(out / "P-H3-Image" / ".cache", ignore_errors=True)

    training_adapter_header(api, out)
    snapshot_download(H3, revision=H3_DOCS_REV, local_dir=out / "MiniMax-H3-docs", allow_patterns=H3_DOCS)
    shutil.rmtree(out / "MiniMax-H3-docs" / ".cache", ignore_errors=True)
    (out / "pai").mkdir(exist_ok=True)
    shutil.copyfile(hf_hub_download(PAI, "minimax_h3_pdd.py", revision=PAI_REV), out / "pai" / "minimax_h3_pdd.py")
    (out / "modeltc").mkdir(exist_ok=True)
    for name in MODELTC_FILES:
        url = f"https://raw.githubusercontent.com/ModelTC/Minimax-H3-Turbo/{MODELTC_REV}/{name}"
        with urllib.request.urlopen(url) as r:  # noqa: S310 (a pinned https URL)
            (out / "modeltc" / name).write_bytes(r.read())
    fetch_latentsync(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
