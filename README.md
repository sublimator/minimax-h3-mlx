# h3mlx

Three models in [MLX](https://github.com/ml-explore/mlx), for Apple silicon:

- **MiniMax H3:** text and reference images to video with sound.
- **[P-H3-Image](#p-h3-image):** Pruna AI's image model built on H3's transformer, for text-to-image and editing with up
  to 8 pictures.
- **[LatentSync 1.6](#latentsync-lip-sync):** ByteDance's lip-sync model, which repaints the mouth in a video to follow
  an audio track.

H3 and P-H3-Image were built op by op and tested against their implementations in
[diffusers](https://github.com/huggingface/diffusers) (`transformer_minimax_h3.py`, `scheduling_minimax_h3.py`,
`modular_pipelines/minimax_h3/`, `modular_pipelines/p_h3_image/` and the autoencoders) on small random tensors. The LoRA
code is tested the same way against [PEFT](https://github.com/huggingface/peft) and diffusers, and LatentSync against
ByteDance's own modules.

## What's here

- **ref2va end to end:** reference images (and video/audio references) to video and audio, staged so the text encoder
  and the transformer are never resident together.
- **The parts:** the DiT and its token refiner, the scheduler and denoise loop, the packed-sequence layouts (t2va,
  fl2va, ref2va), the Qwen3-VL presentation and text encoder (via mlx-vlm), the video VAE (encoder, ViT decoder,
  tiling) and the audio VAE.
- **HyperFlow:** Video Rebirth's [8-step LoRA](https://github.com/Video-Rebirth/hyperflow) (`--hyperflow`), 8
  transformer calls instead of 49.
- **PDD:** Alibaba PAI's [8-step Acc LoRA](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs) (`--pdd`), Parallel
  Decoding Distillation: a LoRA plus parallel output heads fused per call, on H3's standard grid. Tested against PAI's
  own module on tiny models; runs on the real weights (a 576p orbit, 8 calls at ~110 s each on an M3 Ultra).
- **Turbo:** LightX2V's [4-step and 8-step LoRAs](https://huggingface.co/lightx2v/Minimax-h3-Turbo) for ref2va
  (`--turbo`), plain LoRAs on H3's own grid, with the reference sizing they were trained with (`--ref-resize match`). Tested against
  ModelTC's own loader on tiny models; the 4-step runs on the real weights (4 calls, ~9 min at 576p on an M3
  Ultra); the 8-step has not been run.
- **Sparse attention:** NVIDIA's Sol-Attn (`--sparse`) as one fused Metal kernel on MLX's own attention tiles, with
  NVIDIA's H3 policy: a native 1344x768 take 50.3 -> 36.7 min on an M3 Ultra; on a still portrait the picture was
  judged the same, a fast orbit drifted further from dense (see `docs/porting-sol-attn.md`).
- **The prompt format:** `scripts/h3_prompt.py` lays out H3's prompt dialect (MiniMax's "Context-IR") for a task and
  its references, with the rules that matter, and checks a filled-in prompt against it. No model inside: whoever knows
  the film writes the content.
- **P-H3-Image:** both workflows end to end, its text connector, the single-frame image decoder, and its prompt
  upsampler (Qwen3.5-9B, via mlx-vlm). It reuses H3's transformer, packing and denoise loop unchanged.
- **LoRA adapters, and the first pieces of training:** `h3mlx.lora` reads and writes adapters in diffusers' format
  (any rank and alpha, on any `Linear` of the transformer), converts ones saved under the original checkpoint's key
  names, attaches or merges them, and stacks named adapters, a frozen one beside a trainable one. `h3mlx.train` has
  the forward process, the training target, the loss, the noise-level sampling, a training example for one picture
  with or without reference pictures, its loss and gradient, and the optimizer step; `h3mlx.backward` has two ways to
  take that gradient without holding every block's graph at once; `h3mlx.cache` keeps encoded examples on disk under
  keys that change with every input, encode choice and code version. `scripts/train_lora.py` puts them together:
  every training argument required, a `--plan-only` that opens no weights, limits that stop a run, a run record, and
  checkpoints it resumes from, one session to a run directory. It has trained on the released P-H3-Image weights
  (see [Training a LoRA](#training-a-lora)). `scripts/run_p_h3_image.py --lora` samples with a trained adapter,
  attached at a scale that has no default (§12 of `docs/porting-lora-training.md`).
- **Porting guides:** [`docs/porting.md`](docs/porting.md) (diffusers -> h3mlx),
  [`docs/porting-hyperflow.md`](docs/porting-hyperflow.md),
  [`docs/porting-p-h3-image.md`](docs/porting-p-h3-image.md),
  [`docs/porting-lora-training.md`](docs/porting-lora-training.md),
  [`docs/porting-sol-attn.md`](docs/porting-sol-attn.md) (sparse attention),
  [`docs/porting-pdd.md`](docs/porting-pdd.md) (PAI's PDD), [`docs/porting-turbo.md`](docs/porting-turbo.md)
  (LightX2V's Turbo) and [`docs/porting-latentsync.md`](docs/porting-latentsync.md) (ByteDance's LatentSync), side by
  side, with permalinks to the originals.
  Each is rendered from its `.md.j2` template with [projected-source](https://github.com/sublimator/projected-source);
  the template's header says which upstream checkouts it reads.

## Tests

    uv sync
    uv run pytest

The test suite runs without model weights. Some tests use the releases' tokenizers,
processors, configs and weight indexes, HyperFlow's manifest and adapter header, a public training adapter's header,
MiniMax's prompt guides, PAI's PDD module, ModelTC's Turbo scripts and ByteDance's LatentSync sources. These files
aren't shipped here because they belong to MiniMax, Video Rebirth, Pruna, Alibaba PAI, ModelTC, ByteDance and the
adapter's publisher. Fetch the pinned fixtures (about 50 MB) to run the release and prompt-guide tests. With these
fixtures and the `latentsync` extra, the remaining conditional skips are:
- three need sparse attention's NVIDIA fixtures, made by `scripts/sol_attn_fixtures.ipynb` on a CUDA machine;
- one is skipped where the CPU matmul returns +0 for a negative zero.

    uv run python scripts/fetch_test_fixtures.py   # writes tests/data/release/ (git-ignored)
    uv run --extra latentsync pytest

Or point `H3MLX_FIXTURES` at a copy. Some tests also need `ffmpeg` and `ffprobe` on the `PATH`.
The detector test uses the `latentsync` Python extra with a stand-in detector. The video runner needs both the
extra and the `buffalo_l` model pack.

The oracle is diffusers main at `d3d8af89` (P-H3-Image isn't in a diffusers release yet); its H3 code is 0.42.1's plus a
tensor-parallel plan, and the H3 tests pass against both.

## Running H3

You need:
- **The MiniMax H3 weights:** `MiniMaxAI/MiniMax-H3` on Hugging Face, tested at revision `42ed227` (about 144 GB).
  `scripts/check_weights.sh` checks a local copy against its sizes and sha256s.
- **For `--hyperflow`, the HyperFlow adapter:** `minimax_h3_hyperflow_8step_v1.0.safetensors` from
  `VideoRebirthAI/hyperflow`, revision `5bde94d7`. The run script checks its sha256 (`9297f450...f447`).
- **Or for `--pdd`, PAI's adapter:** `MiniMax-H3-Ref2VA-Acc-8Step.safetensors` from `alibaba-pai/MiniMax-H3-Acc-LoRAs`,
  revision `335001fb`. The run script checks its sha256 (`111c82e6...b18c`).
- **Or for `--turbo`, LightX2V's adapter:** `minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors` (4 calls) or
  `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors` (8 calls) from `lightx2v/Minimax-h3-Turbo`, revision
  `ff0edf44`. The run script checks their sha256s (`9e642fc8...ae99`, `9bac880b...d2d2`).
- **`ffmpeg` and `ffprobe`** with H.264 and AAC encoders. The script checks the writer before loading any model.
- **A reference image and a prompt file.**

    bash scripts/check_weights.sh MiniMax-H3
    uv run python scripts/run_ref2va.py --weights MiniMax-H3 --image ref.png --prompt-file prompt.txt \
        --height 576 --width 1024 --frames 124 --seed 0 --ref-short-edge 768 --out out/run \
        --hyperflow minimax_h3_hyperflow_8step_v1.0.safetensors

**H3's prompt format** is documented in MiniMax's two prompt guides. Set `H3MLX_GUIDES_DIR` to your local
MiniMax-H3 download, or pass its path with `--guides-dir`. The tool reads the guides from its `docs/` directory.
`scripts/h3_prompt.py skeleton ref2va --frames 124 --ref picture:subject=ref.png "what happens"`
prints the template and the rules for the task; fill it in, then `scripts/h3_prompt.py check ...` holds it to the
format.

`--plan-only` prints the sizes a run would use without reading any weights. The script writes `video.mp4` (with sound),
`audio.wav`, the final latents and a `run.json` with per-stage times and memory.

`--ref-short-edge 768` sizes the reference image at 768 px on its short edge. The release's rule (the default) is 2048,
which adds many rows to the sequence and makes runs much slower (see the table).

**Measured on an M3 Ultra (60-core GPU, 256 GB),** one image reference, 124 frames (5.2 s), bf16, dense attention:

| output | reference short edge | calls | total |
| --- | --- | --- | --- |
| 512x288 | 512 | 49 (base) | 16.9 min |
| 512x288 | 512 | 8 (HyperFlow) | 3.5 min |
| 672x384 | 768 | 8 (HyperFlow) | 6.7 min |
| 1024x576 | 768 | 8 (HyperFlow) | 16.5 min |
| 1344x768 | 2048 | 8 (HyperFlow) | 54 min |

The denoise peak was 70-88 GB. At 384p faces and clothing broke down; 576p held up better. HyperFlow adds some
frame-to-frame shimmer against the base model.

## P-H3-Image

[P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) (Pruna AI) is an image model built from MiniMax H3: H3's
transformer (the same architecture and weight names, fine-tuned), a Qwen3-VL-4B text encoder whose hidden states 13,
19, 25, 31 and 36 a small connector maps to the transformer's text input, an image VAE (H3's encoder and latent space,
a single-frame ViT decoder), and a Qwen3.5-9B prompt upsampler. It samples 8 steps on its own sigma grid with no
guidance and works best at 8 MP. `h3mlx.image` runs both workflows, text-to-image and editing (Picture 1 is edited,
up to 7 more are references), and `h3mlx.upsampler` runs the upsampler with mlx-vlm.

### Examples

Made with this port on an M3 Ultra, from the release at seed 0.

**Text-to-image, then an edit of it.** Left: 8 MP from the prompt below as written, 4.2 min. Right: "give her a wide
straw hat" with `--upsample`, 10.5 min. The face, the fish, the scale and the light are kept.

| text-to-image | edit: "give her a wide straw hat" |
| --- | --- |
| ![A fishmonger laughing at dawn as she lifts a mackerel onto a scale](docs/images/fishmonger.jpg) | ![The same picture, the fishmonger now wearing a wide straw hat](docs/images/fishmonger-hat.jpg) |

<details><summary>The text-to-image prompt</summary>

> A documentary photograph taken by an experienced street photographer on a 35mm lens. At dawn in a Phnom Penh wet
> market, a middle-aged fishmonger in a faded blue apron laughs as she lifts a silver mackerel onto a dented brass
> scale. Behind her are stacked ice crates and a hanging bare bulb; soft daylight comes from an open doorway on the
> left, and the bulb puts a warm rim of light on her hair. Shallow depth of field, natural skin texture, a little
> motion blur on her hand.

</details>

**A chain of edits.** The source picture was made with ChatGPT. Each edit starts from the one before, with
`--upsample`, on a 2368x1760 canvas, in about 4.7 min.

| source (made with ChatGPT) | "have the girl turn around to face the camera and the cat sleepily waking up" |
| --- | --- |
| ![A woman at a desk gazing at a glowing figure rising from a laptop, a tabby cat asleep in front](docs/images/study-0-source.jpg) | ![The woman now faces the camera and the cat lifts its head, half awake](docs/images/study-1-turn.jpg) |
| **fix the Rubik's cube** | **"make the ghost in the screen turn towards the camera too"** |
| ![The Rubik's cube on the desk redrawn as a proper cube](docs/images/study-2-cube.jpg) | ![The glowing figure now faces the camera too](docs/images/study-3-ghost.jpg) |

The cube took two tries. "fix the rubix cube, it needs to be a cube" gave a flat slab five stickers wide; spelling out
the geometry ("a real 3x3x3 Rubik's cube seen from a corner, so three faces show, each face exactly three rows of three
square stickers") gave the cube above, a little larger than asked and not in Rubik's colours. Turning the ghost cost
it the reaching hand it had in the source.

You need the weights: `PrunaAI/P-H3-Image`, tested at revision `7f98ace` (about 100 GB with the upsampler, 81 GB
without).

    uv run python scripts/run_p_h3_image.py --weights P-H3-Image --prompt-file prompt.txt --out out/img
    uv run python scripts/run_p_h3_image.py --weights P-H3-Image --prompt-file edit.txt --image photo.png \
        --image hat.png --upsample --out out/edit

Without `--upsample` the prompt is rendered as written, so write it the way the model card says: say what the image
is, describe one scene, quote every word of text, leave out hype words. `--upsample` runs the upsampler first, as the
diffusers pipeline does by default (its greedy decoding can differ from torch's in places; the prompt it wrote is saved
as `prompt.txt`). `--plan-only` prints the sizes without reading weights.

`--lora adapter.safetensors --lora-scale 1.0` samples with a LoRA adapter, for instance one `scripts/train_lora.py`
wrote. The scale has no default: 1.0 is the adapter as trained, and 0 is the run without it, bit for bit. The adapter
is attached beside the weights for the whole denoise, never merged into them; with `--quantize` the base matrices are
quantized and the adapter stays at full precision. The plan names the adapter from its file's header, and `run.json`
and `final_rows.npz` record the file's hash and the scale. This is tested against diffusers on tiny models only
(`docs/porting-lora-training.md`, §12) and has been used on the real weights by hand (§14.1).

Sizes follow the pipeline. Text-to-image defaults to 2912x2912 (8 MP); the card lists the 8 MP size for each aspect
ratio, and other sizes are rounded to multiples of 32. An edit is generated at Picture 1's size, scaled up to at least
4 MP, unless `--height` and `--width` set the canvas; the pictures keep their own sizes between 1 and 8 MP, so each
one adds its rows to the sequence. `--sigmas` replaces the 9-point grid. The VAE decodes in float32 by default;
`--vae-dtype bfloat16` loads it the way the pipeline does (bfloat16, with the encoder, `quant_conv` and the decoder's
`proj_out` kept in float32). The script writes `image.png`, `prompt.txt` (the prompt rendered), the final latents
(with a record of the request that made them) and a `run.json` with per-stage times and memory. `--decode-from`
re-decodes saved latents on their own: it takes no prompt or sampling options, checks the rows, and logs the saved
request as its source.

The AdaLN modulation depends only on the timestep, and a run makes 8 calls, so the script computes each call's tables
up front and drops the 13B `adaln_proj` parameters (26 GB in bf16) block by block as it goes (`--no-modulation-cache`
turns that off). Each call's tables are computed from that call's own timesteps, so a cached run is bit-identical to
an uncached one. (A first version batched all the timesteps into one product, which rounds differently in bf16 and
drew a different picture from the same seed.)

**Measured on the M3 Ultra (60-core GPU, 256 GB),** 8 calls, bf16 transformer, float32 decode (the total includes
loading; the peak is the largest of MLX's per-stage peaks of active allocations, over the whole run):

| request | size | rows | warm call (mean after the first) | total | MLX peak (GB) |
| --- | --- | --- | --- | --- | --- |
| text-to-image, prompt as written | 2912x2912 | 8,395 | 26 s | 4.2 min | 69 GB |
| the same, with the modulation cache | 2912x2912 | 8,395 | 26 s | 4.1 min | 43 GB |
| edit, one 8.5 MP picture, `--upsample` | 2912x2912 | 17,749 | 69 s | 10.5 min | 72 GB |
| edit, one 1.6 MP picture, `--upsample` | 2368x1760 | 9,382 | 30 s | 4.7 min | 69 GB |

The second row is the first's request with the cache: the same image, bit for bit. The others ran without it. The
upsampler took 14 s, the text encoder 2 s, the decode 34 s at 8 MP. An edit's picture adds its own rows, so an 8 MP picture doubles an 8 MP sequence.

### Quantized transformer

`--quantize 8` or `--quantize 4` quantizes the transformer's attention and feed-forward matrices: 312 matrices, 40 GB
of its 66 GB in bf16 (the other 26 GB are the AdaLN projections the modulation cache drops). It runs once the text and
pictures are encoded, so the text encoder is never resident beside the quantized matrices. It is MLX's affine
quantization in groups of 64, takes a few seconds, and is ours, not the pipeline's: diffusers runs the transformer in
bf16. The tests check the quantized product against the dequantized matrix, and the tiny transformer's whole forward
against the unquantized one.

The same prompt (the text-to-image one above) and seed, with the modulation cache (so the bf16 row's image is the
one above, bit for bit), on the M3 Ultra; the peak is the whole run's (the text encoder's stage peaked at 8 GB):

| `--quantize` | quantized matrices | warm call | total | MLX peak (GB) |
| --- | --- | --- | --- | --- |
| none (bf16) | | 26 s | 4.1 min | 43 GB |
| 8 | 21.3 GB | 25 s | 4.0 min | 24 GB |
| 4 | 11.3 GB | 25 s | 4.0 min | 14 GB |

These runs show the memory saving and almost no change in time (warm calls 25.7 s in bf16, 25.0 s quantized).
A seed fixes the starting noise, not the picture: the first steps decide the layout, and different weights can take
them elsewhere. 8-bit stays close enough to follow bf16 (the face matches at full resolution; the bulb, the fish's
angle and the scale move). 4-bit takes another path from the same seed: another woman and another framing, on the
same brief. Neither lost detail at full resolution (faces, hands, the fish's scales).

| bf16 | 8-bit | 4-bit |
| --- | --- | --- |
| ![The fishmonger in bf16](docs/images/quant-bf16.jpg) | ![The same seed with 8-bit weights: the same scene, small details moved](docs/images/quant-8bit.jpg) | ![The same seed with 4-bit weights: a different fishmonger and framing](docs/images/quant-4bit.jpg) |

## Training a LoRA

`scripts/train_lora.py` trains a LoRA on P-H3-Image. The dataset is a JSON file of examples, each a picture (path
relative to the file), its caption and its size:

    {"examples": [{"picture": "front.png", "prompt": "a studio portrait of ohwx man ...", "height": 768, "width": 768}]}

Nothing that decides the training has a default, so put the arguments in a file, one per line (each flag and each
value on its own line), and pass it with `@`. [`examples/train-lora.args`](examples/train-lora.args) is that file
with the settings of our fourth run (§14.1 of [`docs/porting-lora-training.md`](docs/porting-lora-training.md));
the same, grouped here for reading:

    --weights P-H3-Image --dataset data/dataset.json --cache-dir data/cache --run-dir runs/run-004
    --rank 16 --alpha 16 --targets attn.to_q,attn.to_k,attn.to_v,attn.to_out.0,ff.net.0.proj,ff.net.2 --refiner
    --assistant p_h3_image_training_adapter_v1.safetensors
    --learning-rate 1e-4 --betas 0.9 0.999 --eps 1e-6 --weight-decay 1e-4 --max-grad-norm 1.0
    --shift 12 --grid 1000 --density uniform --weighting none --condition-t 0.999 --seed 1
    --latent-seed 42 --no-latent-float16-round --vae-dtype float32 --text-dtype bfloat16
    --max-steps 1500 --max-seconds 12600 --max-peak-memory-gb 150 --checkpoint-every 250

    uv run python scripts/train_lora.py @examples/train-lora.args --plan-only   # sizes and checks, no weights read
    uv run python scripts/train_lora.py @examples/train-lora.args
    uv run python scripts/train_lora.py @examples/train-lora.args --resume      # after a stop, from its checkpoint

The assistant is ostris's P-H3-Image training adapter (`ostris/minimax_h3_training_adapter`,
`p_h3_image_training_adapter_v1.safetensors`): P-H3-Image is step- and guidance-distilled, and training on it without
the adapter left the early checkpoints soft and smeared. Each checkpoint's `adapter.safetensors` samples with
`run_p_h3_image.py --lora PATH --lora-scale 1.0`; the assistant is not used at sampling. SIGTERM stops a run with a
checkpoint, and the same arguments with `--resume` continue it.

**Measured on the M3 Ultra** (MLX 0.32.4, bf16 transformer, the block-by-block gradient): 6.4 to 6.9 s a step at
768 x 768 with an MLX peak of 70 GB; 22.5 s a step at 1536 x 1536 with 73 GB. With the assistant and the attention
fix, one person's face reached a face-recognition similarity (cosine) of 0.73 to 0.82 on a portrait prompt by step
500 to 750, and 0.35 to 0.58 in two new scenes where the face was turned toward the camera (0.07 where it was turned
away): one subject, three prompts, one seed. At 768 the adapters learned the face's structure and styling, not fine
skin detail or small marks. §14 of the guide has the runs, the table and what is not done.

## LatentSync (lip-sync)

ByteDance's [LatentSync 1.6](https://github.com/bytedance/LatentSync) (at `a229c39`) takes a video with a face and an
audio track, and repaints the mouth so the lips follow the audio.

How it works:
- A Stable-Diffusion-1.5-shaped 3D UNet hears the audio through Whisper-tiny's encoder.
- It works on a 512x512 aligned face crop, in the latent space of the SD VAE: DDIM, 20 steps, guidance 1.5, in
  16-frame chunks.
- The new mouth is pasted back into the frame.

The model targets the mouth. The pipeline resamples the aligned face crop, blends it into the source frame and
re-encodes the video, so pixels elsewhere can also change.

You need:
- **The weights:** `ByteDance/LatentSync-1.6` on Hugging Face at revision `c42c7e6`: `latentsync_unet.pt` (5.1 GB)
  and `whisper/tiny.pt`.
  - Convert the UNet once with `scripts/convert_latentsync.py`. It checks the key schema against ByteDance's own module,
    fetched by `scripts/fetch_test_fixtures.py`.
  - Put the one converted `.safetensors` and `whisper/tiny.pt` in a single folder.
- **The VAE:** `stabilityai/sd-vae-ft-mse` at a pinned revision, fetched on the first run.
- **The face detector:** InsightFace's `buffalo_l` pack. The setup script fetches it and checks its pinned sha256
  before extracting it.
- **`ffmpeg`.** Video is read at 25 fps (the model's rate) and audio at 16 kHz.

    uv sync --extra latentsync
    uv run python scripts/fetch_test_fixtures.py
    uv run python scripts/latentsync_setup.py buffalo
    mkdir -p weights/latentsync/whisper
    uv run python scripts/convert_latentsync.py latentsync_unet.pt weights/latentsync/latentsync_unet.safetensors
    cp whisper/tiny.pt weights/latentsync/whisper/
    uv run python scripts/run_latentsync.py --video take.mp4 --audio line.wav --out synced.mp4 \
        --weights-dir weights/latentsync --steps 20 --guidance 1.5 --seed 1247 --dtype float32

`--plan-only` reads the media and prints the output frame and chunk counts, frame rate, resolution, sampler settings,
dtype, input paths and model resources without loading weights. A missing face in a required frame stops the run.

**Measured on an M3 Ultra:**
- A 4-second clip at 1024x576 (102 frames once matched to the audio's length), float32, 20 steps: 8 minutes 11
  seconds, with an MLX peak of 25.5 GB and a process RSS of 7.3 GB.
- A UNet call in bf16 is 14% faster than in float32 and peaks at half the memory. Lip quality in bf16 hasn't been
  checked.

**How it was checked:**
- On the released weights, one UNet call matches ByteDance's module to a relative L2 of 6.0e-7.
- The same clip and seed ran through ByteDance's own pipeline, on CPU in float32 (`scripts/latentsync_upstream.py`;
  `scripts/latentsync_upstream_venv.py` builds its environment). On that clip `scripts/latentsync_compare.py` puts the
  port at a mean PSNR of 37.5 dB over the mouth and 41.7 dB outside it. In the lowest-scoring frames the mouth shapes
  and teeth match; the difference is fine texture at the lip and beard edges.
- Not checked: a CUDA float16 reference, and quality in bfloat16 or float16.
- The guide is [`docs/porting-latentsync.md`](docs/porting-latentsync.md).

## Licence

The code is under the Apache License 2.0 ([`LICENSE`](LICENSE)). Parts are translated from, or quote, diffusers (its
P-H3-Image code is Pruna AI's), HyperFlow, PEFT, MLX, NVIDIA's Sol-Attn, Alibaba PAI's VideoX-Fun, ModelTC's Turbo
scripts, ByteDance's LatentSync, Tencent Music's MuseTalk, OpenAI's Whisper, mlx-vlm and torchaudio. Their notices are
in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [`NOTICE`](NOTICE) says what came from where. The MiniMax H3
and P-H3-Image weights and release files are not included. MiniMax H3 comes under MiniMax's own licence, which has
territory exclusions, so read it before you use them. P-H3-Image's transformer, VAE, text connector and text encoder
come under that same licence, with the text encoder's Qwen3-VL-4B parts and the prompt upsampler (based on Qwen3.5-9B)
under the Apache License 2.0: see the
[NOTICE](https://huggingface.co/PrunaAI/P-H3-Image/blob/7f98acef503cf2bcfba821a78cb1cf1a9928b2df/NOTICE) in its release.

LatentSync needs files this repo doesn't include, each under its own terms:
- the LatentSync 1.6 checkpoint (its model card: openrail++);
- the SD VAE (MIT);
- Whisper tiny (MIT);
- InsightFace's `buffalo_l` face detector, which InsightFace makes available "for non-commercial research purposes
  only".
