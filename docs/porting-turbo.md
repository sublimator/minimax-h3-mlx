<!--
rendered_from: porting-turbo.md.j2
rendered_at: 2026-11-27T09:53:07Z
branch: main
commit: 4fbf980
commit_message: feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync
-->

---

<sub>Last updated: 2026-11-27 | branch: main | commit: 4fbf980 (feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync)</sub>

---

# Porting the Turbo LoRAs to MLX: LightX2V's 4-step acceleration → `h3mlx.turbo`

ModelTC's LightX2V team released **MiniMax-H3 Turbo**: LoRAs distilled so that H3 runs in 4 or 8 transformer calls
instead of 49. It is the third few-call acceleration in this port, after HyperFlow (`docs/porting-hyperflow.md`) and
PAI's PDD (`docs/porting-pdd.md`), and the plainest. HyperFlow adds a second time input and its own grid. PDD adds
parallel output heads. Turbo is an ordinary PEFT LoRA, sampled with plain Euler on H3's own schedule. So almost
nothing here is new code: the adapter goes through `h3mlx.lora` (`docs/porting-lora-training.md`) and the schedule
through `Schedules`. This guide says what the file does not, and checks it against ModelTC's own scripts.

**Sources, pinned.**

| what | where | pin |
| --- | --- | --- |
| model specs, the Diffusers inference script and the Ref2VA pipeline | `github.com/ModelTC/Minimax-H3-Turbo` (Apache-2.0) | `02e26d591f7a04d5d1a074c9566d5dd4f22f6225` |
| the weights (MiniMax H3 Community License) | `minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors` (1,383,677,768 bytes) and `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors` (1,383,677,808), Hugging Face `lightx2v/Minimax-h3-Turbo` | revision `ff0edf44`; sha256 `9e642fc8…ae99` and `9bac880b…d2d2` (`turbo.KNOWN`) |
| LightX2V's own engine and configs (read, not ported) | `github.com/ModelTC/LightX2V`, `configs/minimax_h3/distill/4steps/minimax_h3_ref2av_4step.json` | `e574493231fc019abe70f6e7727902ea45e59474` |

**Run, as the oracle.** ModelTC's scripts are plain Diffusers and PEFT. `scripts/fetch_test_fixtures.py` fetches
them at the pinned commit, and `tests/test_turbo.py` calls their loader and their sizing function directly.

## 1. What the file is

The Ref2VA 4-step v0.1 file holds 624 tensors: PEFT's `lora_A` / `lora_B` pairs, under PEFT's own state-dict names
(a `.default.` infix), on the six attention and feed-forward Linears of each of the 50 blocks and of the 2 token
refiner blocks. All are rank 128, bf16. The header says `alpha: 8`. There are no AdaLN adapters, no output heads and
no grid.

📍 [`Minimax-H3-Turbo:inference_minimax_h3.py:713-786`](https://github.com/ModelTC/Minimax-H3-Turbo/blob/02e26d591f7a04d5d1a074c9566d5dd4f22f6225/inference_minimax_h3.py#L713-L786)
```python
 713 def load_lora_adapter(
 714     transformer: torch.nn.Module,
 715     lora_path: Path,
 716     lora_alpha: int,
 717     lora_scale: float,
 718     fuse_lora: bool,
 719 ) -> None:
 720     """Inject and load a PEFT LoRA checkpoint into the H3 transformer."""
 721     state_dict = _load_lora_state_dict(lora_path)
 722     rank = _validate_lora_state_dict(state_dict, lora_path)
 723     transformer.add_adapter(
 724         LoraConfig(
 725             r=rank,
 726             lora_alpha=lora_alpha,
 727             init_lora_weights=False,
 728             target_modules=list(LORA_TARGET_MODULES),
 729             use_rslora=False,
 730         )
 731     )
 732
 733     adapter_parameters = {
 734         name: parameter
 735         for name, parameter in transformer.named_parameters()
 736         if ".lora_A." in name or ".lora_B." in name
 737     }
 738     missing = sorted(adapter_parameters.keys() - state_dict.keys())
 739     unexpected = sorted(state_dict.keys() - adapter_parameters.keys())
 740     shape_mismatches = [
 741         (name, tuple(state_dict[name].shape), tuple(parameter.shape))
 742         for name, parameter in adapter_parameters.items()
 743         if name in state_dict and state_dict[name].shape != parameter.shape
 744     ]
 745     if missing or unexpected or shape_mismatches:
 746         raise ValueError(
 747             "LoRA checkpoint is incompatible with the loaded H3 transformer: "
 748             f"missing={missing[:3]}, unexpected={unexpected[:3]}, "
 749             f"shape_mismatches={shape_mismatches[:3]}."
 750         )
 751
 752     incompatible = transformer.load_state_dict(state_dict, strict=False)
 753     missing_lora = [
 754         key
 755         for key in incompatible.missing_keys
 756         if ".lora_A." in key or ".lora_B." in key
 757     ]
 758     if incompatible.unexpected_keys or missing_lora:
 759         raise RuntimeError(
 760             "LoRA loading did not consume the expected adapter tensors: "
 761             f"missing={missing_lora[:3]}, "
 762             f"unexpected={incompatible.unexpected_keys[:3]}."
 763         )
 764
 765     transformer.set_adapters("default", weights=lora_scale)
 766     if fuse_lora:
 767         # ``set_adapters`` has already applied ``lora_scale``. Fuse with 1.0
 768         # here so the runtime multiplier is not applied a second time.
 769         transformer.fuse_lora(
 770             lora_scale=1.0,
 771             safe_fusing=True,
 772             adapter_names=["default"],
 773         )
 774         transformer.unload_lora()
 775     transformer.requires_grad_(False)
 776     transformer.eval()
 777     tensor_count = len(state_dict)
 778     del state_dict
 779     gc.collect()
 780     print(
 781         f"Loaded LoRA: path={lora_path} tensors={tensor_count} rank={rank} "
 782         f"alpha={lora_alpha} scale={lora_scale} "
 783         f"effective_scale={lora_scale * lora_alpha / rank:.8g} "
 784         f"fused={fuse_lora}",
 785         flush=True,
 786     )
```

📍 [`src/h3mlx/turbo.py:64-83`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/turbo.py#L64-L83)
```python
  64 def _header_alpha(header: dict):
  65     """The alpha a header actually gives (diffusers' `lora_adapter_metadata` with a `lora_alpha`, or a plain `alpha`
  66     that is a positive, finite number), else None. `lora.read` would fall back to the rank for anything less (an
  67     unparsable or empty entry), which for a Turbo file means the wrong scale."""
  68     import json
  69     import math
  70
  71     raw = header.get(lora.METADATA_KEY)
  72     if raw:
  73         try:
  74             config = json.loads(raw)
  75         except ValueError:
  76             return None
  77         if config is not None:  # a JSON null is no metadata, as `lora.read` treats it: fall through to `alpha`
  78             return config.get("lora_alpha") if isinstance(config, dict) else None
  79     try:
  80         a = float(header.get("alpha", "nan"))
  81     except ValueError:
  82         return None
  83     return a if math.isfinite(a) and a > 0 else None
```
📍 [`src/h3mlx/turbo.py:86-128`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/turbo.py#L86-L128)
```python
  86 def load(path, cfg: dict, alpha: float | None = None) -> lora.Adapter:
  87     """The adapter, checked: it covers exactly the attention and feed-forward Linears of every block and refiner
  88     block (PEFT injects one into each module the six targets match, and ModelTC's loader refuses a file that misses
  89     any of them), at one rank (ModelTC refuses mixed ranks), and with a known alpha.
  90
  91     The alpha: ModelTC's loader takes it from its `--lora-alpha` (default 8), not from the file; the released files
  92     write that value in the header, which `lora.read` takes as the network alpha. A file with no alpha in its header
  93     needs `alpha` given (here a missing one would mean alpha = rank, scale 1: sixteen times ModelTC's 8 / 128 at rank
  94     128). Given beside a header alpha, the two must agree; a released file must carry its released alpha."""
  95     import mlx.core as mx
  96
  97     tensors, header = mx.load(str(path), return_metadata=True)
  98     want = {f"{m}.lora_{x}.default.weight" for m in lora.block_modules(cfg) for x in "AB"}
  99     missing, other = sorted(want - set(tensors)), sorted(set(tensors) - want)
 100     if missing or other:  # ModelTC compares the raw keys with the ones PEFT injects, before reading anything
 101         raise ValueError(f"{Path(path).name} is not this transformer's Turbo LoRA (a pure PEFT state dict on every "
 102                          f"block's and refiner block's six Linears): missing {missing[:3]}, other keys {other[:3]}")
 103     in_file = _header_alpha(header) is not None
 104     if alpha is not None:
 105         lora.check_alpha("the given alpha", alpha)
 106     elif not in_file:
 107         raise ValueError(f"{Path(path).name}: the header carries no alpha; ModelTC's loader takes it from --lora-alpha "
 108                          "(default 8): pass it (--turbo-alpha)")
 109     adapter = lora.read(tensors, header)
 110     if alpha is not None:
 111         if in_file and set(adapter.alpha.values()) != {float(alpha)}:
 112             raise ValueError(f"{Path(path).name}: the given alpha {alpha} is not the header's "
 113                              f"{sorted(set(adapter.alpha.values()))}")
 114         adapter = lora.Adapter(adapter.tensors, {m: float(alpha) for m in adapter.alpha})
 115     lora.check(adapter, cfg)
 116     want = set(lora.block_modules(cfg))
 117     missing, extra = sorted(want - set(adapter.modules)), sorted(set(adapter.modules) - want)
 118     if missing or extra:
 119         raise ValueError(f"not a Turbo adapter for this transformer: missing {missing[:3]}, other modules {extra[:3]}")
 120     ranks = sorted({adapter.rank(m) for m in adapter.modules})
 121     if len(ranks) != 1:
 122         raise ValueError(f"mixed LoRA ranks {ranks}: ModelTC's loader takes one rank")
 123     known = release(path)
 124     if known is not None:
 125         alphas = set(adapter.alpha.values())
 126         if alphas != {known.alpha}:
 127             raise ValueError(f"{Path(path).name}: alpha {sorted(alphas)} is not the released {known.alpha}")
 128     return adapter
```

ModelTC's loader asks PEFT for an adapter on every module the six target names match. That is every block's and
every refiner block's, the same set `lora.block_modules` lists. It compares the file's raw keys with the ones PEFT
injects and refuses anything else, then sets the adapter's weight to 1, so the scale is `alpha / rank = 8 / 128`.
`turbo.load` makes the same raw-key check first: exactly `<module>.lora_A/B.default.weight` for those modules, so a
tensor alpha or the original checkpoint's layout (which the generic `lora.read` would accept and convert) is refused.

The alpha comes from ModelTC's `--lora-alpha` (default 8), not from the file. The released files write that value in
the header, and `lora.read` takes the header's `alpha` as the network alpha. Anything short of a usable alpha there
(none, a word, empty or null metadata) would leave `lora.read` at alpha = rank (scale 1, sixteen times theirs at rank
128), so `turbo._header_alpha` decides first: without a usable one, `turbo.load` requires it given (`--turbo-alpha`);
given beside a header alpha, the two must agree. It also requires one rank (their loader refuses mixed ranks) and, for
a released file, the released alpha.
`lora.for_sampling` attaches it unmerged, at scale 1, as for any adapter.
`test_one_forward_with_modeltcs_loader` runs ModelTC's `load_lora_adapter` on a tiny diffusers transformer and
compares one forward with ours on the same file (bf16 adapter values, a float32 model: the real run's bf16 backbone is
not tested against ModelTC here). A released name is refused if it is an FL2VA file (`turbo.partition`: those are the
keyframe transformer's, with the same shapes).

## 2. The schedule

The model specs say Ref2VA 4-step v0.1 was distilled at 4 calls with shifts 12 / 3: H3's defaults. ModelTC's script
passes `num_inference_steps = steps + 1` because diffusers' scheduler counts the terminal sigma. Their note on shift
spells out the grid: `q_i = (N − i) / N`, shifted per modality, then 0.

📍 [`src/h3mlx/turbo.py:131-135`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/turbo.py#L131-L135)
```python
 131 def schedules(nfe: int, video_shift: float = 12.0, audio_shift: float = 3.0) -> Schedules:
 132     """H3's schedule at `nfe + 1` grid points: `nfe` calls."""
 133     if nfe < 1:
 134         raise ValueError(f"a Turbo run makes at least one call, got {nfe}")
 135     return Schedules.make(nfe + 1, video_shift, audio_shift)
```

That is `Schedules.make(nfe + 1)` (`test_the_schedule_is_h3s_at_nfe_plus_one_points`). LightX2V's config for the same
file says the same: `infer_steps 4`, `scheduler_type euler`, shifts 12 / 3, `enable_cfg false`. H3 is guidance-
distilled, so this port runs no unconditional pass anyway.

## 3. The reference sizing

📍 [`Minimax-H3-Turbo:minimax_h3_ref2va_pipeline.py:38-68`](https://github.com/ModelTC/Minimax-H3-Turbo/blob/02e26d591f7a04d5d1a074c9566d5dd4f22f6225/minimax_h3_ref2va_pipeline.py#L38-L68)
```python
  38 def resolve_reference_image_size(
  39     width: int,
  40     height: int,
  41     *,
  42     target_width: int,
  43     target_height: int,
  44     mode: str = DEFAULT_REFERENCE_RESIZE_MODE,
  45     multiple: int = 32,
  46     max_short_edge: int = REFERENCE_SHORT_EDGE,
  47 ) -> tuple[int, int]:
  48     """Return ``(height, width)`` for one of the three reference policies."""
  49     if width <= 0 or height <= 0:
  50         raise ValueError(f"A reference image must have a positive size, got {width}x{height}.")
  51     if target_width <= 0 or target_height <= 0:
  52         raise ValueError(f"The target canvas must have a positive size, got {target_width}x{target_height}.")
  53     if width > 4 * height or height > 4 * width:
  54         raise ValueError(f"A reference image must be within 1:4 and 4:1, got {width}x{height}.")
  55     if mode not in REFERENCE_RESIZE_MODES:
  56         raise ValueError(f"reference_resize_mode must be one of {REFERENCE_RESIZE_MODES}, got {mode!r}.")
  57
  58     if mode == "match":
  59         scale = min(1.0, math.sqrt((target_width * target_height) / (width * height)))
  60     elif mode == "max":
  61         scale = min(1.0, max_short_edge / min(width, height))
  62     else:
  63         scale = max_short_edge / min(width, height)
  64
  65     return (
  66         max(multiple, round(height * scale / multiple) * multiple),
  67         max(multiple, round(width * scale / multiple) * multiple),
  68     )
```

📍 [`src/h3mlx/references.py:66-78`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/references.py#L66-L78)
```python
  66 def image_reference_size_match(width: int, height: int, target_width: int, target_height: int,
  67                                multiple=CANVAS_MULTIPLE) -> tuple[int, int]:
  68     """(width, height) for an image reference under ModelTC's `match` policy, which its Turbo LoRAs train and sample
  69     with: the reference's pixel area brought to the canvas's (never up), its aspect kept, each axis rounded to
  70     `multiple` (`resolve_reference_image_size(mode="match")`)."""
  71     if width <= 0 or height <= 0:
  72         raise ValueError(f"image size must be positive, got {width}x{height}")
  73     if target_width <= 0 or target_height <= 0:
  74         raise ValueError(f"the canvas must have a positive size, got {target_width}x{target_height}")
  75     if width > 4 * height or height > 4 * width:
  76         raise ValueError(f"image must be within 1:4 and 4:1, got {width}x{height}")
  77     s = min(1.0, math.sqrt((target_width * target_height) / (width * height)))
  78     return max(multiple, round(width * s / multiple) * multiple), max(multiple, round(height * s / multiple) * multiple)
```

ModelTC trained the Ref2VA LoRA with the `match` policy. Each image reference keeps its aspect ratio and is scaled to
the output canvas's pixel area, with the scale capped at 1 before both axes are rounded to 32. So the rounding can
still enlarge a small image a little: 503×311 on a 1344×768 canvas becomes 512×320. Their README recommends the same at
inference. Diffusers' rule, which the port's default follows, gives every reference a 2048-pixel short edge instead.
`--ref-resize match` selects theirs, and is the default with any `--turbo` file (ModelTC trains them all with it);
`--ref-short-edge` beside `--turbo` is refused unless `--ref-resize short-edge` says so (`test_match_sizing_is_modeltcs`, size for size against their function). It
applies to image references, in the setup that both the plan and the run call; video references keep their own
sizing, as in ModelTC's pipeline.

## 4. The run script

`scripts/run_ref2va.py --turbo FILE` reads and checks the adapter's header, alpha and shapes before any weights (the
plan, including `--plan-only`, does not hash the file; the run does). A released file sets the calls, the shifts and
the reference sizing from `turbo.KNOWN` and must hash to the released sha256. For any other file `--steps` is
required and the shifts are 12 / 3 (there is no shift option). All three accelerations exclude each other, checked
before any file is read. It refuses `--hyperflow` and `--pdd` beside it, and `--decode-from`. With `--sparse` it
requires `--sparse-dense-steps`, since no count is validated for 4 calls.

## 5. What is not established

- **On the real weights: the 4-step v0.1 only.** On an M3 Ultra it runs at 1024×576, 124 frames, in about 537 s
  (4 calls at ~112 s, references at 1024×576 by `match`), against ~16.5 min for the 8-call PDD and HyperFlow. On one
  fast-orbiting shot at three seeds, both blind comparisons put PDD first. Turbo showed grain, off-centre
  framing, low hum and crackle. HyperFlow's orbit failed at one seed. The 8-step v1.0 768p file has not been run.
- **Two Ref2VA files are known.** The 4-step v0.1 (model specs) and the 8-step v1.0 768p: LightX2V's roll example
  (`configs/minimax_h3_roll/minimax_h3_ref2av_bf16_8step.json`, `scripts/minimax_h3_roll/README.md`, at `e574493`)
  runs it at 8 calls, shifts 12 / 3, alpha 8, strength 1 and `match`. The 4-step v1.0 768p and 8-step v1.1 768p are
  not: their headers carry alpha 8, but nothing published gives their shifts, and their 768p FL2VA sibling needed a
  video shift of 6 (and an alpha of 128). They load with `--steps`, at the caller's risk.
- **The FL2VA files** are for the keyframe transformer; only ref2va is wired here.