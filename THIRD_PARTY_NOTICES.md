# Third-party notices

h3mlx is licensed under the Apache License, Version 2.0 (`LICENSE`). Parts of it are translated from, or quote, the
projects below. Their notices are reproduced here as their licences require. Translated files are modified: the code
was rewritten from PyTorch (or Triton, for Sol-Attn) to MLX, Metal and NumPy.

## diffusers (Hugging Face)

https://github.com/huggingface/diffusers, tag v0.42.1. Apache License 2.0.

The MiniMax H3 transformer, scheduler, modular pipeline and autoencoders
(`src/diffusers/models/transformers/transformer_minimax_h3.py`, `src/diffusers/schedulers/scheduling_minimax_h3.py`,
`src/diffusers/modular_pipelines/minimax_h3/`, `src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py`,
`autoencoder_kl_minimax_h3_audio.py`) are the source of the translated modules in `src/h3mlx/`, and are quoted in
`docs/porting.md` and `docs/porting-hyperflow.md`. Its P-H3-Image implementation, at main commit d3d8af89
(`src/diffusers/modular_pipelines/p_h3_image/`, `src/diffusers/models/autoencoders/autoencoder_kl_p_h3_image.py`,
`src/diffusers/models/condition_embedders/condition_embedder_p_h3_image.py`), is the source of `src/h3mlx/image.py`,
`src/h3mlx/upsampler.py` and the single-frame decoder in `src/h3mlx/vae.py` and `vae_ops.py`, and is quoted in
`docs/porting-p-h3-image.md`. Its LoRA loading and saving (`src/diffusers/loaders/peft.py`, `loaders/lora_pipeline.py`,
`loaders/lora_base.py`, `utils/peft_utils.py`), its MiniMax H3 LoRA converter (`loaders/lora_conversion_utils.py`) and
its training utilities (`training_utils.py`), at the same commit, are the source of `src/h3mlx/lora.py` and
`src/h3mlx/train.py`, and are quoted in `docs/porting-lora-training.md`, which also quotes seven lines of
`schedulers/scheduling_flow_match_euler_discrete.py`. Those files carry these notices:

```
Copyright 2025 The HuggingFace Inc. team.
Copyright 2026 The HuggingFace Team. All rights reserved.
Copyright 2025 Stability AI, Katherine Crowson and The HuggingFace Team. All rights reserved.
Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
Copyright 2025 The MiniMax authors and The HuggingFace Team. All rights reserved.
Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
Copyright 2026 Pruna AI and The HuggingFace Team. All rights reserved.
Copyright 2026 Pruna AI, The MiniMax and HuggingFace Teams. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## HyperFlow (Video Rebirth)

https://github.com/Video-Rebirth/hyperflow, commit 1dd2f342. Apache License 2.0.

Its loader (`src/hyperflow_h3/lora.py`), two-time embedder (`embedder.py`) and schedule (`schedule.py`) are translated
in `src/h3mlx/hyperflow.py`, `ops.py` and `denoise.py`, transcribed in torch in `tests/test_hyperflow.py`, and quoted
in `docs/porting-hyperflow.md`. Its own third-party notices (parts derived from diffusers, above) apply to those parts.
Its Sol-Attn recipe (`src/hyperflow_h3/sol_attn.py`: `SolAttnRecipe`, `HyperFlowSolAttnProcessor.use_sparse`) and the
README's Sol-Attn settings are followed in `src/h3mlx/sparse.py` and quoted in `docs/porting-sol-attn.md`.

```
Copyright 2026 The HyperFlow authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## PEFT (Hugging Face)

https://github.com/huggingface/peft, v0.21.2. Apache License 2.0. `docs/porting-hyperflow.md` quotes LoRA
`Linear.forward` (`src/peft/tuners/lora/layer.py`). The scaling, the initialisation, `Linear.get_delta_weight`,
`Linear.merge` and `Linear.forward` of that file, the rank and alpha pattern lookup of `src/peft/tuners/lora/model.py`
and `get_pattern_key` (`src/peft/utils/other.py`) are translated in `src/h3mlx/lora.py` and `ops.py`, and quoted in
`docs/porting-lora-training.md`. `layer.py` notes that its `Linear` is based on Microsoft's loralib
(https://github.com/microsoft/LoRA, MIT License, Copyright (c) Microsoft Corporation).

```
Copyright 2023-present the HuggingFace Inc. team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## ai-toolkit (Ostris)

https://github.com/ostris/ai-toolkit, commit d6a18ad72da9abca3ffb67ea8e42c25764eee61a. MIT License, Copyright (c) 2024
Ostris, LLC.

No code of it is copied, translated or quoted here. Its MiniMax H3 and P-H3-Image model files
(`extensions_built_in/diffusion_models/minimax_h3/minimax_h3.py`, `p_h3_image.py` and `src/packing.py`) were read as a
training recipe, and `src/h3mlx/train.py`'s example builder follows that recipe where diffusers has no code to follow:
silence for a picture's audio rows, no loss on them, references held at the conditioning timestep, and the reference
encode without float16 rounding as an option. `docs/porting-lora-training.md` cites the lines. It is a third-party
trainer's recipe, not the model maker's.

## MLX (Apple)

https://github.com/ml-explore/mlx, tag v0.32.4 (36969c09). MIT License. `src/h3mlx/kernels/sol_attn.metal` is adapted
from `mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h`, whose tiles, loaders, online softmax and store it
keeps, with the key loop replaced. `src/h3mlx/sparse_metal.py` copies that file's `MaxOp`, `SumOp`, `MulOp`, `ExpSubOp`
and `DivOp`. `docs/porting-sol-attn.md` quotes the adapted kernel. `steel_attention.h` carries
`Copyright © 2024-26 Apple Inc.`

```
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Sol-Attn (NVIDIA, NVlabs/Sana)

https://github.com/NVlabs/Sana, commit 9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0. Apache License 2.0 (the README at that
commit; the repository's `LICENSE` on `main`). Its Triton reference
(`techniques/sparse_backends/sol_attn/triton_ref/preprocess.py`, `triton_ref/fwd.py`), its preprocessing kernels
(`preprocess.py`), its sink range (`interface.py`) and NVIDIA's MiniMax H3 integration
(`models/minimax_h3/gb200/optimized/sol_attn_h3.py`) are translated in `src/h3mlx/sparse.py` and `sparse_metal.py`,
transcribed in torch in `tests/sol_attn_transcription.py`, and quoted in `docs/porting-sol-attn.md`. Those files carry
no copyright line. Nothing is taken from the parts its own third-party notices cover (FlashAttention, cuDNN Frontend).

```
Copyright 2024 Nvidia

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## VideoX-Fun (Alibaba PAI)

https://github.com/aigc-apps/VideoX-Fun, commit 98fffa929bb373edcbfa3620e9aa05cd65a53103. Apache License 2.0. Its
Parallel Decoding Distillation code (`videox_fun/utils/lora_utils_pdd.py`: `shifted_sigma`, `pdd_time_grid`,
`pdd_sampling_plan`, `PDDParallelHead`, `PDDLoRALinear`, `add_pdd_lora`; `videox_fun/models/minimax_h3_pdd.py`:
`load_pdd_lora`, `pdd_step_callback`) is translated in `src/h3mlx/pdd.py` and quoted in `docs/porting-pdd.md`. The
same functions are in the module PAI publishes beside its weights on Hugging Face (`alibaba-pai/MiniMax-H3-Acc-LoRAs`,
`minimax_h3_pdd.py`), which `pdd.py` was checked against and which is not included. The files carry no copyright line.

```
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## Minimax-H3-Turbo (ModelTC)

https://github.com/ModelTC/Minimax-H3-Turbo, commit 02e26d591f7a04d5d1a074c9566d5dd4f22f6225. Apache License 2.0.
`resolve_reference_image_size` (`minimax_h3_ref2va_pipeline.py`, the "match" policy) is translated in
`src/h3mlx/references.py`; it and `load_lora_adapter` (`inference_minimax_h3.py`) are quoted in
`docs/porting-turbo.md`; its README's model specs are the source of the release table in `src/h3mlx/turbo.py`.
`inference_minimax_h3.py` carries this notice:

```
Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## LatentSync (ByteDance)

https://github.com/bytedance/LatentSync, commit a229c3948406bc2cf6eaf4873e662e70c6a04746. Apache License 2.0. Its
1.6 inference path is translated in `src/h3mlx/latentsync/`:
- the UNet and its blocks (`latentsync/models/unet.py`, `resnet.py`, `attention.py`, `motion_module.py`);
- the pipeline (`latentsync/pipelines/lipsync_pipeline.py`, `scripts/inference.py`);
- the face selection, warp, restore and mask (`latentsync/utils/face_detector.py`, `image_processor.py`,
  `affine_transform.py`). The similarity fit inside the alignment is not translated: `affine_from_points` is this
  port's own closed form, tested against upstream's output;
- the audio windows (`latentsync/whisper/audio2feature.py`).

Parts of them are quoted in `docs/porting-latentsync.md` and `docs/latentsync/`. `src/h3mlx/latentsync/mask.png` is
`latentsync/utils/mask.png`, unchanged. LatentSync notes that some of these files are adapted from AnimateDiff
(Apache License 2.0), diffusers (above), MuseTalk (MIT License) and StyleSync. Its files carry this notice:

```
Copyright (c) 2024 Bytedance Ltd. and/or its affiliates

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## MuseTalk (Tencent Music Entertainment Group)

https://github.com/TMElyralab/MuseTalk, commit db204311a54a332843fea9b336e7649ad2322596. MIT License. LatentSync's
`latentsync/whisper/audio2feature.py` (above) is adapted from MuseTalk's `musetalk/whisper/audio2feature.py`. Its
feature windows (`get_sliced_feature`, `feature2chunks`; `crop_overlap_audio_window` is LatentSync's own) are
translated in `src/h3mlx/latentsync/audio.py` and quoted in `docs/latentsync/pipeline.md` and
`docs/porting-latentsync.md`.

```
MIT License

Copyright (c) 2024 Tencent Music Entertainment Group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Whisper (OpenAI)

https://github.com/openai/whisper, as vendored in LatentSync (`latentsync/whisper/whisper/`, above). MIT License.
`src/h3mlx/latentsync/audio.py` translates its `AudioEncoder` (`model.py`), `src/h3mlx/latentsync/run.py` follows its
log-mel (`audio.py`), and `src/h3mlx/latentsync/mel_filters.npz` is its `assets/mel_filters.npz` (the 80-band filter
bank), unchanged. `docs/latentsync/` quotes `AudioEncoder.forward`.

```
MIT License

Copyright (c) 2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## mlx-vlm

https://github.com/Blaizzy/mlx-vlm, tag v0.7.11. MIT License. `docs/porting.md` and `docs/porting-p-h3-image.md`
quote the Qwen3-VL `hidden_state_at_layer` method.

```
MIT License

Copyright © 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## torchaudio (PyTorch)

https://github.com/pytorch/audio, v2.9.1. BSD 2-Clause License. `src/h3mlx/resample.py` is its sinc resampler, copied
verbatim; the file carries torchaudio's copyright notice, conditions and disclaimer in full.
