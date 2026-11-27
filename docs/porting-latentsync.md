<!--
rendered_from: porting-latentsync.md.j2
rendered_at: 2026-11-27T09:52:46Z
branch: main
commit: 4fbf980
commit_message: feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync
-->

---

<sub>Last updated: 2026-11-27 | branch: main | commit: 4fbf980 (feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync)</sub>

---

# Porting LatentSync 1.6 to MLX

LatentSync takes a video and a replacement audio track. It aligns a face crop, encodes the picture with the SD VAE,
and uses per-frame Whisper features to condition a video UNet. DDIM denoises a new mouth region, which is restored
to the original frame. The released path works on 512×512 crops, uses 16-frame chunks at 25 fps, and samples with
20 DDIM steps and guidance 1.5.

| Source | Revision |
| --- | --- |
| [ByteDance LatentSync](https://github.com/bytedance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746), Apache-2.0 | `a229c3948406bc2cf6eaf4873e662e70c6a04746` |
| [LatentSync 1.6 release weights](https://huggingface.co/ByteDance/LatentSync-1.6/tree/c42c7e6c8e9c213626389fa7d9a3c444b8536353) | `c42c7e6c8e9c213626389fa7d9a3c444b8536353` |
| [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fde) | `31f26fde` |
| Upstream inference configurations | `configs/unet/stage2_512.yaml`, `configs/scheduler_config.json` at `a229c39` |

## The UNet boundary

The UNet sees 13 input channels per latent pixel: 4 noisy latents, 1 mouth mask, 4 latents of the masked face and 4
of the reference face. Each video frame gets 50 audio tokens of width 384: ten Whisper steps around the frame, times
five stacked encoder states. The pipeline sections below show where each of those comes from.

The upstream pipeline concatenates noisy latents, a latent-size mask, masked-image latents, and reference-image
latents along C. At the MLX boundary the shape is still `(B,C,F,H,W)`, with 13 input and 4 output channels.
Audio is `(B*F,S,D)` in batch-major order. A `(B,F,S,D)` layout is accepted and flattened identically. For
classifier-free guidance, the caller stacks null before conditioned, then combines the two predictions outside
the UNet. The released audio width is 384 and the released chunk length is 16, with shorter final chunks.

📍 [`LatentSync:latentsync/models/unet.py:312-471`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/models/unet.py#L312-L471)
```python
 312     def forward(
 313         self,
 314         sample: torch.FloatTensor,
 315         timestep: Union[torch.Tensor, float, int],
 316         encoder_hidden_states: torch.Tensor = None,
 317         class_labels: Optional[torch.Tensor] = None,
 318         attention_mask: Optional[torch.Tensor] = None,
 319         # support controlnet
 320         down_block_additional_residuals: Optional[Tuple[torch.Tensor]] = None,
 321         mid_block_additional_residual: Optional[torch.Tensor] = None,
 322         return_dict: bool = True,
 323     ) -> Union[UNet3DConditionOutput, Tuple]:
 324         r"""
 325         Args:
 326             sample (`torch.FloatTensor`): (batch, channel, height, width) noisy inputs tensor
 327             timestep (`torch.FloatTensor` or `float` or `int`): (batch) timesteps
 328             encoder_hidden_states (`torch.FloatTensor`): (batch, sequence_length, feature_dim) encoder hidden states
 329             return_dict (`bool`, *optional*, defaults to `True`):
 330                 Whether or not to return a [`models.unet_2d_condition.UNet2DConditionOutput`] instead of a plain tuple.
 331
 332         Returns:
 333             [`~models.unet_2d_condition.UNet2DConditionOutput`] or `tuple`:
 334             [`~models.unet_2d_condition.UNet2DConditionOutput`] if `return_dict` is True, otherwise a `tuple`. When
 335             returning a tuple, the first element is the sample tensor.
 336         """
 337         # By default samples have to be AT least a multiple of the overall upsampling factor.
 338         # The overall upsampling factor is equal to 2 ** (# num of upsampling layears).
 339         # However, the upsampling interpolation output size can be forced to fit any upsampling size
 340         # on the fly if necessary.
 341         default_overall_up_factor = 2**self.num_upsamplers
 342
 343         # upsample size should be forwarded when sample is not a multiple of `default_overall_up_factor`
 344         forward_upsample_size = False
 345         upsample_size = None
 346
 347         if any(s % default_overall_up_factor != 0 for s in sample.shape[-2:]):
 348             logger.info("Forward upsample size to force interpolation output size.")
 349             forward_upsample_size = True
 350
 351         # prepare attention_mask
 352         if attention_mask is not None:
 353             attention_mask = (1 - attention_mask.to(sample.dtype)) * -10000.0
 354             attention_mask = attention_mask.unsqueeze(1)
 355
 356         # center input if necessary
 357         if self.config.center_input_sample:
 358             sample = 2 * sample - 1.0
 359
 360         # time
 361         timesteps = timestep
 362         if not torch.is_tensor(timesteps):
 363             # This would be a good case for the `match` statement (Python 3.10+)
 364             is_mps = sample.device.type == "mps"
 365             if isinstance(timestep, float):
 366                 dtype = torch.float32 if is_mps else torch.float64
 367             else:
 368                 dtype = torch.int32 if is_mps else torch.int64
 369             timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
 370         elif len(timesteps.shape) == 0:
 371             timesteps = timesteps[None].to(sample.device)
 372
 373         # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
 374         timesteps = timesteps.expand(sample.shape[0])
 375
 376         t_emb = self.time_proj(timesteps)
 377
 378         # timesteps does not contain any weights and will always return f32 tensors
 379         # but time_embedding might actually be running in fp16. so we need to cast here.
 380         # there might be better ways to encapsulate this.
 381         t_emb = t_emb.to(dtype=self.dtype)
 382         emb = self.time_embedding(t_emb)
 383
 384         if self.class_embedding is not None:
 385             if class_labels is None:
 386                 raise ValueError("class_labels should be provided when num_class_embeds > 0")
 387
 388             if self.config.class_embed_type == "timestep":
 389                 class_labels = self.time_proj(class_labels)
 390
 391             class_emb = self.class_embedding(class_labels).to(dtype=self.dtype)
 392             emb = emb + class_emb
 393
 394         # pre-process
 395         sample = self.conv_in(sample)
 396
 397         # down
 398         down_block_res_samples = (sample,)
 399         for downsample_block in self.down_blocks:
 400             if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
 401                 sample, res_samples = downsample_block(
 402                     hidden_states=sample,
 403                     temb=emb,
 404                     encoder_hidden_states=encoder_hidden_states,
 405                     attention_mask=attention_mask,
 406                 )
 407             else:
 408                 sample, res_samples = downsample_block(
 409                     hidden_states=sample, temb=emb, encoder_hidden_states=encoder_hidden_states
 410                 )
 411
 412             down_block_res_samples += res_samples
 413
 414         # support controlnet
 415         down_block_res_samples = list(down_block_res_samples)
 416         if down_block_additional_residuals is not None:
 417             for i, down_block_additional_residual in enumerate(down_block_additional_residuals):
 418                 if down_block_additional_residual.dim() == 4:  # boardcast
 419                     down_block_additional_residual = down_block_additional_residual.unsqueeze(2)
 420                 down_block_res_samples[i] = down_block_res_samples[i] + down_block_additional_residual
 421
 422         # mid
 423         sample = self.mid_block(
 424             sample, emb, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask
 425         )
 426
 427         # support controlnet
 428         if mid_block_additional_residual is not None:
 429             if mid_block_additional_residual.dim() == 4:  # boardcast
 430                 mid_block_additional_residual = mid_block_additional_residual.unsqueeze(2)
 431             sample = sample + mid_block_additional_residual
 432
 433         # up
 434         for i, upsample_block in enumerate(self.up_blocks):
 435             is_final_block = i == len(self.up_blocks) - 1
 436
 437             res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
 438             down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]
 439
 440             # if we have not reached the final block and need to forward the
 441             # upsample size, we do it here
 442             if not is_final_block and forward_upsample_size:
 443                 upsample_size = down_block_res_samples[-1].shape[2:]
 444
 445             if hasattr(upsample_block, "has_cross_attention") and upsample_block.has_cross_attention:
 446                 sample = upsample_block(
 447                     hidden_states=sample,
 448                     temb=emb,
 449                     res_hidden_states_tuple=res_samples,
 450                     encoder_hidden_states=encoder_hidden_states,
 451                     upsample_size=upsample_size,
 452                     attention_mask=attention_mask,
 453                 )
 454             else:
 455                 sample = upsample_block(
 456                     hidden_states=sample,
 457                     temb=emb,
 458                     res_hidden_states_tuple=res_samples,
 459                     upsample_size=upsample_size,
 460                     encoder_hidden_states=encoder_hidden_states,
 461                 )
 462
 463         # post-process
 464         sample = self.conv_norm_out(sample)
 465         sample = self.conv_act(sample)
 466         sample = self.conv_out(sample)
 467
 468         if not return_dict:
 469             return (sample,)
 470
 471         return UNet3DConditionOutput(sample=sample)
```
📍 [`src/h3mlx/latentsync/unet.py:47-167`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/unet.py#L47-L167)
```python
  47 def unet_forward(
  48     params: Mapping[str, mx.array],
  49     config: Mapping[str, object],
  50     sample: mx.array,
  51     timestep: int | float | mx.array,
  52     encoder_hidden_states: mx.array | None = None,
  53 ) -> mx.array:
  54     """Predict noise as a (B, out_channels, F, H, W) array in the sample dtype.
  55
  56     ``config`` is the ``model`` section of the upstream YAML. ``params`` uses
  57     upstream state-dict names, with convolution weights in MLX (O, KH, KW, I)
  58     order. The caller owns both mappings.
  59
  60     ``sample`` has order (B, C, F, H, W). The 1.6 pipeline concatenates four
  61     noisy latent channels, one mask channel, four masked-image channels, and
  62     four reference-image channels. The timestep can be scalar or per batch.
  63
  64     Audio conditioning is (B*F, tokens, cross_attention_dim), with frames
  65     contiguous within each batch item. A (B, F, tokens, cross_attention_dim)
  66     array is equivalent. With classifier-free guidance the caller stacks
  67     unconditional then conditioned samples and audio and combines the two
  68     predictions after this call. The released chunk size is 16 frames, with
  69     shorter final chunks accepted. No scheduler step is taken here.
  70     """
  71     if sample.ndim != 5 or not all(sample.shape):
  72         raise ValueError(f"sample must be nonempty (B, C, F, H, W), got {sample.shape}")
  73     batch, channels, frames, _, _ = sample.shape
  74     in_channels = config.get("in_channels", 4)
  75     if channels != in_channels:
  76         raise ValueError(f"sample has {channels} channels, expected {in_channels}")
  77     if isinstance(timestep, mx.array) and timestep.shape not in ((), (1,), (batch,)):
  78         raise ValueError(f"timestep must be scalar or have one value per batch item, got {timestep.shape}")
  79     if encoder_hidden_states is not None:
  80         shape = encoder_hidden_states.shape
  81         if not (len(shape) == 3 and shape[0] == batch * frames
  82                 or len(shape) == 4 and shape[:2] == (batch, frames)):
  83             raise ValueError(f"audio must have one sequence per sample frame, got {shape} for B={batch}, F={frames}")
  84         width = config.get("cross_attention_dim", 1280)
  85         if shape[-2] == 0 or shape[-1] != width:
  86             raise ValueError(f"audio needs nonempty sequences of width {width}, got {shape}")
  87         encoder_hidden_states = encoder_hidden_states.reshape(batch * frames, *shape[-2:])
  88
  89     down = tuple(config.get("down_block_types", _DOWN_TYPES))
  90     up = tuple(config.get("up_block_types", _UP_TYPES))
  91     stages = len(config.get("block_out_channels", (320, 640, 1280, 1280)))
  92     if not stages or len(down) != stages or len(up) != stages:
  93         raise ValueError("block_out_channels, down_block_types and up_block_types must have the same nonzero length")
  94     if any(t not in _DOWN_TYPES for t in down) or any(t not in _UP_TYPES for t in up):
  95         raise ValueError("unsupported LatentSync UNet block type")
  96     if config.get("mid_block_type", "UNetMidBlock3DCrossAttn") != "UNetMidBlock3DCrossAttn":
  97         raise ValueError("LatentSync requires UNetMidBlock3DCrossAttn")
  98     only_cross = config.get("only_cross_attention", False)
  99     if (any(only_cross) if isinstance(only_cross, (tuple, list)) else only_cross) or config.get("dual_cross_attention"):
 100         raise ValueError("LatentSync 1.6 uses spatial self-attention followed by audio cross-attention")
 101     if config.get("class_embed_type") is not None or config.get("num_class_embeds") is not None:
 102         raise ValueError("LatentSync 1.6 does not use class embeddings")
 103     if config.get("act_fn", "silu") not in ("silu", "swish"):
 104         raise ValueError("LatentSync 1.6 uses SiLU")
 105
 106     groups = config.get("norm_num_groups", 32)
 107     eps = float(config.get("norm_eps", 1e-5))
 108     per_frame = config.get("use_inflated_groupnorm", False)
 109     time_norm = config.get("resnet_time_scale_shift", "default")
 110     if time_norm not in ("default", "scale_shift"):
 111         raise ValueError(f"unsupported ResNet time normalization {time_norm!r}")
 112     layers = config.get("layers_per_block", 2)
 113     head_count = config.get("attention_head_dim", 8)  # upstream's argument names the number of heads
 114     heads = (head_count,) * stages if isinstance(head_count, int) else tuple(head_count)
 115     if len(heads) != stages or any(n <= 0 for n in heads):
 116         raise ValueError("attention_head_dim must give a positive head count for every stage")
 117
 118     motion = config.get("motion_module_kwargs", {}) if config.get("use_motion_module", False) else None
 119     if motion is not None and config.get("motion_module_type") != "Vanilla":
 120         raise ValueError("LatentSync supports the Vanilla motion module")
 121     motion_scales = config.get("motion_module_resolutions", (1, 2, 4, 8))
 122     down_motion = None if config.get("motion_module_decoder_only", False) else motion
 123     mid_motion = motion if config.get("motion_module_mid_block", False) else None
 124
 125     emb = _timestep_embedding(params, config, timestep, batch)
 126
 127     def residual(x, name, scale=1.0):
 128         return resnet(x, emb, params, name, groups, eps, per_frame=per_frame,
 129                       scale_shift=time_norm == "scale_shift", scale=scale)
 130
 131     x = sample.transpose(0, 2, 3, 4, 1)
 132     if config.get("center_input_sample", False):
 133         x = 2 * x - 1
 134     x = conv(x, params, "conv_in", padding=1)
 135     skips = [x]
 136     for i, block_type in enumerate(down):
 137         name = f"down_blocks.{i}"
 138         cross = block_type == "CrossAttnDownBlock3D"
 139         stage_motion = down_motion if 2 ** i in motion_scales else None
 140         for j in range(layers):
 141             x = residual(x, f"{name}.resnets.{j}")
 142             x = _condition(x, encoder_hidden_states, params, name, j, heads[i], groups, cross=cross, motion=stage_motion)
 143             skips.append(x)
 144         if i + 1 < stages:
 145             x = conv(x, params, f"{name}.downsamplers.0.conv", stride=2, padding=config.get("downsample_padding", 1))
 146             skips.append(x)
 147
 148     mid_scale = config.get("mid_block_scale_factor", 1.0)
 149     x = residual(x, "mid_block.resnets.0", mid_scale)
 150     x = _condition(x, encoder_hidden_states, params, "mid_block", 0, heads[-1], groups, cross=True, motion=mid_motion)
 151     x = residual(x, "mid_block.resnets.1", mid_scale)
 152
 153     for i, block_type in enumerate(up):
 154         name = f"up_blocks.{i}"
 155         cross = block_type == "CrossAttnUpBlock3D"
 156         # The pinned constructor indexes decoder motion from scale 8 even on a reduced test model.
 157         stage_motion = motion if 2 ** (3 - i) in motion_scales else None
 158         for j in range(layers + 1):
 159             x = residual(mx.concatenate((x, skips.pop()), axis=-1), f"{name}.resnets.{j}")
 160             x = _condition(x, encoder_hidden_states, params, name, j, heads[-i - 1], groups,
 161                            cross=cross, motion=stage_motion)
 162         if i + 1 < stages:
 163             h, w = skips[-1].shape[2:4]
 164             x = conv(_resize_nearest(x, h, w), params, f"{name}.upsamplers.0.conv", padding=1)
 165
 166     x = group_norm(x, params, "conv_norm_out", groups, eps, per_frame=per_frame)
 167     return conv(silu(x), params, "conv_out", padding=1).transpose(0, 4, 1, 2, 3)
```

The API takes flat upstream state names and the `model` mapping from the YAML. Use the converted weights' dtype for
the sample and audio. The result is the noise array. Internally, the port transposes to `(B,F,H,W,C)`. The down path
saves each skip after the corresponding attention and motion blocks and saves the downsample output too. The up path
pops in reverse order and uses the next skip's
spatial extent for nearest-neighbor resize. That is the pinned model's forced-size branch on odd lattices.

## Spatial and temporal blocks

📍 [`LatentSync:latentsync/models/resnet.py:11-18`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/models/resnet.py#L11-L18)
```python
  11     def forward(self, x):
  12         video_length = x.shape[2]
  13
  14         x = rearrange(x, "b c f h w -> (b f) c h w")
  15         x = super().forward(x)
  16         x = rearrange(x, "(b f) c h w -> b c f h w", f=video_length)
  17
  18         return x
```
📍 [`LatentSync:latentsync/models/resnet.py:22-29`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/models/resnet.py#L22-L29)
```python
  22     def forward(self, x):
  23         video_length = x.shape[2]
  24
  25         x = rearrange(x, "b c f h w -> (b f) c h w")
  26         x = super().forward(x)
  27         x = rearrange(x, "(b f) c h w -> b c f h w", f=video_length)
  28
  29         return x
```
📍 [`src/h3mlx/latentsync/layers.py:8-13`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/layers.py#L8-L13)
```python
   8 def conv(x, params, name, *, stride=1, padding=0):
   9     """InflatedConv3d applies a 2-D convolution independently to each frame."""
  10     b, f, h, w, c = x.shape
  11     weight, bias = params[name + ".weight"], params[name + ".bias"]
  12     y = mx.conv2d(x.reshape(b * f, h, w, c), weight, stride=stride, padding=padding) + bias
  13     return y.reshape(b, f, *y.shape[1:])
```
📍 [`src/h3mlx/latentsync/layers.py:16-23`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/layers.py#L16-L23)
```python
  16 def group_norm(x, params, name, groups, eps, *, per_frame):
  17     """GroupNorm uses the population variance; the inflated variant excludes F."""
  18     b, f, h, w, c = x.shape
  19     y = x.astype(mx.float32).reshape(b, f, h * w, groups, c // groups)
  20     axes = (2, 4) if per_frame else (1, 2, 4)
  21     y = y - y.mean(axis=axes, keepdims=True)
  22     y = (y * mx.rsqrt(mx.square(y).mean(axis=axes, keepdims=True) + eps)).reshape(x.shape)
  23     return (y * params[name + ".weight"] + params[name + ".bias"]).astype(x.dtype)
```
📍 [`LatentSync:latentsync/models/resnet.py:182-223`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/models/resnet.py#L182-L223)
```python
 182     def forward(self, input_tensor, temb):
 183         hidden_states = input_tensor
 184
 185         hidden_states = self.norm1(hidden_states)
 186         hidden_states = self.nonlinearity(hidden_states)
 187
 188         hidden_states = self.conv1(hidden_states)
 189
 190         if temb is not None:
 191             if temb.dim() == 2:
 192                 # input (1, 1280)
 193                 temb = self.time_emb_proj(self.nonlinearity(temb))
 194                 temb = temb[:, :, None, None, None]  # unsqueeze
 195             else:
 196                 # input (1, 1280, 16)
 197                 temb = temb.permute(0, 2, 1)
 198                 temb = self.time_emb_proj(self.nonlinearity(temb))
 199                 if self.double_len_linear is not None:
 200                     temb = self.double_len_linear(self.nonlinearity(temb))
 201                 temb = temb.permute(0, 2, 1)
 202                 temb = temb[:, :, :, None, None]
 203
 204         if temb is not None and self.time_embedding_norm == "default":
 205             hidden_states = hidden_states + temb
 206
 207         hidden_states = self.norm2(hidden_states)
 208
 209         if temb is not None and self.time_embedding_norm == "scale_shift":
 210             scale, shift = torch.chunk(temb, 2, dim=1)
 211             hidden_states = hidden_states * (1 + scale) + shift
 212
 213         hidden_states = self.nonlinearity(hidden_states)
 214
 215         hidden_states = self.dropout(hidden_states)
 216         hidden_states = self.conv2(hidden_states)
 217
 218         if self.conv_shortcut is not None:
 219             input_tensor = self.conv_shortcut(input_tensor)
 220
 221         output_tensor = (input_tensor + hidden_states) / self.output_scale_factor
 222
 223         return output_tensor
```
📍 [`src/h3mlx/latentsync/layers.py:34-48`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/layers.py#L34-L48)
```python
  34 def resnet(x, emb, params, name, groups, eps, *, per_frame, scale_shift=False, scale=1.0):
  35     """ResnetBlock3D with the scalar/per-batch timestep embedding used at inference."""
  36     y = group_norm(x, params, name + ".norm1", groups, eps, per_frame=per_frame)
  37     y = conv(silu(y), params, name + ".conv1", padding=1)
  38     temb = project(silu(emb), params, name + ".time_emb_proj")[:, None, None, None, :]
  39     if not scale_shift:
  40         y = y + temb
  41     y = group_norm(y, params, name + ".norm2", groups, eps, per_frame=per_frame)
  42     if scale_shift:
  43         gain, shift = mx.split(temb, 2, axis=-1)
  44         y = y * (1 + gain) + shift
  45     y = conv(silu(y), params, name + ".conv2", padding=1)
  46     if name + ".conv_shortcut.weight" in params:
  47         x = conv(x, params, name + ".conv_shortcut")
  48     return (x + y) / scale
```

Convolutions flatten frame and batch, then run MLX's 2-D convolution. The converted convolution weights are OHWI.
The released ResNet group norms include frames in their statistics. The optional inflated variant, and the norms
inside the spatial and temporal transformers, normalize frames separately. The normalized affine operation uses
float32 arithmetic before casting back. Convolution and its bias addition are separate MLX operations.

📍 [`LatentSync:latentsync/models/attention.py:174-199`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/models/attention.py#L174-L199)
```python
 174     def forward(
 175         self, hidden_states, encoder_hidden_states=None, timestep=None, attention_mask=None, video_length=None
 176     ):
 177         norm_hidden_states = (
 178             self.norm1(hidden_states, timestep) if self.use_ada_layer_norm else self.norm1(hidden_states)
 179         )
 180
 181         hidden_states = self.attn1(norm_hidden_states, attention_mask=attention_mask) + hidden_states
 182
 183         if self.attn2 is not None and encoder_hidden_states is not None:
 184             if encoder_hidden_states.dim() == 4:
 185                 encoder_hidden_states = rearrange(encoder_hidden_states, "b f s d -> (b f) s d")
 186             norm_hidden_states = (
 187                 self.norm2(hidden_states, timestep) if self.use_ada_layer_norm else self.norm2(hidden_states)
 188             )
 189             hidden_states = (
 190                 self.attn2(
 191                     norm_hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask
 192                 )
 193                 + hidden_states
 194             )
 195
 196         # Feed-forward
 197         hidden_states = self.ff(self.norm3(hidden_states)) + hidden_states
 198
 199         return hidden_states
```
📍 [`src/h3mlx/latentsync/layers.py:70-84`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/layers.py#L70-L84)
```python
  70 def spatial_transformer(x, audio, params, name, heads, groups):
  71     """Transformer3DModel keeps one sequence of H*W tokens per frame."""
  72     b, f, h, w, _ = x.shape
  73     y = group_norm(x, params, name + ".norm", groups, 1e-6, per_frame=True)
  74     use_linear = params[name + ".proj_in.weight"].ndim == 2
  75     projection = project if use_linear else conv
  76     y = projection(y, params, name + ".proj_in").reshape(b * f, h * w, -1)
  77     block = name + ".transformer_blocks.0"
  78     q = layer_norm(y, params, block + ".norm1")
  79     y = y + attend(q, q, params, block + ".attn1", heads)
  80     if audio is not None and block + ".attn2.to_q.weight" in params:
  81         q = layer_norm(y, params, block + ".norm2")
  82         y = y + attend(q, audio, params, block + ".attn2", heads)
  83     y = y + feed_forward(layer_norm(y, params, block + ".norm3"), params, block + ".ff")
  84     return x + projection(y.reshape(b, f, h, w, -1), params, name + ".proj_out")
```
📍 [`LatentSync:latentsync/models/motion_module.py:126-151`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/models/motion_module.py#L126-L151)
```python
 126     def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None):
 127         assert hidden_states.dim() == 5, f"Expected hidden_states to have ndim=5, but got ndim={hidden_states.dim()}."
 128         video_length = hidden_states.shape[2]
 129         hidden_states = rearrange(hidden_states, "b c f h w -> (b f) c h w")
 130
 131         batch, channel, height, weight = hidden_states.shape
 132         residual = hidden_states
 133
 134         hidden_states = self.norm(hidden_states)
 135         hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * weight, channel)
 136         hidden_states = self.proj_in(hidden_states)
 137
 138         # Transformer Blocks
 139         for block in self.transformer_blocks:
 140             hidden_states = block(
 141                 hidden_states, encoder_hidden_states=encoder_hidden_states, video_length=video_length
 142             )
 143
 144         # output
 145         hidden_states = self.proj_out(hidden_states)
 146         hidden_states = hidden_states.reshape(batch, height, weight, channel).permute(0, 3, 1, 2).contiguous()
 147
 148         output = hidden_states + residual
 149         output = rearrange(output, "(b f) c h w -> b c f h w", f=video_length)
 150
 151         return output
```
📍 [`src/h3mlx/latentsync/layers.py:87-109`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/layers.py#L87-L109)
```python
  87 def temporal_transformer(x, params, name, options):
  88     """VanillaTemporalModule's released Temporal_Self mode, one sequence of F tokens per location."""
  89     b, f, h, w, _ = x.shape
  90     heads = options.get("num_attention_heads", 8)
  91     block_types = options.get("attention_block_types", ("Temporal_Self", "Temporal_Self"))
  92     if any(block_type != "Temporal_Self" for block_type in block_types):
  93         raise ValueError("LatentSync 1.6 uses Temporal_Self motion attention")
  94     y = group_norm(x, params, name + ".norm", 32, 1e-6, per_frame=True)
  95     y = project(y, params, name + ".proj_in").transpose(0, 2, 3, 1, 4).reshape(b * h * w, f, -1)
  96     for i in range(options.get("num_transformer_block", 2)):
  97         block = f"{name}.transformer_blocks.{i}"
  98         for j in range(len(block_types)):
  99             layer = f"{block}.attention_blocks.{j}"
 100             q = layer_norm(y, params, f"{block}.norms.{j}")
 101             if options.get("temporal_position_encoding", False):
 102                 position = params[layer + ".pos_encoder.pe"]
 103                 if f > position.shape[1]:
 104                     raise ValueError(f"motion positional encoding supports {position.shape[1]} frames, got {f}")
 105                 q = q + position[:, :f]
 106             y = y + attend(q, q, params, layer, heads)
 107         y = y + feed_forward(layer_norm(y, params, block + ".ff_norm"), params, block + ".ff")
 108     y = project(y, params, name + ".proj_out").reshape(b, h, w, f, -1)
 109     return x + y.transpose(0, 3, 1, 2, 4)
```

Spatial self-attention is over `H*W` tokens for each frame. Its cross-attention uses that frame's audio sequence.
Motion attention uses `F` tokens at each spatial location. The port keeps the location-major layout across the temporal
blocks because the LayerNorm and GEGLU operate independently on each token. The positional encoding is loaded from the
checkpoint buffer. The release config enables the Vanilla motion module in the down and up paths and leaves it off in
the middle. Its positional buffer supports up to 24 frames. Tests include both that placement and a reduced model with
it enabled in the middle.

## Initial noise and DDIM

📍 [`LatentSync:latentsync/pipelines/lipsync_pipeline.py:177-191`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/pipelines/lipsync_pipeline.py#L177-L191)
```python
 177     def prepare_latents(self, num_frames, num_channels_latents, height, width, dtype, device, generator):
 178         shape = (
 179             1,
 180             num_channels_latents,
 181             1,
 182             height // self.vae_scale_factor,
 183             width // self.vae_scale_factor,
 184         )  # (b, c, f, h, w)
 185         rand_device = "cpu" if device.type == "mps" else device
 186         latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype).to(device)
 187         latents = latents.repeat(1, 1, num_frames, 1, 1)
 188
 189         # scale the initial noise by the standard deviation required by the scheduler
 190         latents = latents * self.scheduler.init_noise_sigma
 191         return latents
```
📍 [`src/h3mlx/latentsync/sampler.py:48-63`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/sampler.py#L48-L63)
```python
  48 def initial_latents(shape: tuple[int, int, int, int, int], generator, *, dtype=mx.float32) -> mx.array:
  49     """Draw one frame from the caller's torch CPU generator, then repeat it over F.
  50
  51     The independent per-frame noise used in training does not enter inference.
  52     The same generator can continue through the VAE posterior draws.
  53     """
  54     import torch
  55
  56     if len(shape) != 5 or any(size <= 0 for size in shape):
  57         raise ValueError(f"initial latents need positive (B, C, F, H, W), got {shape}")
  58     torch_dtype = {mx.float32: torch.float32, mx.float16: torch.float16, mx.bfloat16: torch.bfloat16}.get(dtype)
  59     if torch_dtype is None:
  60         raise ValueError(f"unsupported latent dtype {dtype}")
  61     b, c, f, h, w = shape
  62     noise = torch.randn((b, c, 1, h, w), dtype=torch_dtype, device="cpu", generator=generator)
  63     return mx.repeat(mx.array(noise.float().numpy()).astype(dtype), f, axis=2)
```
📍 [`src/h3mlx/latentsync/sampler.py:40-45`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/sampler.py#L40-L45)
```python
  40 def classifier_free_guidance(noise_prediction: mx.array, scale: float = 1.5) -> mx.array:
  41     """Combine the unconditional and audio-conditioned batch halves, in that order."""
  42     if noise_prediction.ndim == 0 or not noise_prediction.shape[0] or noise_prediction.shape[0] % 2:
  43         raise ValueError("guidance needs two equally sized prediction batches")
  44     null, audio = mx.split(noise_prediction, 2, axis=0)
  45     return null + times_scalar(audio - null, scale)
```
📍 [`src/h3mlx/latentsync/sampler.py:8-37`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/sampler.py#L8-L37)
```python
   8 class DDIM:
   9     """The released scaled-linear epsilon schedule, with eta=0 and no clipping."""
  10
  11     def __init__(self, steps: int = 20):
  12         import torch
  13
  14         if not 1 <= steps < 1000:
  15             raise ValueError("DDIM steps must be between 1 and 999 for the released offset of 1")
  16         stride = 1000 // steps
  17         self.timesteps = tuple(1 + stride * i for i in reversed(range(steps)))
  18         betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float32) ** 2
  19         alphas = torch.cumprod(1.0 - betas, dim=0)
  20         self._coefficients = {}
  21         for t in self.timesteps:
  22             current, previous = alphas[t], alphas[max(0, t - stride)]
  23             self._coefficients[t] = tuple(float(x.sqrt()) for x in (current, 1 - current, previous, 1 - previous))
  24
  25     def step(self, noise_prediction: mx.array, timestep: int, sample: mx.array) -> mx.array:
  26         """Take one DDIM step. The upstream scheduler's input scaling is the identity."""
  27         if noise_prediction.shape != sample.shape or noise_prediction.dtype != sample.dtype:
  28             raise ValueError("the DDIM noise prediction must match the sample shape and dtype")
  29         if timestep not in self._coefficients:
  30             raise ValueError(f"timestep {timestep} is not in the DDIM schedule")
  31         sqrt_alpha, sqrt_beta, prev_alpha, prev_beta = self._coefficients[timestep]
  32         # Torch rounds its 0-D float32 coefficients to the latent dtype for
  33         # multiply. The divisor is consumed in float32.
  34         residual = sample - noise_prediction * mx.array(sqrt_beta, dtype=sample.dtype)
  35         original = (residual.astype(mx.float32) / sqrt_alpha).astype(sample.dtype)
  36         return original * mx.array(prev_alpha, dtype=sample.dtype) + noise_prediction * mx.array(
  37             prev_beta, dtype=sample.dtype)
```

Inference draws one latent frame for the whole clip, repeats it, then slices the chunks. The shared-plus-independent
noise mixture is used in upstream training, outside this inference path. The caller can retain the Torch CPU generator
for VAE posterior draws. Exact CPU noise matching uses a CPU Torch oracle; a CUDA generator has its own random sequence.

DDIM takes the leading, offset-one grid. For 20 steps it starts at 951 and finishes at 1. `alphas_cumprod[0]` is the
final previous alpha, with epsilon prediction, no clipping and `eta=0`. On half types Torch rounds its scalar
tensor coefficients to the latent dtype for products and uses the float32 divisor. The port mirrors those points.
Guidance uses the released scale of 1.5 by default and keeps the subtraction, product, and sum in that order.

## Conversion and comparison

📍 [`src/h3mlx/latentsync/weights.py:35-61`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/weights.py#L35-L61)
```python
  35 def convert_state(state, expected_shapes: Mapping[str, tuple[int, ...]], *, dtype=mx.float32):
  36     """Match every upstream weight/buffer, keeping names and converting OIHW convolutions to OHWI."""
  37     import torch
  38
  39     if dtype not in (mx.float32, mx.float16, mx.bfloat16):
  40         raise ValueError(f"unsupported target weight dtype {dtype}")
  41     missing, extra = sorted(expected_shapes.keys() - state.keys()), sorted(state.keys() - expected_shapes.keys())
  42     if missing or extra:
  43         raise ValueError(f"UNet state keys differ: missing {missing[:8]}, unexpected {extra[:8]}")
  44     for name, shape in expected_shapes.items():
  45         tensor = state[name]
  46         if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
  47             raise ValueError(f"{name}: expected a strided tensor")
  48         if tuple(tensor.shape) != shape:
  49             raise ValueError(f"{name}: shape {tuple(tensor.shape)} does not match {shape}")
  50         if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
  51             raise ValueError(f"{name}: expected float32, float16 or bfloat16, got {tensor.dtype}")
  52
  53     out = {}
  54     for name, tensor in state.items():
  55         value = tensor.detach().cpu()
  56         if value.ndim == 4:  # all four-dimensional UNet state entries are Conv2d weights
  57             value = value.permute(0, 2, 3, 1)
  58         if value.dtype == torch.bfloat16:
  59             value = value.float()  # NumPy has no bfloat16, and the widening is exact
  60         out[name] = mx.array(value.contiguous().numpy()).astype(dtype)
  61     return out
```
📍 [`src/h3mlx/latentsync/weights.py:12-20`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/weights.py#L12-L20)
```python
  12 def normalize_model_config(config: Mapping) -> dict:
  13     """Match OmegaConf's numeric epsilon when PyYAML parsed '1e-5' as text."""
  14     result = dict(config)
  15     if "norm_eps" in result:
  16         eps = float(result["norm_eps"])
  17         if not isfinite(eps) or eps <= 0:
  18             raise ValueError(f"norm_eps must be positive and finite, got {eps}")
  19         result["norm_eps"] = eps
  20     return result
```
📍 [`scripts/convert_latentsync.py:27-53`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/scripts/convert_latentsync.py#L27-L53)
```python
  27 def reference_unet(root: Path, config_path: Path | None = None):
  28     """Build the original model on meta. No parameter storage is allocated."""
  29     root = root.resolve()
  30     if not (root / "latentsync/models/unet.py").is_file():
  31         raise FileNotFoundError(f"pinned LatentSync UNet sources not found in {root}; pass --reference")
  32     path = config_path or root / "configs/unet/stage2_512.yaml"
  33     config = normalize_model_config(yaml.safe_load(path.read_text())["model"])
  34     sys.path.insert(0, str(root))
  35     # Only the rank-zero logger is needed from the upstream training/IO helpers.
  36     key = "latentsync.utils.util"
  37     prior = sys.modules.get(key)
  38     util = ModuleType(key)
  39     util.zero_rank_log = lambda logger, message: logger.info(message)
  40     sys.modules[key] = util
  41     try:
  42         module = importlib.import_module("latentsync.models.unet")
  43         if Path(module.__file__).resolve() != root / "latentsync/models/unet.py":
  44             raise ValueError(f"imported {module.__file__} instead of the pinned LatentSync sources in {root}")
  45         with torch.device("meta"):
  46             model = module.UNet3DConditionModel(**config).eval()
  47     finally:
  48         sys.path.remove(str(root))
  49         if prior is None:
  50             del sys.modules[key]
  51         else:
  52             sys.modules[key] = prior
  53     return model, config
```

The converter constructs the pinned model on Torch's meta device, validates exact key coverage and the original
shapes and floating dtypes, and saves the model mapping and checkpoint SHA-256 as safetensors metadata. It uses
PyTorch's restricted tensor loader. `load_converted(path)` opens the MLX arrays lazily and returns `(params, config)`.
The released schema has 1,246 tensors including buffers, checked against the pinned configuration before conversion.
The stage-2 YAML writes `norm_eps: 1e-5`. PyYAML can read that exponent as text. The converter normalizes it before
building the Torch oracle, and the reader applies the same normalization to files with earlier metadata.

The tests import the pinned LatentSync model files as the oracle, with the project's diffusers test dependency; only an
unused rank-zero logger import is stubbed out. `test_latentsync_unet.py` checks both normalization reductions, full
forwards on even and odd lattices, both audio layouts and a four-stage FP16 forward. `test_latentsync_sampler.py`
compares diffusers' DDIM outputs, guidance and CPU initial noise. The converter and the checker below were also run as a
pair on a tiny checkpoint: the round trip measured `2.02e-6` relative L2 in float32 on a two-frame latent input.

```sh
uv run python scripts/convert_latentsync.py "$LATENTSYNC_CHECKPOINT" "$LATENTSYNC_MLX_WEIGHTS" --reference "$LATENTSYNC_REFERENCE"
uv run python scripts/check_latentsync_unet.py "$LATENTSYNC_CHECKPOINT" "$LATENTSYNC_MLX_WEIGHTS" --reference "$LATENTSYNC_REFERENCE"
uv run python scripts/bench_latentsync_unet.py "$LATENTSYNC_MLX_WEIGHTS"
```

`LATENTSYNC_REFERENCE` is the pinned source checkout or the source fixture directory. The comparison starts with
float32 weights and a 2×16×16 latent grid. It reports numerical error and both runtimes and exits nonzero if the
relative L2 exceeds `0.002`.

On an M3 Ultra, the released checkpoint converted to float32 with all 1,246 tensors. At timestep 951, output shape
`(1,4,2,16,16)` with 10 synthetic audio tokens per frame, the Torch vs MLX comparison measured `6.03e-7` relative L2
and `3.10e-6` max absolute difference.
This one-call check took 0.568 s in Torch and 0.716 s in MLX including lazy loading. These reduced-grid timings
are for the parity check. `scripts/bench_latentsync_unet.py` measures the 64×64 latent grid, 16 frames, two CFG
batch items and 50 audio tokens per frame, with separate cold and warm timings.

The full-size benchmark on an M3 Ultra ran one cold and one warm call per dtype.

| Converted weights | Cold time | Warm time | Peak MLX allocation, cold / warm |
| --- | ---: | ---: | ---: |
| FP32 | 4.274 s | 3.280 s | 24.75 / 25.13 GB |
| BF16 | 3.579 s | 2.824 s | 12.52 / 12.56 GB |

BF16 reduced the measured warm time by 14% and used about half the peak allocation. At 20 steps, the FP32 warm
timing projects to about 66 s of UNet work per full 16-frame chunk. This estimate excludes VAE, audio, face alignment
and video I/O. The BF16 measurement is a timing result. Lip-sync quality in BF16 still needs a paired clip check.


## The VAE

LatentSync paints in the latent space of `stabilityai/sd-vae-ft-mse` and decodes back to the face crop. The
pipeline's three uses of it are the same formula.

📍 [`LatentSync:latentsync/pipelines/lipsync_pipeline.py:140-144`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/pipelines/lipsync_pipeline.py#L140-L144)
```python
 140     def decode_latents(self, latents):
 141         latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
 142         latents = rearrange(latents, "b c f h w -> (b f) c h w")
 143         decoded_latents = self.vae.decode(latents).sample
 144         return decoded_latents
```
📍 [`LatentSync:latentsync/pipelines/lipsync_pipeline.py:193-220`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/pipelines/lipsync_pipeline.py#L193-L220)
```python
 193     def prepare_mask_latents(
 194         self, mask, masked_image, height, width, dtype, device, generator, do_classifier_free_guidance
 195     ):
 196         # resize the mask to latents shape as we concatenate the mask to the latents
 197         # we do that before converting to dtype to avoid breaking in case we're using cpu_offload
 198         # and half precision
 199         mask = torch.nn.functional.interpolate(
 200             mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)
 201         )
 202         masked_image = masked_image.to(device=device, dtype=dtype)
 203
 204         # encode the mask image into latents space so we can concatenate it to the latents
 205         masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(generator=generator)
 206         masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
 207
 208         # aligning device to prevent device errors when concating it with the latent model input
 209         masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)
 210         mask = mask.to(device=device, dtype=dtype)
 211
 212         # assume batch size = 1
 213         mask = rearrange(mask, "f c h w -> 1 c f h w")
 214         masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")
 215
 216         mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask
 217         masked_image_latents = (
 218             torch.cat([masked_image_latents] * 2) if do_classifier_free_guidance else masked_image_latents
 219         )
 220         return mask, masked_image_latents
```
📍 [`LatentSync:latentsync/pipelines/lipsync_pipeline.py:222-229`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/pipelines/lipsync_pipeline.py#L222-L229)
```python
 222     def prepare_image_latents(self, images, device, dtype, generator, do_classifier_free_guidance):
 223         images = images.to(device=device, dtype=dtype)
 224         image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)
 225         image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
 226         image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")
 227         image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents
 228
 229         return image_latents
```

After encoding, the pipeline samples the posterior and computes `(sample - shift_factor) * scaling_factor`. Decode
undoes that, `z / scaling_factor + shift_factor`, and calls `decode`. The mask is resized to the latent grid and
concatenated with the encoded masked and reference images. `vae_scale_factor` is 8, so a 512 crop is a 64 latent.

📍 [`src/h3mlx/latentsync/vae.py:145-151`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/vae.py#L145-L151)
```python
 145 def encode(x: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> tuple[mx.array, mx.array]:
 146     """`(mean, logvar)` of `AutoencoderKL.encode`, logvar clamped to [-30, 20]. `x` is NCHW."""
 147     moments = _encoder(x, params, channels, layers, groups)
 148     if "quant_conv.weight" in params:
 149         moments = _conv2d(moments, params["quant_conv.weight"], params["quant_conv.bias"])
 150     mean, logvar = mx.split(moments, 2, axis=1)
 151     return mean, mx.clip(logvar, -30.0, 20.0)
```
📍 [`src/h3mlx/latentsync/vae.py:154-158`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/vae.py#L154-L158)
```python
 154 def decode(z: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> mx.array:
 155     """`AutoencoderKL.decode(...).sample`. `z` is the unscaled latent, NCHW."""
 156     if "post_quant_conv.weight" in params:
 157         z = _conv2d(z, params["post_quant_conv.weight"], params["post_quant_conv.bias"])
 158     return _decoder(z, params, channels, layers, groups)
```
📍 [`src/h3mlx/latentsync/vae.py:161-163`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/vae.py#L161-L163)
```python
 161 def scale_latents(z: mx.array, scaling_factor: float, shift_factor: float) -> mx.array:
 162     """The pipeline's encode-side scaling: `(z - shift_factor) * scaling_factor`."""
 163     return (z - shift_factor) * scaling_factor
```
📍 [`src/h3mlx/latentsync/vae.py:166-168`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/vae.py#L166-L168)
```python
 166 def unscale_latents(z: mx.array, scaling_factor: float, shift_factor: float) -> mx.array:
 167     """The pipeline's decode-side scaling: `z / scaling_factor + shift_factor`."""
 168     return z / scaling_factor + shift_factor
```

The port is diffusers' `AutoencoderKL` for this config: the down and up resnets, the stride-2 downsample with one
zero on the right and the bottom, nearest ×2 then a 3×3, the 1×1 quant convolutions, and the mid-block
self-attention. That attention is one head (the head dim is the channel count), group norm, a float32 softmax, and
a residual. Log-variance is clamped to [-30, 20], as `DiagonalGaussianDistribution` does. The Hub revision of
`sd-vae-ft-mse` is `SD_VAE_FT_MSE_REVISION` (`31f26fdeee1355a5c34592e401dd41e45d25a493`). The weights are not in
this repo.

`test_encode_matches_the_distribution_and_the_pipeline_scaling` and `test_decode_matches_after_unscaling` build a tiny
`AutoencoderKL` (two levels, 4 then 8 channels, group norm of 2) with the mid attention off and on, copy its weights,
and compare mean, clamped log-variance, the scaled latent, and the decode, at 1e-4. On the real weights,
`scripts/latentsync_vae_check.py` encodes and decodes one 64×64 float32 image with Torch on CPU and MLX on its default
device. One run of that script printed a max abs decode error of 2.162e-05.

## Whisper and the audio windows

The conditioner is Whisper-tiny's audio encoder, not the decoder. `Audio2Feature`, which LatentSync adapted from
MuseTalk, then cuts a window out of that feature for each video frame.

📍 [`LatentSync:latentsync/whisper/whisper/model.py:143-171`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/whisper/whisper/model.py#L143-L171)
```python
 143     def forward(self, x: Tensor, include_embeddings: bool = False):
 144         """
 145         x : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
 146             the mel spectrogram of the audio
 147         include_embeddings: bool
 148             whether to include intermediate steps in the output
 149         """
 150         x = F.gelu(self.conv1(x))
 151         x = F.gelu(self.conv2(x))
 152         x = x.permute(0, 2, 1)
 153
 154         assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
 155         x = (x + self.positional_embedding).to(x.dtype)
 156
 157         if include_embeddings:
 158             embeddings = [x.cpu().detach().numpy()]
 159
 160         for block in self.blocks:
 161             x = block(x)
 162             if include_embeddings:
 163                 embeddings.append(x.cpu().detach().numpy())
 164
 165         x = self.ln_post(x)
 166
 167         if include_embeddings:
 168             embeddings = np.stack(embeddings, axis=1)
 169             return x, embeddings
 170         else:
 171             return x
```
📍 [`LatentSync:latentsync/whisper/audio2feature.py:27-52`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/whisper/audio2feature.py#L27-L52)
```python
  27     def get_sliced_feature(self, feature_array, vid_idx, fps=25):
  28         """
  29         Get sliced features based on a given index
  30         :param feature_array:
  31         :param start_idx: the start index of the feature
  32         :param audio_feat_length:
  33         :return:
  34         """
  35         length = len(feature_array)
  36         selected_feature = []
  37         selected_idx = []
  38
  39         center_idx = int(vid_idx * 50 / fps)
  40         left_idx = center_idx - self.audio_feat_length[0] * 2
  41         right_idx = center_idx + (self.audio_feat_length[1] + 1) * 2
  42
  43         for idx in range(left_idx, right_idx):
  44             idx = max(0, idx)
  45             idx = min(length - 1, idx)
  46             x = feature_array[idx]
  47             selected_feature.append(x)
  48             selected_idx.append(idx)
  49
  50         selected_feature = torch.cat(selected_feature, dim=0)
  51         selected_feature = selected_feature.reshape(-1, self.embedding_dim)  # 50*384
  52         return selected_feature, selected_idx
```
📍 [`LatentSync:latentsync/whisper/audio2feature.py:88-103`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/whisper/audio2feature.py#L88-L103)
```python
  88     def feature2chunks(self, feature_array, fps):
  89         whisper_chunks = []
  90         whisper_idx_multiplier = 50.0 / fps
  91         i = 0
  92         print(f"video in {fps} FPS, audio idx in 50FPS")
  93
  94         while True:
  95             start_idx = int(i * whisper_idx_multiplier)
  96             selected_feature, selected_idx = self.get_sliced_feature(feature_array=feature_array, vid_idx=i, fps=fps)
  97             # print(f"i:{i},selected_idx {selected_idx}")
  98             whisper_chunks.append(selected_feature)
  99             i += 1
 100             if start_idx > len(feature_array):
 101                 break
 102
 103         return whisper_chunks
```
📍 [`LatentSync:latentsync/whisper/audio2feature.py:142-148`](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/latentsync/whisper/audio2feature.py#L142-L148)
```python
 142     def crop_overlap_audio_window(self, audio_feat, start_index):
 143         selected_feature_list = []
 144         for i in range(start_index, start_index + self.num_frames):
 145             selected_feature, selected_idx = self.get_sliced_feature(feature_array=audio_feat, vid_idx=i, fps=25)
 146             selected_feature_list.append(selected_feature)
 147         mel_overlap = torch.stack(selected_feature_list)
 148         return mel_overlap
```

The encoder applies two convolutions (the second at stride 2), GELU, sinusoidal positions and four residual blocks of
width 384. Conditioning keeps the residual stream before the final layer norm: the embedding and each block's output,
five states for every 20 ms step. A frame at `vid_idx` reads ten steps, the half-open interval `[center - 4, center +
6)` at 50 Hz with `center = int(vid_idx * 50 / fps)`, clamped to the feature. Ten steps times five states gives the
frame's 50 tokens of width 384. The released `audio_feat_length` of `[2, 2]` sets that window: two frames before and two
after at 25 fps, two steps per frame, plus the frame's own. Inference uses `feature2chunks`, which walks frames until
the center passes the end. `crop_overlap_audio_window` is the training path: it stacks `num_frames` of those windows
from a start index.

📍 [`src/h3mlx/latentsync/audio.py:91-97`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/audio.py#L91-L97)
```python
  91 def encoder_embeddings(mel: mx.array, params: dict, n_head: int, n_layer: int) -> np.ndarray:
  92     """The residual stream `include_embeddings=True` returns: conv output, then each block, stacked on axis 1.
  93
  94     The post layer-norm is not in the stack. Shape (batch, n_layer + 1, time, width).
  95     """
  96     _, stacked = _encode(mel, params, n_head, n_layer, include_embeddings=True)
  97     return stacked
```
📍 [`src/h3mlx/latentsync/audio.py:158-160`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/audio.py#L158-L160)
```python
 158 def feature_chunks(feature: np.ndarray, fps: float, feat_length=(2, 2), dim=None) -> list[np.ndarray]:
 159     dim = feature.shape[-1] if dim is None else dim
 160     return [_window(feature, i, fps, feat_length, dim)[0] for i in range(window_count(len(feature), fps))]
```

The encoder matches a tiny random `AudioEncoder` (8 mels, context 8, width 16, 2 heads, 1 layer) at 1e-4
(`test_whisper_encoder_matches_a_tiny_random_model`). The windows are indexing, so
`test_audio_windows_match_audio2feature` compares them to `Audio2Feature` exactly, on a random feature array. Both
oracle modules, the Whisper copy LatentSync vendors and its `Audio2Feature`, are fetched by
`scripts/fetch_test_fixtures.py` into `tests/data/release/latentsync/` at `a229c394`; both tests skip without them. The
checkpoint `whisper/tiny.pt` comes with the weights at `c42c7e6c` and isn't fetched here.

## Faces, the aligner, and the mouth mask

The runtime extra supplies InsightFace and ONNX Runtime. The CPU detector uses a 512-pixel detection size
and selects the largest face passing the confidence, integer box size and aspect filters. It averages the two
brows and the nose from the 106 landmarks. A similarity fit maps the rounded centers onto the three template
points. The translation carries 20% of the previous nose residual and 80% of the current one.

📍 [`src/h3mlx/latentsync/faces.py:105-122`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/faces.py#L105-L122)
```python
 105 def choose_face(faces, width: int, height: int, threshold: float = 0.5):
 106     """The original detector's filters, then `face_box`. `faces` have bbox, det_score, landmark_2d_106."""
 107     best = None
 108     best_size = 0
 109     for face in faces:
 110         bbox = np.asarray(face.bbox).astype(np.int_)
 111         w = float(bbox[2] - bbox[0])
 112         h = float(bbox[3] - bbox[1])
 113         if w < 50 or h < 80 or w / h > 1.5 or w / h < 0.2 or float(face.det_score) < threshold:
 114             continue
 115         if w * h > best_size:
 116             best = face
 117             best_size = w * h
 118     if best is None:
 119         return None, None
 120     landmarks = np.round(np.asarray(best.landmark_2d_106)).astype(np.int_)
 121     box = tuple(int(v) for v in np.asarray(best.bbox))
 122     return face_box(landmarks, width, height, bbox=box), landmarks
```
📍 [`src/h3mlx/latentsync/faces.py:21-27`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/faces.py#L21-L27)
```python
  21 def three_points(landmarks_106: np.ndarray) -> np.ndarray:
  22     """Left eyebrow, right eyebrow, nose. Rounded, shape (3, 2)."""
  23     lmk = np.asarray(landmarks_106)
  24     left = np.mean(lmk[[43, 48, 49, 51, 50]], axis=0)
  25     right = np.mean(lmk[101:106], axis=0)
  26     nose = np.mean(lmk[[74, 77, 83, 86]], axis=0)
  27     return np.round(np.stack([left, right, nose], axis=0))
```

The fit is this port's own closed form, not a translation of upstream's SVD. With the three source points and the three
template points each centered, let `dot` be the sum of their dot products and `cross` the sum of their 2-D cross
products. A rotation through θ scores `dot·cos θ + cross·sin θ`, which is largest at θ = `atan2(cross, dot)`. That angle
is always a proper rotation, never a reflection. The scale is the ratio of the two centered spreads. Upstream measures
the nose residual in units of `torch.std` over the six centered coordinates, which divides by 5 (N − 1); the port uses
the same units. `test_affine_matches_alignrestore_including_the_carried_bias` compares the matrix and the carried bias
with the pinned CPU aligner.

📍 [`src/h3mlx/latentsync/faces.py:62-94`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/faces.py#L62-L94)
```python
  62 def affine_from_points(landmarks3: np.ndarray, resolution: int, smooth: bool = True,
  63                        p_bias: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
  64     """Fit a proper planar rotation and the template/source spread ratio to the two brows and nose."""
  65     source = np.asarray(landmarks3, dtype=np.float64)
  66     target = face_template(resolution).astype(np.float64)
  67     source_center = source.mean(axis=0)
  68     target_center = target.mean(axis=0)
  69     src = source - source_center
  70     dst = target - target_center
  71     source_radius = np.linalg.norm(src)
  72     target_radius = np.linalg.norm(dst)
  73     if source_radius == 0 or target_radius == 0:
  74         raise ValueError("a similarity fit needs landmarks with nonzero spread")
  75
  76     # A rotation through theta maximizes dot*cos(theta) + cross*sin(theta).
  77     # Parameterizing by angle excludes reflections, even if the input landmarks are mirrored.
  78     dot = np.sum(src * dst)
  79     cross = np.sum(src[:, 0] * dst[:, 1] - src[:, 1] * dst[:, 0])
  80     angle = np.arctan2(cross, dot)
  81     c, s = np.cos(angle), np.sin(angle)
  82     linear = (target_radius / source_radius) * np.array([[c, -s], [s, c]])
  83     offset = target_center - linear @ source_center
  84
  85     if smooth:
  86         # Each normalized nose coordinate is measured in sample standard deviations
  87         # across the six centered scalar coordinates (five degrees of freedom).
  88         nose_delta = np.sqrt(src.size - 1) * (dst[2] / target_radius - src[2] / source_radius)
  89         if p_bias is not None:
  90             nose_delta += 0.2 * (np.asarray(p_bias, dtype=np.float64) - nose_delta)
  91         p_bias = nose_delta.astype(np.float32)
  92         offset += p_bias
  93     matrix = np.column_stack((linear, offset)).astype(np.float32)
  94     return matrix, None if p_bias is None else np.asarray(p_bias, dtype=np.float32)
```

The forward warp uses float32 bilinear sampling, a gray border, uint8 truncation and a square Lanczos resize.
The fixed mask is white over the pixels to retain. For restoration, the composited crop is resized with
antialiased bicubic interpolation and inverse-warped in normalized space. The result is clamped to the pixel
range and blended into the original with an eroded, feathered mask. Tests compare fractional warps and
over-range synthetic pixels directly with the pinned processor, using generated landmarks.

📍 [`src/h3mlx/latentsync/faces.py:193-199`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/faces.py#L193-L199)
```python
 193 def mouth_mask(resolution: int) -> np.ndarray:
 194     """The fixed mouth mask as a (3, resolution, resolution) float32 image in 0..1, RGB."""
 195     image = cv2.imread(str(_MASK))
 196     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
 197     image = cv2.resize(image, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4)
 198     chw = np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))
 199     return chw
```

## Video, audio, and the 16-frame loop

The first video stream is transcoded at 25 fps and CRF 18, then decoded in RGB at its display dimensions.
Whisper reads signed 16-bit mono PCM at 16 kHz, normalized to float32. Each feature window produces one output
frame, including the repeated windows at the end. Shorter audio trims the video before face detection. Longer
audio reuses the source frames, crops and transforms in alternating forward and reverse order.

📍 [`src/h3mlx/latentsync/io.py:53-58`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/io.py#L53-L58)
```python
  53 def read_video(path: str) -> np.ndarray:
  54     """Transcode the first video stream at 25 fps/CRF 18, then decode its display geometry."""
  55     with tempfile.TemporaryDirectory() as directory:
  56         clip = Path(directory) / "video.mp4"
  57         _ffmpeg("-i", path, "-map", "0:v:0", "-an", "-r", FPS, "-c:v", "libx264", "-crf", 18, clip)
  58         return read_native_video(str(clip))
```
📍 [`src/h3mlx/latentsync/io.py:61-64`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/io.py#L61-L64)
```python
  61 def read_audio(path: str) -> np.ndarray:
  62     """Whisper file conditioning: signed 16-bit PCM at 16 kHz mono, normalized to float32."""
  63     raw = _ffmpeg("-i", path, "-vn", "-ac", 1, "-ar", AUDIO_RATE, "-f", "s16le", "-")
  64     return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
```

The default sampler takes 20 DDIM steps with guidance 1.5 and DeepCache off. One spatial noise frame is drawn
for the entire clip. Each chunk of up to 16 frames draws two batches of posterior noise, first masked, then
reference. The VAE evaluates one image at a time using the corresponding draw. Guidance stacks silent then
conditioned audio. The denoiser receives noisy latents, the mask, masked-image latents and reference latents.

📍 [`src/h3mlx/latentsync/pipeline.py:130-141`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/pipeline.py#L130-L141)
```python
 130 def sync_chunk_latents(noisy: mx.array, unet, audio: mx.array, mask: mx.array, masked: mx.array,
 131                        reference: mx.array, steps: int, guidance: float, log=None) -> mx.array:
 132     """One chunk from already-encoded latents. Arrays are (1, C, F, H, W) except audio (F, tokens, dim)."""
 133     guided = guidance > 1.0
 134     context = mx.concatenate([mask, masked, reference], axis=1)
 135     if guided:
 136         context = mx.concatenate([context, context], axis=0)
 137         null = mx.zeros_like(audio)
 138         audio_batch = mx.stack([null, audio])
 139     else:
 140         audio_batch = audio[None]
 141     return denoise_chunk(noisy, unet, audio_batch, context, steps, guidance, log)
```
📍 [`src/h3mlx/latentsync/pipeline.py:42-48`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/latentsync/pipeline.py#L42-L48)
```python
  42 def paste_mouth(decoded: np.ndarray, pixels: np.ndarray, mouth: np.ndarray) -> np.ndarray:
  43     """Put the decoded mouth back. `mouth` is 1 on the mouth, matching `1 - mask` in the original call.
  44
  45     The original passes `1 - masks` into `paste_surrounding_pixels_back`, which computes
  46     `decoded * argument + pixels * (1 - argument)`.
  47     """
  48     return decoded * mouth + pixels * (1.0 - mouth)
```

The port encodes every rendered frame at CRF 13, then muxes at CRF 18 with one AAC track, mono at 16 kHz,
trimmed to the output frame duration. Short audio leaves the remaining generated video frames intact.

## Run a clip

Run the following commands from the h3mlx repository with ffmpeg and ffprobe on your path. Supply the input
video and replacement audio in `VIDEO` and `AUDIO`, and set `PORT_OUT` and `REFERENCE_OUT` to separate output
files. `WEIGHTS` contains one converted UNet safetensors file and `whisper/tiny.pt` from the pinned release.

```sh
uv sync --frozen --no-dev --extra latentsync
uv run --no-sync python scripts/latentsync_setup.py buffalo
uv run --no-sync python scripts/run_latentsync.py --video "$VIDEO" --audio "$AUDIO" --out "$PORT_OUT" --weights-dir "$WEIGHTS"
```

Add `--plan-only` to inspect frame count, chunks and files before loading any model. The real run fetches
the pinned SD VAE and defaults to float32. The detector pack's SHA-256 is
`80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f`.

For the CPU reference, set `REF` to the pinned upstream checkout, `REF_ENV` to a separate Python 3.11
environment location and `CHECKPOINT` to the original UNet checkpoint. The wrapper runs upstream inference
in a temporary working directory. Its aligner uses float32. CPU random draws and arithmetic differ from CUDA
fp16. If decord is unavailable, ffmpeg decodes the mux audio. Whisper still performs its own file decode.
Upstream loads its face detector from `$REF/checkpoints/auxiliary`, so put the checked pack there first; otherwise
InsightFace downloads an unchecked copy into the checkout.

```sh
uv run --no-sync python scripts/latentsync_setup.py buffalo --root "$REF/checkpoints/auxiliary"
uv run --no-sync python scripts/latentsync_upstream_venv.py --ref "$REF" --venv "$REF_ENV"
"$REF_ENV/bin/python" scripts/latentsync_upstream.py --ref "$REF" --video "$VIDEO" --audio "$AUDIO" --out "$REFERENCE_OUT" --checkpoint "$CHECKPOINT" --whisper "$WEIGHTS/whisper/tiny.pt"
uv run --no-sync python scripts/latentsync_compare.py --source "$VIDEO" --port "$PORT_OUT" --upstream "$REFERENCE_OUT"
```

The comparison requires matching frame counts and display dimensions. It uses the source video's alignment
and per-frame inverse transform to place the mouth mask, then measures PSNR over the mouth and its full-frame
complement. A perfect match scores infinity. An empty region raises an error.

## Measured on the released weights

On an M3 Ultra, one 4-second clip at 1024×576 sung to its own vocal: 102 frames once matched to the audio's length,
float32, 20 steps, guidance 1.5, seed 1247.

- **The port** took 8 minutes 11 seconds, with an MLX peak of 25.5 GB and a process RSS of 7.3 GB.
- **ByteDance's pipeline** ran on the same clip and seed through `scripts/latentsync_upstream.py`, on CPU in float32,
  in 1 hour 59 minutes. Two runs of it a day apart wrote byte-identical files.
- **`scripts/latentsync_compare.py`** scores the port against it at a mean PSNR of 37.5 dB over the mouth (35.1 to 39.3
  dB per frame) and 41.7 dB outside it, on this clip. Outside the mouth both outputs are the source frame plus each
  pipeline's resampled, blended face crop, re-encoded; no encode-only control was run, so how much of the difference
  outside the mouth comes from the encoding is not measured. In mouth crops of the three lowest-scoring frames (24, 46
  and 56) the two outputs show the same mouth shapes and teeth. The difference is fine texture at the lip and beard
  edges: a mean absolute difference of 2.7 to 2.9 levels out of 255 over the crop.

## What is not established

- How close the port is to ByteDance's pipeline on CUDA in float16, its default there. The reference here is CPU
  float32, whose random draws and arithmetic differ.
- Lip-sync quality in bfloat16 or float16. Those modes run end to end on tiny models; they haven't been compared on
  the released weights.
- Any measure of lip-sync quality itself, such as a SyncNet score, beyond matching the original.