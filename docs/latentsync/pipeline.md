<!--
rendered_from: pipeline.md.j2
rendered_at: 2026-11-27T09:53:16Z
branch: main
commit: 4fbf980
commit_message: feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync
-->

---

<sub>Last updated: 2026-11-27 | branch: main | commit: 4fbf980 (feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync)</sub>

---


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