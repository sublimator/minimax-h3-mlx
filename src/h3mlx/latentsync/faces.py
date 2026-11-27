"""Face selection, three-point similarity alignment and inverse compositing."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

# The 106-point subset the original uses to size the box. Same order as face_detector.py.
LMK_ADAPT_ORIGIN_ORDER = np.array(
    [1, 10, 12, 14, 16, 3, 5, 7, 0, 23, 21, 19, 32, 30, 28, 26, 17,
     43, 48, 49, 51, 50, 102, 103, 104, 105, 101, 73, 74, 86],
    dtype=np.intp,
)

_MASK = Path(__file__).with_name("mask.png")


def three_points(landmarks_106: np.ndarray) -> np.ndarray:
    """Left eyebrow, right eyebrow, nose. Rounded, shape (3, 2)."""
    lmk = np.asarray(landmarks_106)
    left = np.mean(lmk[[43, 48, 49, 51, 50]], axis=0)
    right = np.mean(lmk[101:106], axis=0)
    nose = np.mean(lmk[[74, 77, 83, 86]], axis=0)
    return np.round(np.stack([left, right, nose], axis=0))


def face_box(landmarks_106: np.ndarray, width: int, height: int,
             bbox: tuple[int, int, int, int] | None = None) -> tuple[int, int, int, int] | None:
    """The crop box around one 106-point face, or None when the landmarks do not span a box.

    This is the geometry after a face has already passed the detector's size and score filters.
    """
    lmk = np.round(np.asarray(landmarks_106)).astype(np.int_)
    half = np.mean(np.stack([lmk[74], lmk[73]], axis=0), axis=0)
    sub = lmk[LMK_ADAPT_ORIGIN_ORDER]
    dist = np.max(sub[:, 1]) - half[1]
    upper = half[1] - dist
    x1 = int(np.min(sub[:, 0]))
    y1 = int(upper)
    x2 = int(np.max(sub[:, 0]))
    y2 = int(np.max(sub[:, 1]))
    if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
        if bbox is None:
            return None
        x1, y1, x2, y2 = (int(v) for v in bbox)
    y2 += int((x2 - x1) * 0.1)
    x1 -= int((x2 - x1) * 0.05)
    x2 += int((x2 - x1) * 0.05)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def face_template(resolution: int) -> np.ndarray:
    """The three template points `AlignRestore` builds for `align_points=3`."""
    ratio = resolution / 256 * 2.8
    template = np.array([[17, 20], [58, 20], [37.5, 40]], dtype=np.float32)
    return template * np.float32(ratio)


def affine_from_points(landmarks3: np.ndarray, resolution: int, smooth: bool = True,
                       p_bias: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit a proper planar rotation and the template/source spread ratio to the two brows and nose."""
    source = np.asarray(landmarks3, dtype=np.float64)
    target = face_template(resolution).astype(np.float64)
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    src = source - source_center
    dst = target - target_center
    source_radius = np.linalg.norm(src)
    target_radius = np.linalg.norm(dst)
    if source_radius == 0 or target_radius == 0:
        raise ValueError("a similarity fit needs landmarks with nonzero spread")

    # A rotation through theta maximizes dot*cos(theta) + cross*sin(theta).
    # Parameterizing by angle excludes reflections, even if the input landmarks are mirrored.
    dot = np.sum(src * dst)
    cross = np.sum(src[:, 0] * dst[:, 1] - src[:, 1] * dst[:, 0])
    angle = np.arctan2(cross, dot)
    c, s = np.cos(angle), np.sin(angle)
    linear = (target_radius / source_radius) * np.array([[c, -s], [s, c]])
    offset = target_center - linear @ source_center

    if smooth:
        # Each normalized nose coordinate is measured in sample standard deviations
        # across the six centered scalar coordinates (five degrees of freedom).
        nose_delta = np.sqrt(src.size - 1) * (dst[2] / target_radius - src[2] / source_radius)
        if p_bias is not None:
            nose_delta += 0.2 * (np.asarray(p_bias, dtype=np.float64) - nose_delta)
        p_bias = nose_delta.astype(np.float32)
        offset += p_bias
    matrix = np.column_stack((linear, offset)).astype(np.float32)
    return matrix, None if p_bias is None else np.asarray(p_bias, dtype=np.float32)


# InsightFace 0.7.3, the release LatentSync pins. The buffalo_l pack is downloaded into the user cache
# (~/.insightface/models/buffalo_l), never into this repo.
INSIGHTFACE_VERSION = "0.7.3"
BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
BUFFALO_L_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
DETECT_SIZE = 512


def choose_face(faces, width: int, height: int, threshold: float = 0.5):
    """The original detector's filters, then `face_box`. `faces` have bbox, det_score, landmark_2d_106."""
    best = None
    best_size = 0
    for face in faces:
        bbox = np.asarray(face.bbox).astype(np.int_)
        w = float(bbox[2] - bbox[0])
        h = float(bbox[3] - bbox[1])
        if w < 50 or h < 80 or w / h > 1.5 or w / h < 0.2 or float(face.det_score) < threshold:
            continue
        if w * h > best_size:
            best = face
            best_size = w * h
    if best is None:
        return None, None
    landmarks = np.round(np.asarray(best.landmark_2d_106)).astype(np.int_)
    box = tuple(int(v) for v in np.asarray(best.bbox))
    return face_box(landmarks, width, height, bbox=box), landmarks


class FaceDetector:
    """InsightFace on CPU. Import fails with a clear error when the `latentsync` extra is not installed."""

    def __init__(self, root: str | None = None):
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise ImportError("face detection needs the latentsync extra: insightface==0.7.3 and onnxruntime") from exc
        self.app = FaceAnalysis(
            allowed_modules=["detection", "landmark_2d_106"],
            root=os.path.expanduser(root or os.environ.get("INSIGHTFACE_HOME", "~/.insightface")),
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(DETECT_SIZE, DETECT_SIZE))

    def __call__(self, frame: np.ndarray, threshold: float = 0.5):
        height, width = frame.shape[:2]
        return choose_face(self.app.get(frame), width, height, threshold)


def crop_size(resolution: int) -> tuple[int, int]:
    """`(width, height)` of the warp, before the resize to `resolution`. Kornia is given this swapped."""
    ratio = resolution / 256 * 2.8
    return int(75 * ratio), int(100 * ratio)


def warp_face(image: np.ndarray, landmarks3: np.ndarray, resolution: int,
              p_bias: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`align_warp_face` then the Lanczos resize to `resolution`. Returns the face, the matrix, and the bias."""
    matrix, bias = affine_from_points(landmarks3, resolution, True, p_bias)
    width, height = crop_size(resolution)
    import torch
    from kornia.geometry.transform import warp_affine

    pixels = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float()
    crop = warp_affine(pixels, torch.from_numpy(matrix)[None], (height, width),
                       padding_mode="fill", fill_value=torch.full((3,), 127.0))
    cropped = crop[0].permute(1, 2, 0).numpy().astype(np.uint8)
    face = cv2.resize(cropped, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4)
    return face, matrix, bias


def restore_face(frame: np.ndarray, face: np.ndarray, matrix: np.ndarray, resolution: int) -> np.ndarray:
    """Resize and inverse-warp in normalized space, then feather the eroded face onto the frame."""
    import torch
    from kornia.filters import gaussian_blur2d
    from kornia.geometry.transform import invert_affine_transform, warp_affine
    from kornia.morphology import erosion
    from torchvision.transforms.functional import InterpolationMode, resize

    output_size = frame.shape[:2]
    width, height = crop_size(resolution)
    inverse = invert_affine_transform(torch.as_tensor(matrix, dtype=torch.float32)[None])
    face = resize(torch.as_tensor(face).float(), [height, width], InterpolationMode.BICUBIC, antialias=True)
    warped = warp_affine(face[None], inverse, output_size, padding_mode="fill", fill_value=torch.full((3,), 127.0))
    pixels = ((warped * 0.5 + 0.5).clamp(0, 1) * 255)[0]
    mask = warp_affine(torch.ones((1, 1, height, width)), inverse, output_size)
    eroded = erosion(mask, torch.ones((2, 2)))
    edge = int(eroded.sum().item() ** 0.5) // 20
    radius = max(1, 2 * edge)
    interior = cv2.erode(eroded[0, 0].numpy(), np.ones((radius, radius), np.uint8))
    blur = 2 * edge + 1
    sigma = 0.3 * (edge - 1) + 0.8
    soft = gaussian_blur2d(torch.from_numpy(interior)[None, None], (blur, blur), (sigma, sigma))[0]
    original = torch.from_numpy(frame).permute(2, 0, 1)
    return (soft * (eroded[0] * pixels) + (1 - soft) * original).permute(1, 2, 0).byte().numpy()


def mouth_mask(resolution: int) -> np.ndarray:
    """The fixed mouth mask as a (3, resolution, resolution) float32 image in 0..1, RGB."""
    image = cv2.imread(str(_MASK))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4)
    chw = np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))
    return chw
