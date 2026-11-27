"""Compare the CPU face pipeline with the pinned release code, using synthetic RGB and detections."""

import hashlib
import importlib.util
import sys
import types

import cv2
import numpy as np
import pytest
import torch
from conftest import FIXTURES
from torchvision.transforms.functional import InterpolationMode, resize

from h3mlx.latentsync import faces
from h3mlx.latentsync.pipeline import normalize_face, paste_mouth


def _load_originals(monkeypatch):
    root = FIXTURES / "latentsync/latentsync/utils"
    if not (root / "image_processor.py").exists():
        pytest.skip("fetch the LatentSync fixtures")
    package = types.ModuleType("latentsync_face_oracle")
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = object
    monkeypatch.setitem(sys.modules, app.__name__, app)
    util = types.ModuleType("latentsync.utils.util")
    util.read_video = util.write_video = None
    monkeypatch.setitem(sys.modules, util.__name__, util)
    for name in ("affine_transform", "face_detector", "image_processor"):
        full_name = f"{package.__name__}.{name}"
        spec = importlib.util.spec_from_file_location(full_name, root / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full_name, module)
        spec.loader.exec_module(module)
        setattr(package, name, module)
    return package


@pytest.fixture
def originals(monkeypatch):
    return _load_originals(monkeypatch)


def test_oracle_loading_restores_optional_modules():
    names = ("kornia", "einops", "insightface.app", "latentsync.utils.util")
    import einops
    import kornia
    before = {name: sys.modules.get(name) for name in names}
    rearrange = einops.rearrange
    with pytest.MonkeyPatch.context() as scoped:
        _load_originals(scoped)
    assert all(sys.modules.get(name) is module for name, module in before.items())
    assert einops.rearrange is rearrange and sys.modules["kornia"] is kornia


@pytest.mark.parametrize("candidates", [
    [((0.8, 0, 50.2, 90), .8)],
    [((0, 0, 10, 10), .9), ((0, 0, 130, 81), .9), ((0, 0, 180, 180), .2),
     ((3, 5, 111, 140), .8), ((1, 2, 130, 139), .7)],
])
def test_box_and_selected_landmarks_match_detector(originals, candidates):
    rng = np.random.default_rng(123)
    detections = [types.SimpleNamespace(bbox=np.array(box), det_score=score,
                                         landmark_2d_106=rng.uniform(20, 230, (106, 2)))
                  for box, score in candidates]
    oracle = originals.face_detector.FaceDetector.__new__(originals.face_detector.FaceDetector)
    oracle.app = types.SimpleNamespace(get=lambda frame: detections)
    wanted, points = oracle(np.zeros((256, 256, 3), np.uint8))
    actual, selected = faces.choose_face(detections, 256, 256)
    assert actual == wanted
    np.testing.assert_array_equal(selected, points)


def test_affine_matches_alignrestore_including_the_carried_bias(originals):
    oracle = originals.affine_transform.AlignRestore(resolution=256, device="cpu", dtype=torch.float32)
    rng = np.random.default_rng(2)
    for smooth in (False, True):
        bias = carried = None
        for mirror in (1, -1, 1, -1):
            points = rng.normal(loc=(100, 80), scale=15, size=(3, 2)).astype(np.float32)
            points[:, 0] *= mirror
            want, bias = oracle.transformation_from_points(points, oracle.face_template, smooth, bias)
            got, carried = faces.affine_from_points(points, 256, smooth, carried)
            assert np.linalg.det(got[:, :2]) > 0
            np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4)
            if smooth:
                np.testing.assert_allclose(carried, bias.numpy(), atol=1e-4, rtol=1e-4)
            else:
                assert carried is None


def test_affine_and_paste_on_synthetic_pixels(originals):
    resolution = 128
    y, x = np.indices((180, 240))
    frame = np.stack([(x//5+y//5)%200, (x//6+y//8)%215, (x//9+y//4)%230], -1).astype(np.uint8)
    lmk = np.zeros((106, 2), np.float32)
    lmk[[43,48,49,51,50]] = [83,45]
    lmk[101:106] = [134,47]
    lmk[[74,77,83,86]] = [109,75]
    oracle = originals.image_processor.ImageProcessor.__new__(originals.image_processor.ImageProcessor)
    oracle.resolution = resolution
    oracle.restorer = originals.affine_transform.AlignRestore(resolution=resolution, device="cpu", dtype=torch.float32)
    oracle.face_detector = lambda _: ((0, 0, 180, 180), lmk)
    real_face, _, real_matrix = oracle.affine_transform(frame)
    face, matrix, _ = faces.warp_face(frame, faces.three_points(lmk), resolution)
    np.testing.assert_allclose(matrix, real_matrix[0].numpy(), atol=3e-5)
    np.testing.assert_allclose(face, real_face.permute(1, 2, 0).numpy(), atol=2)
    pixels = normalize_face(face)
    # Over-range generated values and sharp transitions distinguish clamp-before-warp and antialiasing.
    decoded = np.where(np.indices(pixels.shape)[2] % 2, 2.5, -1.4).astype(np.float32)
    mouth = 1 - faces.mouth_mask(resolution)[:1]
    pasted = paste_mouth(decoded, pixels, mouth)
    np.testing.assert_array_equal(pasted[:, mouth[0] == 0], pixels[:, mouth[0] == 0])
    np.testing.assert_array_equal(pasted[:, mouth[0] == 1], decoded[:, mouth[0] == 1])
    w, h = faces.crop_size(resolution)
    face_tensor = resize(torch.from_numpy(pasted), [h, w], InterpolationMode.BICUBIC, antialias=True)
    wanted = oracle.restorer.restore_img(frame, face_tensor, matrix.copy())
    np.testing.assert_array_equal(faces.restore_face(frame, pasted, matrix, resolution), wanted)


def test_face_detector_uses_cpu_and_106_landmarks(monkeypatch):
    app = pytest.importorskip("insightface.app")
    calls = {}
    class Analysis:
        def __init__(self, **options):
            calls.update(options)
        def prepare(self, **options):
            calls.update(options)
    monkeypatch.setattr(app, "FaceAnalysis", Analysis)
    faces.FaceDetector()
    assert calls["providers"] == ["CPUExecutionProvider"]
    assert calls["allowed_modules"] == ["detection", "landmark_2d_106"]
    assert calls["ctx_id"] == -1 and calls["det_size"] == (512, 512)


def test_mouth_mask_matches_a_lanczos_resize_of_the_png():
    assert hashlib.sha256(faces._MASK.read_bytes()).hexdigest() == "aa233251b9ff5691a1565a4108f0910ab1e5e7ad79a7bb2b741ab4d92c81053c"
    raw = cv2.cvtColor(cv2.imread(str(faces._MASK)), cv2.COLOR_BGR2RGB)
    want = cv2.resize(raw, (64, 64), interpolation=cv2.INTER_LANCZOS4).astype(np.float32) / 255
    np.testing.assert_array_equal(faces.mouth_mask(64), want.transpose(2, 0, 1))
