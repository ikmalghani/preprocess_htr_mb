import cv2
import numpy as np
import pytest

from htrmb_ft import preprocess as pp


def sample_image():
    img = np.full((128, 128), 200, np.uint8)
    cv2.putText(img, "Napa", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 30, 4, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("name", pp.available_methods())
def test_every_method_keeps_shape_and_dtype(name):
    out = pp.Pipeline(name)(sample_image())
    assert out.shape == (128, 128) and out.dtype == np.uint8


def test_binarisation_is_binary():
    for name in ("otsu", "adaptive", "sauvola", "binarise"):
        assert set(np.unique(pp.Pipeline(name)(sample_image()))) <= {0, 255}


def test_chain_parameters_and_errors():
    p = pp.Pipeline("clahe:clip=3;grid=4+deskew:max_angle=5")
    assert [s[0] for s in p.steps] == ["clahe", "deskew"] and p.steps[0][2] == {"clip": 3, "grid": 4}
    with pytest.raises(ValueError, match="unknown"):
        pp.Pipeline("nope")


def test_deskew_reduces_rotation():
    img = sample_image()
    h, w = img.shape
    rot = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1.0), (w, h), borderValue=200)
    fixed = pp.Pipeline("deskew")(rot)

    def score(a):
        ink = (a < 120).astype(np.float32)
        return float(np.sum(np.diff(ink.sum(1)) ** 2))
    assert score(fixed) > score(rot)


def test_user_registered_method():
    @pp.register("invert_test")
    def invert_test(img):
        return 255 - img
    assert int(pp.Pipeline("invert_test")(np.zeros((4, 4), np.uint8))[0, 0]) == 255
