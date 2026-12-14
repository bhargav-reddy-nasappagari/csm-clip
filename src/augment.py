"""Training-only image augmentation (v2 anti-memorisation recipe, decision D029). PIL in, PIL out.

Applied to real and fake images alike, after the protocol step (so on top of controlled_pre) and before the resize to
the CLIP input size. Validation and test images are never augmented. All randomness comes from the `rng` passed in,
which EpochSeeded derives from (seed, epoch, row), so a resumed run replays the same pixels.

The settings are fixed in advance and are not tuned. The blur + JPEG idea follows Wang et al. 2020 (CNN-generated
image detection); the ranges here are milder than theirs.
"""
import io

from PIL import Image, ImageFilter

AUGMENTS = ("none", "aug1")
P_EACH = 0.5                  # each of the three steps is applied independently with this probability
CROP_MIN = 0.8                # resize jitter: square-side fraction kept, uniform in [CROP_MIN, 1]
BLUR_SIGMA_MAX = 2.0          # Gaussian blur sigma in pixels, uniform in [0, BLUR_SIGMA_MAX]
JPEG_Q = (50, 95)             # JPEG quality, uniform integer, both ends included


def random_crop_resize(img, rng):
    """Crop a random region keeping a fraction of each side, then resize back to the original size."""
    w, h = img.size
    f = rng.uniform(CROP_MIN, 1.0)
    cw, ch = max(1, round(w * f)), max(1, round(h * f))
    left, top = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)


def gaussian_blur(img, rng):
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, BLUR_SIGMA_MAX)))


def jpeg(img, rng):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(rng.integers(JPEG_Q[0], JPEG_Q[1] + 1)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment(img, name, rng):
    assert name in AUGMENTS, name
    if name == "none":
        return img
    for step in (random_crop_resize, gaussian_blur, jpeg):
        if rng.random() < P_EACH:
            img = step(img, rng)
    return img