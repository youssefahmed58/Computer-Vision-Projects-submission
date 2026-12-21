"""
Generate SYNTHETIC leaf images (drawn by code, not real photos) for testing the notebook.

    python make_synthetic_leaves.py            # writes synthetic_leaf_dataset/ with 5 classes

Classes: healthy, leaf_spot, rust, blight, mildew.
These images only check that the pipeline runs. They say nothing about how the model will do on real leaves.
"""
import math, os, sys
import cv2
import numpy as np

CLASSES = ["healthy", "leaf_spot", "rust", "blight", "mildew"]


def _noise(h, w, sigma, rng, amp):
    return cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma) * amp


def make_leaf(kind, seed, size=384, bg="auto"):
    """Returns (bgr image, leaf mask, damage mask). The damage mask marks pixels where the painted lesion color clearly dominates (0/255)."""
    rng = np.random.default_rng(seed)
    h = w = size

    # ---- background: plain, slightly uneven ----
    colors = {"white": (238, 238, 236), "gray": (150, 150, 152), "dark": (45, 45, 48), "blue": (170, 120, 90)}
    if bg == "auto":
        bg = list(colors)[int(rng.integers(0, len(colors)))]
    img = np.zeros((h, w, 3), np.float32)
    img[:] = colors[bg]
    img += _noise(h, w, 25, rng, 10)[..., None]
    img += rng.normal(0, 2.0, img.shape)

    # ---- leaf shape: pointed ovate outline along a rotated midrib ----
    length = rng.uniform(0.62, 0.78) * size
    width = length * rng.uniform(0.38, 0.52)
    t = np.linspace(0, 1, 90)
    half = width / 2 * np.sin(np.pi * t ** 0.85) ** 0.9
    xs = (t - 0.5) * length
    top = np.stack([xs, -half], 1)
    bottom = np.stack([xs[::-1], half[::-1]], 1)
    outline = np.concatenate([top, bottom])
    ang = rng.uniform(0, 2 * math.pi)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    cx, cy = w / 2 + rng.uniform(-0.05, 0.05) * size, h / 2 + rng.uniform(-0.05, 0.05) * size
    outline = outline @ R.T + [cx, cy]
    leaf_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(leaf_mask, [outline.astype(np.int32)], 255)

    # local leaf coordinates for every pixel (u along midrib, v across), used for veins and gradients
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = (dx * math.cos(ang) + dy * math.sin(ang)) / length + 0.5
    v = (-dx * math.sin(ang) + dy * math.cos(ang)) / (width / 2)

    # ---- healthy green texture ----
    base = np.array([48, 122, 62], np.float32) * rng.uniform(0.85, 1.12)       # BGR
    leaf = np.zeros((h, w, 3), np.float32)
    leaf[:] = base
    leaf *= (1.0 + 0.10 * (0.5 - np.abs(v)) + 0.05 * _noise(h, w, 10, rng, 6))[..., None]
    leaf += _noise(h, w, 1.2, rng, 6)[..., None]
    # veins: midrib + lateral veins, lighter yellow-green
    vein = np.exp(-(v * width / 2) ** 2 / (2 * 1.8 ** 2))
    for k in np.linspace(0.10, 0.85, 8):
        for side in (-1, 1):
            sv = v * side                                   # distance from the midrib on this side
            d = sv - (u - k) * 1.1                          # lateral vein leaving the midrib at u = k, angled toward the tip
            vein = np.maximum(vein, np.exp(-(d * width / 2) ** 2 / (2 * 1.2 ** 2)) * ((sv > 0) & (u > k - 0.01)) * 0.7)
    leaf += vein[..., None] * np.array([6, 30, 22], np.float32)

    lesion = np.zeros((h, w), np.uint8)
    paint = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)

    def blob(cx0, cy0, r, irregular=0.35):
        pts = []
        for a in np.linspace(0, 2 * math.pi, 18, endpoint=False):
            rr = r * (1 + irregular * rng.uniform(-1, 1))
            pts.append([cx0 + rr * math.cos(a), cy0 + rr * math.sin(a)])
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
        return m

    def inside_points(n, margin=0.12):
        pts = []
        while len(pts) < n:
            px, py = rng.uniform(0, w), rng.uniform(0, h)
            uu = ((px - cx) * math.cos(ang) + (py - cy) * math.sin(ang)) / length + 0.5
            vv = (-(px - cx) * math.sin(ang) + (py - cy) * math.cos(ang)) / (width / 2)
            if margin < uu < 1 - margin and abs(vv) < 1 - margin * 2:
                pts.append((px, py))
        return pts

    def stamp(mask, color, soft=1.0, a=1.0, count_as_lesion=True):
        nonlocal alpha, paint
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), soft) * a
        m *= leaf_mask.astype(np.float32) / 255.0
        paint = paint * (1 - m[..., None]) + np.array(color, np.float32) * m[..., None]
        alpha = np.maximum(alpha, m)
        # (the damage mask is computed at the end from the paint opacity)

    if kind == "leaf_spot":
        for (px, py) in inside_points(int(rng.integers(8, 26))):
            r = rng.uniform(4, 13)
            stamp(blob(px, py, r * 1.9, 0.25), (40, 170, 190), soft=3.0, a=0.85)  # yellow halo (damaged tissue too)
            stamp(blob(px, py, r, 0.25), (25, 55, 95), soft=0.8)                                         # brown core
    elif kind == "rust":
        for (px, py) in inside_points(int(rng.integers(40, 140)), 0.08):
            r = rng.uniform(1.8, 4.2)
            stamp(blob(px, py, r * 2.2, 0.2), (45, 150, 190), soft=2.0, a=0.6)
            stamp(blob(px, py, r, 0.2), (20, 105, 225), soft=0.7)
    elif kind == "blight":
        for _ in range(int(rng.integers(1, 4))):
            u0 = rng.choice([0.08, 0.92, rng.uniform(0.2, 0.8)])
            side = rng.choice([-1, 1])
            px = cx + (u0 - 0.5) * length * math.cos(ang) - side * 0.75 * (width / 2) * math.sin(ang)
            py = cy + (u0 - 0.5) * length * math.sin(ang) + side * 0.75 * (width / 2) * math.cos(ang)
            r = rng.uniform(0.09, 0.17) * size
            stamp(blob(px, py, r * 1.35, 0.3), (45, 165, 175), soft=6.0, a=0.8)
            stamp(blob(px, py, r, 0.45), (22, 48, 82), soft=1.5)
    elif kind == "mildew":
        for (px, py) in inside_points(int(rng.integers(5, 12)), 0.06):
            r = rng.uniform(0.04, 0.09) * size
            stamp(blob(px, py, r, 0.5), (222, 226, 224), soft=4.0, a=0.88)

    leaf = leaf * (1 - alpha[..., None]) + paint * alpha[..., None]
    lesion = (((alpha > 0.5) & (leaf_mask > 0)) * 255).astype(np.uint8)    # damage = lesion color clearly dominates
    # soft leaf edge, then compose onto background (with a faint shadow)
    m = cv2.GaussianBlur(leaf_mask.astype(np.float32) / 255.0, (0, 0), 0.9)[..., None]
    shadow = cv2.GaussianBlur(np.roll(leaf_mask, (6, 6), (0, 1)).astype(np.float32) / 255.0, (0, 0), 7)[..., None]
    img = img * (1 - 0.18 * shadow)
    img = img * (1 - m) + leaf * m
    img += rng.normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), leaf_mask, lesion


def make_dataset(out_dir, per_class=40, size=224, start_seed=1000):
    n = 0
    for ci, cls in enumerate(CLASSES):
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)
        for i in range(per_class):
            img, _, _ = make_leaf(cls, start_seed + ci * 10000 + i, size=size)
            cv2.imwrite(os.path.join(out_dir, cls, f"{cls}_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
    return n


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_leaf_dataset"
    print("wrote", make_dataset(out), "images to", out)
