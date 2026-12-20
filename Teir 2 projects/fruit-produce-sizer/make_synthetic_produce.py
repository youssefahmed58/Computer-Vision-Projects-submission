"""
Draws the SYNTHETIC demo images used in the README (nothing here is a real photo).

    python make_synthetic_produce.py              # writes everything into examples/
    python make_synthetic_produce.py --out my_dir # write somewhere else

The scene is first drawn from straight above at a known scale (pixels per millimetre), so the true
size of every fruit is known. It is then "photographed" at an angle: perspective, lighting, a shadow,
camera noise and JPEG compression.

It creates:
  * printable_marker_50mm.pdf/.png an A4 page with the 50 mm reference marker (print at 100%, no scaling)
  * synthetic_oranges.jpg          9 oranges on a tray, some touching
  * synthetic_mixed.jpg            lemons, limes, apples and oranges, another angle, a soft shadow
  * synthetic_ground_truth.csv     the true size of every fruit in both photos

Needs only: opencv-python-headless (with cv2.aruco, OpenCV 4.7 or newer), numpy (pillow for the PDF)
"""
import argparse
import csv
import os

import cv2
import numpy as np

PX_MM = 3.0                      # drawing scale of the flat scene
WORLD_W, WORLD_H = 640, 470      # mm, the area the camera sees (table + tray)
MARKER_MM = 50.0                 # side of the black marker square
MARKER_ID = 7
DICT = cv2.aruco.DICT_4X4_50


def mm(v):
    return int(round(v * PX_MM))


# ---------------------------------------------------------------- printable marker
def marker_image(side_px):
    d = cv2.aruco.getPredefinedDictionary(DICT)
    return cv2.aruco.generateImageMarker(d, MARKER_ID, side_px)


def printable_page():
    dpi = 300
    px = lambda v: int(round(v / 25.4 * dpi))
    page = np.full((px(297), px(210)), 255, np.uint8)
    m = marker_image(px(MARKER_MM))
    x0, y0 = px(30), px(40)
    page[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "Reference marker: 50 mm x 50 mm (black square)", (px(30), px(25)), f, 1.6, 0, 3, cv2.LINE_AA)
    cv2.putText(page, f"ArUco DICT_4X4_50, id {MARKER_ID}", (px(30), px(100)), f, 1.4, 0, 3, cv2.LINE_AA)
    cv2.putText(page, "Print at 100% (no 'fit to page'). Check: the bar below must be 100 mm long.", (px(30), px(115)), f, 1.2, 0, 2, cv2.LINE_AA)
    cv2.rectangle(page, (px(30), px(125)), (px(130), px(129)), 0, -1)
    for k in range(11):
        cv2.line(page, (px(30 + 10 * k), px(122)), (px(30 + 10 * k), px(129)), 0, 3)
    cv2.putText(page, "0", (px(29), px(136)), f, 1.2, 0, 2, cv2.LINE_AA)
    cv2.putText(page, "100 mm", (px(122), px(136)), f, 1.2, 0, 2, cv2.LINE_AA)
    cv2.putText(page, "Cut it out with a white border of at least 5 mm, and lay it flat next to the produce.", (px(30), px(155)), f, 1.2, 0, 2, cv2.LINE_AA)
    return page


# ---------------------------------------------------------------- the flat scene
def noise(rng, h, w, sigma, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6) * amp


KINDS = {  # base BGR color, texture strength, texture size (px), stem color
    "orange": ((20, 120, 235), 0.10, 1.3, (40, 90, 60)),
    "lemon": ((40, 215, 240), 0.08, 1.3, (40, 120, 90)),
    "lime": ((40, 170, 95), 0.10, 1.2, (30, 80, 50)),
    "apple": ((40, 40, 185), 0.05, 4.0, (40, 70, 90)),
}


def draw_shadow(shadow, kind, cx, cy, major, minor, angle):
    """Soft contact shadow, a little down-right of the fruit."""
    a, b = major / 2 * PX_MM, minor / 2 * PX_MM
    cv2.ellipse(shadow, (mm(cx + 0.06 * minor), mm(cy + 0.09 * minor)), (int(a * 1.02), int(b * 1.02)), angle, 0, 360, 1.0, -1, cv2.LINE_AA)


def draw_fruit(img, rng, kind, cx, cy, major, minor, angle):
    """Shaded top-down fruit. major/minor are true diameters in mm, angle in degrees."""
    base, tex_amp, tex_sigma, stem = KINDS[kind]
    h, w = img.shape[:2]
    a, b = major / 2 * PX_MM, minor / 2 * PX_MM
    pad = int(a) + 30
    x0, y0 = max(0, mm(cx) - pad), max(0, mm(cy) - pad)
    x1, y1 = min(w, mm(cx) + pad), min(h, mm(cy) + pad)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    t = np.deg2rad(angle)
    u = ((xx - cx * PX_MM) * np.cos(t) + (yy - cy * PX_MM) * np.sin(t)) / a
    v = (-(xx - cx * PX_MM) * np.sin(t) + (yy - cy * PX_MM) * np.cos(t)) / b
    r2 = u * u + v * v
    mask = np.clip((1 - np.sqrt(r2)) * a / 1.2, 0, 1)               # antialiased edge
    z = np.sqrt(np.clip(1 - r2, 0, 1))                               # fake height for shading
    light = 0.55 + 0.45 * np.clip(-0.45 * u - 0.55 * v + 0.75 * z, 0, 1)
    spec = np.exp(-(((u + 0.35) ** 2 + (v + 0.4) ** 2) / 0.04)) * 0.35
    tex = 1 + noise(rng, y1 - y0, x1 - x0, tex_sigma, tex_amp)
    col = np.array(base, np.float32) * (np.array([0.97, 1.0, 1.03]) + rng.normal(0, 0.03, 3)).astype(np.float32)
    fruit = col * (light * tex)[..., None] + 255 * spec[..., None]
    sd = np.exp(-((u ** 2 + v ** 2) / 0.003))                       # stem / calyx dot
    fruit = fruit * (1 - sd[..., None]) + np.array(stem, np.float32) * sd[..., None]
    region = img[y0:y1, x0:x1]
    region[:] = region * (1 - mask[..., None]) + fruit * mask[..., None]


def flat_scene(fruits, seed):
    rng = np.random.default_rng(seed)
    H, W = mm(WORLD_H), mm(WORLD_W)
    # wooden table
    grain = noise(rng, H, W, 1.0, 1.0) * 0.4 + cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 60, sigmaY=1.5) * 6
    img = (np.array([60, 100, 150], np.float32) * (1 + 0.12 * grain[..., None])).astype(np.float32)
    # light grey tray / paper
    tx0, ty0, tx1, ty1 = 25, 20, WORLD_W - 25, WORLD_H - 20
    cv2.rectangle(img, (mm(tx0) + 6, mm(ty0) + 9), (mm(tx1) + 6, mm(ty1) + 9), (35, 55, 80), -1)
    cv2.rectangle(img, (mm(tx0), mm(ty0)), (mm(tx1), mm(ty1)), (226, 230, 232), -1)
    img[mm(ty0):mm(ty1), mm(tx0):mm(tx1)] += noise(rng, mm(ty1) - mm(ty0), mm(tx1) - mm(tx0), 3, 2.0)[..., None]
    # marker, printed on white paper with a quiet zone
    mx, my = 45, 35
    cv2.rectangle(img, (mm(mx - 8), mm(my - 8)), (mm(mx + MARKER_MM + 8), mm(my + MARKER_MM + 8)), (250, 250, 250), -1)
    m = marker_image(mm(MARKER_MM))
    img[mm(my):mm(my) + m.shape[0], mm(mx):mm(mx) + m.shape[1]] = np.where(m[..., None] > 0, 250, 25)

    shadow = np.zeros(img.shape[:2], np.float32)
    for f in fruits:
        draw_shadow(shadow, *f)
    img = img * (1 - 0.35 * cv2.GaussianBlur(shadow, (0, 0), 6)[..., None])
    for f in fruits:
        draw_fruit(img, rng, *f)
    return img


# ---------------------------------------------------------------- the "photo"
def photograph(flat, quad, seed, size=(1600, 1200), shadow_poly=None):
    w, h = size
    rng = np.random.default_rng(seed)
    H, W = flat.shape[:2]
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, np.float32(quad))
    img = cv2.warpPerspective(flat, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 1.06 - 0.22 * (((xx - w * 0.4) / w) ** 2 + ((yy - h * 0.35) / h) ** 2) * 2
    if shadow_poly is not None:
        sh = np.zeros((h, w), np.uint8)
        cv2.fillPoly(sh, [np.array(shadow_poly, np.int32)], 255)
        light = light * (1 - 0.30 * cv2.GaussianBlur(sh, (0, 0), 45) / 255.0)
    img = img * light[..., None] * np.array([0.98, 1.0, 1.03], np.float32)       # slightly warm light
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the demo scenes
def oranges(rng):
    """9 oranges: a touching pair, a touching group of three, and four on their own."""
    d = [74, 68, 81, 63, 77, 70, 86, 59, 72]
    pos = [(170, 140), (238, 145), (360, 120), (480, 150), (150, 290), (226, 300), (300, 340), (440, 300), (540, 330)]
    pos[1] = (170 + (d[0] + d[1]) / 2 - 1, 140)                       # touching pair
    pos[5] = (150 + (d[4] + d[5]) / 2 - 1, 290)                       # group of three
    pos[6] = (pos[5][0] + 40, pos[5][1] + 0.5 * (d[5] + d[6]) * 0.80)
    out = []
    for (x, y), di in zip(pos, d):
        out.append(("orange", x, y, di * 1.02, di, float(rng.uniform(0, 180))))
    return out


def mixed(rng):
    return [("lemon", 160, 130, 72, 54, 20), ("lemon", 230, 150, 66, 51, 160),
            ("lime", 330, 115, 48, 46, 0), ("lime", 376, 118, 45, 44, 0), ("lime", 423, 122, 51, 48, 0),
            ("apple", 180, 300, 78, 76, 0), ("apple", 290, 310, 71, 69, 0),
            ("orange", 400, 300, 80, 78, 0), ("orange", 520, 270, 66, 65, 0), ("orange", 545, 375, 74, 72, 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples", help="output folder (default: examples)")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    page = printable_page()
    try:                                               # PNG with 300 DPI info + an exact-size PDF (needs pillow)
        from PIL import Image
        im = Image.fromarray(page)
        im.save(os.path.join(out, "printable_marker_50mm.png"), dpi=(300, 300))
        im.save(os.path.join(out, "printable_marker_50mm.pdf"), resolution=300.0)
    except ImportError:
        cv2.imwrite(os.path.join(out, "printable_marker_50mm.png"), page)

    rows = []
    rng = np.random.default_rng(1)
    f1 = oranges(rng)
    photo = photograph(flat_scene(f1, 1), quad=[(150, 110), (1470, 160), (1560, 1130), (40, 1060)], seed=1)
    cv2.imwrite(os.path.join(out, "synthetic_oranges.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
    rows += [("synthetic_oranges.jpg", i + 1, *f) for i, f in enumerate(f1)]

    f2 = mixed(rng)
    photo = photograph(flat_scene(f2, 2), quad=[(260, 70), (1500, 210), (1430, 1170), (120, 1010)], seed=2,
                       shadow_poly=[(900, 0), (1600, 0), (1600, 1200), (1250, 1200)])
    cv2.imwrite(os.path.join(out, "synthetic_mixed.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
    rows += [("synthetic_mixed.jpg", i + 1, *f) for i, f in enumerate(f2)]

    with open(os.path.join(out, "synthetic_ground_truth.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "fruit", "kind", "center_x_mm", "center_y_mm", "length_mm", "width_mm", "angle_deg"])
        for r in rows:
            wr.writerow([r[0], r[1], r[2], round(r[3], 1), round(r[4], 1), round(r[5], 1), round(r[6], 1), round(r[7], 1)])
    print("Wrote demo images to", out)


if __name__ == "__main__":
    main()
