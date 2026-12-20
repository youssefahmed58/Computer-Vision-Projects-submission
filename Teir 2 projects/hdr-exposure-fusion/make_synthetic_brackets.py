"""
Draws the SYNTHETIC demo photos used in the README (nothing here is a real photo).

    python make_synthetic_brackets.py              # writes everything into examples/
    python make_synthetic_brackets.py --out my_dir # write somewhere else

A room with a bright window is first built as a "radiance map" (how much light every point really
sends to the camera, with a range far wider than one photo can hold). Each photo is then made the way
a camera does it: light x exposure time -> camera response curve -> clipping -> noise -> 8-bit JPEG.
The exposure time is written into the JPEG's EXIF data, like a phone camera does.

It creates:
  * set1_window/       3 photos (1/500 s, 1/60 s, 1/8 s), small hand-shake between shots
  * set2_moving_ball/  5 photos (1/1000 s ... 1/4 s), bigger hand-shake and a ball rolling across the floor

Needs only: opencv-python-headless, numpy, pillow
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image

W, H = 1200, 800
K = 90.0                       # camera sensitivity: pixel value (linear) = radiance x exposure time x K


# ---------------------------------------------------------------- the scene (linear radiance, float32 BGR)
def rect(img, x0, y0, x1, y1, color):
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), tuple(float(c) for c in color), -1, cv2.LINE_AA)


def soft_noise(rng, h, w, sigma, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    return 1 + n / (n.std() + 1e-6) * amp


def scene(rng, ball_x=None):
    img = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # wall: lit from the window on the right, darker on the left
    wall = 0.05 + 0.16 * np.clip((xx / W) ** 1.6, 0, 1)
    img[:] = (wall * soft_noise(rng, H, W, 6, 0.04))[..., None] * np.array([0.85, 0.95, 1.0], np.float32)

    # floor (wood) below y = 600
    fy = 600
    floor = (0.05 + 0.10 * (xx / W)) * soft_noise(rng, H, W, 1.2, 0.10) * (1 + 0.15 * np.sin(yy / 9.0))
    img[fy:] = (floor[fy:, :, None] * np.array([0.35, 0.6, 0.95], np.float32))
    cv2.line(img, (0, fy), (W, fy), (0.02, 0.03, 0.04), 3, cv2.LINE_AA)

    # window: sky, clouds, trees, sun
    x0, y0, x1, y1 = 720, 110, 1110, 500
    sky = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    t = np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None]
    sky[..., 0] = 4.0 - 1.2 * t
    sky[..., 1] = 2.6 - 0.6 * t
    sky[..., 2] = 1.5 - 0.2 * t
    cloud = cv2.GaussianBlur(rng.normal(0, 1, sky.shape[:2]).astype(np.float32), (0, 0), 18)
    cloud = np.clip((cloud / cloud.std() - 0.4) * 1.2, 0, 1)
    sky = sky * (1 - cloud[..., None]) + np.float32(3.5) * cloud[..., None]
    sh, sw = sky.shape[:2]
    syy, sxx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    d = np.hypot(sxx - 300, syy - 70)
    sky += (np.float32(400.0) * (d < 18) + 6.0 * np.exp(-(d / 50.0) ** 2))[..., None] * np.array([0.8, 0.95, 1.0], np.float32)
    trees = np.zeros(sky.shape[:2], np.uint8)
    for k in range(14):
        cx = int(rng.integers(0, sw))
        cv2.circle(trees, (cx, sh - int(rng.integers(20, 90))), int(rng.integers(35, 70)), 255, -1)
    trees[sh - 40:] = 255
    tm = cv2.GaussianBlur(trees, (5, 5), 0)[..., None] / 255.0
    leaves = np.array([0.12, 0.8, 0.45], np.float32) * soft_noise(rng, sh, sw, 2, 0.25)[..., None]
    sky = sky * (1 - tm) + leaves * tm
    img[y0:y1, x0:x1] = sky
    for xm in (x0, (x0 + x1) // 2, x1):                     # window frame + bars
        rect(img, xm - 9, y0 - 9, xm + 9, y1 + 9, (0.20, 0.23, 0.26))
    for ym in (y0, (y0 + y1) // 2, y1):
        rect(img, x0 - 9, ym - 9, x1 + 9, ym + 9, (0.20, 0.23, 0.26))

    # sunlight pool on the floor
    pool = np.zeros((H, W), np.uint8)
    cv2.fillPoly(pool, [np.array([[640, 800], [1000, 800], [1150, 620], [860, 620]], np.int32)], 255)
    pool = cv2.GaussianBlur(pool, (0, 0), 6) / 255.0
    img *= (1 + 9.0 * pool)[..., None]

    # bookshelf in the dark left corner (tests shadow detail)
    rect(img, 40, 150, 330, 600, (0.012, 0.018, 0.026))
    colors = [(0.02, 0.02, 0.09), (0.06, 0.03, 0.01), (0.015, 0.05, 0.02), (0.05, 0.05, 0.05),
              (0.01, 0.03, 0.08), (0.07, 0.06, 0.02)]
    for shelf_y in (190, 330, 470):
        x = 55
        while x < 310:
            bw = int(rng.integers(14, 30))
            bh = int(rng.integers(80, 125))
            rect(img, x, shelf_y + 125 - bh, x + bw - 3, shelf_y + 125, colors[int(rng.integers(0, len(colors)))])
            x += bw
        rect(img, 40, shelf_y + 125, 330, shelf_y + 135, (0.03, 0.04, 0.05))
    txt = np.zeros((H, W), np.uint8)                                 # dark poster text above the shelf
    cv2.putText(txt, "HDR", (110, 130), cv2.FONT_HERSHEY_DUPLEX, 2.2, 255, 4, cv2.LINE_AA)
    a = (txt / 255.0)[..., None]
    img = img * (1 - a) + np.float32(0.012) * a

    # color chart on the wall (4 x 6 patches), in the room light
    patches = [(68, 82, 115), (130, 150, 194), (157, 122, 98), (67, 108, 87), (177, 128, 133), (170, 189, 103),
               (44, 126, 214), (166, 91, 80), (99, 90, 193), (108, 60, 94), (64, 188, 157), (46, 163, 224),
               (150, 61, 56), (73, 148, 70), (60, 54, 175), (31, 199, 231), (149, 86, 187), (161, 133, 8),
               (242, 243, 243), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)]
    cx0, cy0, ps = 400, 200, 42
    rect(img, cx0 - 10, cy0 - 10, cx0 + 6 * (ps + 6) + 4, cy0 + 4 * (ps + 6) + 4, (0.01, 0.01, 0.01))
    for i, c in enumerate(patches):
        r, col = divmod(i, 6)
        lin = (np.array(c, np.float32) / 255.0) ** 2.2 * 0.22
        rect(img, cx0 + col * (ps + 6), cy0 + r * (ps + 6), cx0 + col * (ps + 6) + ps, cy0 + r * (ps + 6) + ps, lin)

    # table lamp with a very bright bulb
    rect(img, 470, 470, 650, 490, (0.04, 0.05, 0.06))          # table top
    rect(img, 480, 490, 492, 600, (0.03, 0.04, 0.05))
    rect(img, 628, 490, 640, 600, (0.03, 0.04, 0.05))
    rect(img, 553, 380, 559, 470, (0.05, 0.05, 0.05))
    shade = np.array([[515, 330], [597, 330], [620, 390], [492, 390]], np.int32)
    cv2.fillPoly(img, [shade], (0.45, 1.1, 1.6), cv2.LINE_AA)
    glow = np.zeros((H, W), np.float32)
    cv2.circle(glow, (556, 395), 9, 1.0, -1, cv2.LINE_AA)
    img += (cv2.GaussianBlur(glow, (0, 0), 3) * 80 + cv2.GaussianBlur(glow, (0, 0), 22) * 5)[..., None] * \
        np.array([0.6, 0.85, 1.0], np.float32)

    if ball_x is not None:                                      # red ball on the floor
        bc = (int(ball_x), 690)
        cv2.ellipse(img, (bc[0] + 10, 728), (46, 9), 0, 0, 360, (0.01, 0.01, 0.01), -1, cv2.LINE_AA)
        ball = np.zeros((H, W), np.float32)
        cv2.circle(ball, bc, 40, 1.0, -1, cv2.LINE_AA)
        shading = np.clip(1.1 - np.hypot(xx - bc[0] + 14, yy - bc[1] + 16) / 55.0, 0.25, 1.1)
        ball_col = np.array([0.02, 0.03, 0.30], np.float32) * shading[..., None]
        img = img * (1 - ball[..., None]) + ball_col * ball[..., None]
    return img


# ---------------------------------------------------------------- the "camera"
def response(x):
    """Camera response curve: linear light (0..inf) -> 0..1, gamma with a soft shoulder before clipping."""
    x = np.maximum(x, 0)
    y = np.power(x, 1 / 2.2)
    return np.where(y < 0.85, y, 0.85 + 0.15 * np.tanh((y - 0.85) / 0.15))


def shoot(radiance, t, rng, shift=(0, 0)):
    lin = radiance * (t * K)
    lin = lin + rng.normal(0, 1, lin.shape).astype(np.float32) * (0.002 + 0.01 * np.sqrt(np.clip(lin, 0, 1)))  # shot + read noise
    img = response(lin)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def save_jpeg(path, bgr, t):
    ex = Image.Exif()
    ex[0x010F] = "Synthetic"                          # Make
    ex[0x0110] = "make_synthetic_brackets.py"          # Model
    ifd = ex.get_ifd(0x8769)
    ifd[33434] = float(t)                             # ExposureTime (seconds)
    ifd[34855] = 100                                  # ISO
    ex[0x8769] = ifd
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(path, quality=92, exif=ex.tobytes())


def tag(t):
    return f"1-{round(1 / t)}s" if t < 1 else f"{t:g}s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples", help="output folder (default: examples)")
    out = ap.parse_args().out

    rng = np.random.default_rng(3)
    rad = scene(rng)
    os.makedirs(out, exist_ok=True)

    d1 = os.path.join(out, "set1_window")
    os.makedirs(d1, exist_ok=True)
    shifts = [(0, 0), (3, -2), (-2, 4)]
    for i, (t, s) in enumerate(zip([1 / 500, 1 / 60, 1 / 8], shifts)):
        save_jpeg(os.path.join(d1, f"window_{i + 1}_{tag(t)}.jpg"), shoot(rad, t, np.random.default_rng(10 + i), s), t)

    d2 = os.path.join(out, "set2_moving_ball")
    os.makedirs(d2, exist_ok=True)
    times = [1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4]
    shifts = [(-6, 3), (4, -5), (0, 0), (7, 2), (-3, 8)]
    balls = [150, 260, 370, 480, 590]
    for i, (t, s, bx) in enumerate(zip(times, shifts, balls)):
        r = scene(np.random.default_rng(3), ball_x=bx)
        save_jpeg(os.path.join(d2, f"ball_{i + 1}_{tag(t)}.jpg"), shoot(r, t, np.random.default_rng(20 + i), s), t)
    print("Wrote demo images to", out)


if __name__ == "__main__":
    main()
