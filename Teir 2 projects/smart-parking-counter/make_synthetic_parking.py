"""
Draws the SYNTHETIC demo images used in the README (nothing here is a real camera image).

    python make_synthetic_parking.py              # writes everything into examples/frames/
    python make_synthetic_parking.py --out my_dir # write somewhere else

A car park with 20 spaces is drawn from above, then "filmed" by a fixed camera mounted high on a pole
(perspective view). Every frame has its own light, shadows, noise and set of parked cars.

It creates:
  * empty_reference.jpg           the car park with no cars (early morning)
  * lot_0900.jpg, lot_1200.jpg, lot_1730.jpg, lot_2000.jpg   four frames during the day
  * slots.json                    the 20 parking spaces (polygons in image pixels), matching the camera
  * ground_truth.csv              which spaces are really taken in every frame

Needs only: opencv-python-headless, numpy
"""
import argparse
import csv
import json
import os
import zlib

import cv2
import numpy as np

WW, WH = 1600, 1000                 # top-down world, 1 px = 2 cm (32 m x 20 m)
SLOT_W, SLOT_H = 125, 250           # 2.5 m x 5 m
X0 = 175
ROWS = [(90, "A"), (660, "B")]      # top y of each row of 10 spaces
CAM_SIZE = (1600, 1000)
CAM_QUAD = [(300, 150), (1300, 150), (1590, 985), (10, 985)]   # where the world corners land in the camera image


def slot_rect(i):
    """Top-down rectangle (x0, y0, x1, y1) of space i (0..19)."""
    row, k = divmod(i, 10)
    y0 = ROWS[row][0]
    return X0 + k * SLOT_W, y0, X0 + (k + 1) * SLOT_W, y0 + SLOT_H


def slot_name(i):
    row, k = divmod(i, 10)
    return f"{ROWS[row][1]}{k + 1}"


def noise(rng, h, w, sigma, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6) * amp


# ---------------------------------------------------------------- the static car park
def ground():
    rng = np.random.default_rng(42)
    img = np.full((WH, WW, 3), 92, np.float32) * np.array([1.0, 1.0, 0.97], np.float32)
    img += (noise(rng, WH, WW, 0.8, 7) + noise(rng, WH, WW, 25, 6))[..., None]
    for _ in range(12):                                         # oil stains and patches (they never move)
        x, y = int(rng.integers(150, 1450)), int(rng.integers(100, 900))
        st = np.zeros((WH, WW), np.float32)
        cv2.ellipse(st, (x, y), (int(rng.integers(15, 45)), int(rng.integers(10, 30))), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        img *= (1 - 0.25 * cv2.GaussianBlur(st, (0, 0), 6))[..., None]
    paint = np.zeros((WH, WW), np.float32)                      # white lines, a bit worn
    for _, y0 in [(r, ROWS[r][0]) for r in range(2)]:
        for k in range(11):
            x = X0 + k * SLOT_W
            cv2.line(paint, (x, y0), (x, y0 + SLOT_H), 1.0, 6, cv2.LINE_AA)
    cv2.line(paint, (X0, ROWS[0][0]), (X0 + 10 * SLOT_W, ROWS[0][0]), 1.0, 6, cv2.LINE_AA)
    cv2.line(paint, (X0, ROWS[1][0] + SLOT_H), (X0 + 10 * SLOT_W, ROWS[1][0] + SLOT_H), 1.0, 6, cv2.LINE_AA)
    paint *= np.clip(1 - np.clip(noise(rng, WH, WW, 2, 1), 0, None) * 0.5, 0, 1)
    img = img * (1 - paint[..., None]) + 215 * paint[..., None]
    # things painted or built into some spaces (they never move): a disabled-parking sign, a crack, a drain
    x0, y0, x1, y1 = slot_rect(12)                              # B3: painted wheelchair sign
    sign = np.zeros((WH, WW), np.float32)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cv2.circle(sign, (cx - 8, cy - 40), 10, 1.0, -1, cv2.LINE_AA)
    cv2.line(sign, (cx - 8, cy - 25), (cx - 8, cy + 15), 1.0, 9, cv2.LINE_AA)
    cv2.line(sign, (cx - 8, cy + 15), (cx + 25, cy + 15), 1.0, 9, cv2.LINE_AA)
    cv2.line(sign, (cx + 25, cy + 15), (cx + 32, cy + 45), 1.0, 9, cv2.LINE_AA)
    cv2.ellipse(sign, (cx - 5, cy + 30), (32, 32), 0, 100, 330, 1.0, 8, cv2.LINE_AA)
    cv2.rectangle(sign, (x0 + 12, y0 + 20), (x1 - 12, y1 - 20), 1.0, 5, cv2.LINE_AA)
    img = img * (1 - sign[..., None]) + np.array([200, 160, 120], np.float32) * sign[..., None]
    x0, y0, x1, y1 = slot_rect(6)                               # A7: a long crack
    pts = np.array([[x0 + 20, y0 + 15], [x0 + 45, y0 + 70], [x0 + 38, y0 + 120], [x0 + 80, y0 + 170], [x0 + 70, y1 - 20]], np.int32)
    crack = np.zeros((WH, WW), np.float32)
    cv2.polylines(crack, [pts], False, 1.0, 3, cv2.LINE_AA)
    img *= (1 - 0.6 * crack)[..., None]
    x0, y0, x1, y1 = slot_rect(19)                              # B10: a drain grate
    gx, gy = (x0 + x1) // 2 - 30, (y0 + y1) // 2 - 20
    cv2.rectangle(img, (gx, gy), (gx + 60, gy + 40), (40, 40, 42), -1)
    for k in range(6):
        cv2.line(img, (gx + 5 + k * 10, gy + 4), (gx + 5 + k * 10, gy + 36), (120, 120, 125), 3)
    rect = lambda a, b, c: cv2.rectangle(img, a, b, c, -1)
    rect((0, 0), (WW, 60), (110, 125, 120))                     # kerb / grass at the edges
    rect((0, WH - 50), (WW, WH), (70, 120, 80))
    for k in range(10):                                         # numbers painted on the lane
        for r in range(2):
            x0, y0, x1, y1 = slot_rect(r * 10 + k)
            t = np.zeros((WH, WW), np.uint8)
            txt = slot_name(r * 10 + k)
            ty = y1 + 40 if r == 0 else y0 - 18
            cv2.putText(t, txt, (x0 + 35, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 3, cv2.LINE_AA)
            a = (t / 255.0 * 0.8)[..., None]
            img = img * (1 - a) + 200 * a
    return img


# ---------------------------------------------------------------- cars
CAR_COLORS = {"white": (225, 228, 230), "silver": (170, 172, 175), "black": (28, 28, 30), "red": (35, 35, 170),
              "blue": (150, 80, 30), "grey": (105, 108, 110), "green": (60, 100, 40), "beige": (150, 180, 200)}


def draw_car(img, shadow, rng, cx, cy, angle, color, length=228, width=90, sun=(14, 10)):
    """A car seen from above, front facing the lane. angle in degrees (90 = nose down)."""
    L, W = length, width
    car = np.zeros((L + 40, W + 40, 3), np.float32)
    m = np.zeros(car.shape[:2], np.float32)
    ox, oy = 20, 20
    cv2.rectangle(m, (ox, oy), (ox + W, oy + L), 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    base = np.array(CAR_COLORS[color], np.float32)
    shade = np.linspace(0.92, 1.06, W)[None, :] * np.ones((L, 1))
    body = base * shade[..., None]
    car[oy:oy + L, ox:ox + W] = body
    glass = np.array([60, 55, 50], np.float32) if color != "black" else np.array([45, 42, 40], np.float32)
    wf = (int(L * 0.23), int(L * 0.36))                           # windscreen
    wr = (int(L * 0.74), int(L * 0.84))                           # rear window
    for a, b in (wf, wr):
        car[oy + a:oy + b, ox + 8:ox + W - 8] = glass + np.linspace(0, 40, b - a)[:, None, None]
    roof = slice(oy + wf[1], oy + wr[0])
    car[roof, ox + 10:ox + W - 10] = base * 1.08 + 8
    car[oy + 2:oy + 10, ox + 12:ox + W - 12] = (200, 230, 240)      # headlights
    car[oy + L - 8:oy + L - 2, ox + 12:ox + W - 12] = (40, 40, 160) # tail lights
    car += noise(rng, *car.shape[:2], 1.0, 2)[..., None]

    M = cv2.getRotationMatrix2D(((W + 40) / 2, (L + 40) / 2), angle - 90, 1.0)
    big = int(np.hypot(L + 40, W + 40)) + 4
    M[0, 2] += (big - (W + 40)) / 2
    M[1, 2] += (big - (L + 40)) / 2
    car_r = cv2.warpAffine(car, M, (big, big))
    m_r = cv2.warpAffine(m, M, (big, big))
    x0, y0 = int(cx - big / 2), int(cy - big / 2)
    sx, sy = sun
    region = shadow[y0 + sy:y0 + sy + big, x0 + sx:x0 + sx + big]
    region[:] = np.maximum(region, cv2.GaussianBlur(m_r, (0, 0), 6)[:region.shape[0], :region.shape[1]])
    reg = img[y0:y0 + big, x0:x0 + big]
    a = m_r[..., None]
    reg[:] = reg * (1 - a) + car_r * a


# ---------------------------------------------------------------- frames
FRAMES = {
    # name: (light gain, color tint BGR, sun shadow offset, building shadow polygon (top-down) or None, noise, cars)
    # cars: (space index, color, dx, dy, angle offset)
    "empty_reference": (0.95, (1.0, 1.0, 1.0), (10, 8), None, 2.5, []),
    "lot_0900": (1.05, (1.02, 1.0, 0.98), (16, 12), None, 2.5,
                 [(0, "white", 0, 5, 0), (2, "silver", 8, 0, 2), (3, "red", -5, 10, -1), (7, "black", 3, 0, 0),
                  (11, "blue", 0, -8, 0), (12, "grey", -6, 0, 3), (16, "white", 4, 0, 0)]),
    "lot_1200": (1.15, (1.0, 1.0, 1.0), (4, 6), None, 2.5,
                 [(0, "white", 0, 5, 0), (1, "beige", 0, 0, 0), (2, "silver", 8, 0, 2), (3, "red", -5, 10, -1),
                  (4, "black", 0, 0, 1), (5, "green", 0, 0, 0), (6, "grey", 6, 0, -2), (7, "black", 3, 0, 0),
                  (8, "white", -4, 4, 0), (10, "silver", 0, 0, 0), (11, "blue", 0, -8, 0), (12, "grey", -6, 0, 3),
                  (13, "white", 0, 0, 0), (14, "red", 4, -6, 0), (15, "black", 0, 0, 0), (17, "silver", 30, 0, 4),
                  (19, "beige", 0, 0, 0)]),
    "lot_1730": (0.85, (0.92, 0.98, 1.08), (34, 20),
                 [(1000, 600), (1600, 600), (1600, 1000), (700, 1000)], 3.0,
                 [(1, "beige", 0, 0, 0), (4, "black", 0, 0, 1), (5, "green", 0, 0, 0), (9, "grey", 0, 6, 0),
                  (13, "white", 0, 0, 0), (15, "black", 0, 0, 0), (17, "silver", 30, 0, 4), (3, "black", -5, 0, 0)]),
    "lot_2000": (0.55, (1.08, 1.0, 0.9), (0, 0), None, 4.5,
                 [(4, "black", 0, 0, 1), (9, "grey", 0, 6, 0), (15, "black", 0, 0, 0), (16, "red", 0, 0, 0)]),
}


def render(name, base):
    gain, tint, sun, bshadow, nz, cars = FRAMES[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))       # stable seed per frame
    img = base.copy()
    shadow = np.zeros((WH, WW), np.float32)
    for idx, color, dx, dy, dang in cars:
        x0, y0, x1, y1 = slot_rect(idx)
        cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        ang = (90 if idx >= 10 else -90) + dang                    # nose towards the lane
        draw_car(img, shadow, rng, cx, cy, ang, color, length=int(rng.integers(215, 240)), width=int(rng.integers(86, 95)), sun=sun)
    light = np.ones((WH, WW), np.float32)
    light *= 1 - 0.45 * shadow
    if bshadow is not None:
        b = np.zeros((WH, WW), np.uint8)
        cv2.fillPoly(b, [np.array(bshadow, np.int32)], 255)
        light *= 1 - 0.5 * cv2.GaussianBlur(b, (0, 0), 12) / 255.0
    img = img * light[..., None]
    # perspective (camera on a pole) + lens blur, light, noise
    src = np.float32([[0, 0], [WW - 1, 0], [WW - 1, WH - 1], [0, WH - 1]])
    M = cv2.getPerspectiveTransform(src, np.float32(CAM_QUAD))
    cam = cv2.warpPerspective(img, M, CAM_SIZE, flags=cv2.INTER_AREA, borderValue=(95, 120, 110))
    cam[:150] = np.array([170, 150, 120], np.float32) * np.linspace(1.0, 0.75, 150)[:, None, None]   # buildings/sky band
    cam = cv2.GaussianBlur(cam, (0, 0), 0.8)
    cam = cam * gain * np.array(tint, np.float32)
    cam += np.random.default_rng(len(name)).normal(0, nz, cam.shape)
    return np.clip(cam, 0, 255).astype(np.uint8), M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples/frames", help="output folder (default: examples/frames)")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    base = ground()
    M = None
    for name in FRAMES:
        img, M = render(name, base)
        cv2.imwrite(os.path.join(out, f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    slots = []
    for i in range(20):
        x0, y0, x1, y1 = slot_rect(i)
        pts = cv2.perspectiveTransform(np.float32([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]]), M).reshape(4, 2)
        slots.append({"id": slot_name(i), "points": [[round(float(x), 1), round(float(y), 1)] for x, y in pts]})
    with open(os.path.join(out, "slots.json"), "w") as f:
        json.dump({"image_size": list(CAM_SIZE), "slots": slots}, f, indent=1)

    with open(os.path.join(out, "ground_truth.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "slot", "occupied"])
        for name, spec in FRAMES.items():
            if name == "empty_reference":
                continue
            taken = {c[0] for c in spec[5]}
            for i in range(20):
                wr.writerow([f"{name}.jpg", slot_name(i), int(i in taken)])
    print("Wrote demo images to", out)


if __name__ == "__main__":
    main()
