"""
Draws the SYNTHETIC demo images used in the README (nothing here is real exam data).

    python make_synthetic_sheet.py              # writes everything into examples/
    python make_synthetic_sheet.py --out my_dir # write somewhere else

It creates:
  * blank_answer_sheet.png   a printable 20-question, 5-choice sheet that matches the notebook's default settings
  * synthetic_sheet.jpg      "photo" of a filled-in sheet on a desk (a few wrong, blank and double-marked answers)
  * synthetic_sheet_2.jpg    a second, messier photo (rotated, shadow, one light pencil mark)

Needs only: opencv-python-headless, numpy
"""
import argparse
import os

import cv2
import numpy as np

KEY = "BDACEABCDECAEBDACBED"          # same answer key as the notebook default
LETTERS = "ABCDE"
QUESTIONS, COLUMNS = 20, 2
SHEET_W, SHEET_H = 1000, 1414           # A4 proportions
RADIUS = 17                             # bubble radius in pixels (at scale 1)


# ---------------------------------------------------------------- the flat sheet
def bubble_center(q, c):
    """Pixel center of choice c (0-4) for question q (1-20), at scale 1."""
    per_col = QUESTIONS // COLUMNS
    col, row = divmod(q - 1, per_col)
    block_x = (90, 560)[col]
    return block_x + 90 + c * 68, 330 + row * 100


def blank_sheet(scale=1.0):
    img = np.full((SHEET_H, SHEET_W, 3), (248, 250, 250), np.uint8)
    ink, grey = (45, 45, 45), (150, 150, 150)

    title = "ANSWER SHEET"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 1.6, 2)
    cv2.putText(img, title, ((SHEET_W - tw) // 2, 110), cv2.FONT_HERSHEY_DUPLEX, 1.6, ink, 2, cv2.LINE_AA)
    cv2.putText(img, "Demo sheet - synthetic", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, grey, 1, cv2.LINE_AA)
    cv2.putText(img, "Name:", (60, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ink, 2, cv2.LINE_AA)
    cv2.line(img, (170, 218), (560, 218), ink, 2)
    cv2.putText(img, "ID:", (600, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ink, 2, cv2.LINE_AA)
    cv2.line(img, (660, 218), (940, 218), ink, 2)
    cv2.putText(img, "Use a dark pencil. Fill ONE bubble per question completely.", (60, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 1, cv2.LINE_AA)

    for q in range(1, QUESTIONS + 1):
        x0, y = bubble_center(q, 0)
        if q % 2 == 0:  # light row shading, like many printed forms
            cv2.rectangle(img, (x0 - 85, y - 42), (x0 + 4 * 68 + 45, y + 42), (238, 240, 240), -1)
        cv2.putText(img, f"{q}", (x0 - 78 if q < 10 else x0 - 84, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 2, cv2.LINE_AA)
        for c in range(5):
            cx, cy = bubble_center(q, c)
            cv2.circle(img, (cx, cy), RADIUS, ink, 2, cv2.LINE_AA)
            (lw, lh), _ = cv2.getTextSize(LETTERS[c], cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(img, LETTERS[c], (cx - lw // 2, cy + lh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, grey, 1, cv2.LINE_AA)

    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return img


def pencil_mark(sheet, cx, cy, rng, light=False):
    """Draw a graphite-looking mark. light=True is a quick diagonal scribble (about 60% filled)."""
    r = RADIUS
    pad = r + 6
    patch = sheet[cy - pad: cy + pad, cx - pad: cx + pad]
    mask = np.zeros(patch.shape[:2], np.uint8)
    if light:
        for k in range(-2 * pad, 2 * pad, 7):
            cv2.line(mask, (k, 0), (k + 2 * pad, 2 * pad), 255, 3, cv2.LINE_AA)
        inside = np.zeros_like(mask)
        cv2.circle(inside, (pad, pad), r - 3, 255, -1)
        mask = cv2.bitwise_and(mask, inside)
        strength = 0.8
    else:
        center = (pad + int(rng.integers(-1, 2)), pad + int(rng.integers(-1, 2)))
        cv2.ellipse(mask, center, (r - 2, r - 3), int(rng.integers(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
        strength = 0.92
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    tone = np.clip(rng.normal(70, 14, mask.shape), 30, 130)
    a = (mask / 255.0 * strength)[..., None]
    patch[:] = np.clip(patch * (1 - a) + tone[..., None] * a, 0, 255).astype(np.uint8)


def filled_sheet(answers, light=(), seed=0):
    """answers: {question: set of letters}. light: questions whose mark is a light scribble."""
    rng = np.random.default_rng(seed)
    img = blank_sheet()
    for q, letters in answers.items():
        for ch in letters:
            cx, cy = bubble_center(q, LETTERS.index(ch))
            pencil_mark(img, cx, cy, rng, light=q in light)
    return img


# ---------------------------------------------------------------- the "photo"
def desk(h, w, rng):
    base = np.array([62, 104, 158], np.float32)                       # BGR wood tan
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=70, sigmaY=1.3)
    grain = grain / grain.std() * 9
    img = base + grain[..., None] * np.array([0.8, 1.0, 1.2], np.float32)
    for y in (int(h * 0.31), int(h * 0.67)):                           # plank gaps
        cv2.line(img, (0, y), (w, y + 6), (25, 45, 75), 3)
    return img


def draw_pencil(img, p0, p1, width=34):
    """Yellow pencil lying on the desk from eraser end p0 to tip p1."""
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    L = np.linalg.norm(p1 - p0)

    def quad(a, b, hw):
        pts = [p0 + d * a + n * hw, p0 + d * b + n * hw, p0 + d * b - n * hw, p0 + d * a - n * hw]
        return np.array(pts, np.int32)

    h = width / 2
    cv2.fillPoly(img, [quad(0, 34, h)], (150, 140, 230))               # eraser
    cv2.fillPoly(img, [quad(34, 62, h)], (190, 190, 190))              # metal band
    cv2.fillPoly(img, [quad(62, L - 70, h)], (40, 200, 240))           # body
    cv2.fillPoly(img, [quad(62, L - 70, h * 0.18)], (25, 150, 200))    # shading stripe
    tip = [p0 + d * (L - 70) + n * h, p0 + d * (L - 70) - n * h, p0 + d * L]
    cv2.fillPoly(img, [np.array(tip, np.int32)], (150, 190, 225))      # sharpened wood
    tip2 = [p0 + d * (L - 20) + n * h * 0.3, p0 + d * (L - 20) - n * h * 0.3, p0 + d * L]
    cv2.fillPoly(img, [np.array(tip2, np.int32)], (60, 60, 60))        # graphite


def photograph(sheet, quad, seed, pencil, shadow=None, size=(1280, 1700)):
    """Place the flat sheet on a desk with perspective, shading, shadows and camera noise."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = desk(h, w, rng)
    draw_pencil(img, *pencil)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)

    src = np.array([[0, 0], [SHEET_W - 1, 0], [SHEET_W - 1, SHEET_H - 1], [0, SHEET_H - 1]], np.float32)
    quad = np.array(quad, np.float32)
    M = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(sheet, M, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(sheet.shape[:2], 255, np.uint8), M, (w, h), flags=cv2.INTER_LINEAR)

    # soft contact shadow under the paper
    drop = cv2.warpAffine(cv2.GaussianBlur(mask, (0, 0), 14), np.float32([[1, 0, 12], [0, 1, 18]]), (w, h))
    img = img * (1 - 0.45 * (drop / 255.0)[..., None])

    a = (cv2.GaussianBlur(mask, (3, 3), 0) / 255.0)[..., None]
    img = img * (1 - a) + warped.astype(np.float32) * a

    # lighting: gentle vignette, plus an optional soft shadow (a hand or a window frame)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 1.04 - 0.16 * (((xx - w * 0.45) / w) ** 2 + ((yy - h * 0.4) / h) ** 2) * 2
    if shadow is not None:
        sh = np.zeros((h, w), np.uint8)
        cv2.fillPoly(sh, [np.array(shadow, np.int32)], 255)
        sh = cv2.GaussianBlur(sh, (0, 0), 55) / 255.0
        light = light * (1 - 0.38 * sh)
    img = img * light[..., None]

    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = img + rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the demo students
def student_one():
    """16/20 correct: Q4 and Q13 wrong, Q8 left blank, Q17 double-marked."""
    ans = {q: {KEY[q - 1]} for q in range(1, QUESTIONS + 1)}
    ans[4], ans[13], ans[8], ans[17] = {"B"}, {"B"}, set(), {"C", "D"}
    return ans, ()


def student_two():
    """A weaker student with one blank answer and one light pencil mark."""
    rng = np.random.default_rng(7)
    ans = {}
    for q in range(1, QUESTIONS + 1):
        right = KEY[q - 1]
        if rng.random() < 0.6:
            ans[q] = {right}
        else:
            ans[q] = {str(rng.choice([c for c in LETTERS if c != right]))}
    ans[5] = set()
    return ans, (12,)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples", help="output folder (default: examples)")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)

    cv2.imwrite(os.path.join(out, "blank_answer_sheet.png"), blank_sheet(scale=2.0))

    ans, light = student_one()
    photo = photograph(filled_sheet(ans, light, seed=1),
                       quad=[(200, 170), (1000, 190), (1090, 1470), (110, 1420)], seed=1,
                       pencil=((180, 1625), (800, 1575)))
    cv2.imwrite(os.path.join(out, "synthetic_sheet.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])

    ans, light = student_two()
    photo = photograph(filled_sheet(ans, light, seed=2),
                       quad=[(260, 260), (1040, 180), (1130, 1410), (170, 1500)], seed=2,
                       pencil=((1180, 330), (1150, 1000)),
                       shadow=[(0, 700), (1280, 250), (1280, 900), (0, 1700)])
    cv2.imwrite(os.path.join(out, "synthetic_sheet_2.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("Wrote demo images to", out)


if __name__ == "__main__":
    main()
