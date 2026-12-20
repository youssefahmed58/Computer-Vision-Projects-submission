"""
Draws the SYNTHETIC demo images and video used in the README (nothing here is real footage).

    python make_synthetic_court.py              # writes everything into examples/
    python make_synthetic_court.py --out my_dir # write somewhere else

A virtual camera looks at a 3D court (surface, painted lines, net, boards, players, ball), so the lines have
true perspective. It creates, for four sports:
  * synthetic_court.jpg / synthetic_court_clay.jpg   two tennis photos (hard court, clay court with players on the lines)
  * synthetic_court_sample.mp4                       a tennis video with a moving camera, players and a ball
  * synthetic_court_basketball.jpg / _volleyball.jpg / _badminton.jpg

Needs: opencv-python-headless, numpy (and ffmpeg for the video, if you have it)
"""
import argparse
import math
import os
import shutil
import subprocess

import cv2
import numpy as np

W_IMG, H_IMG = 1280, 720
SS = 2                                   # supersampling for smooth thin lines
LINE_W = 0.10                            # painted line width in meters (a little wide so far lines stay visible)


# ---------------------------------------------------------------- court models (meters)
def rect(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


def tennis():
    w, l, s, sv = 10.97, 23.77, 1.37, 6.40
    lines = rect(0, 0, w, l) + [((s, 0), (s, l)), ((w - s, 0), (w - s, l)),
                                ((s, l / 2 - sv), (w - s, l / 2 - sv)), ((s, l / 2 + sv), (w - s, l / 2 + sv)),
                                ((w / 2, l / 2 - sv), (w / 2, l / 2 + sv))]
    return dict(width=w, length=l, lines=lines, net=dict(height=0.914, post=1.07, over=0.914), margin=(3.6, 5.5))


def badminton():
    w, l = 6.10, 13.40
    lines = rect(0, 0, w, l) + [((0.46, 0), (0.46, l)), ((w - 0.46, 0), (w - 0.46, l)),
                                ((0, l / 2 - 1.98), (w, l / 2 - 1.98)), ((0, l / 2 + 1.98), (w, l / 2 + 1.98)),
                                ((0, 0.76), (w, 0.76)), ((0, l - 0.76), (w, l - 0.76)),
                                ((w / 2, 0), (w / 2, l / 2 - 1.98)), ((w / 2, l / 2 + 1.98), (w / 2, l))]
    return dict(width=w, length=l, lines=lines, net=dict(height=1.52, post=1.55, over=0.1), margin=(2.0, 2.5))


def volleyball():
    w, l = 9.0, 18.0
    lines = rect(0, 0, w, l) + [((0, l / 2), (w, l / 2)), ((0, l / 2 - 3), (w, l / 2 - 3)), ((0, l / 2 + 3), (w, l / 2 + 3))]
    return dict(width=w, length=l, lines=lines, net=dict(height=2.43, post=2.43, over=0.5), margin=(3.0, 3.0))


def basketball():
    w, l = 15.0, 28.0
    x0, x1 = (w - 4.9) / 2, (w + 4.9) / 2
    lines = rect(0, 0, w, l) + [((0, l / 2), (w, l / 2)),
                                ((x0, 0), (x0, 5.8)), ((x1, 0), (x1, 5.8)), ((x0, 5.8), (x1, 5.8)),
                                ((x0, l), (x0, l - 5.8)), ((x1, l), (x1, l - 5.8)), ((x0, l - 5.8), (x1, l - 5.8))]
    paint = [(x0, 0, x1, 5.8), (x0, l - 5.8, x1, l)]
    return dict(width=w, length=l, lines=lines, net=None, margin=(2.0, 2.0), paint=paint)


COURTS = dict(tennis=tennis(), badminton=badminton(), volleyball=volleyball(), basketball=basketball())

# BGR colors: inner court, surrounding floor, (extra paint)
LOOKS = dict(
    hard=dict(inner=(170, 105, 45), outer=(95, 140, 60)),
    clay=dict(inner=(60, 110, 190), outer=(45, 80, 140)),
    badminton=dict(inner=(85, 140, 70), outer=(120, 85, 55)),
    volleyball=dict(inner=(70, 145, 215), outer=(170, 100, 40)),
    basketball=dict(inner=(100, 155, 210), outer=(60, 90, 130), paint=(70, 80, 170)),
)

# camera = (position, look-at point, horizontal field of view in degrees), in meters from the court center
SCENES = dict(
    tennis=dict(sport="tennis", look="hard", cam=((1.0, -24.0, 14.0), (0.0, 2.0, 0.0), 78),
                people=[((1.5, -13.4), (245, 245, 245)), ((-2.2, 12.9), (40, 40, 220))], ball=(-0.5, -2.0, 1.6), seed=1),
    tennis_clay=dict(sport="tennis", look="clay", cam=((-5.0, -24.5, 13.5), (0.5, 1.0, 0.0), 80),
                     people=[((-5.3, -11.7), (255, 255, 255)), ((3.2, 5.5), (60, 200, 255)), ((1.0, 12.4), (200, 60, 60))],
                     ball=(2.0, -6.0, 2.2), seed=2),
    basketball=dict(sport="basketball", look="basketball", cam=((-24.0, 0.5, 14.0), (0.0, 0.0, 0.0), 90),
                    people=[((-3, -4), (40, 40, 230)), ((2, 3), (240, 240, 240)), ((5, -2), (40, 40, 230)),
                            ((-6, 5), (240, 240, 240)), ((0, 8), (40, 40, 230))], ball=(2.5, 2.0, 2.2), seed=3),
    volleyball=dict(sport="volleyball", look="volleyball", cam=((1.0, -20.0, 11.0), (0.0, 0.5, 0.0), 78),
                    people=[((-2, -5), (240, 240, 240)), ((1.5, -3.5), (240, 240, 240)), ((-1.5, 6), (40, 40, 220)),
                            ((2.5, 4.5), (40, 40, 220))], ball=(0.5, 0.5, 3.6), seed=4),
    badminton=dict(sport="badminton", look="badminton", cam=((0.6, -14.5, 8.5), (0.0, 0.5, 0.0), 78),
                   people=[((0.8, -4.2), (245, 245, 245)), ((-0.8, 4.4), (40, 40, 220))], ball=(0.2, 0.5, 2.3), seed=5),
)


# ---------------------------------------------------------------- camera
class Camera:
    """Pinhole camera. World: x to the right, y along the court, z up; origin = court center."""

    def __init__(self, pos, target, hfov):
        self.C = np.array(pos, float)
        f = np.array(target, float) - self.C
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        self.R = np.stack([right, down, f])
        self.fx = (W_IMG / 2) / math.tan(math.radians(hfov) / 2)

    def project(self, pts):
        pc = (self.R @ (np.atleast_2d(np.asarray(pts, float)) - self.C).T).T
        z = np.maximum(pc[:, 2], 0.05)
        return np.stack([self.fx * pc[:, 0] / z + W_IMG / 2, self.fx * pc[:, 1] / z + H_IMG / 2], 1), z


def to_world(court, x, y, z=0.0):
    return (x - court["width"] / 2, y - court["length"] / 2, z)


def court_corners_px(cam, court):
    """Ground truth: image position of the 4 outer corners, ordered top-left, top-right, bottom-right, bottom-left."""
    w, l = court["width"], court["length"]
    pts, _ = cam.project([to_world(court, *p) for p in ((0, 0), (w, 0), (w, l), (0, l))])
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


# ---------------------------------------------------------------- drawing
def fill3d(img, cam, pts3d, color):
    p, _ = cam.project(pts3d)
    cv2.fillPoly(img, [np.round(p * SS).astype(np.int32)], color, cv2.LINE_AA)


def line3d(img, cam, a, b, color, width=LINE_W):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0], 0.0]) * width / 2
    fill3d(img, cam, [a + n, b + n, b - n, a - n], color)


def background(seed):
    """Dark stands with a colorful crowd (fixed per scene)."""
    rng = np.random.default_rng(seed + 100)
    img = np.zeros((H_IMG * SS, W_IMG * SS, 3), np.uint8)
    img[:] = (45, 38, 34)
    for _ in range(2500):
        c = tuple(int(v) for v in rng.integers(40, 230, 3))
        cv2.circle(img, (int(rng.integers(0, W_IMG * SS)), int(rng.integers(0, H_IMG * SS))), int(rng.integers(3, 9)), c, -1)
    return cv2.GaussianBlur(img, (0, 0), 6)


def person(img, cam, pos, color, height=1.75):
    foot, head = np.array((pos[0], pos[1], 0.0)), np.array((pos[0], pos[1], height))
    pf, zf = cam.project(foot)
    ph, _ = cam.project(head)
    pm, _ = cam.project(foot + (head - foot) * 0.5)
    pk, _ = cam.project(foot + (head - foot) * 0.45)
    k = cam.fx * SS / zf[0]
    shadow = np.array([[pos[0] + 0.55 * math.cos(t), pos[1] + 0.3 * math.sin(t) - 0.1, 0.0] for t in np.linspace(0, 6.28, 20)])
    ov = img.copy()
    cv2.fillPoly(ov, [np.round(cam.project(shadow)[0] * SS).astype(np.int32)], (20, 20, 20), cv2.LINE_AA)
    img[:] = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
    cv2.line(img, tuple(np.round(pf[0] * SS).astype(int)), tuple(np.round(pk[0] * SS).astype(int)), (60, 60, 60), max(1, int(0.28 * k)), cv2.LINE_AA)
    cv2.line(img, tuple(np.round(pk[0] * SS).astype(int)), tuple(np.round(ph[0] * SS + (pm[0] - ph[0]) * 0.28 * SS * 0).astype(int)), color, max(1, int(0.45 * k)), cv2.LINE_AA)
    cv2.circle(img, tuple(np.round(ph[0] * SS).astype(int)), max(2, int(0.11 * k)), (140, 170, 220), -1, cv2.LINE_AA)


def ball(img, cam, pos):
    p, z = cam.project(pos)
    g, _ = cam.project((pos[0], pos[1], 0.0))
    r = max(2, int(0.045 * cam.fx * SS / z[0]))
    cv2.ellipse(img, tuple(np.round(g[0] * SS).astype(int)), (r, max(1, r // 2)), 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.circle(img, tuple(np.round(p[0] * SS).astype(int)), r, (60, 235, 215), -1, cv2.LINE_AA)


def render(scene, cam_override=None, people=None, ball_pos=None, bg=None):
    """Draw one frame (BGR, 1280x720)."""
    court = COURTS[scene["sport"]]
    look = LOOKS[scene["look"]]
    cam = Camera(*(cam_override or scene["cam"]))
    img = (bg if bg is not None else background(scene["seed"])).copy()
    w, l = court["width"], court["length"]
    mx, my = court["margin"]
    hw, hl = w / 2, l / 2

    fill3d(img, cam, [(-hw - mx, -hl - my, 0), (hw + mx, -hl - my, 0), (hw + mx, hl + my, 0), (-hw - mx, hl + my, 0)], look["outer"])
    fill3d(img, cam, [(-hw, -hl, 0), (hw, -hl, 0), (hw, hl, 0), (-hw, hl, 0)], look["inner"])
    for x0, y0, x1, y1 in court.get("paint", []):
        fill3d(img, cam, [to_world(court, x0, y0), to_world(court, x1, y0), to_world(court, x1, y1), to_world(court, x0, y1)], look["paint"])
    for a, b in court["lines"]:
        line3d(img, cam, to_world(court, *a), to_world(court, *b), (245, 245, 245))

    # painted "logo" letters on the floor behind the far end: look-alikes of lines
    for k in range(6):
        cx = -3.0 + k * 1.2
        fill3d(img, cam, [(cx, hl + my * 0.45, 0), (cx + 0.7, hl + my * 0.45, 0), (cx + 0.7, hl + my * 0.45 + 0.45, 0), (cx, hl + my * 0.45 + 0.45, 0)], (235, 235, 235))

    # boards on the sides that are behind the court (seen from the camera)
    sides = [((0, hl + my), (1, 0), hw + mx), ((0, -hl - my), (1, 0), hw + mx), ((hw + mx, 0), (0, 1), hl + my), ((-hw - mx, 0), (0, 1), hl + my)]
    for (cx, cy), (dx, dy), half in sides:
        if np.linalg.norm(cam.C[:2] - (cx, cy)) < np.linalg.norm(cam.C[:2]):
            continue
        d = np.array([dx, dy, 0.0])
        c0 = np.array([cx, cy, 0.0])
        fill3d(img, cam, [c0 - d * half, c0 + d * half, c0 + d * half + (0, 0, 1.0), c0 - d * half + (0, 0, 1.0)], (60, 45, 40))
        for t in np.arange(-half + 1.0, half - 1.5, 2.6):
            fill3d(img, cam, [c0 + d * t + (0, 0, 0.25), c0 + d * (t + 1.6) + (0, 0, 0.25), c0 + d * (t + 1.6) + (0, 0, 0.75), c0 + d * t + (0, 0, 0.75)], (240, 240, 240))

    def draw_net():
        net = court["net"]
        if not net:
            return
        o = net["over"]
        a, b = (-hw - o, 0.0), (hw + o, 0.0)
        ov = img.copy()
        fill3d(ov, cam, [(a[0], 0, 0), (b[0], 0, 0), (b[0], 0, net["height"]), (a[0], 0, net["height"])], (35, 35, 35))
        img[:] = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
        fill3d(img, cam, [(a[0], 0, net["height"] - 0.09), (b[0], 0, net["height"] - 0.09), (b[0], 0, net["height"]), (a[0], 0, net["height"])], (240, 240, 240))
        for x in (a[0], b[0]):
            fill3d(img, cam, [(x - 0.05, 0, 0), (x + 0.05, 0, 0), (x + 0.05, 0, net["post"]), (x - 0.05, 0, net["post"])], (50, 50, 50))

    things = [(cam.project((p[0][0], p[0][1], 0.0))[1][0], "p", p) for p in (people if people is not None else scene["people"])]
    bp = ball_pos if ball_pos is not None else scene["ball"]
    things.append((cam.project(bp)[1][0], "b", bp))
    net_depth = cam.project((0, 0, 0.5))[1][0]
    things.append((net_depth, "n", None))
    for _, kind, obj in sorted(things, key=lambda t: -t[0]):         # far to near
        if kind == "p":
            person(img, cam, obj[0], obj[1])
        elif kind == "b":
            ball(img, cam, obj)
        else:
            draw_net()

    out = cv2.resize(img, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)
    out *= (1.05 - 0.22 * (((xx - W_IMG / 2) / W_IMG) ** 2 + ((yy - H_IMG / 2) / H_IMG) ** 2) * 2)[..., None]
    out = cv2.GaussianBlur(out, (0, 0), 0.7)
    out += np.random.default_rng(scene["seed"]).normal(0, 2.5, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the tennis video
def make_video(path, seconds=5, fps=25):
    scene = SCENES["tennis"]
    bg = background(scene["seed"])
    raw = path + ".raw.mp4"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W_IMG, H_IMG))
    n = seconds * fps
    for i in range(n):
        t = i / fps
        cam = ((1.0 + 3.0 * math.sin(2 * math.pi * t / 5.0), -24.0 + 1.0 * math.sin(2 * math.pi * t / 4.0), 14.0 + 0.5 * math.sin(2 * math.pi * t / 3.0)),
               (1.2 * math.sin(2 * math.pi * t / 5.0), 2.0, 0.0), 78)
        people = [((3.0 * math.sin(2 * math.pi * t / 3.0), -13.4), (245, 245, 245)),
                  ((-2.5 * math.sin(2 * math.pi * t / 4.0), 12.9), (40, 40, 220))]
        s = (t / seconds)
        ball_pos = (-3 + 6 * (0.5 - 0.5 * math.cos(2 * math.pi * 2 * s)), -10 + 20 * abs(math.sin(math.pi * 2 * s)) - 10 * 0, 1.0 + 1.6 * abs(math.sin(2 * math.pi * 4 * s)))
        vw.write(render(scene, cam_override=cam, people=people, ball_pos=ball_pos, bg=bg))
    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", raw, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "27", "-preset", "veryfast", path], check=True)
        os.remove(raw)
    else:
        os.replace(raw, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples", help="output folder (default: examples)")
    ap.add_argument("--no-video", action="store_true", help="skip the video (faster)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = dict(tennis="synthetic_court.jpg", tennis_clay="synthetic_court_clay.jpg", basketball="synthetic_court_basketball.jpg",
                 volleyball="synthetic_court_volleyball.jpg", badminton="synthetic_court_badminton.jpg")
    for key, fn in names.items():
        cv2.imwrite(os.path.join(args.out, fn), render(SCENES[key]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", fn)
    if not args.no_video:
        make_video(os.path.join(args.out, "synthetic_court_sample.mp4"))
        print("wrote synthetic_court_sample.mp4")


if __name__ == "__main__":
    main()
