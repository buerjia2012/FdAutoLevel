import os, subprocess, sys, math
import numpy as np, cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(ROOT, "test_core.exe")
TMP = os.path.join(ROOT, "test_tmp")
os.makedirs(TMP, exist_ok=True)

def dump_and_run(name, rgb, out_img=None):
    h, w = rgb.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = rgb.astype(np.float32)[..., ::-1] / 255.0  # input rgb is BGR from cv2
    raw = os.path.join(TMP, name + ".raw")
    rgba.tofile(raw)
    args = [EXE, raw, str(w), str(h)]
    out_raw = None
    if out_img:
        out_raw = os.path.join(TMP, name + "_out.raw")
        args.append(out_raw)
    p = subprocess.run(args, capture_output=True, text=True)
    print(name, "->", p.stdout.strip(), p.stderr.strip())
    if out_raw and os.path.exists(out_raw):
        data = np.fromfile(out_raw, np.float32).reshape(h, w, 4)
        bgr = (np.clip(data[..., :3][..., ::-1], 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(TMP, name + "_out.jpg"), bgr)

# synthetic: flat grid, then rotate whole image to simulate camera roll
for ang in [0.0, 2.5, -4.0, 6.0]:
    w, h = 540, 960
    base = np.full((h + 200, w + 200, 3), 230, np.uint8)
    for y0 in range(60, h + 160, 140):
        cv2.line(base, (0, y0), (w + 199, y0), (30, 30, 30), 4)
    for x0 in range(70, w + 160, 110):
        cv2.line(base, (x0, 0), (x0, h + 199), (150, 170, 190), 7)
    M = cv2.getRotationMatrix2D(((w + 200) / 2, (h + 200) / 2), -ang, 1.0)
    rot = cv2.warpAffine(base, M, (w + 200, h + 200), borderMode=cv2.BORDER_REPLICATE)
    img = rot[100:100 + h, 100:100 + w].copy()
    dump_and_run(f"synth_{ang}", img, out_img=True)

# real source frames
files = [
    (r"F:\02_视频素材\探店\03_门头海报\IMG_3555.MOV", 1.0),
    (r"F:\02_视频素材\探店\05_点单等菜\IMG_3576.MOV", 5.0),
    (r"F:\02_视频素材\探店\08_试吃口播\辣椒炒肉\IMG_3593.MOV", 88.0),
    (r"F:\02_视频素材\探店\09_结尾总结\IMG_3611.MOV", 20.0),
]
for i, (path, t) in enumerate(files):
    if not os.path.exists(path):
        print("missing", path)
        continue
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("read failed", path)
        continue
    dump_and_run(f"real_{i}", frame, out_img=True)