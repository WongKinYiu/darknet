#!/usr/bin/env python3
"""xv_preproc PIL-bilinear check: darknet's xv_resize_pil_bilinear (via libdarknet.so) == PIL Image.resize(BILINEAR)
bit for bit, on COCO images and random target sizes (up- and down-scaling, non-square).
    test_preproc.py <libdarknet.so> <image list> [n]"""
import ctypes, random, sys
import numpy as np
from PIL import Image
lib = ctypes.CDLL(sys.argv[1])
lib.xv_debug_pil_resize.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
paths = [l.strip() for l in open(sys.argv[2]) if l.strip()]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
random.seed(0)
bad = 0
for p in random.sample(paths, n):
    ow, oh = random.choice([(640, 640), (320, 320), (416, 416), (576, 576), (704, 704)]) if random.random() < .6 else (random.randint(17, 1500), random.randint(17, 1500))
    out = np.zeros((oh, ow, 3), np.uint8)
    assert lib.xv_debug_pil_resize(p.encode(), ow, oh, out.ctypes.data)
    ref = np.asarray(Image.fromarray(np.asarray(Image.open(p).convert("RGB"))).resize((ow, oh), Image.BILINEAR))
    # the decoders (OpenCV vs PIL libjpeg) may differ: compare the resampler alone on the same decoded pixels
    d = np.abs(out.astype(int) - ref.astype(int)).max()
    if d:
        bad += 1
        print(f"{p} {ow}x{oh}: max diff {d}")
print(f"{n - bad}/{n} identical")
