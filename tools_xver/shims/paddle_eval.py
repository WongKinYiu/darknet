"""PaddleDetection tools/eval.py with pycocotools (and cv2) imported before paddle: after `import paddle` (2.6 wheels)
the pycocotools C extension import fails with a zlib error. Usage: python paddle_eval.py <tools/eval.py> <args...>"""
import runpy
import sys

import pycocotools.mask  # noqa: F401
import pycocotools.coco  # noqa: F401
import cv2  # noqa: F401

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, ".")
runpy.run_path(script, run_name="__main__")
