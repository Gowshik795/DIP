"""Unit II - Colour image processing."""
from .common import *
from .unit1 import smooth, sharpen
TITLE = "Unit II: Colour"

def models(a, p):
    m = p["model"]
    if m == "cmy": return 255 - a
    code = {"rgb": None, "hsv": cv2.COLOR_BGR2HSV, "lab": cv2.COLOR_BGR2LAB, "ycrcb": cv2.COLOR_BGR2YCrCb}[m]
    c = a[:, :, ::-1] if code is None else cv2.cvtColor(a, code)
    return cv2.cvtColor(np.hstack(cv2.split(c)), cv2.COLOR_GRAY2BGR)  # three channels side by side

def pseudo(a, p):
    return cv2.applyColorMap(gray(a), getattr(cv2, "COLORMAP_" + p["map"].upper()))

def transform(a, p):
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:, :, 0] = (hsv[:, :, 0] + int(p["hue"])) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * p["sat"], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def segment(a, p):
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    diff = np.abs(hsv[:, :, 0].astype(int) - int(p["hue"]))
    mask = (np.minimum(diff, 180 - diff) <= p["range"]) & (hsv[:, :, 1] > 40)
    return cv2.bitwise_and(a, a, mask=mask.astype(np.uint8) * 255)

OPS = {
    "models": ("Colour models", models, [C("model", "Model", "rgb", "hsv", "cmy", "lab", "ycrcb")]),
    "pseudo": ("Pseudo colour", pseudo, [C("map", "Colour map", "jet", "hot", "bone", "ocean")]),
    "smooth": ("Colour smoothing", smooth, [C("filter", "Filter", "mean", "gaussian", "median"), S("size", "Kernel size", 3, 15, 5, 2)]),
    "sharpen": ("Colour sharpening", sharpen, [C("filter", "Filter", "unsharp", "laplacian"), S("amount", "Amount", 0.2, 3, 1, 0.1)]),
    "transform": ("Colour transformation", transform, [S("hue", "Hue shift", 0, 179, 30), S("sat", "Saturation", 0, 2, 1.3, 0.1)]),
    "segment": ("Colour segmentation", segment, [S("hue", "Target hue", 0, 179, 100), S("range", "Hue range", 3, 60, 20)]),
}
