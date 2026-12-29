"""Unit IV - Segmentation."""
from .common import *
TITLE = "Unit IV: Segmentation"

def edges(a, p):
    g = gray(a)
    if p["detector"] == "sobel":
        return u8(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 2)
    if p["detector"] == "laplacian": return cv2.convertScaleAbs(cv2.Laplacian(g, cv2.CV_16S))
    k = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)  # Prewitt
    return u8(np.abs(cv2.filter2D(g, cv2.CV_32F, k)) + np.abs(cv2.filter2D(g, cv2.CV_32F, k.T)))

def linking(a, p):
    return cv2.Canny(cv2.GaussianBlur(gray(a), (5, 5), 0), p["low"], p["high"])

def binary(a):
    return cv2.threshold(cv2.GaussianBlur(gray(a), (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def boundary(a, p):
    found = cv2.findContours(binary(a), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    return cv2.drawContours(a.copy(), found, -1, (0, 0, 255), 2), {"Boundaries found": len(found)}, None

def threshold(a, p):
    g = gray(a)
    if p["method"] == "otsu": return binary(a)
    if p["method"] == "global": return cv2.threshold(g, p["value"], 255, cv2.THRESH_BINARY)[1]
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)

def region(a, p):
    h, w = a.shape[:2]; d = int(p["tolerance"])
    seed = (int(p["x"] / 100 * (w - 1)), int(p["y"] / 100 * (h - 1)))
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(cv2.GaussianBlur(a, (5, 5), 0), mask, seed, 0, (d,) * 3, (d,) * 3, cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | 4 | (255 << 8))
    out = a.copy(); out[mask[1:-1, 1:-1] > 0] = (0, 255, 0)
    cv2.circle(out, seed, 5, (0, 0, 255), -1)
    return out

def watershed(a, p):
    k = np.ones((3, 3), np.uint8)
    th = cv2.morphologyEx(binary(a), cv2.MORPH_OPEN, k, iterations=2)
    dist = cv2.distanceTransform(th, cv2.DIST_L2, 5)
    fg = (dist > p["marker"] * dist.max()).astype(np.uint8) * 255
    markers = cv2.connectedComponents(fg)[1] + 1
    markers[cv2.subtract(cv2.dilate(th, k, iterations=3), fg) == 255] = 0
    markers = cv2.watershed(a, markers)
    out = a.copy(); out[markers == -1] = (0, 0, 255)
    return out

OPS = {
    "edges": ("Edge detection", edges, [C("detector", "Detector", "sobel", "prewitt", "laplacian")]),
    "linking": ("Edge linking (Canny)", linking, [S("low", "Low threshold", 0, 255, 60), S("high", "High threshold", 0, 255, 150)]),
    "boundary": ("Boundary detection", boundary, []),
    "threshold": ("Thresholding", threshold, [C("method", "Method", "otsu", "global", "adaptive"), S("value", "Global value", 0, 255, 127)]),
    "region": ("Region growing", region, [S("x", "Seed X (%)", 0, 100, 50), S("y", "Seed Y (%)", 0, 100, 10), S("tolerance", "Tolerance", 1, 80, 20)]),
    "watershed": ("Morphological watershed", watershed, [S("marker", "Marker level", 0.1, 0.9, 0.4, 0.05)]),
}
