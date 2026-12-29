"""Unit I - Introduction and image enhancement."""
from .common import *
TITLE = "Unit I: Enhancement"

def sampling(a, p):
    h, w = a.shape[:2]; f = int(p["factor"])
    small = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_NEAREST)
    step = 256 // int(p["levels"])
    return u8(cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST) // step * step + step // 2)

def graylevel(a, p):
    g = gray(a).astype(np.float32)
    if p["kind"] == "negative": return u8(255 - g)
    if p["kind"] == "log": return u8(255 * np.log1p(g) / np.log(256))
    if p["kind"] == "gamma": return u8(255 * (g / 255) ** p["gamma"])
    return norm(g)

def histogram(a, p):
    g = gray(a)
    return cv2.equalizeHist(g) if p["method"] == "global" else cv2.createCLAHE(2.0, (8, 8)).apply(g)

def logic(a, p):
    mask = np.zeros_like(a)
    h, w = a.shape[:2]
    cv2.circle(mask, (w // 2, h // 2), min(h, w) // 3, (255, 255, 255), -1)
    k = p["kind"]
    if k == "and": return cv2.bitwise_and(a, mask)
    if k == "or": return cv2.bitwise_or(a, mask)
    if k == "xor": return cv2.bitwise_xor(a, mask)
    if k == "not": return cv2.bitwise_not(a)
    if k == "add": return cv2.add(a, (60, 60, 60, 0))
    return cv2.subtract(a, (60, 60, 60, 0))

def smooth(a, p):
    k = int(p["size"]) | 1
    if p["filter"] == "mean": return cv2.blur(a, (k, k))
    if p["filter"] == "gaussian": return cv2.GaussianBlur(a, (k, k), 0)
    return cv2.medianBlur(a, k)

def sharpen(a, p):
    if p["filter"] == "laplacian":
        return u8(a.astype(np.float32) - p["amount"] * cv2.Laplacian(a, cv2.CV_32F))
    return cv2.addWeighted(a, 1 + p["amount"], cv2.GaussianBlur(a, (0, 0), 1.5), -p["amount"], 0)

def frequency(a, p):
    g = gray(a); h, w = g.shape
    y, x = np.ogrid[:h, :w]
    d = np.hypot(y - h // 2, x - w // 2)
    H = np.exp(-d**2 / (2 * p["cutoff"]**2)) if p["shape"] == "gaussian" else (d <= p["cutoff"]).astype(float)
    if p["pass"] == "high": H = 1 - H
    out = np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(g)) * H)))
    return u8(out if p["pass"] == "low" else np.abs(out))

OPS = {
    "sampling": ("Sampling and quantization", sampling, [S("factor", "Sampling factor", 1, 16, 6), S("levels", "Gray levels", 2, 64, 8)]),
    "graylevel": ("Gray level transformations", graylevel, [C("kind", "Transform", "negative", "log", "gamma", "stretch"), S("gamma", "Gamma", 0.2, 3, 0.6, 0.1)]),
    "histogram": ("Histogram processing", histogram, [C("method", "Method", "global", "clahe")]),
    "logic": ("Arithmetic and logic operations", logic, [C("kind", "Operation", "and", "or", "xor", "not", "add", "subtract")]),
    "smooth": ("Spatial smoothing", smooth, [C("filter", "Filter", "mean", "gaussian", "median"), S("size", "Kernel size", 3, 15, 5, 2)]),
    "sharpen": ("Spatial sharpening", sharpen, [C("filter", "Filter", "unsharp", "laplacian"), S("amount", "Amount", 0.2, 3, 1, 0.1)]),
    "frequency": ("Frequency domain filtering", frequency, [C("pass", "Pass", "low", "high"), C("shape", "Shape", "gaussian", "ideal"), S("cutoff", "Cutoff radius", 5, 150, 40)]),
}
