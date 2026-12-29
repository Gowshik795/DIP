"""Unit V - Case study: enhancement and restoration system."""
from .common import *
TITLE = "Unit V: Case study"

def restore(a, p):
    out = cv2.fastNlMeansDenoisingColored(a, None, p["denoise"], p["denoise"], 7, 21) if p["denoise"] else a
    ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0]
    eq = cv2.createCLAHE(2.0, (8, 8)).apply(y)
    ycc[:, :, 0] = cv2.addWeighted(y, 1 - p["equalize"], eq, p["equalize"], 0)
    out = cv2.convertScaleAbs(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), alpha=1, beta=p["brightness"])
    out = cv2.addWeighted(out, 1 + p["sharpen"], cv2.GaussianBlur(out, (0, 0), 1.5), -p["sharpen"], 0)
    def stats(i):
        g = gray(i)
        return f"brightness {g.mean():.0f}, contrast {g.std():.0f}, sharpness {cv2.Laplacian(g, cv2.CV_64F).var():.0f}"
    return out, {"Input": stats(a), "Output": stats(out)}, None

OPS = {"restore": ("Enhancement and restoration", restore, [S("denoise", "Noise removal", 0, 20, 8), S("equalize", "Equalization", 0, 1, 0.7, 0.05), S("brightness", "Brightness", -100, 100, 25), S("sharpen", "Sharpening", 0, 3, 0.8, 0.1)])}
