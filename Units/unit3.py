"""Unit III - Wavelets and compression."""
from .common import *
TITLE = "Unit III: Compression"

def haar(g):
    a, d = (g[0::2] + g[1::2]) / 2, (g[0::2] - g[1::2]) / 2
    split = lambda m: ((m[:, 0::2] + m[:, 1::2]) / 2, (m[:, 0::2] - m[:, 1::2]) / 2)
    (LL, LH), (HL, HH) = split(a), split(d)
    return LL, LH, HL, HH

def wavelet(a, p):
    n = int(p["levels"]); g = gray(a).astype(np.float32)
    g = g[:g.shape[0] // 2**n * 2**n, :g.shape[1] // 2**n * 2**n]
    out = np.zeros_like(g); cur = g
    for _ in range(n):
        LL, LH, HL, HH = haar(cur); h, w = LL.shape
        out[:h, w:2*w], out[h:2*h, :w], out[h:2*h, w:2*w] = (np.abs(x) * 4 for x in (LH, HL, HH))
        cur = LL
    out[:cur.shape[0], :cur.shape[1]] = cur
    return u8(out)

def pyramid(a, p):
    out = a
    for _ in range(int(p["levels"])): out = cv2.pyrDown(out)
    return cv2.resize(out, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)

def lossy(a, p):
    fmt = p["standard"]
    flag = {"jpg": cv2.IMWRITE_JPEG_QUALITY, "webp": cv2.IMWRITE_WEBP_QUALITY, "png": cv2.IMWRITE_PNG_COMPRESSION}[fmt]
    buf = cv2.imencode("." + fmt, a, [flag, 9 if fmt == "png" else int(p["quality"])])[1]
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    psnr = cv2.PSNR(a, out)
    info = {"Original size (KB)": round(a.nbytes / 1024, 1), "Compressed size (KB)": round(len(buf) / 1024, 1),
            "Compression ratio": f"{a.nbytes / len(buf):.1f} : 1", "PSNR (dB)": "lossless" if np.array_equal(a, out) else round(psnr, 2)}
    return out, info, ("compressed." + fmt, buf.tobytes())

OPS = {
    "wavelet": ("Haar wavelet decomposition", wavelet, [S("levels", "Levels", 1, 3, 2)]),
    "pyramid": ("Multiresolution pyramid", pyramid, [S("levels", "Levels", 1, 5, 2)]),
    "lossy": ("Compression standards", lossy, [C("standard", "Format", "jpg", "webp", "png"), S("quality", "Quality", 1, 100, 30)]),
}
