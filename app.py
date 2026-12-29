"""Digital Image Processing lab (MSI C361), unit wise. Flask + OpenCV."""
import base64, io, zipfile
import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, ImageDraw
from units import unit1, unit2, unit3, unit4, unit5

UNITS = [unit1, unit2, unit3, unit4, unit5]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

def read_image():
    f = request.files.get("image")
    data = np.frombuffer(f.read(), np.uint8) if f else np.empty(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        abort(400, "Choose a valid image file.")
    s = min(1, 1000 / max(img.shape[:2]))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img

def apply(unit, key, img, form):
    _, func, params = unit.OPS[key]
    values = {}
    for p in params:
        raw = form.get(p["name"], p["value"])
        if "choices" in p:
            values[p["name"]] = raw if raw in p["choices"] else p["value"]
        else:
            try: values[p["name"]] = max(p["min"], min(p["max"], float(raw)))
            except ValueError: values[p["name"]] = p["value"]
    result = func(img, values)
    out, info, extra = result if isinstance(result, tuple) else (result, {}, None)
    if out.ndim == 2: out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return out, info, extra, values

def chosen():
    try:
        unit = UNITS[int(request.form["unit"]) - 1]
        unit.OPS[request.form["op"]]
    except (KeyError, ValueError, IndexError):
        abort(400, "Unknown unit or operation.")
    return unit, request.form["op"]

def png(img):
    return cv2.imencode(".png", img)[1].tobytes()

def uri(img):
    return "data:image/png;base64," + base64.b64encode(png(img)).decode()

def rgb(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def report_page(title, a, b, lines):
    page = Image.new("RGB", (1240, 1754), "white"); d = ImageDraw.Draw(page)
    d.text((60, 50), title, fill="black", font_size=34)
    y = 120
    for label, img in (("Input", a), ("Output", b)):
        d.text((60, y), label, fill="black", font_size=24)
        t = rgb(img); t.thumbnail((1120, 650)); page.paste(t, (60, y + 36)); y += t.height + 80
    for line in lines:
        d.text((60, y), line, fill="black", font_size=22); y += 30
    return page

def lines_of(values, info):
    return [f"{k}: {v}" for k, v in {**values, **info}.items()]

def download(data, name):
    return send_file(io.BytesIO(data), as_attachment=True, download_name=name)

@app.errorhandler(400)
@app.errorhandler(413)
def bad(e):
    return jsonify(error=e.description), e.code

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/units")
def units():
    return jsonify([dict(title=u.TITLE, ops=[dict(key=k, label=v[0], params=v[2]) for k, v in u.OPS.items()]) for u in UNITS])

@app.route("/sample")
def sample():
    img = np.full((420, 640, 3), (225, 190, 150), np.uint8)
    cv2.circle(img, (500, 100), 55, (60, 200, 250), -1)
    cv2.rectangle(img, (80, 180), (260, 360), (60, 80, 170), -1)
    cv2.circle(img, (390, 290), 80, (70, 140, 60), -1)
    cv2.putText(img, "DIP LAB", (190, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (30, 30, 30), 3)
    noisy = img * 0.6 + np.random.default_rng(1).normal(0, 12, img.shape)
    return send_file(io.BytesIO(png(np.clip(noisy, 0, 255).astype(np.uint8))), mimetype="image/png")

@app.route("/run", methods=["POST"])
def run():
    unit, key = chosen(); img = read_image()
    out, info, extra, _ = apply(unit, key, img, request.form)
    return jsonify(input=uri(img), output=uri(out), info=info, extra=extra[0] if extra else None)

@app.route("/download/<kind>", methods=["POST"])
def get_file(kind):
    unit, key = chosen(); img = read_image()
    out, info, extra, values = apply(unit, key, img, request.form)
    name = f"unit{request.form['unit']}_{key}"
    if kind == "png": return download(png(out), name + ".png")
    if kind == "jpg": return download(cv2.imencode(".jpg", out)[1].tobytes(), name + ".jpg")
    if kind == "compressed" and extra: return download(extra[1], extra[0])
    if kind == "pdf":
        buf = io.BytesIO()
        report_page(f"{unit.TITLE} - {unit.OPS[key][0]}", img, out, lines_of(values, info)).save(buf, "PDF", resolution=150)
        return download(buf.getvalue(), name + ".pdf")
    abort(400, "That download is not available.")

@app.route("/download/unit/<int:n>", methods=["POST"])
def get_unit(n):
    if not 1 <= n <= len(UNITS): abort(400, "Unknown unit.")
    unit, img, pages, buf = UNITS[n - 1], read_image(), [], io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("input.png", png(img))
        for key, (label, _, _) in unit.OPS.items():
            out, info, _, values = apply(unit, key, img, {})
            z.writestr(key + ".png", png(out))
            pages.append(report_page(f"{unit.TITLE} - {label}", img, out, lines_of(values, info)))
        pdf = io.BytesIO()
        pages[0].save(pdf, "PDF", resolution=150, save_all=True, append_images=pages[1:])
        z.writestr(f"unit{n}_report.pdf", pdf.getvalue())
    return download(buf.getvalue(), f"unit{n}_results.zip")

if __name__ == "__main__":
    app.run(debug=True)
