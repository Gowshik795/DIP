const $ = id => document.getElementById(id);
let units = [], unit = 0, blob = null, latest = 0, timer;

function form() {
  const fd = new FormData();
  fd.append("image", blob, "input.png");
  fd.append("unit", unit + 1);
  fd.append("op", $("op").value);
  $("params").querySelectorAll("[name]").forEach(e => fd.append(e.name, e.value));
  return fd;
}

async function post(url) {
  if (!blob) throw new Error("Choose an image or use the sample first.");
  const res = await fetch(url, { method: "POST", body: form() });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "Processing failed.");
  return res;
}

async function run() {
  if (!blob) return;
  const id = ++latest;
  $("status").textContent = "Processing…";
  try {
    const d = await (await post("/run")).json();
    if (id !== latest) return;
    $("in").src = d.input; $("out").src = d.output;
    $("info").innerHTML = Object.entries(d.info).map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
    $("comp").hidden = !d.extra;
    $("status").textContent = "";
  } catch (e) { $("status").textContent = e.message; }
}

async function save(url, name) {
  $("status").textContent = "Preparing download…";
  try {
    const res = await post(url);
    const file = /filename="?([^";]+)/.exec(res.headers.get("Content-Disposition"));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await res.blob());
    a.download = file ? file[1] : name;
    a.click();
    $("status").textContent = "Downloaded " + a.download;
  } catch (e) { $("status").textContent = e.message; }
}

function showParams() {
  const op = units[unit].ops.find(o => o.key === $("op").value);
  $("params").innerHTML = op.params.map(p => p.choices
    ? `<label>${p.label}<select name="${p.name}">${p.choices.map(c => `<option>${c}</option>`).join("")}</select></label>`
    : `<label>${p.label} <span>${p.value}</span><input type="range" name="${p.name}" min="${p.min}" max="${p.max}" step="${p.step}" value="${p.value}"></label>`).join("");
  run();
}

function showUnit(i) {
  unit = i;
  [...$("tabs").children].forEach((b, j) => b.classList.toggle("on", i === j));
  $("op").innerHTML = units[i].ops.map(o => `<option value="${o.key}">${o.label}</option>`).join("");
  showParams();
}

$("params").oninput = e => {
  const s = e.target.parentElement.querySelector("span");
  if (s) s.textContent = e.target.value;
  clearTimeout(timer); timer = setTimeout(run, 250);
};
$("op").onchange = showParams;
$("file").onchange = e => { blob = e.target.files[0]; run(); };
$("sample").onclick = async () => { blob = await (await fetch("/sample")).blob(); run(); };
document.querySelectorAll("[data-kind]").forEach(b => b.onclick = () => save("/download/" + b.dataset.kind, "result"));
$("zip").onclick = () => save("/download/unit/" + (unit + 1), "unit.zip");

fetch("/units").then(r => r.json()).then(u => {
  units = u;
  u.forEach((x, i) => {
    const b = document.createElement("button");
    b.textContent = x.title; b.onclick = () => showUnit(i);
    $("tabs").append(b);
  });
  showUnit(0);
});
