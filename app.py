import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = joblib.load(Path(__file__).parent / "Loan_pridetion_using_Naive_Bayes.pkl")

# IMPORTANT: these numbers must match the encoding used in your training notebook.
# They assume sklearn's LabelEncoder (alphabetical order).
HOME = {"MORTGAGE": 0, "OTHER": 1, "OWN": 2, "RENT": 3}
INTENT = {"DEBTCONSOLIDATION": 0, "EDUCATION": 1, "HOMEIMPROVEMENT": 2,
          "MEDICAL": 3, "PERSONAL": 4, "VENTURE": 5}
DEFAULTS = {"No": 0, "Yes": 1}

# name: (label, min, max, step, default)
NUMBERS = {
    "person_age": ("Age", 18, 100, 1, 28),
    "person_income": ("Annual income", 1000, 10000000, 1, 60000),
    "person_emp_exp": ("Work experience (years)", 0, 60, 1, 4),
    "loan_amnt": ("Loan amount", 500, 100000, 1, 10000),
    "loan_int_rate": ("Interest rate (%)", 1, 40, 0.01, 11.5),
    "cb_person_cred_hist_length": ("Credit history (years)", 0, 50, 1, 5),
    "credit_score": ("Credit score", 300, 850, 1, 650),
}
# name: (label, choices, default)
SELECTS = {
    "person_home_ownership": ("Home ownership", HOME, "RENT"),
    "loan_intent": ("Loan purpose", INTENT, "PERSONAL"),
    "previous_loan_defaults_on_file": ("Previous loan default", DEFAULTS, "No"),
}

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Prediction</title>
{% if show_lock %}<script>document.documentElement.classList.add("locked");</script>{% endif %}
<style>
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; font-family: system-ui, sans-serif; color: #e5e7eb; min-height: 100vh;
         overflow-x: hidden;
         background: linear-gradient(-45deg, #0b1026, #2a0a4a, #062f3f, #140b33);
         background-size: 400% 400%; animation: sky 14s ease infinite; }
  @keyframes sky { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }

  /* floating glowing orbs */
  .orb { position: fixed; border-radius: 50%; filter: blur(60px); opacity: .45; z-index: 0;
         pointer-events: none; animation: drift 12s ease-in-out infinite alternate; }
  .o1 { width: 320px; height: 320px; background: #7c3aed; top: -80px; left: -80px; }
  .o2 { width: 280px; height: 280px; background: #06b6d4; bottom: -60px; right: -60px; animation-delay: -4s; }
  .o3 { width: 200px; height: 200px; background: #ec4899; top: 45%; left: 70%; animation-delay: -8s; }
  @keyframes drift { to { transform: translate(60px, 50px) scale(1.25); } }

  /* coins rising in the background */
  .coin { position: fixed; bottom: -50px; width: 34px; height: 34px; border-radius: 50%;
          background: radial-gradient(circle at 35% 35%, #fde68a, #d97706); color: #78350f;
          font-weight: 800; display: grid; place-items: center; opacity: .35; z-index: 0;
          pointer-events: none; animation: rise linear infinite; }
  @keyframes rise { to { transform: translateY(-115vh) rotateY(1080deg); } }

  main { position: relative; z-index: 1; max-width: 720px; margin: 40px auto; padding: 0 16px; }
  .card { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
          border-radius: 22px; overflow: hidden; backdrop-filter: blur(16px);
          box-shadow: 0 25px 60px rgba(0,0,0,.45); animation: cardIn .9s cubic-bezier(.2,.9,.3,1.2) both; }
  @keyframes cardIn { from { opacity: 0; transform: perspective(900px) rotateX(25deg) translateY(60px); } }
  header { position: relative; overflow: hidden; padding: 28px;
           background: linear-gradient(120deg, #6d28d9, #0e7490); }
  header::after { content: ""; position: absolute; top: 0; bottom: 0; width: 80px; left: -120px;
                  background: rgba(255,255,255,.22); transform: skewX(-20deg);
                  animation: shine 4s ease-in-out infinite; }
  @keyframes shine { 40%,100% { left: 120%; } }
  header h1 { margin: 0 0 6px; font-size: 1.8rem; }
  header p { margin: 0; opacity: .9; min-height: 1.3em; }

  form { padding: 28px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .field { animation: fieldIn .6s ease both; animation-delay: calc(var(--i) * 80ms + .3s); }
  .field:nth-child(odd) { --from: -40px; }
  .field:nth-child(even) { --from: 40px; }
  @keyframes fieldIn { from { opacity: 0; transform: translateX(var(--from)); } }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 11px; border: 1px solid rgba(255,255,255,.18);
                  border-radius: 10px; font-size: 1rem; color: #fff; background: rgba(8,10,30,.55);
                  transition: transform .2s, box-shadow .2s, border-color .2s; }
  option { background: #14113a; }
  input:focus, select:focus { outline: none; border-color: #22d3ee; transform: translateY(-3px);
                              box-shadow: 0 0 0 3px rgba(34,211,238,.25), 0 10px 22px rgba(0,0,0,.35); }
  button { font-family: inherit; cursor: pointer; }
  .predict { grid-column: 1 / -1; padding: 15px; border: 0; border-radius: 12px; color: #fff;
             font-size: 1.1rem; font-weight: 700; background: linear-gradient(90deg, #7c3aed, #06b6d4, #ec4899, #7c3aed);
             background-size: 300% 100%; animation: flow 5s linear infinite; transition: transform .15s, box-shadow .2s; }
  .predict:hover { transform: scale(1.02); box-shadow: 0 0 28px rgba(124,58,237,.8); }
  .predict:active { transform: scale(.97); }
  @keyframes flow { to { background-position: 300% 0; } }

  .result { margin: 24px 28px 0; padding: 18px; border-radius: 14px; display: flex; gap: 18px;
            align-items: center; animation: pop .7s cubic-bezier(.2,1.6,.4,1) both; }
  .ok { background: rgba(34,197,94,.18); border: 1px solid #22c55e; --c: #4ade80; }
  .no { background: rgba(239,68,68,.18); border: 1px solid #ef4444; --c: #f87171; }
  .result.no { animation: pop .5s ease both, shake .5s .5s; }
  @keyframes pop { from { opacity: 0; transform: scale(.5); } }
  @keyframes shake { 20%,60% { transform: translateX(-10px); } 40%,80% { transform: translateX(10px); } }
  .result h2 { margin: 0 0 4px; color: var(--c); }
  .ring { flex: 0 0 90px; height: 90px; border-radius: 50%; display: grid; place-items: center;
          background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(255,255,255,.12) 0); }
  .ring span { width: 70px; height: 70px; border-radius: 50%; background: #14113a;
               display: grid; place-items: center; font-weight: 800; }
  footer { text-align: center; font-size: .8rem; color: #a5b4fc; margin: 16px; }

  .confetti { position: fixed; top: -12px; width: 9px; height: 15px; z-index: 5; pointer-events: none;
              animation: fall linear forwards; }
  @keyframes fall { to { transform: translateY(110vh) rotate(720deg); } }

  /* full-screen layers: lock, intro video, loader */
  .screen { position: fixed; inset: 0; z-index: 10; display: flex; flex-direction: column;
            align-items: center; justify-content: center; text-align: center; padding: 16px; overflow-y: auto;
            background: radial-gradient(circle at 50% 30%, #241457, #070a1c 70%); }
  #lock, #intro { display: none; }
  .locked #lock { display: flex; justify-content: safe center; }
  .locked main { visibility: hidden; }
  .locked main * { animation: none !important; }
  #lock.leaving { animation: leave .6s .7s forwards; }
  @keyframes leave { to { opacity: 0; transform: scale(1.4); visibility: hidden; } }
  .padlock { width: 96px; flex: 0 0 auto; filter: drop-shadow(0 0 18px #22d3ee);
             animation: float 2.5s ease-in-out infinite; }
  @keyframes float { 50% { transform: translateY(-10px); } }
  .shackle { transition: transform .5s cubic-bezier(.3,1.6,.5,1); }
  .open .shackle { transform: translateY(-14px) rotate(-22deg); transform-origin: 72px 55px; }
  .dots { display: flex; gap: 14px; margin: 14px 0 20px; }
  .dots i { width: 15px; height: 15px; border-radius: 50%; border: 2px solid #a5b4fc; transition: .2s; }
  .dots i.on { background: #22d3ee; border-color: #22d3ee; box-shadow: 0 0 12px #22d3ee; transform: scale(1.25); }
  .wrong .dots { animation: shake .45s; }
  .wrong .dots i { border-color: #f87171; }
  .pad { display: grid; grid-template-columns: repeat(3, 68px); gap: 12px; }
  .pad button { height: 68px; border-radius: 50%; border: 1px solid rgba(255,255,255,.2); color: #fff;
                font-size: 1.4rem; background: rgba(255,255,255,.08); transition: .15s; }
  .pad button:hover { background: rgba(34,211,238,.25); }
  .pad button:active { transform: scale(.85); }
  .pad .zero { grid-column: 2; }

  canvas { width: min(640px, 100%); aspect-ratio: 16 / 9; border-radius: 16px; background: #0b1026;
           box-shadow: 0 0 50px rgba(124,58,237,.6); }
  .bar { width: min(640px, 100%); height: 5px; margin-top: 12px; background: rgba(255,255,255,.15);
         border-radius: 4px; overflow: hidden; }
  .bar i { display: block; height: 100%; width: 0; background: #22d3ee; }
  .skip { margin-top: 16px; padding: 9px 22px; border-radius: 20px; color: #fff;
          background: transparent; border: 1px solid rgba(255,255,255,.4); }

  .spinner { width: 80px; height: 80px; border-radius: 50%; border: 8px solid rgba(255,255,255,.12);
             border-top-color: #22d3ee; border-bottom-color: #ec4899; animation: spin .9s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  #loader { background: rgba(7,10,28,.85); }

  @media (max-width: 560px) { form { grid-template-columns: 1fr; } main { margin: 16px auto; } }
</style>
</head>
<body>
<div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>

<div class="screen" id="lock">
  <svg class="padlock" viewBox="0 0 100 120" aria-hidden="true">
    <path class="shackle" d="M28 58V36a22 22 0 0 1 44 0v22" fill="none" stroke="#c4b5fd" stroke-width="10" stroke-linecap="round"/>
    <rect x="14" y="54" width="72" height="58" rx="12" fill="#06b6d4"/>
    <circle cx="50" cy="78" r="8" fill="#0b1026"/><rect x="46" y="80" width="8" height="17" rx="3" fill="#0b1026"/>
  </svg>
  <h2 id="lockText">Enter PIN to unlock</h2>
  <small>Demo PIN: 1234</small>
  <div class="dots"><i></i><i></i><i></i><i></i></div>
  <div class="pad">
    {% for n in range(1, 10) %}<button type="button">{{ n }}</button>{% endfor %}
    <button type="button" class="zero">0</button>
    <button type="button" aria-label="Delete">&#9003;</button>
  </div>
</div>

<div class="screen" id="intro">
  <canvas id="film" width="640" height="360" aria-label="Animated introduction"></canvas>
  <div class="bar"><i id="progress"></i></div>
  <button type="button" class="skip" id="skip">Skip intro</button>
</div>

<div class="screen" id="loader" hidden>
  <div class="spinner"></div>
  <h2 id="loadText">Reading details...</h2>
</div>

<main>
  <div class="card">
    <header>
      <h1>Loan Prediction</h1>
      <p id="typing">Enter the applicant details to get an instant estimate.</p>
    </header>

    {% if error %}<div class="result no">{{ error }}</div>{% endif %}
    {% if result %}
    <div class="result {{ 'ok' if result.approved else 'no' }}" id="result">
      <div class="ring" id="ring" style="--p: {{ result.probability }}"><span id="percent" data-value="{{ result.probability }}">{{ result.probability }}%</span></div>
      <div>
        <h2>{{ 'Likely approved' if result.approved else 'Likely rejected' }}</h2>
        Model's approval probability: <b>{{ result.probability }}%</b>
      </div>
    </div>
    {% endif %}

    <form method="post" id="form">
      {% for name, f in numbers.items() %}
      <div class="field" style="--i: {{ loop.index0 }}">
        <label for="{{ name }}">{{ f[0] }}</label>
        <input type="number" id="{{ name }}" name="{{ name }}" min="{{ f[1] }}" max="{{ f[2] }}"
               step="{{ f[3] }}" value="{{ form.get(name, f[4]) }}" required>
      </div>
      {% endfor %}
      {% for name, f in selects.items() %}
      <div class="field" style="--i: {{ loop.index0 + numbers|length }}">
        <label for="{{ name }}">{{ f[0] }}</label>
        <select id="{{ name }}" name="{{ name }}">
          {% for option in f[1] %}
          <option value="{{ option }}" {{ 'selected' if form.get(name, f[2]) == option }}>{{ option.title() }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
      <button type="submit" class="predict">Predict</button>
    </form>
  </div>
  <footer>Educational demo. Not a real lending decision.</footer>
</main>

<script>
const $ = id => document.getElementById(id);
const root = document.documentElement;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---------- background coins ----------
if (!calm) for (let i = 0; i < 12; i++) {
  const c = document.createElement("div");
  c.className = "coin";
  c.textContent = "\u20B9";
  c.style.left = Math.random() * 95 + "vw";
  c.style.animationDuration = 9 + Math.random() * 10 + "s";
  c.style.animationDelay = -Math.random() * 15 + "s";
  document.body.appendChild(c);
}

// ---------- typing effect ----------
function typeText() {
  const el = $("typing"), text = el.textContent;
  let n = 0;
  el.textContent = "";
  const timer = setInterval(() => {
    el.textContent = text.slice(0, ++n);
    if (n >= text.length) clearInterval(timer);
  }, 35);
}

// ---------- lock screen (visual only, not real security) ----------
const PIN = "1234";
let entered = "", busy = false;
const dots = document.querySelectorAll(".dots i");
const paint = () => dots.forEach((d, i) => d.classList.toggle("on", i < entered.length));

function press(key) {
  if (busy || !root.classList.contains("locked") || $("lock").classList.contains("leaving")) return;
  if (key === "del") entered = entered.slice(0, -1);
  else entered += key;
  paint();
  if (entered.length < 4) return;
  busy = true;
  if (entered === PIN) {
    $("lock").classList.add("open");
    $("lockText").textContent = "Unlocked!";
    setTimeout(() => $("lock").classList.add("leaving"), 0);
    setTimeout(playIntro, 1300);
  } else {
    $("lock").classList.add("wrong");
    $("lockText").textContent = "Wrong PIN, try again";
    setTimeout(() => {
      entered = ""; busy = false; paint();
      $("lock").classList.remove("wrong");
    }, 700);
  }
}
document.querySelectorAll(".pad button").forEach(b =>
  b.addEventListener("click", () => press(b.getAttribute("aria-label") ? "del" : b.textContent)));
addEventListener("keydown", e => {
  if (/^[0-9]$/.test(e.key)) press(e.key);
  if (e.key === "Backspace") press("del");
});

// ---------- intro "video" drawn on canvas ----------
const ctx = $("film").getContext("2d");
const SCENE = 2000, TITLES = ["Welcome", "Scanning your details", "The model does the maths", "Get your result"];
let start = null, done = false;

function box(x, y, w, h, color) { ctx.fillStyle = color; ctx.fillRect(x, y, w, h); }
function circle(x, y, r, color) { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); }
function words(text, x, y, size, color) {
  ctx.fillStyle = color; ctx.font = "bold " + size + "px system-ui"; ctx.textAlign = "center"; ctx.fillText(text, x, y);
}

const scenes = [
  t => {  // coins drop into a bank
    ctx.fillStyle = "#a78bfa"; ctx.beginPath(); ctx.moveTo(220, 130); ctx.lineTo(320, 70); ctx.lineTo(420, 130); ctx.fill();
    for (let i = 0; i < 4; i++) box(240 + i * 46, 140, 22, 90, "#c4b5fd");
    box(220, 235, 200, 18, "#a78bfa");
    for (let i = 0; i < 10; i++) circle(60 + i * 58, ((t * 500 + i * 73) % 330) - 20, 11, "#fbbf24");
  },
  t => {  // document being scanned
    box(245, 45, 150, 210, "#f8fafc");
    for (let i = 0; i < 7; i++) box(265, 70 + i * 24, i % 2 ? 80 : 110, 8, "#94a3b8");
    box(225, 50 + Math.abs(Math.sin(t * Math.PI * 2)) * 195, 190, 5, "#22d3ee");
  },
  t => {  // bar chart grows
    [70, 120, 95, 160, 200].forEach((h, i) => {
      const now = h * Math.min(1, Math.max(0, t * 2 - i * .15));
      box(165 + i * 65, 250 - now, 42, now, ["#7c3aed", "#6366f1", "#06b6d4", "#14b8a6", "#22c55e"][i]);
    });
  },
  t => {  // tick mark draws itself
    circle(320, 150, 95 * Math.min(1, t * 2.5), "#16a34a");
    const k = Math.min(1, Math.max(0, t * 2 - .5));
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 16; ctx.lineCap = "round"; ctx.beginPath();
    ctx.moveTo(275, 150);
    ctx.lineTo(275 + 32 * Math.min(1, k * 2), 150 + 32 * Math.min(1, k * 2));
    if (k > .5) ctx.lineTo(307 + 60 * (k - .5) * 2, 182 - 62 * (k - .5) * 2);
    ctx.stroke();
  }
];

function frame(now) {
  if (done) return;
  if (start === null) start = now;
  const time = now - start, i = Math.floor(time / SCENE);
  if (i >= scenes.length) return finishIntro();
  const t = (time % SCENE) / SCENE;
  ctx.globalAlpha = 1; box(0, 0, 640, 360, "#0b1026");
  ctx.globalAlpha = Math.min(1, t * 5, (1 - t) * 5);   // fade between scenes
  ctx.save();
  ctx.translate(320, 180); ctx.scale(1 + t * .08, 1 + t * .08); ctx.translate(-320, -180);  // camera zoom
  scenes[i](t);
  ctx.restore();
  words(TITLES[i], 320, 320, 28, "#fff");
  $("progress").style.width = time / (SCENE * scenes.length) * 100 + "%";
  requestAnimationFrame(frame);
}

function playIntro() {
  if (calm) return finishIntro();
  $("lock").style.display = "none";
  $("intro").style.display = "flex";
  requestAnimationFrame(frame);
}
function finishIntro() {
  done = true;
  $("lock").style.display = "none";
  $("intro").style.display = "none";
  root.classList.remove("locked");   // card and fields animate in now
  if (!calm) typeText();
}
$("skip").addEventListener("click", finishIntro);

// ---------- loading animation on Predict ----------
$("form").addEventListener("submit", e => {
  e.preventDefault();
  $("loader").hidden = false;
  setTimeout(() => $("loadText").textContent = "Running the model...", 600);
  setTimeout(() => $("form").submit(), 1200);
});
addEventListener("pageshow", () => $("loader").hidden = true);

// ---------- result animations ----------
if ($("result")) {
  const target = +$("percent").dataset.value;
  if (!calm) {
    let begin = null;
    const count = now => {
      if (begin === null) begin = now;
      const k = Math.min(1, (now - begin) / 1400), v = target * (1 - Math.pow(1 - k, 3));
      $("percent").textContent = v.toFixed(1) + "%";
      $("ring").style.setProperty("--p", v);
      if (k < 1) requestAnimationFrame(count);
    };
    requestAnimationFrame(count);
    if ($("result").classList.contains("ok")) for (let i = 0; i < 90; i++) {
      const c = document.createElement("div");
      c.className = "confetti";
      c.style.left = Math.random() * 100 + "vw";
      c.style.background = "hsl(" + Math.random() * 360 + " 90% 60%)";
      c.style.animationDuration = 2 + Math.random() * 2 + "s";
      c.style.animationDelay = Math.random() + "s";
      c.addEventListener("animationend", () => c.remove());
      document.body.appendChild(c);
    }
  }
}
</script>
</body>
</html>
"""


def build_row(form):
    row = {}
    for name, (label, low, high, _, _) in NUMBERS.items():
        value = float(form.get(name, ""))
        if not low <= value <= high:
            raise ValueError(name)
        row[name] = value
    for name, (_, choices, _) in SELECTS.items():
        row[name] = choices[form[name]]
    # Calculated for the user instead of asking for it
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)
    # Same column order as during training
    return pd.DataFrame([row])[list(model.feature_names_in_)]


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            probability = model.predict_proba(build_row(request.form))[0][1]
            result = {"approved": probability >= 0.5, "probability": round(probability * 100, 1)}
        except (ValueError, KeyError):
            error = "Please check your inputs and try again."
    return render_template_string(PAGE, numbers=NUMBERS, selects=SELECTS,
                                  form=request.form, result=result, error=error,
                                  show_lock=request.method == "GET")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))