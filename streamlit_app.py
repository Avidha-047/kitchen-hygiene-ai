"""Kitchen Watch: the website for Kitchen Hygiene AI.

Run locally:   streamlit run streamlit_app.py
Deploy free:   share.streamlit.io -> New app -> this repo -> streamlit_app.py
"""
import hashlib
import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import streamlit as st

from kitchen_hygiene.calibrate import calibrate_pests
from kitchen_hygiene.config import Config
from kitchen_hygiene.perception import Perceiver
from kitchen_hygiene.pipeline import process_video

ROOT = Path(__file__).parent
SAMPLE_DIR = ROOT / "samples"
MODEL = ROOT / "models" / "best.pt"
IGNORE_FILE = SAMPLE_DIR / "pest_ignore.json"
CALIBRATION_CLIPS = ["S01.mp4", "S05.mp4", "S12.mp4", "H1.mp4"]

# Zones for the demo kitchen camera, as fractions of the frame. A new camera needs these marked once.
ZONES = {
    "sink":       [[0.05, 0.38], [0.33, 0.38], [0.33, 0.90], [0.05, 0.90]],
    "soap":       [[0.15, 0.34], [0.24, 0.34], [0.24, 0.55], [0.15, 0.55]],
    "prep":       [[0.36, 0.52], [0.55, 0.52], [0.55, 0.75], [0.36, 0.75]],
    "storage":    [[0.45, 0.42], [0.56, 0.42], [0.56, 0.51], [0.45, 0.51]],
    "used_oil":   [[0.56, 0.46], [0.62, 0.46], [0.62, 0.64], [0.56, 0.64]],
    "cooking":    [[0.61, 0.54], [0.87, 0.54], [0.87, 0.93], [0.61, 0.93]],
    "clean_rack": [[0.67, 0.15], [0.96, 0.15], [0.96, 0.35], [0.67, 0.35]],
    "used_rack":  [[0.66, 0.36], [0.95, 0.36], [0.95, 0.58], [0.66, 0.58]],
}

# What each sample shows, written the way a kitchen manager would describe it.
SAMPLES = {
    "S01.mp4": ("Morning shift, done right", "Washes with soap at the sink, then starts chopping."),
    "S05.mp4": ("Straight to the board", "Walks in and starts on the vegetables. No sink, no soap."),
    "S04.mp4": ("Clean carrots, dirty hands", "Rinses the carrots properly but never washes their own hands."),
    "S12.mp4": ("Visitor on the counter", "Nobody in the kitchen. A cockroach crosses near the stove."),
}

RULES = {
    "HANDWASH_VIOLATION": "Hands washed before food prep",
    "VEGETABLE_WASH_VIOLATION": "Vegetables washed before cutting",
    "DIRTY_UTENSIL_VIOLATION": "Clean utensils only",
    "CROSS_CONTAMINATION_RISK": "Raw kept apart from cooked",
    "PPE_VIOLATION": "Head cover and gloves",
    "PEST_DETECTED": "No pests",
    "SURFACE_NOT_CLEANED": "Surfaces wiped",
    "OIL_REUSE_FLAG": "Oil not reused",
}

st.set_page_config(page_title="Kitchen Watch · CCTV hygiene check", page_icon="▪", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root { --paper:#0B0C0D; --paper2:#141618; --ink:#EDEBE7; --body:#C3C6C9; --soft:#878C91; --rule:#24282C; --line:#3A3F44;
        --green:#C9CCCF; --rust:#E2654E; --ochre:#D8A23F; --moss:#6DBE8C; }
::selection { background:#3A3F44; }
html, body, [data-testid="stAppViewContainer"], .stApp { background: var(--paper) !important; color: var(--ink); }
[data-testid="stHeader"], [data-testid="stToolbar"], footer, #MainMenu, [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display:none !important; }
.block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem; }
html, body, p, li, label, .stMarkdown, button, input { font-family: 'IBM Plex Sans', sans-serif; }
p, li { font-size: 16px; line-height: 1.6; color: var(--body); }
[data-testid="stRadioOption"] p, .rule, .verdict, b { color: var(--ink); }
h1, h2, h3, .serif { font-family: 'Newsreader', Georgia, serif !important; color: var(--ink) !important;
        font-weight: 500 !important; letter-spacing: -0.01em; }
.mono { font-family: 'IBM Plex Mono', monospace; font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--soft); }
a { color: var(--green) !important; }

.mast { display:flex; justify-content:space-between; align-items:baseline; border-bottom: 1px solid var(--line);
        padding-bottom: 14px; margin-bottom: 44px; }
.mast .name { font-family:'Newsreader',serif; font-size: 22px; font-weight: 600; }
.mast .name span { display:inline-block; width:9px; height:9px; background: var(--rust); border-radius:50%;
        margin-right:9px; position:relative; top:-2px; }
.hero h1 { font-size: 58px !important; line-height: 1.02; letter-spacing: -0.02em; margin: 0 0 18px 0; max-width: 760px; }
.hero p.lede { font-size: 19px; color: var(--body); max-width: 640px; }
.facts { display:flex; gap: 40px; margin: 26px 0 8px 0; flex-wrap: wrap; }
.facts div { border-left: 1px solid var(--line); padding-left: 16px; }
.facts b { display:block; font-family:'Newsreader',serif; font-size: 26px; font-weight:500; }
.facts small { color: var(--soft); font-size: 13px; }

.sec { display:flex; gap: 14px; align-items: baseline; border-top: 1px solid var(--rule); padding-top: 18px; margin: 46px 0 18px 0; }
.sec .num { font-family:'IBM Plex Mono',monospace; color: var(--rust); font-size: 13px; }
.sec h2 { font-size: 30px !important; margin: 0 !important; padding: 0 !important; }

/* the clip list */
[data-testid="stRadioGroup"] { gap: 0 !important; width: 100%; }
[data-testid="stRadioGroup"] > div { width: 100%; border-bottom: 1px solid var(--rule); }
[data-testid="stRadioGroup"] > div:first-child { border-top: 1px solid var(--rule); }
[data-testid="stRadioOption"] { width: 100%; padding: 12px 8px !important; margin: 0 !important; }
[data-testid="stRadioGroup"] > div:hover { background: var(--paper2); }
[data-testid="stRadioGroup"] > div[data-selected="true"] { background: #1D2023; }
[data-testid="stRadioOption"] p { font-size: 15.5px !important; }
.about { margin-top: 22px; padding: 16px 18px; background: var(--paper2); border: 1px solid var(--rule); border-left: 2px solid var(--rust); }
.about p { margin: 4px 0 0 0; font-size: 15px; color: var(--body); }
.legend { margin-top: 16px; font-size: 13.5px; color: var(--soft); line-height: 1.9; }
.legend i { display:inline-block; width:10px; height:10px; margin: 0 6px 0 0; position: relative; top: 1px; }
.stButton > button, .stDownloadButton > button { background: var(--ink) !important; color: var(--paper) !important;
        border: 0 !important; border-radius: 3px !important; padding: 10px 22px !important; font-weight: 500 !important; }
.stButton > button:hover { background: #FFFFFF !important; }
.stButton > button p { font-weight: 500; letter-spacing: .01em; }
.stButton > button p { color: var(--paper) !important; }
[data-testid="stFileUploader"] section { background: var(--paper2); border: 1px dashed var(--line); border-radius: 3px; }
[data-testid="stVideo"], video, [data-testid="stImage"] img { border-radius: 4px; border: 1px solid var(--rule); }
.caption { font-size: 13.5px; color: var(--soft); margin-top: 6px; }
.note { font-size: 13.5px; color: var(--soft); }

/* report */
.report { background: linear-gradient(#111315,#0F1113); border: 1px solid var(--line); border-radius: 4px; padding: 26px 30px 10px 30px; margin-top: 8px; }
.report .head { display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; border-bottom: 1px dashed var(--rule); padding-bottom: 10px; }
.verdict { font-family:'Newsreader',serif; font-size: 40px; margin: 18px 0 2px 0; }
.verdict.bad { color: var(--rust); } .verdict.mid { color: var(--ochre); } .verdict.ok { color: var(--moss); }
.tally { display:flex; gap: 34px; margin: 10px 0 18px 0; color: var(--soft); font-size: 14px; }
.tally b { color: var(--ink); font-size: 18px; margin-right: 4px; }
.row { display:grid; grid-template-columns: 110px 1fr 150px; gap: 18px; padding: 16px 0; border-top: 1px solid var(--rule); }
.row .when { font-family:'IBM Plex Mono',monospace; font-size: 13px; color: var(--soft); padding-top: 3px; }
.row .rule { font-weight: 600; font-size: 16px; }
.row .why { color: var(--body); font-size: 15px; margin-top: 2px; }
.row .ev { color: var(--soft); font-size: 13px; margin-top: 6px; }
.tag { font-family:'IBM Plex Mono',monospace; font-size: 12px; letter-spacing:.06em; text-transform: uppercase; font-weight:500; }
.tag.bad { color: var(--rust); } .tag.mid { color: var(--ochre); } .tag.ok { color: var(--moss); }
.bar { height: 4px; background: var(--rule); margin-top: 8px; } .bar i { display:block; height: 4px; }
.conf { font-size: 12.5px; color: var(--soft); margin-top: 4px; }

/* how it works */
.steps { display:grid; grid-template-columns: repeat(3, 1fr); gap: 34px; }
.steps h3 { font-size: 22px !important; margin: 6px 0 8px 0 !important; }
.steps > div { border-top: 1px solid var(--line); padding-top: 14px; }
.steps p { font-size: 15px; color: var(--body); }
table.plain, table.plain th, table.plain td { border-left: 0 !important; border-right: 0 !important; border-top: 0; }
table.plain { width:100%; border-collapse: collapse; border: 0 !important; font-size: 14.5px; margin-top: 6px; }
table.plain th { text-align:left; font-family:'IBM Plex Mono',monospace; font-weight:500; font-size: 11.5px; letter-spacing:.06em;
        text-transform: uppercase; color: var(--soft); border-bottom: 1px solid var(--line); padding: 8px 10px 8px 0; }
table.plain td { color: var(--body); border-bottom: 1px solid var(--rule); padding: 10px 10px 10px 0; vertical-align: top; }
.limits li { margin-bottom: 6px; font-size: 15px; }
.foot { border-top: 1px solid var(--line); margin-top: 60px; padding-top: 14px; display:flex; justify-content:space-between;
        flex-wrap:wrap; gap: 8px; font-size: 13.5px; color: var(--soft); }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 0 !important; background: transparent; }
@media (max-width: 760px) { .hero h1 { font-size: 38px !important; } .mast .mono { display:none; } .mast .name { white-space: nowrap; } .facts { gap: 18px; } .steps { grid-template-columns: 1fr; }
        .row { grid-template-columns: 1fr; gap: 4px; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- models (loaded once per server)
@st.cache_resource(show_spinner="Loading the models (first visit only)…")
def load_system():
    cfg = Config()
    cfg.zones = ZONES
    cfg.sample_fps = 5
    cfg.wash_min_s = 6                     # demo clips are short; the WHO figure is 20 s
    cfg.custom_models = [str(MODEL)] if MODEL.exists() else []
    cfg.custom_imgsz = 1280                # a cockroach is a few pixels wide in a wide CCTV view
    cfg.pest_min_frames = 6                # a real pest is seen moving across many frames; a flicker is not one
    cfg.thresholds = {"HANDWASH_VIOLATION": 0.935, "VEGETABLE_WASH_VIOLATION": 0.886, "PEST_DETECTED": 0.583}
    if IGNORE_FILE.exists():               # empty-kitchen calibration, done once for this camera
        cfg.pest_ignore_boxes = [tuple(b) for b in json.loads(IGNORE_FILE.read_text())]
    elif cfg.custom_models:
        clips = [str(SAMPLE_DIR / c) for c in CALIBRATION_CLIPS if (SAMPLE_DIR / c).exists()]
        cfg.pest_ignore_boxes, _ = calibrate_pests(clips, cfg)
    return cfg, Perceiver(cfg)


@st.cache_data(show_spinner=False)
def thumbnail(path):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def browser_mp4(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
    return str(dst)


@st.cache_data(show_spinner=False, max_entries=24)
def inspect(video_bytes, name):
    """Run the full system on one clip. Cached by content, so a sample is only analysed once per server."""
    cfg, perceiver = load_system()
    work = Path(tempfile.mkdtemp(prefix="kw_"))
    stem = "".join(ch for ch in Path(name).stem if ch.isalnum() or ch in "-_")[:40] or "clip"
    clip = work / f"{stem}.mp4"
    clip.write_bytes(video_bytes)
    r = process_video(clip, cfg, work / "out", perceiver=perceiver, save_clips=False, progress=False)
    annotated = browser_mp4(r["annotated"], work / "annotated.mp4") if r.get("annotated") else None
    findings = []
    for f in r["findings"]:
        f = {k: v for k, v in f.items() if k != "events"}
        findings.append(json.loads(json.dumps(f, default=str)))
    return {"findings": findings, "duration": r["info"]["duration_s"], "annotated": annotated}


def outcome(f):
    if f["status"] == "compliant":
        return "Passed", "ok"
    if f["status"] == "violation" and f.get("reported"):
        return "Violation", "bad"
    return "Needs a look", "mid"


def evidence_line(ev):
    facts = []
    if "food_prep_start" in ev:
        facts.append(f"food prep began at {ev['food_prep_start']} s")
    if "visibility" in ev:
        facts.append(f"person in view {ev['visibility'] * 100:.0f}% of the time")
    if "washes_before" in ev:
        n = len(ev["washes_before"])
        facts.append("no wash before it" if n == 0 else f"{n} wash{'es' if n > 1 else ''} before it")
    if "p_soap" in ev:
        facts.append(f"chance soap was used {float(ev['p_soap']):.2f}")
    if "moved_frac_width" in ev:
        facts.append(f"moved {ev['moved_frac_width'] * 100:.0f}% of the frame width")
    return " · ".join(facts)


def report_html(res, label):
    fs = res["findings"]
    kinds = [outcome(f)[1] for f in fs]
    nb, nm, no = kinds.count("bad"), kinds.count("mid"), kinds.count("ok")
    if nb:
        verdict, cls = ("One violation found." if nb == 1 else f"{nb} violations found."), "bad"
    elif nm:
        verdict, cls = "Nothing certain. Worth a second look.", "mid"
    elif no:
        verdict, cls = "All clear.", "ok"
    else:
        verdict, cls = "Nothing to judge in this clip.", "mid"
    rows = []
    for f in sorted(fs, key=lambda x: x["t_start"]):
        word, c = outcome(f)
        conf = float(f["confidence"])
        colour = {"bad": "var(--rust)", "mid": "var(--ochre)", "ok": "var(--moss)"}[c]
        who = f" · person {f['person']}" if f.get("person") not in (None, "", "None") else ""
        ev = evidence_line(f.get("evidence") or {})
        rows.append(
            f'<div class="row"><div class="when">{f["t_start"]:.1f}–{f["t_end"]:.1f} s</div>'
            f'<div><div class="rule">{html.escape(RULES.get(f["vtype"], f["vtype"]))}<span class="note">{who}</span></div>'
            f'<div class="why">{html.escape(f["reason"])}</div>'
            + (f'<div class="ev">{html.escape(ev)}</div>' if ev else "") +
            f'</div><div><div class="tag {c}">{word}</div><div class="bar"><i style="width:{conf * 100:.0f}%;background:{colour}"></i></div>'
            f'<div class="conf">confidence {conf:.2f}' + (f' · {html.escape(f["severity"])}' if f.get("severity") else "") +
            '</div></div></div>')
    if not rows:
        rows.append('<div class="row"><div class="when">—</div><div class="why">No food preparation and no pests in this clip, '
                    'so no rule applied.</div><div></div></div>')
    return (f'<div class="report"><div class="head"><span class="mono">Inspection report · {html.escape(label)}</span>'
            f'<span class="mono">{res["duration"]:.1f} s of footage · 5 frames a second</span></div>'
            f'<div class="verdict {cls}">{verdict}</div>'
            f'<div class="tally"><span><b>{nb}</b>violation{"s" if nb != 1 else ""}</span><span><b>{nm}</b>to check</span>'
            f'<span><b>{no}</b>passed</span></div>{"".join(rows)}</div>')


# ---------------------------------------------------------------- page
st.markdown("""
<div class="mast"><div class="name"><span></span>Kitchen Watch</div>
<div class="mono">A student project · IIM Sambalpur · 2026</div></div>
<div class="hero">
<h1>Can a camera tell whether the cook washed their hands?</h1>
<p class="lede">Kitchen Watch watches ordinary CCTV footage of a kitchen and checks it against basic food-safety rules.
When something goes wrong it says what, when, who and how sure it is, and shows you the frame. When it can't see well
enough, it says so instead of guessing.</p>
<div class="facts">
<div><b>8 rules</b><small>hand washing, vegetables, pests and more</small></div>
<div><b>No faces</b><small>people are numbers, not names</small></div>
<div><b>0.87</b><small>cockroach detector score (mAP@0.5)</small></div>
</div></div>
""", unsafe_allow_html=True)

st.markdown('<div class="sec"><span class="num">01</span><h2>Try it on some footage</h2></div>', unsafe_allow_html=True)

available = [c for c in SAMPLES if (SAMPLE_DIR / c).exists()]
UPLOAD = "Upload your own clip"
left, right = st.columns([5, 6], gap="large")
with left:
    st.markdown('<div class="mono" style="margin-bottom:6px">Footage from our test kitchen</div>', unsafe_allow_html=True)
    choice = st.radio("Clip", available + [UPLOAD], label_visibility="collapsed",
                      format_func=lambda c: c if c == UPLOAD else f"{Path(c).stem} — {SAMPLES[c][0]}")
    uploaded = None
    if choice != UPLOAD:
        st.markdown(f'<div class="about"><span class="mono">About this clip</span><p>{SAMPLES[choice][1]}</p></div>'
                    '<div class="legend"><span class="mono">In the marked-up video</span><br>'
                    '<i style="background:#28A0E6"></i>sink &nbsp; <i style="background:#4BB43C"></i>chopping board &nbsp; '
                    '<i style="background:#FF7800"></i>stove &nbsp; <i style="background:#9AA59F"></i>shelves and storage<br><i style="background:#FF00FF;border-radius:50%"></i>wrists, with a number for each person</div>',
                    unsafe_allow_html=True)
    if choice == UPLOAD:
        uploaded = st.file_uploader("MP4 from the same camera view", type=["mp4", "mov"], label_visibility="collapsed")
        st.markdown('<p class="note">The sink, board and stove are marked for our test camera, so footage from a different '
                    'kitchen will not be judged correctly until its zones are marked.</p>', unsafe_allow_html=True)
with right:
    if choice != UPLOAD:
        st.video(str(SAMPLE_DIR / choice))
    elif uploaded is not None:
        st.video(uploaded)
    else:
        st.markdown('<div style="height:260px;border:1px dashed #3A3F44;display:flex;align-items:center;justify-content:center;'
                    'color:#878C91;font-size:14px">Your clip will play here</div>', unsafe_allow_html=True)
    go = st.button("Inspect this footage", type="primary")
    st.markdown('<span class="note">Takes about a minute for a 10-second clip on the free server. '
                'Samples that someone has already run come back straight away.</span>', unsafe_allow_html=True)

if go:
    if choice == UPLOAD and uploaded is None:
        st.warning("Choose a clip to upload first.")
    else:
        data, label = ((SAMPLE_DIR / choice).read_bytes(), Path(choice).stem) if choice != UPLOAD \
            else (uploaded.getvalue(), Path(uploaded.name).stem)
        with st.spinner("Watching the footage: finding people and their wrists, following each person, checking the rules…"):
            st.session_state["result"] = (inspect(data, label + ".mp4"), label)

if "result" in st.session_state:
    res, label = st.session_state["result"]
    st.markdown(report_html(res, label), unsafe_allow_html=True)
    frames = [f for f in res["findings"] if f.get("keyframe") and Path(f["keyframe"]).exists()]
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="mono" style="margin:22px 0 8px 0">What it saw</div>', unsafe_allow_html=True)
        if res["annotated"]:
            st.video(res["annotated"])
            st.markdown('<div class="caption">Coloured areas are the sink, board and stove. Each person gets a number; '
                        'the dots are their wrists.</div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="mono" style="margin:22px 0 8px 0">The moment behind each alert</div>', unsafe_allow_html=True)
        if frames:
            for f in frames[:3]:
                st.image(f["keyframe"], use_container_width=True)
                st.markdown(f'<div class="caption" style="margin-bottom:14px">{html.escape(RULES.get(f["vtype"], f["vtype"]))}'
                            f' · {outcome(f)[0].lower()} · {f["t_start"]:.1f}–{f["t_end"]:.1f} s</div>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="note">No alert frames for this clip.</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------- how it works
st.markdown('<div class="sec"><span class="num">02</span><h2>How it decides</h2></div>', unsafe_allow_html=True)
st.markdown("""
<div class="steps">
<div><span class="mono">Look</span><h3>Who is where</h3>
<p>Five times a second, a pose model finds every person and their wrists. A tracker keeps each person's number steady
from frame to frame, even when they turn or walk behind someone.</p></div>
<div><span class="mono">Remember</span><h3>What each person did</h3>
<p>Wrists together at the sink and moving for a few seconds counts as a wash. Did they press the soap dispenser? Was
there lather? A small probability model turns those clues into a chance that soap was used.</p></div>
<div><span class="mono">Judge</span><h3>Which rule was broken</h3>
<p>Rules are written once and applied to every person: <em>if someone starts preparing food and has not washed since
they came in, that's a violation</em>. Anything below the confidence bar goes to "needs a look", not to a warning.</p></div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<table class="plain" style="margin-top:30px">
<tr><th>Job</th><th>What we used</th><th>Why this one</th></tr>
<tr><td>Find people and wrists</td><td>YOLOv8-pose</td><td>Fast enough for live video, and it gives the 17 body points we need</td></tr>
<tr><td>Keep track of each person</td><td>ByteTrack (Kalman filter + Hungarian matching)</td><td>Holds on to people through short blurs and overlaps</td></tr>
<tr><td>Spot vegetables, knives, sinks</td><td>YOLOv8, pretrained on COCO</td><td>Already knows everyday kitchen objects</td></tr>
<tr><td>Spot cockroaches</td><td>YOLOv8n, fine-tuned by us on 310 photos</td><td>No ready-made model knew pests; precision 0.82, recall 0.81 on unseen photos</td></tr>
<tr><td>Was soap used?</td><td>A small Bayesian network</td><td>Combines weak clues into one honest probability</td></tr>
<tr><td>Was a rule broken?</td><td>First-order rules with a memory per person</td><td>Every decision can be traced back and explained</td></tr>
</table>
""", unsafe_allow_html=True)

st.markdown('<div class="sec"><span class="num">03</span><h2>What it can\'t do yet</h2></div>', unsafe_allow_html=True)
st.markdown("""
<ul class="limits">
<li>All the footage here is AI-generated from one fixed camera view. We haven't tested it in a real kitchen yet.</li>
<li>On our 12 test scenes it scored an F1 of 0.50 overall. Hand washing is the strongest rule: when it flags a missed
wash, it has been right every time. Dirty utensils, raw-versus-cooked and head covers aren't reliable yet.</li>
<li>A cockroach is only a few pixels wide in a wide CCTV view, so the pest model looks at the frame at full resolution,
and spots that only look like pests (a drain, a stove knob) are learned once from the empty kitchen and ignored.</li>
<li>It is meant to help a manager, not replace one. Every alert comes with the frame, so a person makes the final call.</li>
</ul>
""", unsafe_allow_html=True)

st.markdown("""
<div class="foot"><span>Built by Avidha Chandra · BS Data Science &amp; AI, IIM Sambalpur</span>
<span><a href="https://github.com/Avidha-047/kitchen-hygiene-ai">Source code on GitHub</a></span></div>
""", unsafe_allow_html=True)
