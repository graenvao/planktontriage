"""PlanktonTriage — AI-assisted marine microscopy instrument.

Identify. Compare. Know when to ask an expert.
Run:
    streamlit run app.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
import zipfile
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from planktontriage.artifacts import check_compatible
from planktontriage.model import Embedder, LogisticHead, cosine_topk, l2_normalise

EXTRACT = ROOT / "data/smhi/images"
ASSETS = ROOT / "assets"


def _asset_bytes(name: str) -> bytes:
    """Decode a base85 asset and verify it against assets/manifest.json."""
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    entry = manifest[f"assets/{name}"]
    data = base64.b85decode((ASSETS / name).read_bytes())
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"asset checksum mismatch: {name}")
    return data


def _materialise(name: str, filename: str) -> Path:
    local = ROOT / "models" / filename
    if local.exists():
        return local
    out = Path(tempfile.gettempdir()) / "planktontriage-assets" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.write_bytes(_asset_bytes(name))
    return out
RESULTS = ROOT / "results/smhi_heldout_results.json"
RESULTS_V1 = ROOT / "results/heldout_results.json"

st.set_page_config(page_title="PlanktonTriage", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #0b141b; color: #d7e3ea; }
    h1, h2, h3 { font-family: Georgia, 'Times New Roman', serif; font-weight: 400;
                 letter-spacing: 0.01em; color: #eef5f8; }
    .ps-kicker { font-family: 'Courier New', monospace; font-size: 0.72rem;
                 letter-spacing: 0.32em; text-transform: uppercase; color: #6fa8b8; }
    .ps-rule { border-top: 1px solid #24404e; margin: 0.6rem 0 1.2rem 0; }
    .ps-verdict-ok { font-family: Georgia, serif; font-size: 1.6rem; color: #9fd8c9; }
    .ps-verdict-review { font-family: Georgia, serif; font-size: 1.6rem; color: #e8b34b; }
    .ps-small { color: #8fa9b5; font-size: 0.85rem; line-height: 1.5; }
    .ps-mono { font-family: 'Courier New', monospace; font-size: 0.85rem; color: #b9cfd9; }
    div[data-testid="stMetricValue"] { font-family: Georgia, serif; color: #eef5f8; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_system():
    embedder = Embedder()
    head = LogisticHead.load(_materialise("smhi_logistic_head.npz.b85", "smhi_logistic_head.npz"))
    refs = np.load(_materialise("smhi_references.npz.b85", "smhi_references.npz"), allow_pickle=False)
    # Fail closed: no fallback scorer/threshold. The evaluated config
    # must exist and match head + references run IDs exactly.
    if not RESULTS.exists():
        raise RuntimeError("evaluated SMHI results missing; refusing to guess "
                           "a scorer/threshold")
    results = json.loads(RESULTS.read_text())
    results_v1 = json.loads(RESULTS_V1.read_text()) if RESULTS_V1.exists() else None
    refs_meta = json.loads(str(refs["metadata_json"])) if "metadata_json" in refs.files else None
    if not head.metadata or not refs_meta or not results.get("artifact"):
        raise RuntimeError("artifact run metadata missing; refusing to serve "
                           "an unevaluated configuration")
    check_compatible(head.metadata, refs_meta, results["artifact"])
    if head.metadata.get("chosen_scorer") != results["validation"]["chosen_scorer"]:
        raise RuntimeError("scorer mismatch between head artifact and results")
    if head.metadata.get("threshold") != results["validation"]["threshold"]:
        raise RuntimeError("threshold mismatch between head artifact and results")
    if [str(c) for c in refs["classes"]] != results["known_classes"]:
        raise RuntimeError("class list mismatch between references and results")
    return embedder, head, refs, results, results_v1


def pretty(name: str) -> str:
    return name.replace("_", " ")


embedder, head, refs, results, results_v1 = load_system()
classes = [str(c) for c in refs["classes"]]
ref_emb = refs["embeddings"]
ref_norm = l2_normalise(ref_emb)
ref_labels = refs["labels"]
ref_paths = [str(p) for p in refs["paths"]]
threshold = results["validation"]["threshold"]
scorer = results["validation"]["chosen_scorer"]

st.markdown('<div class="ps-kicker">Marine microscopy · open-set recognition</div>',
            unsafe_allow_html=True)
st.title("PlanktonTriage")
st.markdown(
    '<div class="ps-small">Identify. Compare. Know when to ask an expert. '
    "Trained on 8 known SMHI IFCB134 classes with whole water samples held out; "
    "specimens from withheld classes should "
    "be flagged for human review instead of forced into a label.</div>",
    unsafe_allow_html=True,
)
st.markdown('<div class="ps-rule"></div>', unsafe_allow_html=True)

examples = sorted((ROOT / "examples").glob("*.png")) + sorted((ROOT / "examples").glob("*.jpg"))
example_assets = sorted(ASSETS.glob("smhi-*.png.b85")) if not examples else []
col_input, col_specimen, col_assessment = st.columns([1.1, 1.3, 1.6])

pil_image = None
source_label = None
with col_input:
    st.subheader("Specimen")
    uploaded = st.file_uploader("Upload a plankton micrograph", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        raw = uploaded.read()
        if len(raw) > 15 * 1024 * 1024:
            st.error("Image larger than 15 MB.")
            st.stop()
        try:
            opened = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
            opened.load()
            pil_image = opened.convert("RGB")
            source_label = uploaded.name
        except Exception:
            st.error("That file could not be decoded as an image.")
    elif examples or example_assets:
        names = [p.stem for p in examples] or [p.name[:-8] for p in example_assets]
        choice = st.selectbox(
            "Or inspect a bundled example",
            ["—"] + names,
        )
        if choice != "—":
            if examples:
                path = next(p for p in examples if p.stem == choice)
                pil_image = Image.open(path).convert("RGB")
                source_label = path.name
            else:
                asset = next(p for p in example_assets if p.name[:-8] == choice)
                pil_image = Image.open(io.BytesIO(_asset_bytes(asset.name))).convert("RGB")
                source_label = choice + ".png"
    st.markdown(
        '<div class="ps-small">Examples marked “withheld” come from classes never '
        "used in training or retrieval references.</div>",
        unsafe_allow_html=True,
    )

if pil_image is None:
    with col_specimen:
        st.markdown('<div class="ps-small">Awaiting specimen.</div>', unsafe_allow_html=True)
    st.stop()

with col_specimen:
    st.image(pil_image, caption=source_label, width='stretch')
    st.markdown(
        f'<div class="ps-mono">{pil_image.width} × {pil_image.height} px</div>',
        unsafe_allow_html=True,
    )

emb = embedder.embed_image(pil_image)
probs = head.predict_proba(emb[None, :])[0]
order = np.argsort(-probs)
idx, sims = cosine_topk(l2_normalise(emb[None, :]), ref_norm, k=5)
idx, sims = idx[0], sims[0]
scores = {
    "neg_max_softmax": -float(probs.max()),
    "nn_distance": 1.0 - float(sims[0]),
    "mean_knn_distance": 1.0 - float(sims.mean()),
}
unfamiliarity = scores[scorer]
needs_review = unfamiliarity >= threshold

with col_assessment:
    st.subheader("Model assessment")
    if needs_review:
        st.markdown('<div class="ps-verdict-review">Human review requested</div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div class="ps-small">This specimen looks unfamiliar relative to the '
            "8 known classes. The ranking below is shown for inspection only — "
            "do not treat it as an identification.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="ps-verdict-ok">{pretty(classes[order[0]])}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="ps-mono">unfamiliarity ({scorer}) = {unfamiliarity:.4f} · '
        f"review threshold = {threshold:.4f} · "
        f"margin to threshold = {threshold - unfamiliarity:+.4f}</div>",
        unsafe_allow_html=True,
    )
    if probs.max() >= 0.99:
        st.markdown(
            '<div class="ps-small">High softmax score warning: scores are '
            "uncalibrated and confident wrong predictions were observed in "
            "held-out evaluation; a high score is not proof of identity.</div>",
            unsafe_allow_html=True)
    st.markdown("**Ranking** (uncalibrated softmax scores)")
    for i in order[:3]:
        st.markdown(f"- {pretty(classes[i])} — {probs[i] * 100:.1f}%")

st.markdown('<div class="ps-rule"></div>', unsafe_allow_html=True)
st.subheader("Closest reference specimens")
ref_cols = st.columns(3)
for col, ref_i, sim in zip(ref_cols, idx[:3], sims[:3]):
    with col:
        ref_path = EXTRACT / ref_paths[ref_i]
        if ref_path.exists():
            st.image(Image.open(ref_path).convert("RGB"), width='stretch')
        else:
            try:
                with zipfile.ZipFile(io.BytesIO(_asset_bytes("reference_thumbnails.zip.b85"))) as zf:
                    thumb = Image.open(io.BytesIO(zf.read(f"{ref_i:04d}.jpg"))).convert("RGB")
                st.image(thumb, width='stretch')
            except Exception:
                pass
        st.markdown(
            f'<div class="ps-mono">{pretty(classes[ref_labels[ref_i]])}<br>'
            f"cosine similarity {sim:.3f}</div>",
            unsafe_allow_html=True,
        )

if results:
    st.markdown('<div class="ps-rule"></div>', unsafe_allow_html=True)
    st.subheader("Held-out evaluation — SMHI v2, new water samples")
    test = results["test"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Known macro-F1", f"{test['known_macro_f1']:.3f}")
    m2.metric("Same-class Hit@3", f"{test['retrieval_recall_at_3']:.3f}")
    m3.metric("Unknown AUROC", f"{test['unknown_auroc']:.3f}")
    m4.metric("Unknown false-accept", f"{test['false_accept_rate_unfamiliar'] * 100:.1f}%")
    boot = results["sample_clustered_bootstrap"]
    st.markdown(
        '<div class="ps-small">Whole water samples held out (IFCB134 only): '
        "678 known test images from 127 samples, 145 withheld-class images "
        "from 35 samples. Sample-clustered bootstrap 95% CI: macro-F1 "
        f"{boot['known_macro_f1']['ci95'][0]:.3f}–{boot['known_macro_f1']['ci95'][1]:.3f}, "
        f"unknown AUROC {boot['unknown_auroc']['ci95'][0]:.3f}–"
        f"{boot['unknown_auroc']['ci95'][1]:.3f}. Scorer and threshold were "
        "selected on validation samples/classes only, then frozen. "
        f"Unknown AUROC was {results['validation']['auroc_by_scorer'][scorer]:.3f} "
        "on the validation withheld pair vs "
        f"{test['unknown_auroc']:.3f} on the test withheld pair — the test "
        "pair appears easier; do not read the test number alone. "
        "Protocol: <span class='ps-mono'>results/smhi_evaluation_protocol.md</span>. "
        "Data: SMHI IFCB Plankton Image Reference Library v7 (CC BY 4.0), "
        "doi:10.17044/SCILIFELAB.25883455.</div>",
        unsafe_allow_html=True,
    )
    if results_v1:
        t1 = results_v1["test"]
        st.markdown(
            '<div class="ps-small">Earlier SYKE v1 benchmark (different library, '
            "classes and split unit — image-level split, no sample metadata): "
            f"macro-F1 {t1['known_macro_f1']:.3f}, Same-class Hit@3 "
            f"{t1['retrieval_recall_at_3']:.3f}, unknown AUROC "
            f"{t1['unknown_auroc']:.3f}, false-accept "
            f"{t1['false_accept_rate_unfamiliar'] * 100:.1f}%. The two numbers "
            "are not a pure split-effect comparison. "
            "Data: SYKE-plankton_IFCB_2022 (CC BY 4.0), Kraft et al. 2022.</div>",
            unsafe_allow_html=True,
        )
