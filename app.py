"""
FashionVision AI — Streamlit Application
========================================
Professional demo UI covering all seven pipeline steps:
  1. Upload area                 5. Accessory recommendations
  2. Clothing analysis (CLIP)    6. Outfit suggestions
  3. AI description (BLIP)       7. Similar-items gallery + insights

Run:
    streamlit run app.py

The heavy models are wrapped in @st.cache_resource so they load exactly
once per server process, keeping reruns instant.
"""

import os

import streamlit as st

from src import config

# LITE mode: skip the BLIP captioner (~1 GB) so the app fits on low-memory
# free hosts (e.g. Streamlit Community Cloud). Set FASHIONVISION_LITE=1.
# On Hugging Face Spaces (16 GB free CPU) leave it unset for the full app.
LITE_MODE = os.getenv("FASHIONVISION_LITE", "0") == "1"
from src.preprocessing import load_image, resize_for_display
from src.recommender import complete_outfit, recommend_accessories, styling_insights
from src.similarity_search import SimilaritySearchEngine
from src import evaluation

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FashionVision AI",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main-title {font-size: 2.4rem; font-weight: 800;
                   background: linear-gradient(90deg,#7C3AED,#EC4899);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
      .subtitle {color:#6B7280; font-size:1.05rem; margin-top:-0.6rem;}
      .metric-card {background:#F5F3FF; border-radius:12px; padding:14px 18px;
                    border:1px solid #E9D5FF;}
      div[data-testid="stExpander"] {border-radius:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached model loaders — run once per server process
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading CLIP (ViT-B/32)…")
def load_clip():
    from src.clip_analyzer import ClipFashionAnalyzer
    return ClipFashionAnalyzer()


@st.cache_resource(show_spinner="Loading BLIP captioner…")
def load_blip():
    from src.blip_captioner import BlipFashionCaptioner
    return BlipFashionCaptioner()


@st.cache_resource(show_spinner="Loading ResNet50 classifier…")
def load_cnn():
    from src.classifier import ClassifierService
    return ClassifierService(backbone="resnet50")


@st.cache_resource
def load_search_engine():
    return SimilaritySearchEngine()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    top_k = st.slider("Similar items to retrieve (Top-K)", 1, 10, config.TOP_K)
    min_sim = st.slider("Minimum similarity threshold", 0.0, 1.0,
                        config.MIN_SIMILARITY, 0.05)
    use_cnn = st.toggle("Also run ResNet50 transfer-learning classifier", value=False,
                        help="Compares classic CNN transfer learning with CLIP zero-shot.")
    st.divider()
    st.markdown(
        "### 🧠 Models\n"
        "- **CLIP** ViT-B/32 — attributes + embeddings\n"
        "- **BLIP** base — caption generation\n"
        "- **ResNet50** — transfer-learning baseline\n\n"
        "All pretrained · zero training from scratch."
    )
    engine = load_search_engine()
    st.caption(f"📚 Gallery index: **{engine.size}** images"
               if engine.is_ready else
               "⚠️ No gallery index found — run `python scripts/build_database.py`.")

# ---------------------------------------------------------------------------
# Header + Section 1: Upload area
# ---------------------------------------------------------------------------
st.markdown('<p class="main-title">👗 FashionVision AI</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Intelligent fashion analysis & recommendation — '
            'powered by CLIP, BLIP and transfer learning</p>', unsafe_allow_html=True)
st.divider()

uploaded = st.file_uploader(
    "**Upload a clothing image** (JPG · JPEG · PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is None:
    st.info("👆 Upload a garment photo to get category, style, colors, an AI "
            "description, accessory & outfit recommendations, and visually "
            "similar items from the gallery.")
    st.stop()

image = load_image(uploaded)

# ---------------------------------------------------------------------------
# Run the pipeline
# ---------------------------------------------------------------------------
clip_model = load_clip()
with st.spinner("Analyzing garment with CLIP…"):
    report = clip_model.analyze(image)

col_img, col_analysis = st.columns([1, 2], gap="large")

with col_img:
    st.image(resize_for_display(image), caption="Uploaded item", use_container_width=True)

# ------------------------- Section 2: Clothing Analysis -------------------
with col_analysis:
    st.markdown("### 🔍 Clothing Analysis")
    cat = report["category"][0]
    sty = report["style"][0]
    col = report["color"][0]
    fab = report["fabric"][0]
    form = report["formality"][0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Category", cat["label"].title(), f"{cat['confidence']*100:.1f}% conf.")
    m2.metric("Style", sty["label"].title(), f"{sty['confidence']*100:.1f}% conf.")
    m3.metric("Dominant Color", col["label"].title(), f"{col['confidence']*100:.1f}% conf.")
    m4, m5, m6 = st.columns(3)
    m4.metric("Fabric Appearance", fab["label"].title())
    m5.metric("Dress Code", form["label"].replace(" wear", "").title())
    m6.metric("Best Season", report["season"][0]["label"].title())

    with st.expander("📊 Confidence charts (CLIP zero-shot softmax)"):
        c1, c2 = st.columns(2)
        c1.pyplot(evaluation.plot_confidence_bars(report["category"], "Category"))
        c2.pyplot(evaluation.plot_confidence_bars(report["style"], "Style"))
        c3, c4 = st.columns(2)
        c3.pyplot(evaluation.plot_confidence_bars(report["color"], "Color"))
        c4.pyplot(evaluation.plot_confidence_bars(report["fabric"], "Fabric"))

    if use_cnn:
        with st.spinner("Running ResNet50 transfer-learning classifier…"):
            cnn_preds = load_cnn().predict(image)
        with st.expander("🧪 ResNet50 (transfer learning) — comparison"):
            st.caption("Frozen ImageNet backbone + untrained head (or fine-tuned "
                       "head if a checkpoint is loaded). Contrast with CLIP zero-shot above.")
            for p in cnn_preds:
                st.write(f"- {p['label'].title()} — {p['confidence']*100:.1f}%")

st.divider()

# ------------------------- Section 3: AI Description ----------------------
st.markdown("### 📝 AI-Generated Description")
if LITE_MODE:
    # CLIP-attribute-only description (no BLIP) for low-memory deployments.
    description = (
        f"A {report['color'][0]['label']} {report['fabric'][0]['label']} "
        f"{report['category'][0]['label']} with a {report['style'][0]['label']} "
        f"aesthetic — well suited for {report['occasion'][0]['label']} during "
        f"the {report['season'][0]['label']} season."
    )
    st.caption("Lite mode: description composed from CLIP attributes (BLIP disabled).")
else:
    blip_model = load_blip()
    with st.spinner("Generating description with BLIP…"):
        description = blip_model.fashion_description(image, report)
st.success(description)

st.divider()

# --------------- Sections 4 & 5: Accessories + Outfit ---------------------
left, right = st.columns(2, gap="large")

with left:
    st.markdown("### 💍 Accessory Recommendations")
    for rec in recommend_accessories(report):
        with st.container(border=True):
            st.markdown(f"**{rec['item'].title()}**  ·  `{rec['type']}`")
            st.caption(rec["reason"])

with right:
    st.markdown("### 👔 Complete the Outfit")
    outfit = complete_outfit(report)
    st.markdown(f"**Anchor piece:** {outfit['anchor'].title()}")
    o1, o2 = st.columns(2)
    o1.markdown("**Pair with**\n" + "\n".join(f"- {x}" for x in outfit["layers_and_pairings"]))
    o1.markdown("**Footwear**\n" + "\n".join(f"- {x}" for x in outfit["footwear"]))
    o2.markdown("**Bags**\n" + "\n".join(f"- {x}" for x in outfit["bags"]))
    o2.markdown("**Jewelry**\n" + "\n".join(f"- {x}" for x in outfit["jewelry"]))
    st.info(outfit["summary"])

st.divider()

# ------------------------- Section 6: Similar Items -----------------------
st.markdown("### 🖼️ Visually Similar Items (CLIP embedding search)")
if not engine.is_ready:
    st.warning("Gallery index missing. Add images to `data/database/` and run "
               "`python scripts/build_database.py` to enable similarity search.")
else:
    results = engine.search(report["embedding"], top_k=top_k, min_similarity=min_sim)
    if not results:
        st.info("No gallery item passed the similarity threshold — try lowering it.")
    else:
        cols = st.columns(len(results))
        for c, r in zip(cols, results):
            with c:
                st.image(str(config.PROJECT_ROOT / r["path"]), use_container_width=True)
                st.caption(f"**{r['name']}**")
                st.progress(min(r["similarity"], 1.0),
                            text=f"similarity {r['similarity_pct']}%")
        st.pyplot(evaluation.plot_similarity_scores(results))

st.divider()

# ------------------------- Section 7: Insights -----------------------------
st.markdown("### ✨ Fashion Insights & Styling Recommendations")
for tip in styling_insights(report):
    st.markdown(f"- {tip}")

st.caption("FashionVision AI · CLIP + BLIP + ResNet50 · Transfer learning demo — "
           "no models were trained from scratch.")
