import os

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

MODEL = "gemini-3.5-flash-lite"  # same model name as in app.py

st.set_page_config(page_title="Score Predictor", page_icon="📊", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(124,92,255,.28), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(14,165,180,.22), transparent 60%),
    #0f1020;
}
[data-testid="stSidebar"] { background: rgba(23,25,53,.78); backdrop-filter: blur(14px);
  border-right: 1px solid rgba(255,255,255,.07); }
.block-container { max-width: 1050px; padding-top: 2rem; }
.hero-title { font-size: 2.6rem; font-weight: 800; line-height: 1.15; margin: .2rem 0 .4rem;
  background: linear-gradient(90deg,#9b8cff,#4fd1c5,#ff8ad8,#9b8cff); background-size: 250% auto;
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: shift 9s linear infinite; }
.hero-sub { color: #aab0d6; font-size: 1.05rem; margin-bottom: 1.2rem; }
@keyframes shift { to { background-position: 250% center; } }
[data-testid="stMetric"] { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09);
  border-radius: 18px; padding: 14px 18px; animation: fadeUp .45s ease both; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
.stButton > button { border-radius: 14px; border: 1px solid rgba(255,255,255,.12);
  transition: transform .18s ease, box-shadow .18s ease; }
.stButton > button:hover { transform: translateY(-3px); box-shadow: 0 10px 26px rgba(124,92,255,.35); }
</style>
""",
    unsafe_allow_html=True,
)


def get_setting(name):
    """Read a setting from Streamlit secrets (online) or environment variables (your PC)."""
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


def label(col):
    return col.replace("_", " ").title()


# ---------- Data ----------
DEMO_FEATURES = [
    "study_hours",
    "assignment_marks",
    "previous_score",
    "attendance",
    "sleep_hours",
    "mock_test_score",
]
DEMO_TARGET = "final_score"


@st.cache_data
def make_demo_data(n=2000, seed=42):
    """Made-up (synthetic) data that follows realistic patterns. Only for trying the idea."""
    rng = np.random.default_rng(seed)
    study = rng.uniform(0, 10, n)
    assign = np.clip(rng.normal(70, 15, n), 0, 100)
    prev = np.clip(rng.normal(65, 17, n), 0, 100)
    att = np.clip(rng.normal(82, 12, n), 30, 100)
    sleep = np.clip(rng.normal(7, 1.2, n), 3, 10)
    mock = np.clip(0.45 * prev + 0.25 * assign + 2.0 * study + rng.normal(5, 8, n), 0, 100)
    final = (
        0.30 * prev
        + 0.20 * assign
        + 0.25 * mock
        + 2.2 * np.minimum(study, 8)  # more study helps, with diminishing returns
        + 0.10 * att
        - 1.5 * np.abs(sleep - 7.5)  # too little or too much sleep hurts a bit
        + rng.normal(0, 4, n)
    )
    return pd.DataFrame(
        {
            "study_hours": study.round(1),
            "assignment_marks": assign.round(0),
            "previous_score": prev.round(0),
            "attendance": att.round(0),
            "sleep_hours": sleep.round(1),
            "mock_test_score": mock.round(0),
            DEMO_TARGET: np.clip(final, 0, 100).round(0),
        }
    )


@st.cache_resource(show_spinner=False)
def train_model(df, features, target):
    X, y = df[list(features)], df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return model, {"r2": r2_score(y_te, pred), "mae": mean_absolute_error(y_te, pred)}


def slider_spec(series):
    lo, hi = float(np.floor(series.min())), float(np.ceil(series.max()))
    span = hi - lo
    step = 0.1 if span <= 15 else (1.0 if span <= 200 else span / 100)
    default = float(np.clip(round(series.median() / step) * step, lo, hi))
    return lo, hi, round(step, 4), round(default, 4)


def what_if(model, values, features, df):
    """How much would the prediction change if each input moved by 10% of its range?"""
    base = float(model.predict(pd.DataFrame([values]))[0])
    rows, meta = [], []
    for c in features:
        lo, hi = float(df[c].min()), float(df[c].max())
        step = 0.1 * (hi - lo)
        for sign in (1, -1):
            v = dict(values)
            v[c] = float(np.clip(values[c] + sign * step, lo, hi))
            if v[c] != values[c]:
                rows.append(v)
                meta.append((c, sign, v[c] - values[c]))
    if not rows:
        return pd.DataFrame(columns=["Try changing", "Predicted change"])
    preds = model.predict(pd.DataFrame(rows))
    best = {}
    for (c, sign, change), p in zip(meta, preds):
        delta = float(p) - base
        if c not in best or delta > best[c][0]:
            best[c] = (delta, change)
    out = [
        {
            "Try changing": f"{label(c)} {'+' if ch > 0 else '-'}{abs(ch):.1f}",
            "Predicted change": round(d, 1),
            "_d": d,
        }
        for c, (d, ch) in best.items()
    ]
    out.sort(key=lambda r: r["_d"], reverse=True)
    return pd.DataFrame(out).drop(columns="_d")


# ---------- Page ----------
st.markdown(
    '<div class="hero-title">📊 Score Predictor</div>'
    '<div class="hero-sub">Enter study habits and marks, and a machine-learning model estimates the likely score.</div>',
    unsafe_allow_html=True,
)

source = st.radio(
    "Data to learn from",
    ["Demo data", "Upload my own CSV"],
    horizontal=True,
    help="The model learns patterns from past students' data.",
)

if source == "Demo data":
    df = make_demo_data()
    features, target, is_demo = DEMO_FEATURES, DEMO_TARGET, True
    st.info(
        "Demo mode: the model is trained on realistic **made-up** data so you can try the idea. "
        "For real predictions, upload real past results (one row per student)."
    )
    st.download_button(
        "⬇️ Download a sample CSV to see the format",
        make_demo_data().head(30).to_csv(index=False),
        file_name="sample_scores.csv",
        mime="text/csv",
    )
else:
    is_demo = False
    up = st.file_uploader("Upload a CSV (one row per student, numbers only)", type=["csv"])
    st.caption("Your file is used only in this session. Please don't upload personal details like names.")
    if up is None:
        st.info("Upload a CSV with one column to predict (like final_score) and a few number columns that may affect it.")
        st.stop()
    try:
        raw = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read that file: {e}")
        st.stop()
    numeric = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
    if len(numeric) < 2:
        st.error("The file needs at least 2 number columns (one to predict, one or more inputs).")
        st.stop()
    target = st.selectbox("Column to predict", numeric, index=len(numeric) - 1)
    features = st.multiselect(
        "Columns to learn from", [c for c in numeric if c != target], default=[c for c in numeric if c != target]
    )
    df = raw[features + [target]].dropna() if features else raw
    features = [c for c in features if df[c].nunique() > 1]
    if not features:
        st.warning("Pick at least one input column that has different values in different rows.")
        st.stop()
    if len(df) < 30:
        st.warning(f"Only {len(df)} usable rows. Predictions need more data (aim for 100+).")
        st.stop()

with st.spinner("Training the model..."):
    model, metrics = train_model(df, tuple(features), target)

c1, c2, c3 = st.columns(3)
c1.metric("Students in data", f"{len(df):,}")
c2.metric("Typical error (MAE)", f"±{metrics['mae']:.1f}")
c3.metric("R² on unseen data", f"{metrics['r2']:.2f}")
with st.expander("How does this work?"):
    st.markdown(
        "The model is a **Random Forest**: 200 small decision trees that each learn rules like "
        "*“if previous score is high and study hours are above 4, the score is usually high”*. "
        "Their answers are averaged. Part of the data is hidden during training, then used to test it. "
        "**MAE** is the average miss in marks on that hidden data, and **R²** shows how much of the "
        "ups and downs in scores the model explains (1.0 is perfect)."
    )

st.subheader("Enter the details")
values = {}
cols = st.columns(3)
for i, c in enumerate(features):
    lo, hi, step, default = slider_spec(df[c])
    values[c] = cols[i % 3].slider(label(c), lo, hi, default, step, key=f"in_{c}")

tmin, tmax = float(df[target].min()), float(df[target].max())
pred = float(np.clip(model.predict(pd.DataFrame([values]))[0], tmin, tmax))
frac = (pred - tmin) / (tmax - tmin) if tmax > tmin else 0.5

st.divider()
left, right = st.columns([1, 1])
with left:
    delta = None
    if "previous_score" in values:
        delta = f"{pred - values['previous_score']:+.0f} vs previous score"
    st.metric(f"Predicted {label(target)}", f"{pred:.0f}", delta=delta)
    st.progress(float(np.clip(frac, 0, 1)))
    st.caption(f"Likely range: {max(tmin, pred - metrics['mae']):.0f} to {min(tmax, pred + metrics['mae']):.0f}")
with right:
    if frac >= 0.85:
        st.success("🌟 Excellent track. Keep the routine going.")
    elif frac >= 0.70:
        st.success("👍 On a good path. A few small changes could push it higher.")
    elif frac >= 0.50:
        st.warning("📈 Room to grow. Check the “What to change” tab.")
    else:
        st.warning("💪 Needs focus, but small steady changes add up quickly.")
    st.caption("A prediction is an estimate from patterns in data, not a promise. Effort can change the result.")

imp = pd.Series(model.feature_importances_, index=[label(c) for c in features]).sort_values(ascending=False)
tips = what_if(model, values, features, df)

tab1, tab2, tab3 = st.tabs(["🔑 What matters most", "🎯 What to change", "📈 Curve"])
with tab1:
    st.caption("How much the model relies on each input (higher = more influence).")
    st.bar_chart(imp)
with tab2:
    st.caption("If one input moves by about 10% of its range, here is the predicted effect on the score.")
    st.dataframe(tips, hide_index=True)
with tab3:
    x_col = "study_hours" if "study_hours" in features else features[0]
    lo, hi = float(df[x_col].min()), float(df[x_col].max())
    xs = np.linspace(lo, hi, 30)
    grid = pd.DataFrame([{**values, x_col: float(x)} for x in xs])
    curve = pd.DataFrame({f"Predicted {label(target)}": model.predict(grid)}, index=np.round(xs, 1))
    curve.index.name = label(x_col)
    st.caption(f"Predicted score as {label(x_col)} changes, with your other inputs kept the same.")
    st.line_chart(curve)

# ---------- AI coach ----------
st.divider()
st.subheader("🎓 Ask the AI coach")
if st.button("Explain my result and make a study plan", type="primary"):
    details = "\n".join(f"- {label(c)}: {v:g}" for c, v in values.items())
    levers = "\n".join(
        f"- {r['Try changing']}: {r['Predicted change']:+.1f}" for _, r in tips.head(4).iterrows()
    )
    prompt = (
        "You are a supportive study coach. A student used a simple machine-learning model "
        f"({'trained on made-up demo data' if is_demo else 'trained on their own data'}) "
        f"that predicts {label(target)}.\n\nStudent inputs:\n{details}\n\n"
        f"Predicted {label(target)}: {pred:.0f} (typical error about ±{metrics['mae']:.1f}).\n"
        f"Most influential inputs: {', '.join(imp.index[:3])}.\n"
        f"Changes the model says would help most:\n{levers}\n\n"
        "Write: (1) a short plain-language explanation of the result, (2) a simple 1-week plan "
        "with 3 or 4 concrete actions, (3) one honest sentence that this is an estimate, not a guarantee. "
        "Be encouraging, never alarming, and keep it under 250 words."
    )
    try:
        client = genai.Client(api_key=get_setting("GEMINI_API_KEY"))

        def stream():
            for chunk in client.models.generate_content_stream(model=MODEL, contents=prompt):
                if chunk.text:
                    yield chunk.text

        with st.chat_message("assistant", avatar="🎓"):
            st.write_stream(stream())
    except Exception as e:
        st.error(f"Sorry, the AI coach could not answer: {e}")
