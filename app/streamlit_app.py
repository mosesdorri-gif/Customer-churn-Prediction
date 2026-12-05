"""Churn risk explorer: move the sliders, get a churn probability, see what drives it.

    streamlit run streamlit_app.py
"""
import datetime as dt
import html
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn_features import FEATURE_LABELS, explain, predict_proba, to_model_frame

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("CHURN_MODEL_PATH", os.path.join(HERE, "models", "churn_model.joblib"))

RAISE, LOWER = "#f47230", "#257de0"          # orange = pushes toward churn, blue = pushes toward staying
CRITICAL, GOOD = "#dc3c3d", "#0aac23"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

st.set_page_config(page_title="Churn risk explorer", page_icon="🏦", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .hero {border: 1px solid #e7e7e7; border-radius: 14px; padding: 1.4rem 1.6rem; background: #fff;}
  .hero .label {color: #666; font-size: .9rem; margin-bottom: .2rem;}
  .hero .big {font-size: 3.4rem; font-weight: 700; line-height: 1; color: #191919;}
  .hero .sub {color: #666; font-size: .9rem; margin-top: .5rem;}
  .verdict {display: inline-block; padding: .35rem .8rem; border-radius: 999px; font-weight: 600;
            font-size: 1rem; color: #fff; margin-top: .9rem;}
  .track {position: relative; height: 12px; border-radius: 6px; background: #efefef; margin-top: 1.1rem;}
  .fill {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px;}
  .tick {position: absolute; top: -6px; width: 2px; height: 24px; background: #191919;}
  .ticklabel {position: absolute; top: 20px; transform: translateX(-50%); font-size: .75rem; color: #666;
              white-space: nowrap;}
  section[data-testid="stSidebar"] {min-width: 340px;}
  .stat {color: #666; font-size: .85rem;} .stat b {color: #191919; font-size: 1.15rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ model loading
@st.cache_resource(show_spinner="Loading model…")
def load_bundle(path, mtime):
    return joblib.load(path)


def train_demo_bundle():
    import subprocess
    import sys
    subprocess.run([sys.executable, os.path.join(HERE, "train_demo_model.py"), "--synthetic", "--out", MODEL_PATH],
                   check=True, cwd=HERE)


if not os.path.exists(MODEL_PATH):
    st.title("🏦 Churn risk explorer")
    st.info("No model file found at `models/churn_model.joblib`.\n\n"
            "Run the export cell at the end of `ML_P_1_improved.ipynb` on the real data and put the file there, "
            "or train a demo model on synthetic data right now (about a minute).")
    if st.button("Train a demo model on synthetic data", type="primary"):
        with st.spinner("Generating synthetic data and training CatBoost…"):
            train_demo_bundle()
        st.rerun()
    st.stop()

B = load_bundle(MODEL_PATH, os.path.getmtime(MODEL_PATH))
S = B["schema"]
NUM, CAT, DATES = S["numeric"], S["categorical"], S["dates"]
THR = B["threshold"]
SNAPSHOT = dt.date.fromisoformat(DATES["snapshot"])


# ------------------------------------------------------------------ helpers
def money(v):
    v = float(v)
    for div, suf in [(1e9, "B"), (1e6, "M"), (1e3, "k")]:
        if abs(v) >= div:
            return f"{v / div:,.1f}{suf}".replace(".0" + suf, suf)
    return f"{v:,.0f}"


def money_steps(lo, hi, include_zero=False):
    """Log-spaced 'nice' values (1, 1.5, 2, 3, 5, 7 × 10^k) between lo and hi, for money sliders."""
    lo, hi = max(lo, 1.0), max(hi, lo * 10)
    vals = [m * 10 ** k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
            for m in (1, 1.5, 2, 3, 5, 7)]
    vals = [v for v in vals if lo * 0.999 <= v <= hi * 1.001]
    return ([0] if include_zero else []) + sorted(set(int(v) for v in vals))


def snap(options, v):
    return min(options, key=lambda o: abs(np.log1p(o) - np.log1p(v)))


def iround(c, v):
    return int(round(v)) if NUM[c]["is_int"] else float(v)


def to_date(s):
    return dt.date.fromisoformat(s)


BAL_OPTS = money_steps(NUM["balance"]["q01"], NUM["balance"]["q99"])
INC_OPTS = money_steps(NUM["monthly_ir"]["q01"], NUM["monthly_ir"]["q99"])
TXN_OPTS = money_steps(max(NUM["last_transaction_month"]["q01"], 1e5) if NUM["last_transaction_month"]["share_zero"] < 1
                       else 1e5, NUM["last_transaction_month"]["max"], include_zero=True)


def preset(kind):
    """Widget values for a preset customer, built from quantiles of the training data (no real customer rows)."""
    pct = {"typical": "q50", "loyal": "q90", "drifting": "q10"}[kind]   # high = good for every column used with q()

    def q(c):
        return NUM[c][pct]

    good = kind == "loyal"
    v = {
        "credit_sco": iround("credit_sco", q("credit_sco")), "age": iround("age", NUM["age"]["q50"]),
        "tenure_ye": iround("tenure_ye", q("tenure_ye")), "married": iround("married", NUM["married"]["q50"]),
        "nums_card": iround("nums_card", q("nums_card")), "nums_service": iround("nums_service", q("nums_service")),
        "engagement_score": iround("engagement_score", q("engagement_score")),
        "risk_score": round(NUM["risk_score"]["q10" if good else "q90" if kind == "drifting" else "q50"], 3),
        "cluster_group": iround("cluster_group", NUM["cluster_group"]["q50"]),
        "balance": snap(BAL_OPTS, q("balance")), "monthly_ir": snap(INC_OPTS, q("monthly_ir")),
        "last_transaction_month": snap(TXN_OPTS, NUM["last_transaction_month"]["positive_q50"]) if good else 0,
        "active_member": good or (kind == "typical" and S["active_member_share"] >= 0.5),
        "created": to_date(DATES["created_q50" if kind == "typical" else "created_q10"]),
        "last_active": SNAPSHOT if good else to_date(DATES["last_active_q10" if kind == "drifting" else "last_active_q50"]),
    }
    for c in ["gender", "occupation", "origin_province", "district", "customer_segment", "loyalty_level",
              "digital_behavior", "risk_segment"]:
        v[c] = CAT[c][0]
    if good:
        v["loyalty_level"] = next((x for x in CAT["loyalty_level"] if x.lower() in ("platinum", "gold")), v["loyalty_level"])
    v["last_active"] = max(v["last_active"], v["created"])
    return v


def apply_preset(kind):
    for k, val in preset(kind).items():
        st.session_state[f"in_{k}"] = val


if "in_age" not in st.session_state:
    apply_preset("typical")


def derive_risk_segment(score):
    ranges = S.get("risk_segment_ranges")
    if not ranges:
        return None
    for seg, (lo, hi) in ranges.items():
        if lo <= score <= hi:
            return seg
    return min(ranges, key=lambda s: min(abs(score - ranges[s][0]), abs(score - ranges[s][1])))


def num_slider(container, col, label, step=1, fmt=None, help=None):
    n = NUM[col]
    lo, hi = (n["min"], n["max"]) if n["is_int"] else (n["q01"], n["q99"])
    if n["is_int"]:
        return container.slider(label, int(lo), int(hi), key=f"in_{col}", step=step, help=help)
    return container.slider(label, float(round(lo, 3)), float(round(hi, 3)), key=f"in_{col}", step=0.005,
                            format=fmt or "%.3f", help=help)


# ------------------------------------------------------------------ sidebar inputs
sb = st.sidebar
sb.markdown("### Customer")
p1, p2, p3 = sb.columns(3)
p1.button("Typical", on_click=apply_preset, args=("typical",), width="stretch")
p2.button("Loyal", on_click=apply_preset, args=("loyal",), width="stretch")
p3.button("Drifting", on_click=apply_preset, args=("drifting",), width="stretch")
sb.caption("Presets are built from percentiles of the training data, not real customers.")

with sb.expander("Activity", expanded=True):
    created = st.slider("Account opened", to_date(DATES["created_min"]), SNAPSHOT, key="in_created", format="MMM YYYY")
    last_active = st.slider("Last active", to_date(DATES["last_active_min"]), SNAPSHOT, key="in_last_active",
                            format="DD MMM YYYY",
                            help=f"The data was extracted on {SNAPSHOT:%d %b %Y}; days inactive are counted up to then.")
    if last_active < created:
        st.warning("Last active is before the account was opened; using the opening date.")
        last_active = created
    st.caption(f"Account age **{(SNAPSHOT - created).days:,} days** · inactive for **{(SNAPSHOT - last_active).days:,} days**")
    engagement = num_slider(st, "engagement_score", "Engagement score")
    txn = st.select_slider("Last transaction this month (VND)", TXN_OPTS, key="in_last_transaction_month",
                           format_func=lambda v: "none" if v == 0 else money(v))
    active = st.toggle("Active member", key="in_active_member")

with sb.expander("Money", expanded=True):
    balance = st.select_slider("Balance (VND)", BAL_OPTS, key="in_balance", format_func=money)
    income = st.select_slider("Monthly income (VND)", INC_OPTS, key="in_monthly_ir", format_func=money)
    credit = num_slider(st, "credit_sco", "Credit score")

with sb.expander("Relationship with the bank", expanded=True):
    tenure = num_slider(st, "tenure_ye", "Tenure (years)")
    cards = num_slider(st, "nums_card", "Number of cards")
    services = num_slider(st, "nums_service", "Number of services")
    segment = st.selectbox("Customer segment", CAT["customer_segment"], key="in_customer_segment")
    loyalty = st.selectbox("Loyalty level", CAT["loyalty_level"], key="in_loyalty_level")
    digital = st.selectbox("Digital behaviour", CAT["digital_behavior"], key="in_digital_behavior")

with sb.expander("Profile"):
    age = num_slider(st, "age", "Age")
    gender = st.selectbox("Gender", CAT["gender"], key="in_gender", format_func=str.capitalize)
    married = num_slider(st, "married", "Marital status (code)", help="Coded 0–3 in the source data.")
    occupation = st.selectbox("Occupation", CAT["occupation"], key="in_occupation")
    province = st.selectbox("Home province", CAT["origin_province"], key="in_origin_province")
    district = st.selectbox("District", CAT["district"], key="in_district")

with sb.expander("Bank risk scores ⚠️"):
    if "risk_score" in B["feature_columns"]:
        st.caption("These look like outputs of another model and may leak churn information. See *About the model*.")
    else:
        st.caption("This model was trained without these columns, so they don't change the prediction.")
    risk = num_slider(st, "risk_score", "Risk score")
    derived = derive_risk_segment(risk)
    if derived is not None:
        risk_seg = derived
        st.caption(f"Risk segment: **{risk_seg}** (derived from the risk score, as in the data)")
    else:
        risk_seg = st.selectbox("Risk segment", CAT["risk_segment"], key="in_risk_segment")
    cluster = num_slider(st, "cluster_group", "Cluster group")

raw = {
    "full_name": "", "credit_sco": credit, "gender": gender, "age": age, "occupation": occupation,
    "balance": balance, "monthly_ir": income, "address": f"({district})", "origin_province": province,
    "tenure_ye": tenure, "married": married, "nums_card": cards, "nums_service": services,
    "active_member": bool(active), "last_active_date": last_active.strftime("%d/%m/%Y"),
    "last_transaction_month": txn, "created_date": created.strftime("%d/%m/%Y"),
    "customer_segment": segment, "engagement_score": engagement, "loyalty_level": loyalty,
    "digital_behavior": digital, "risk_score": risk, "risk_segment": risk_seg, "cluster_group": cluster,
}

# ------------------------------------------------------------------ prediction
X = to_model_frame(raw, B)
prob = float(predict_proba(B, X)[0])
churn = prob >= THR
base_rate = S["churn_rate"]
THR_NOTE = (f", so it sits below 50% because only {base_rate:.0%} of customers leave" if THR < 0.45 else
            ", rather than the default 50%" if abs(THR - 0.5) > 0.02 else "")

st.title("🏦 Churn risk explorer")
st.markdown(f"<span style='color:{INK2}'>Adjust the customer on the left. The {html.escape(B['model_name'])} model "
            f"estimates how likely they are to leave the bank.</span>", unsafe_allow_html=True)
if B.get("trained_on") == "synthetic":
    st.warning("Demo mode: this model was trained on **synthetic data** with the same columns as the real dataset, "
               "so the numbers illustrate the app, not real customers.", icon="🧪")

left, right = st.columns([3, 2], gap="large")
with left:
    color = CRITICAL if churn else GOOD
    verdict = "⚠ Likely to churn" if churn else "✓ Likely to stay"
    st.markdown(f"""
    <div class="hero">
      <div class="label">Churn probability</div>
      <div class="big">{prob:.0%}</div>
      <div class="track">
        <div class="fill" style="width:{prob * 100:.1f}%; background:{color};"></div>
        <div class="tick" style="left:{THR * 100:.1f}%;"></div>
        <div class="ticklabel" style="left:{THR * 100:.1f}%;">decision threshold {THR:.0%}</div>
      </div>
      <div style="height:1.2rem"></div>
      <span class="verdict" style="background:{color};">{verdict}</span>
      <div class="sub">{prob / base_rate:.1f}× the average churn rate of {base_rate:.0%}</div>
    </div>""", unsafe_allow_html=True)
with right:
    m = B["metrics"]
    st.markdown(f"""
    <div class="hero">
      <div class="label">How the verdict is made</div>
      <div class="stat" style="margin-top:.4rem">Customers at or above <b>{THR:.0%}</b> are flagged as churn risks.
      The cut-off was tuned to maximise F1 on cross-validated training predictions{THR_NOTE}.</div>
      <div class="stat" style="margin-top:.8rem">On held-out test customers this flags
      <b>{m['Recall']:.0%}</b> of real churners, and <b>{m['Precision']:.0%}</b> of flagged customers really leave.
      ROC-AUC <b>{m['ROC-AUC']:.3f}</b>.</div>
    </div>""", unsafe_allow_html=True)

st.write("")
tab_why, tab_whatif, tab_about = st.tabs(["Why this prediction", "What if…", "About the model"])

# ------------------------------------------------------------------ explanation
VALUE_TEXT = {
    "account_age_days": lambda r: f"{r['account_age_days']:,} days", "days_since_active": lambda r: f"{r['days_since_active']:,} days",
    "log_balance": lambda r: money(balance), "log_income": lambda r: money(income),
    "log_last_txn": lambda r: "none" if txn == 0 else money(txn), "has_recent_txn": lambda r: "yes" if txn > 0 else "no",
    "balance_to_income": lambda r: f"{r['balance_to_income']:.1f}×", "active_member": lambda r: "yes" if active else "no",
    "risk_score": lambda r: f"{r['risk_score']:.3f}",
}

with tab_why:
    contrib, method = explain(B, X)
    top = contrib.head(10)[::-1]
    row = X.iloc[0]
    labels = [f"{FEATURE_LABELS.get(c, c)} = {VALUE_TEXT[c](row) if c in VALUE_TEXT else row[c]}" for c in top.index]
    fig = go.Figure(go.Bar(
        x=top.values, y=labels, orientation="h", marker_color=[RAISE if v > 0 else LOWER for v in top.values],
        marker_line_width=0, width=0.6,
        hovertemplate="%{y}<br>%{customdata}<extra></extra>",
        customdata=[f"{'raises' if v > 0 else 'lowers'} churn log-odds by {abs(v):.2f}" for v in top.values]))
    fig.add_vline(x=0, line_color="#c2c2c2", line_width=1)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=40), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=13), showlegend=False,
                      xaxis=dict(title=dict(text="← pushes toward staying      effect on churn (log-odds)      pushes toward churn →",
                                            font=dict(color=INK2, size=12)), gridcolor=GRID, zeroline=False,
                                 tickfont=dict(color=INK2)),
                      yaxis=dict(tickfont=dict(color=INK)))
    c1, c2 = st.columns([3, 1], gap="large")
    with c1:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        up = contrib[contrib > 0].head(3)
        down = contrib[contrib < 0].head(3)
        st.markdown("**Raising the risk**")
        st.markdown("\n".join(f"- <span style='color:{RAISE}'>■</span> {FEATURE_LABELS.get(c, c)}" for c in up.index) or "nothing notable",
                    unsafe_allow_html=True)
        st.markdown("**Lowering the risk**")
        st.markdown("\n".join(f"- <span style='color:{LOWER}'>■</span> {FEATURE_LABELS.get(c, c)}" for c in down.index) or "nothing notable",
                    unsafe_allow_html=True)
    st.caption(f"Method: {method}. Bars show the 10 biggest effects for this customer, compared with an average customer. "
               "Effects are on the log-odds scale, where they add up; the probability above is the sum passed through "
               "a sigmoid. Money columns enter the model as log values.")
    with st.expander("All features as the model sees them"):
        show = pd.DataFrame({"feature": [FEATURE_LABELS.get(c, c) for c in X.columns], "value": X.iloc[0].astype(str).values,
                             "effect (log-odds)": contrib.reindex(X.columns).round(3).values})
        st.dataframe(show, hide_index=True, width="stretch")

# ------------------------------------------------------------------ what-if curve
WHATIF = {
    "Days since last active": ("last_active_date", "days"),
    "Engagement score": ("engagement_score", "num"), "Balance": ("balance", "money"),
    "Monthly income": ("monthly_ir", "money"), "Tenure (years)": ("tenure_ye", "num"),
    "Credit score": ("credit_sco", "num"), "Age": ("age", "num"), "Number of services": ("nums_service", "num"),
}
if "risk_score" in B["feature_columns"]:
    WHATIF["Risk score ⚠️"] = ("risk_score", "num")
with tab_whatif:
    choice = st.selectbox("Sweep one input, keep everything else as set on the left", list(WHATIF))
    col, kind = WHATIF[choice]
    if kind == "days":
        max_days = (SNAPSHOT - created).days
        xs = np.unique(np.linspace(0, max_days, 60).round().astype(int))
        rows = [{**raw, "last_active_date": (SNAPSHOT - dt.timedelta(days=int(d))).strftime("%d/%m/%Y")} for d in xs]
        current, xtitle, xfmt = (SNAPSHOT - last_active).days, "days since last active", None
    elif kind == "money":
        opts = BAL_OPTS if col == "balance" else INC_OPTS
        xs = np.geomspace(opts[0], opts[-1], 60)
        rows = [{**raw, col: float(v)} for v in xs]
        current, xtitle, xfmt = raw[col], f"{choice} (VND, log scale)", "log"
    else:
        n = NUM[col]
        lo, hi = (n["min"], n["max"]) if n["is_int"] else (n["q01"], n["q99"])
        xs = np.unique(np.linspace(lo, hi, 60).round().astype(int)) if n["is_int"] else np.linspace(lo, hi, 60)
        rows = []
        for v in xs:
            r = {**raw, col: v}
            if col == "risk_score" and derive_risk_segment(v) is not None:
                r["risk_segment"] = derive_risk_segment(v)
            rows.append(r)
        current, xtitle, xfmt = raw[col], choice.replace(" ⚠️", ""), None
    from churn_features import engineer
    Xs = engineer(pd.DataFrame(rows), ref=B["snapshot_date"])[B["feature_columns"]]
    ps = predict_proba(B, Xs)
    f2 = go.Figure()
    f2.add_hrect(y0=THR, y1=1, fillcolor=CRITICAL, opacity=0.05, line_width=0)
    f2.add_hline(y=THR, line_dash="dash", line_color=INK2, line_width=1,
                 annotation_text=f"threshold {THR:.0%}", annotation_position="top left", annotation_font_color=INK2)
    f2.add_trace(go.Scatter(x=xs, y=ps, mode="lines", line=dict(color=LOWER, width=2),
                            hovertemplate="%{x}<br>churn probability %{y:.1%}<extra></extra>", name=""))
    f2.add_trace(go.Scatter(x=[current], y=[prob], mode="markers", marker=dict(size=11, color=color, line=dict(color="white", width=2)),
                            hovertemplate="this customer<br>%{y:.1%}<extra></extra>", name=""))
    f2.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=40), plot_bgcolor="white", paper_bgcolor="white",
                     showlegend=False, font=dict(color=INK),
                     xaxis=dict(title=dict(text=xtitle, font=dict(color=INK2)), type=xfmt, gridcolor=GRID, tickfont=dict(color=INK2)),
                     yaxis=dict(title=dict(text="churn probability", font=dict(color=INK2)), tickformat=".0%",
                                range=[0, max(0.05, min(1, max(ps.max(), THR) * 1.15))], gridcolor=GRID,
                                tickfont=dict(color=INK2)))
    st.plotly_chart(f2, width="stretch", config={"displayModeBar": False})
    cross = xs[np.where(np.diff((ps >= THR).astype(int)) != 0)[0]] if len(xs) > 1 else []
    if len(cross):
        st.caption(f"The verdict flips around **{choice.replace(' ⚠️', '')} ≈ "
                   f"{money(cross[0]) if kind == 'money' else f'{cross[0]:,.3g}' if kind == 'num' and not NUM.get(col, {}).get('is_int', True) else f'{int(cross[0]):,}'}** for this customer.")
    else:
        st.caption(f"For this customer, no value of {choice.replace(' ⚠️', '').lower()} alone changes the verdict.")

# ------------------------------------------------------------------ about
with tab_about:
    a1, a2 = st.columns([3, 2], gap="large")
    trained = "synthetic data" if B.get("trained_on") == "synthetic" else f"{int(S['n_rows'] * 0.85):,} bank customers"
    if B.get("source") == "train_demo_model.py":
        model_story = (f"**{B['model_name']}** with fixed hyperparameters from the notebook's grid, trained by "
                       f"`train_demo_model.py` on {trained}. In `ML_P_1_improved.ipynb` six tuned models are compared "
                       "with cross-validation and CatBoost is selected, with logistic regression a close second.")
    else:
        model_story = (f"**{B['model_name']}**, chosen by cross-validated PR-AUC out of six tuned models (logistic "
                       "regression, decision tree, random forest, histogram gradient boosting, XGBoost, CatBoost) in "
                       f"`ML_P_1_improved.ipynb`, trained on {trained}.")
    model_story += f" The scores come from {int(m['test rows']):,} held-out test customers."
    with a1:
        st.markdown(f"""
#### The model
{model_story}

#### From raw columns to features
The app takes the same raw columns as the dataset and applies the notebook's feature engineering:
dates become **account age** and **days since last active** (counted to the extract date, {SNAPSHOT:%d %b %Y}),
plus opening year and month; the address is reduced to its **district**; balance, income and last transaction
are **log-transformed**, with a balance-to-income ratio and a "had a transaction" flag.

#### ⚠️ A caveat about `risk_score`
`risk_score`, `risk_segment` and `cluster_group` look like the outputs of another model or segmentation. In the
original notebook `risk_score` alone carried about 75% of the gradient-boosting importance. If those scores were
computed using information from after a customer left, they leak the answer, and the model would look better
here than it would on genuinely new customers. Until the data owner confirms how they're produced, read the
results with that in mind. The notebook's `DROP_SUSPECT_FEATURES = True` trains without them for comparison.
Try the *What if…* tab on the risk score to see how much the prediction leans on it.

#### Limits
- The threshold maximises F1. A retention team that values recall more (calls are cheap) would pick a lower one.
- Predictions are for customers like those in the training data; slider ranges are limited to that range.
- Explanations show what the model relies on, not what causes churn.
""")
    with a2:
        st.markdown("#### Test-set scores")
        st.dataframe(pd.DataFrame({"metric": ["ROC-AUC", "PR-AUC", "Recall (churners caught)", "Precision", "F1"],
                                   "value": [f"{m['ROC-AUC']:.3f}", f"{m['PR-AUC']:.3f}", f"{m['Recall']:.1%}",
                                             f"{m['Precision']:.1%}", f"{m['F1']:.3f}"]}),
                     hide_index=True, width="stretch")
        gi = pd.Series(B.get("global_importance") or {})
        if len(gi):
            gi = (gi / gi.sum()).sort_values().tail(10)
            f3 = go.Figure(go.Bar(x=gi.values, y=[FEATURE_LABELS.get(c, c) for c in gi.index], orientation="h",
                                  marker_color=[RAISE if c in B["suspect_features"] else "#84b9f3" for c in gi.index],
                                  width=0.6, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
            f3.update_layout(title=dict(text="Overall feature importance (orange = suspect columns)", font=dict(size=13, color=INK)),
                             height=360, margin=dict(l=10, r=10, t=40, b=30), plot_bgcolor="white", paper_bgcolor="white",
                             xaxis=dict(tickformat=".0%", gridcolor=GRID, tickfont=dict(color=INK2)),
                             yaxis=dict(tickfont=dict(color=INK)), font=dict(color=INK))
            st.plotly_chart(f3, width="stretch", config={"displayModeBar": False})
        st.caption(f"Model file created {B['created'][:10]} · scikit-learn {B['versions'].get('sklearn')} · "
                   f"CatBoost {B['versions'].get('catboost') or '–'}")
