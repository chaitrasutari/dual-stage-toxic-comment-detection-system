"""Streamlit demo of the two-stage toxic comment classifier.

Loads the pipelines committed in models/, so it needs no dataset, no training
and no API key. Stage one screens for toxicity; only what it flags reaches
stage two, which assigns the subtype.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

HERE = Path(__file__).resolve().parent
MODELS = next((p for p in (HERE.parent / "models", HERE / "models")
               if (p / "toxic_comment_classifier_binary_metrics.joblib").exists()),
              HERE.parent / "models")

SUBTYPE_LABELS = {
    "identity_attack": "Identity attack",
    "insult": "Insult",
    "obscene": "Obscene",
    "other": "Other toxicity",
    "severe_threat": "Severe threat",
}

EXAMPLES = {
    "Harmless": "Thanks for the detailed review, this was really helpful.",
    "Clearly toxic": "you are an idiot and nobody wants you here",
    "Borderline": "Your writing is sloppy and lazy.",
    "Disagreement, not abuse": "I disagree with this edit and the sources do not support it.",
}

st.set_page_config(page_title="Dual-Stage Toxic Comment Detection",
                   page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading the classifiers…")
def load_models():
    """Cached across sessions, so the models load once per container."""
    return (joblib.load(MODELS / "toxic_comment_classifier_binary_metrics.joblib"),
            joblib.load(MODELS / "toxic_comment_classifier_multi_class.joblib"))


stage1, stage2 = load_models()

st.title("Dual-Stage Toxic Comment Detection")
st.caption("A cheap classifier screens every comment; only the ones it flags "
           "reach the subtype model. Trained on 1.96 million Jigsaw comments.")

left, right = st.columns([3, 2], gap="large")

with left:
    choice = st.radio("Try an example", list(EXAMPLES), horizontal=True,
                      label_visibility="collapsed")
    comment = st.text_area("Comment", value=EXAMPLES[choice], height=120)
    threshold = st.slider("Stage 1 threshold", 0.05, 0.95, 0.5, 0.05,
                          help="Lower catches more toxic comments, and more "
                               "clean ones with them")
    run = st.button("Classify", type="primary")

with right:
    if run or comment:
        text = (comment or "").strip()
        if not text:
            st.info("Type a comment to classify.")
        else:
            probability = float(stage1.predict_proba([text])[0][1])
            is_toxic = probability >= threshold

            st.metric("Probability of toxicity", f"{probability:.1%}")
            st.progress(min(probability, 1.0))

            if not is_toxic:
                st.success(f"**Stage 1: not toxic** — below the "
                           f"{threshold:.2f} threshold, so stage 2 never ran. "
                           f"That is the point of the design: most comments "
                           f"stop here.")
            else:
                probabilities = stage2.predict_proba([text])[0]
                subtypes = pd.DataFrame({
                    "Subtype": [SUBTYPE_LABELS.get(c, c)
                                for c in stage2.named_steps["clf"].classes_],
                    "Probability": probabilities,
                }).sort_values("Probability", ascending=False)
                top = subtypes.iloc[0]
                st.error(f"**Stage 1: toxic** — above the threshold, so stage 2 "
                         f"ran and called it **{top['Subtype'].lower()}**.")
                st.dataframe(subtypes, hide_index=True, width="stretch",
                             column_config={"Probability": st.column_config.ProgressColumn(
                                 "Probability", min_value=0.0, max_value=1.0,
                                 format="%.2f")})

st.divider()
st.markdown("""
### Measured performance

On 63,978 held-out Jigsaw test comments, none of which the model trained on,
stage one scores **ROC-AUC 0.895** and **F1 0.540 on the toxic class** at its
best threshold.

The weighted average F1 is 0.92, but that figure is dominated by the non-toxic
majority, which is 94 per cent of the data. The toxic-class number is the one
that describes this task.

**The threshold is the real control.** At 0.05 the model catches 98 per cent of
toxic comments but flags 41,494 of 63,978 to find them. At 0.95 it flags 5,687
and catches about half. A moderation team picks that point by how much review
it can staff, not by maximizing a metric.

### Limits

Stage one's misses are final: a toxic comment it clears never reaches stage two.
TF-IDF has no notion of word order, so quoting an insult looks much like making
one.
""")
