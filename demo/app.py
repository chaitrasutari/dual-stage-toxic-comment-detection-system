"""Gradio demo of the two-stage toxic comment classifier.

Loads the pipelines committed in models/, so it needs no dataset and no
training. Stage one decides whether a comment is toxic at all; only comments it
flags reach stage two, which assigns the subtype.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import gradio as gr
import joblib

# The pipelines were saved with scikit-learn 1.6; a newer version warns on load.
warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

HERE = Path(__file__).resolve().parent
# models/ sits beside demo/ in the repository, and at the root on a Space.
MODELS = next((p for p in (HERE.parent / "models", HERE / "models")
               if (p / "toxic_comment_classifier_binary_metrics.joblib").exists()),
              HERE.parent / "models")
STAGE1 = MODELS / "toxic_comment_classifier_binary_metrics.joblib"
STAGE2 = MODELS / "toxic_comment_classifier_multi_class.joblib"

SUBTYPE_LABELS = {
    "identity_attack": "Identity attack",
    "insult": "Insult",
    "obscene": "Obscene",
    "other": "Other toxicity",
    "severe_threat": "Severe threat",
}

stage1 = joblib.load(STAGE1)
stage2 = joblib.load(STAGE2)


def classify(comment: str, threshold: float):
    """Run the two stages and report what each one decided."""
    comment = (comment or "").strip()
    if not comment:
        return {}, "Type a comment to classify.", ""

    toxic_probability = float(stage1.predict_proba([comment])[0][1])
    is_toxic = toxic_probability >= threshold

    stage1_scores = {"Toxic": toxic_probability, "Not toxic": 1 - toxic_probability}
    if not is_toxic:
        verdict = (f"**Stage 1: not toxic** at {toxic_probability:.1%} confidence of "
                   f"toxicity, below the {threshold:.2f} threshold. Stage 2 was not run, "
                   f"which is the point of the design: most comments stop here.")
        return stage1_scores, verdict, ""

    probabilities = stage2.predict_proba([comment])[0]
    subtypes = {SUBTYPE_LABELS.get(label, label): float(p)
                for label, p in zip(stage2.named_steps["clf"].classes_, probabilities)}
    top = max(subtypes, key=subtypes.get)
    verdict = (f"**Stage 1: toxic** at {toxic_probability:.1%}, so stage 2 ran and "
               f"called it **{top.lower()}**.")
    return stage1_scores, verdict, subtypes


EXAMPLES = [
    ["This is a nice comment, thank you for the help.", 0.5],
    ["you are an idiot and I hope you get hurt", 0.5],
    ["The weather forecast looks good for Saturday.", 0.5],
    ["I disagree with this edit and I think it should be reverted.", 0.5],
]

NOTES = """
### What you are looking at

Two models, run in sequence. Stage one is a cheap binary classifier over TF-IDF
features; stage two only sees what stage one flags. About 94 per cent of real
comments are clean, so most never reach the second model.

### Measured performance, from the notebooks in this repository

On the full 1.96 million comments, stage one scores **F1 0.52 on the toxic
class**: recall 0.82 and precision 0.38. It catches most toxic comments and
flags roughly two clean ones for every toxic one it finds. That suits a
screening stage feeding human review, not automatic deletion.

The weighted average F1 is 0.92, but that number is dominated by the non-toxic
majority, so it is the toxic-class figure above that matters here.

Stage two reaches accuracy 0.70 and macro F1 0.60 on genuinely toxic comments,
best on insults and weakest on threats, which have only 542 training examples.

### Limits

Stage one's misses are final: a toxic comment it clears never reaches stage two.
TF-IDF has no notion of word order, so quoting an insult looks much like making
one. The threshold slider shows the trade-off directly.
"""

with gr.Blocks(title="Dual-Stage Toxic Comment Detection") as demo:
    gr.Markdown("# Dual-Stage Toxic Comment Detection\n"
                "Screen a comment for toxicity, then classify the subtype.")
    with gr.Row():
        with gr.Column(scale=3):
            comment = gr.Textbox(label="Comment", lines=4,
                                 placeholder="Paste a comment to classify")
            threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05,
                                  label="Stage 1 threshold",
                                  info="Lower catches more toxic comments and "
                                       "more clean ones with them")
            run = gr.Button("Classify", variant="primary")
        with gr.Column(scale=2):
            stage1_out = gr.Label(label="Stage 1: toxic or not", num_top_classes=2)
            verdict_out = gr.Markdown()
            stage2_out = gr.Label(label="Stage 2: subtype", num_top_classes=5)

    gr.Examples(EXAMPLES, inputs=[comment, threshold])
    gr.Markdown(NOTES)

    run.click(classify, [comment, threshold], [stage1_out, verdict_out, stage2_out])
    comment.submit(classify, [comment, threshold], [stage1_out, verdict_out, stage2_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
