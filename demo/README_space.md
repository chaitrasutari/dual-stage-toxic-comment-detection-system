---
title: Dual-Stage Toxic Comment Detection
emoji: 🛡️
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: demo/app.py
pinned: false
license: mit
---

# Dual-Stage Toxic Comment Detection

A screening classifier decides whether a comment is toxic at all, and only the
comments it flags reach a second model that assigns the subtype. Trained on
1.96 million Jigsaw comments.

On the toxic class, stage one scores F1 0.52: recall 0.82, precision 0.38. It
catches most toxic comments and over-flags clean ones, which suits feeding human
review rather than automatic deletion.

Source and the full write-up:
https://github.com/chaitrasutari/dual-stage-toxic-comment-detection-system
