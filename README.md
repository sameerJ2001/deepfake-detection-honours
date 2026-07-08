# Deepfake Detection — Honours Project 31482

Vision Transformer fine-tuning with explainable-AI analysis on
Deepfake-Eval-2024. Final Honours Project submission for UTS, Autumn 2026.

## Files

- `vit_detect.py`  — training, evaluation, saliency, SmoothGrad, FGSM
- `vit_models.py`  — ViT classifier head
- `vit_dataset.py` — text-mask preprocessing dataset wrapper
- `models.py`      — original CLIP-based dataset and head (TRM baseline)
- `detect.py`      — original CLIP training/eval script (TRM baseline)
- `results_log.md` — full experimental log across seven runs

## Dataset

Deepfake-Eval-2024, downloaded from
https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024

## Author

Sameer Jawad, UTS Student ID 14358028.
