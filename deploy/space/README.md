---
title: TerraLens
emoji: 🌏
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Climate stance of Hindi and Bengali comments
---

# TerraLens

Stance of Hindi and Bengali comments (native script, romanised or code-mixed) toward the claim
"Climate change and global warming is a serious concern." Labels: Favour, Against, None.

- Web page: classify one comment (with word importances) or upload `input.csv` (columns `Id`, `text`) and
  download `output_11.csv` (columns `Id,label`, every Id kept in order).
- API: `GET /api/health`, `POST /api/classify`, `POST /api/predict-file` (background job) with
  `GET /api/jobs/<id>` and `GET /api/jobs/<id>/download`, `POST /api/predict-file-sync` (at most 50 rows);
  documentation at `/docs`.
- The model is loaded at start-up from the Space variable `TERRALENS_MODEL`; CUDA is used when a GPU is present.

Code, data documentation and training instructions: https://github.com/shaauryaa/terralens
