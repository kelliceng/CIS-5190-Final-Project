# CIS-5190-Final-Project

PennGuessr: Img2GPS (predict where on Penn's campus a photo was taken).

## Final model

`submissions/11_12-07_tuned/` scored **41.18 m** on the leaderboard.

- Finds the 5 photos in our dataset that look most like the test photo
  (70% DINOv2 features + 30% ResNet-50 features) and averages their GPS.
- Mixes that with the professor's ResNet-18 baseline guess: 50-100% lookalike,
  depending on how much the top matches agree.

To rebuild its `model.pth` (needs the photos in `data/` and the baseline weights in `tested baseline/`):

```
python build_best_model.py --folder submissions/11_12-07_tuned --csv data/index_1187.csv
```

## Files

- `model.py` - copy of the final model (folder 11) so the demo and `eval_project_a.py` can find it. Put the matching `model.pth` next to it.
- `pennguessr_demo.py`, `demo_inference.py` - photo-to-map demo, see `README_DEMO.md`
- `submissions/` - every version we uploaded, numbered by date (see `notes/Img2GPS_Submission_History.pdf`)
- `submissions/experiments/` - later tries (12-16) that didn't beat 41.18 m
- `build_best_model.py` - builds `model.pth` for the DINOv2 + ResNet-50 models (08 and later)
- `make_csv.py` - reads GPS from photo EXIF and writes the CSVs
- `tested baseline/`, `train.py`, `regression_model.py`, `preprocess.py` - professor's baseline and our training code
- `old/` - older ResNet-50 retrieval tools (submissions 01-03). Run from the repo root, e.g. `PYTHONPATH=. python old/eval_retrieval.py`
- `eval_project_a.py`, `model_template.py` - course-provided evaluator and template
- `data/` - our photos (not in git)
