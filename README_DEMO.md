# PennGuessr — local photo-to-map demo

This small Streamlit app uses **the exact `model.py`, `preprocess.py`, and `eval_project_a.py` in your repository**, not a separate toy model. The chosen `.pth` / `.pt` file must match those model definitions.

## Setup (Mac / VS Code terminal)

Copy `pennguessr_demo.py` and `demo_inference.py` into the root of `CIS-5190-Final-Project` alongside `model.py`, `preprocess.py`, and `eval_project_a.py`.

Activate your project's existing Python virtual environment, then install Streamlit:

```bash
cd ~/code/CIS-5190-Final-Project
source .venv/bin/activate
python -m pip install streamlit
python -m streamlit run pennguessr_demo.py --server.address localhost
```

The app opens at `http://localhost:8501`. It uses your existing project's installed `torch`, `torchvision`, `pandas`, `Pillow`, and other dependencies.

1. Copy the **actual final leaderboard checkpoint** to the repository directory, if it isn't there already.
2. In the app sidebar, select the checkpoint that matches the current `model.py` (e.g. final adaptive blend, rather than an earlier DINO-only run).
3. Upload a JPG/PNG/WebP photo from the test area and press **Predict location**.
4. The predicted coordinates appear as a red marker. If the photograph has EXIF GPS information, select **Reveal photograph's EXIF location** to show the true photo coordinates as a blue marker and the distance error in meters. This value is not given to the model.

### Troubleshooting

- **`No .pth or .pt checkpoint found`:** copy your chosen checkpoint into the repo root.
- **Checkpoint mismatches:** run `python eval_project_a.py` with the same files/weights; the app deliberately uses the evaluator's loader. An old ResNet checkpoint won't work with a DINO-only `model.py`.
- **No map tiles:** the model can predict offline, but the map background requires an internet connection.
- **No EXIF GPS:** normal for shared/exported images. The model prediction still works; only the optional truth marker is unavailable.
- **A different Python environment:** use the environment where your latest `model.py`, `preprocess.py`, and weights already work. Installing Streamlit alone does not install the rest of your model dependencies.
- **If a new image fails preprocessing:** make sure your `preprocess.py` follows the project contract `prepare_data(csv_path) -> (X, y)`. The app generates a temporary one-row CSV with dummy `(0,0)` labels, just as the hidden leaderboard data hides true locations.

The app processes the image with the team's own preprocessing, invokes the team's own model through `Model.predict` or `Model`, and uses the course-supplied evaluator checkpoint loader. It never edits the checkpoint, training images, or `preprocess.py`.

### Suggested video demo (30–45 seconds)

Show the source photo, click **Predict location**, zoom or pan the map to show the predicted pin. Optionally reveal the EXIF GPS pin and quote the single-image error. Clarify that this one image is illustrative; the actual submitted leaderboard score is averaged across hidden test images.
