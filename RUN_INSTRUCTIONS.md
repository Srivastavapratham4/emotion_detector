# Human Emotion Detection System - Complete Run Guide

## FOLDER STRUCTURE (final)
```
emotion_detector/
├── fer2013.csv          (dataset - already have it)
├── train_model.py        (trains CNN)
├── emotion_model.h5       (generated after training)
├── detect.py              (webcam/image - OpenCV window version)
├── app.py                 (Streamlit UI version)
├── requirements.txt
└── venv/                  (virtual environment)
```

---

## STEP 1: Open project in VS Code
- File > Open Folder > select "emotion_detector"
- Open terminal: Terminal > New Terminal

---

## STEP 2: Activate virtual environment

Windows:
    venv\Scripts\activate

Mac/Linux:
    source venv/bin/activate

You should see `(venv)` at the start of the terminal line.
If venv doesn't exist yet:
    python -m venv venv
    venv\Scripts\activate

---

## STEP 3: Install all dependencies

    pip install -r requirements.txt

This installs: streamlit, streamlit-webrtc, opencv-python-headless,
tensorflow, numpy, pandas, scikit-learn, pillow, av

(If you already trained before with opencv-python, that's fine too —
opencv-python-headless is just a lighter version for deployment.)

---

## STEP 4: Train the model (if not done already)

    python train_model.py

- Reads fer2013.csv
- Trains CNN for 30 epochs (reduce to 10-15 in the code if it's too slow)
- Creates `emotion_model.h5` in the same folder when done

Skip this step if `emotion_model.h5` already exists from a previous run.

---

## STEP 5: Run the project (TWO ways)

### Option A — Streamlit UI (recommended, this is your new app.py)

    streamlit run app.py

- Opens automatically in browser at http://localhost:8501
- Two tabs:
  - **Webcam (Live)** -> click START, allow camera permission
  - **Upload Image** -> upload a jpg/png, see detected emotion + confidence chart
- To stop: go back to terminal, press CTRL+C

### Option B — Plain OpenCV window (detect.py, optional)

    python detect.py

- Choose 1 (webcam) or 2 (image path)
- Press 'q' to close webcam window

---

## STEP 6: Common issues & fixes

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install -r requirements.txt` again, make sure (venv) is active |
| `emotion_model.h5 not found` | Run `python train_model.py` first, or check it's in the same folder as app.py |
| Webcam tab shows black screen | Allow camera permission in browser popup; close other apps using webcam (Zoom/Teams) |
| `cv2` import error | `pip install opencv-python-headless` |
| Streamlit opens but webcam button does nothing | Refresh the browser tab; check browser camera permissions in site settings |
| Port already in use | `streamlit run app.py --server.port 8502` |

---

## STEP 7: Stopping the app
- In terminal: press `CTRL + C`
- Close browser tab

---

## NEXT STEP: Deployment
Once app.py runs correctly locally, follow `DEPLOYMENT.md` to push to
GitHub and deploy free on Streamlit Community Cloud (or Hugging Face
Spaces).

Quick reminder of deploy requirement:
- app.py, emotion_model.h5, requirements.txt must all be in the GitHub repo
- emotion_model.h5 must be under 100MB (use Git LFS if larger)
