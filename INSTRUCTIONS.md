# Human Emotion Detection System - VS Code Setup Guide

## FILES IN THIS FOLDER
- train_model.py   -> trains the CNN and creates emotion_model.h5
- detect.py        -> runs webcam or image detection using the trained model
- requirements.txt -> Python packages needed

You need to ADD ONE MORE FILE yourself:
- fer2013.csv (the dataset) - see Step 2 below


## STEP 1: Open folder in VS Code
- Open VS Code
- File > Open Folder > select "emotion_detector" folder
- Open a new terminal: Terminal > New Terminal


## STEP 2: Get the dataset
1. Go to: https://www.kaggle.com/datasets/msambare/fer2013
2. You need a free Kaggle account to download
3. Download the file "fer2013.csv"
4. Put fer2013.csv inside this same "emotion_detector" folder
   (same folder as train_model.py)


## STEP 3: Create virtual environment (in terminal)

Windows:
    python -m venv venv
    venv\Scripts\activate

Mac/Linux:
    python3 -m venv venv
    source venv/bin/activate

You should now see (venv) at the start of your terminal line.


## STEP 4: Install required packages

    pip install -r requirements.txt

This installs tensorflow, opencv-python, numpy, pandas, scikit-learn.
This may take a few minutes.


## STEP 5: Train the model

    python train_model.py

- This reads fer2013.csv, builds the CNN, and trains for 30 epochs.
- On a normal laptop CPU this can take 1-3 hours.
- When done, it creates a file called "emotion_model.h5" in this folder.

TIP: If your laptop is slow, you can:
- Reduce epochs in train_model.py (change epochs=30 to epochs=10)
- OR train on Google Colab (free GPU), then download emotion_model.h5
  and place it in this folder, then skip to Step 6.


## STEP 6: Run detection

    python detect.py

- It will ask: "1. Webcam Mode" or "2. Image Mode"
- Type 1 and press Enter -> opens your webcam, detects face + emotion live
  - Press 'q' to close the webcam window
- Type 2 and press Enter -> then type the path to an image file
  (example: test.jpg or C:\Users\YourName\Pictures\test.jpg)


## TROUBLESHOOTING

- "No module named cv2" -> run: pip install opencv-python
- Webcam doesn't open -> close other apps using the camera (Zoom, Teams)
- Training too slow -> reduce epochs or use Google Colab with GPU
- "fer2013.csv not found" -> make sure the file is in the SAME folder
  as train_model.py and is named exactly "fer2013.csv"


## EMOTIONS DETECTED
Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
