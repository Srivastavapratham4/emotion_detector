import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("emotion_model.h5")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def predict_emotion(face_img):
    face_img = cv2.resize(face_img, (48, 48))
    face_img = face_img.astype('float32') / 255.0
    face_img = face_img.reshape(1, 48, 48, 1)
    pred = model.predict(face_img, verbose=0)
    return emotion_labels[np.argmax(pred)]


def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        emotion = predict_emotion(roi)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame


def webcam_mode():
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = process_frame(frame)
        cv2.imshow("Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


def image_mode(path):
    img = cv2.imread(path)
    if img is None:
        print("Image not found. Check the path.")
        return
    img = process_frame(img)
    cv2.imshow("Emotion Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("1. Webcam Mode")
    print("2. Image Mode")
    choice = input("Enter choice (1/2): ")

    if choice == '1':
        webcam_mode()
    elif choice == '2':
        path = input("Enter image path: ")
        image_mode(path)
    else:
        print("Invalid choice")
