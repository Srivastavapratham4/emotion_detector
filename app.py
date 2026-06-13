import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(
    page_title="Human Emotion Detection System",
    page_icon="🙂",
    layout="centered"
)

# ---------------------------------------------------
# Load Model & Cascade (cached so it loads only once)
# ---------------------------------------------------
@st.cache_resource
def load_emotion_model():
    return load_model("emotion_model.h5")

@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

model = load_emotion_model()
face_cascade = load_face_cascade()

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

emotion_emojis = {
    'Angry': '😠', 'Disgust': '🤢', 'Fear': '😨',
    'Happy': '😄', 'Sad': '😢', 'Surprise': '😲', 'Neutral': '😐'
}

# ---------------------------------------------------
# Core Functions
# ---------------------------------------------------
def predict_emotion(face_img):
    face_img = cv2.resize(face_img, (48, 48))
    face_img = face_img.astype('float32') / 255.0
    face_img = face_img.reshape(1, 48, 48, 1)
    pred = model.predict(face_img, verbose=0)
    idx = np.argmax(pred)
    confidence = float(np.max(pred)) * 100
    return emotion_labels[idx], confidence, pred[0]


def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    results = []
    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        emotion, confidence, probs = predict_emotion(roi)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 100, 0), 2)
        label = f"{emotion} ({confidence:.1f}%)"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        results.append((emotion, confidence, probs))
    return frame, results


# ---------------------------------------------------
# Video Processor for Webcam
# ---------------------------------------------------
class EmotionVideoProcessor(VideoProcessorBase):
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img, _ = process_frame(img)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ---------------------------------------------------
# UI Layout
# ---------------------------------------------------
st.title("🙂 Human Emotion Detection System")
st.markdown(
    "Detect human emotions in real time using a **CNN model** trained on the "
    "FER2013 dataset. Choose **Webcam** for live detection or **Upload Image** "
    "to analyze a photo."
)

st.divider()

tab1, tab2 = st.tabs(["📷 Webcam (Live)", "🖼️ Upload Image"])

# ---------------- TAB 1: WEBCAM ----------------
with tab1:
    st.subheader("Live Webcam Emotion Detection")
    st.info("Click **START** below and allow camera access in your browser.")

    webrtc_streamer(
        key="emotion-detection",
        video_processor_factory=EmotionVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
    )

# ---------------- TAB 2: IMAGE UPLOAD ----------------
with tab2:
    st.subheader("Upload an Image")
    uploaded_file = st.file_uploader(
        "Choose an image (jpg, jpeg, png)", type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert('RGB'))
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        result_img, results = process_frame(img_bgr)
        result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        st.image(result_rgb, caption="Detection Result", use_column_width=True)

        if results:
            st.success(f"Detected {len(results)} face(s)")
            for i, (emotion, confidence, probs) in enumerate(results):
                st.markdown(f"### Face {i+1}: {emotion_emojis.get(emotion,'')} **{emotion}** ({confidence:.1f}%)")

                # show probability bar chart for each emotion
                prob_dict = {label: float(p) for label, p in zip(emotion_labels, probs)}
                st.bar_chart(prob_dict)
        else:
            st.warning("No face detected. Try a clearer, front-facing photo.")

st.divider()
st.caption("Built with TensorFlow CNN + OpenCV + Streamlit | Project by Pratham Srivastava | Mentor: Mudit Bhardwaj")
