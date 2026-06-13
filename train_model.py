import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------------------------------
# STEP 1: Load Dataset
# Download fer2013.csv from:
# https://www.kaggle.com/datasets/msambare/fer2013
# (or search "fer2013.csv kaggle")
# Place fer2013.csv in this same folder
# ---------------------------------------------------
"""data = pd.read_csv("fer2013.csv")

emotions = data['emotion'].values
pixels = data['pixels'].tolist()

X = []
for pixel_seq in pixels:
    face = [int(p) for p in pixel_seq.split(' ')]
    face = np.asarray(face).reshape(48, 48)
    X.append(face)

X = np.array(X) / 255.0
X = X.reshape(-1, 48, 48, 1)
y = to_categorical(emotions, num_classes=7)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
"""
# ==============================================================================
# NEW STEP 1: Load Dataset directly from the folder structure
# ==============================================================================

# 1. Initialize the data generator with a 20% validation split and normalization
datagen = ImageDataGenerator(
    rescale=1.0/255.0,        # Replaces the old Line 27 (X / 255.0)
    validation_split=0.2      # Sets up automated train/test split
)

# 2. Load the training data split
train_generator = datagen.flow_from_directory(
    'fer2013.csv',            # Points to your folder name
    target_size=(48, 48),     # Matches your model's input size
    color_mode='grayscale', # FER2013 images are black & white (1 channel)
    batch_size=64,
    class_mode='categorical', # Replaces the old Line 29 (to_categorical)
    subset='training'
)

# 3. Load the validation data split
validation_generator = datagen.flow_from_directory(
    'fer2013.csv',
    target_size=(48, 48),
    color_mode='grayscale',
    batch_size=64,
    class_mode='categorical',
    subset='validation'
)
# ---------------------------------------------------
# STEP 2: Build CNN Model
# ---------------------------------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ---------------------------------------------------
# STEP 3: Train Model
# ---------------------------------------------------
model.fit(train_generator, validation_data=validation_generator,
          epochs=30, batch_size=64)

# ---------------------------------------------------
# STEP 4: Save Model
# ---------------------------------------------------
model.save("emotion_model.h5")
print("Model saved as emotion_model.h5")
