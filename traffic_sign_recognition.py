import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

# =====================
# Step 1: Load Dataset
# =====================
data_dir = "train"
classes = 43
data = []
labels = []

print("📦 Loading images...")   
for i in range(classes):
    path = os.path.join(data_dir, str(i))
    for img in os.listdir(path):
        try:
            image = cv2.imread(os.path.join(path, img))
            image = cv2.resize(image, (32, 32))
            data.append(image)
            labels.append(i)
        except:
            print("⛔ Error loading image:", img)

# =====================
# Step 2: Preprocess
# ====================
X = np.array(data)
y = np.array(labels)

X = X / 255.0  # Normalize images
y = to_categorical(y, classes)  # One-hot encoding

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =====================
# Step 3: Build CNN
# =====================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(classes, activation='softmax')
])

model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
print("✅ CNN Model Summary:")
model.summary()

# =====================
# Step 4: Train Model
# =====================
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# =====================
# Step 5: Save Model
# =====================
model.save("traffic_sign_cnn_model.h5")
print("💾 Model saved as traffic_sign_cnn_model.h5")

# =====================
# Step 6: Plot Accuracy
# =====================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()
plt.show()
