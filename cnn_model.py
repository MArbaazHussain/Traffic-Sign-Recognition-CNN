from load_data import load_data
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

X_train, y_train = load_data("Train.csv")
# 1. Normalize Labels
num_classes = len(set(y_train))
y_train_cat = to_categorical(y_train, num_classes)

# 2. Build CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')  # output layer
])

# 3. Compile Model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train Model
model.fit(X_train, y_train_cat, epochs=10, batch_size=64, validation_split=0.2)
