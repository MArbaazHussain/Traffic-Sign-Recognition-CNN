import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# Load trained model
model = load_model('traffic_sign_cnn_model.h5')

# Load image (replace with your image file path)
image_path = "test_img.png"  # <- Tumhari PNG image ka naam
image = cv2.imread(image_path)
if image is None:
    print("Image not found. Check path.")
    exit()

# Preprocess image
image_resized = cv2.resize(image, (32, 32))
image_normalized = image_resized / 255.0
image_input = np.expand_dims(image_normalized, axis=0)  # Shape: (1, 32, 32, 3)

# Predict class
predictions = model.predict(image_input)
predicted_class = np.argmax(predictions)
confidence = np.max(predictions)

# Labels (0 to 42)
class_labels = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles > 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all restrictions",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing vehicles >3.5 tons"
}

# Get label name
label_name = class_labels.get(predicted_class, "Unknown")

# Print result
print(f"Predicted Class ID: {predicted_class}")
print(f"Predicted Label   : {label_name}")
print(f"Confidence        : {confidence * 100:.2f}%")

# Show image with prediction
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
plt.title(f"Prediction: {label_name}\nConfidence: {confidence * 100:.2f}%")
plt.axis('off')
plt.show()
