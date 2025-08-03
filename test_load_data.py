from load_data import load_data
import matplotlib.pyplot as plt
import cv2

X_train, y_train = load_data("Train.csv")

print("✅ Data loaded successfully!")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# Preview ek image
img = X_train[0]
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title(f"Class ID: {y_train[0]}")
plt.axis('off')
plt.show()
