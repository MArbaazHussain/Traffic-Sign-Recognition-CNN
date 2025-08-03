import pandas as pd
import cv2
import numpy as np

def load_data(csv_path, base_img_dir="."):
    df = pd.read_csv(csv_path)
    X, y = [], []

    for idx, row in df.iterrows():
        img_path = row['Path'].strip()
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Image not found: {img_path}")
            continue

        x1, y1, x2, y2 = row[['Roi.X1', 'Roi.Y1', 'Roi.X2', 'Roi.Y2']]
        cropped_img = img[int(y1):int(y2), int(x1):int(x2)]
        resized_img = cv2.resize(cropped_img, (32, 32))

        X.append(resized_img)
        y.append(row['ClassId'])

    return np.array(X), np.array(y)
