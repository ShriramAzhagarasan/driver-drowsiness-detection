"""Eye-crop preprocessing shared by training and live inference.

Keeping this in one place guarantees the model sees identically prepared
pixels at train time (MRL infrared crops) and run time (webcam crops).
"""
import cv2
import numpy as np

EYE_SIZE = 32  # model input is EYE_SIZE x EYE_SIZE grayscale


def preprocess_eye(img: np.ndarray) -> np.ndarray:
    """BGR or grayscale eye crop -> float32 (EYE_SIZE, EYE_SIZE) in [0, 1].

    Histogram equalisation narrows the gap between infrared training images
    and RGB webcam frames under different lighting.
    """
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (EYE_SIZE, EYE_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.equalizeHist(img)
    return img.astype(np.float32) / 255.0
