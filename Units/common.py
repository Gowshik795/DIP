import cv2
import numpy as np

def gray(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)

def u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

def norm(a):
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def S(name, label, lo, hi, default, step=1):
    return dict(name=name, label=label, min=lo, max=hi, value=default, step=step)

def C(name, label, *choices):
    return dict(name=name, label=label, choices=choices, value=choices[0])
