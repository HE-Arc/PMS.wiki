import numpy as np
import cv2
from scipy import ndimage

# Create your models here.
kernel = np.ones((3, 3), np.uint8)
DIST_TRANSFORM = 41.3969 * 0.5


def pretreatement(filename):
    # Read image, filter it with otsu method and return original image and the new one
    img = cv2.imread(filename)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    return img, thresh


def fill_hole(thresh):
    # Fill holes in the images
    thresh = cv2.dilate(thresh, kernel,  iterations=3)
    thresh = cv2.erode(thresh, kernel,  iterations=3)
    return thresh


def process(thresh):
    # Separate different forms
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(thresh, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
    ret, sure_fg = cv2.threshold(
        dist_transform, DIST_TRANSFORM, 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    return sure_fg, unknown


def draw_circle(sure_fg, unknown, img):
    # Draw circle in the images
    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers+1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img, markers)
    img[markers == -1] = [255, 0, 0]

    return img, ret


def count_grap():
    # Count number of grap in the base_image and save processed_image with the grap surrounded
    filename = "example.JPG"
    img, thresh = pretreatement(filename)
    thresh = fill_hole(thresh)
    sure_fg, unknown = process(thresh)
    img, ret = draw_circle(sure_fg, unknown, img)
    cv2.imwrite("example_process.JPG", img)


if __name__ == "__main__":
    count_grap()
