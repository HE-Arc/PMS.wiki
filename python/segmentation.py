# https://opencv-python-tutroals.readthedocs.io/en/latest/py_tutorials/py_imgproc/py_watershed/py_watershed.html

import numpy as np
import cv2
from matplotlib import pyplot as plt

kernel = np.ones((3, 3), np.uint8)
DIST_TRANSFORM = 41.3969 * 0.5

def pre_travail(filename):
    img = cv2.imread(filename)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)

    cv2.imshow("thresh", thresh)
    return img, thresh

def fill_hole(thresh):
    # im_floodfill = thresh.copy()
    # # Mask used to flood filling.
    # # Notice the size needs to be 2 pixels than the image.
    # h, w = thresh.shape[:2]
    # mask = np.zeros((h+2, w+2), np.uint8)
    # # Floodfill from point (0, 0)
    # cv2.floodFill(im_floodfill, mask, (0,0), 255)
    # # Invert floodfilled image
    # im_floodfill_inv = cv2.bitwise_not(im_floodfill)
    # # Combine the two images to get the foreground.
    # im_out = thresh | im_floodfill_inv

    thresh = cv2.dilate(thresh, kernel,  iterations=3)
    thresh = cv2.erode(thresh, kernel,  iterations=3)
    return thresh

def work(thresh):
   # noise removal
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # sure background area
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Finding sure foreground area
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    cv2.imshow("dist_transform", dist_transform)
    ret, sure_fg = cv2.threshold(
        dist_transform, DIST_TRANSFORM, 255, 0)
    cv2.imshow("sure_fg", sure_fg)

    print(dist_transform.max())

    # Finding unknown region
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    return sure_fg, unknown


def display(sure_fg, unknown, img):
    # Marker labelling
    ret, markers = cv2.connectedComponents(sure_fg)

    # Add one to all labels so that sure background is not 0, but 1
    markers = markers+1

    # Now, mark the region of unknown with zero
    markers[unknown==255] = 0

    markers = cv2.watershed(img,markers)
    img[markers == -1] = [255,0,0]

    return img, ret


if __name__ == "__main__":
    # filename = 'coins.png'
    # filename = 'test1.jpg'
    filename = '1.1.jpg'
    img, thresh = pre_travail(filename)
    thresh = fill_hole(thresh)
    sure_fg, unknown = work(thresh)
    img, ret = display(sure_fg, unknown, img)
    cv2.imshow("img", img)
    print(ret - 1)
    cv2.imwrite("result_" + filename, img)
    cv2.waitKey(0)
