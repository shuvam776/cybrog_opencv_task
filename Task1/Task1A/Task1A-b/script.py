#!/usr/bin/env python3

import cv2
import numpy as np


def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("Error opening video")
        return {}


    result = {

        "top_wall_hits": 0,
        "bottom_wall_hits": 0,
        "left_wall_hits": 0,
        "right_wall_hits": 0
}
    hit_top = False
    hit_bottom = False
    hit_left = False
    hit_right = False

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        height, width = frame.shape[:2]

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_green = np.array([35, 100, 100])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(

            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE

        )

        if contours:

            largest_contour = max(contours, key=cv2.contourArea)

            # ignore tiny noise
            if cv2.contourArea(largest_contour) > 100:


                x, y, w, h = cv2.boundingRect(largest_contour)


                center_x = x + w // 2
                center_y = y + h // 2
                threshold = 25

                # TOP WALL
                if y <= threshold:

                    if not hit_top:
                        result["top_wall_hits"] += 1
                        hit_top = True

                else:
                    hit_top = False

                # BOTTOM WALL
                if y + h >= height - threshold:

                    if not hit_bottom:
                        result["bottom_wall_hits"] += 1
                        hit_bottom = True

                else:
                    hit_bottom = False

                # LEFT WALL
                if x <= threshold:

                    if not hit_left:
                        result["left_wall_hits"] += 1
                        hit_left = True

                else:
                    hit_left = False

                # RIGHT WALL
                if x + w >= width - threshold:

                    if not hit_right:
                        result["right_wall_hits"] += 1
                        hit_right = True

                else:
                    hit_right = False



    cap.release()
    cv2.destroyAllWindows()

    return result