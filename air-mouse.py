import cv2
import mediapipe as mp
import pyautogui
import math
import numpy as np
import time

# Initialize mediapipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Screen size
screen_width, screen_height = pyautogui.size()

# Camera
cap = cv2.VideoCapture(0)
cam_width, cam_height = 640, 480
cap.set(3, cam_width)
cap.set(4, cam_height)

# Smoothing parameters
prev_x, prev_y = 0, 0
smoothening = 7

# Click cooldown params
click_cooldown = 1  # seconds
last_click_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]

        # Get landmark positions
        lm_list = []
        for id, lm in enumerate(hand_landmarks.landmark):
            x, y = int(lm.x * cam_width), int(lm.y * cam_height)
            lm_list.append((x, y))

        x1, y1 = lm_list[8]  # Index finger tip
        x2, y2 = lm_list[4]  # Thumb tip

        # Draw circles and line between thumb and index finger
        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

        length = math.hypot(x2 - x1, y2 - y1)

        screen_x = np.interp(x1, (0, cam_width), (0, screen_width))
        screen_y = np.interp(y1, (0, cam_height), (0, screen_height))

        curr_x = prev_x + (screen_x - prev_x) / smoothening
        curr_y = prev_y + (screen_y - prev_y) / smoothening

        # Move mouse (invert x axis because webcam image is mirrored)
        pyautogui.moveTo(screen_width - curr_x, curr_y)

        prev_x, prev_y = curr_x, curr_y

        current_time = time.time()
        if length < 40 and (current_time - last_click_time) > click_cooldown:
            pyautogui.click()
            last_click_time = current_time
            # Visual feedback for click
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 15, (0, 255, 0), cv2.FILLED)

        mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Air Mouse", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
