import cv2
import pygame
import time

# Initialize alarm sound
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")  # Make sure you have an alarm.wav in the same folder

# Haar cascade classifiers for face and eyes
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Start video capture
cap = cv2.VideoCapture(1)

sleep_count = 0
sleep_limit = 3  # frames (~1 sec if 30 fps)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    eyes_detected = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) >= 1:
            eyes_detected = True
            break

    if eyes_detected:
        sleep_count = 0
        pygame.mixer.music.stop()
    else:
        sleep_count += 1
        if sleep_count > sleep_limit:
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play()

    # Display the video feed
    cv2.imshow('Monitoring - Press Q to quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows() 
pygame.mixer.music.stop()