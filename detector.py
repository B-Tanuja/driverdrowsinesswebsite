import cv2
import mediapipe as mp
import numpy as np
import time
import pygame

# Initialize MediaPipe and Pygame for alert
mp_face_mesh = mp.solutions.face_mesh
pygame.mixer.init()
pygame.mixer.music.load("static/buzzer.mp3")

# Eye landmark indices for left and right eyes (FaceMesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# Global flags
is_drowsy = False
is_running = False

def eye_aspect_ratio(eye_points, landmarks):
    """Calculate Eye Aspect Ratio (EAR)"""
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_points]
    A = np.linalg.norm(p2 - p6)
    B = np.linalg.norm(p3 - p5)
    C = np.linalg.norm(p1 - p4)
    ear = (A + B) / (2.0 * C)
    return ear

def start_detection():
    """Start webcam-based drowsiness detection"""
    global is_drowsy, is_running
    is_running = True

    cap = cv2.VideoCapture(0)
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        blink_start = None
        DROWSY_THRESHOLD = 0.25  # smaller = stricter
        DROWSY_TIME = 2          # seconds eyes closed

        while is_running:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape
                    landmarks = np.array(
                        [(lm.x * w, lm.y * h) for lm in face_landmarks.landmark]
                    )

                    leftEAR = eye_aspect_ratio(LEFT_EYE, landmarks)
                    rightEAR = eye_aspect_ratio(RIGHT_EYE, landmarks)
                    ear = (leftEAR + rightEAR) / 2.0

                    if ear < DROWSY_THRESHOLD:
                        if blink_start is None:
                            blink_start = time.time()
                        elif time.time() - blink_start > DROWSY_TIME:
                            if not is_drowsy:
                                print("⚠️ Drowsy detected! Alerting...")
                                pygame.mixer.music.play()
                            is_drowsy = True
                    else:
                        blink_start = None
                        is_drowsy = False

            # Small delay for CPU safety
            time.sleep(0.05)

        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.music.stop()

def stop_detection():
    """Stop the detection safely"""
    global is_running, is_drowsy
    is_running = False
    is_drowsy = False
    pygame.mixer.music.stop()

def get_status():
    """Return current detection state"""
    return {"drowsy": is_drowsy}
