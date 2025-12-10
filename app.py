import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
from collections import deque
from datetime import datetime
import os
import warnings

# Suppress MediaPipe warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

# Disable PyAutoGUI fail-safe (add safety margins instead)
pyautogui.FAILSAFE = False  # Disabled with safety measures below
pyautogui.PAUSE = 0.01  # Small pause between actions for stability

# ---------------- Configuration ----------------
screen_w, screen_h = pyautogui.size()
cam_w, cam_h = 640, 480

# Safety margins to prevent cursor from reaching screen corners
SAFETY_MARGIN = 50  # pixels from edge

# Hand control settings - OPTIMIZED
smooth_factor = 0.7  # Increased for better smoothing
click_cooldown_frames = 8  # Increased to reduce false clicks
drag_confirm_frames = 5  # Increased for better stability
release_confirm_frames = 5
pinch_threshold = 40  # Adjusted for better detection
pinch_confirm_frames = 3  # Increased to reduce false positives

# Screenshot settings
all_fingers_confirm_frames = 3  # Increased for better accuracy
all_fingers_cooldown_frames = 15

# Face control settings - OPTIMIZED
CALIBRATE_SECONDS = 2.0  # Increased for better baseline
THRESHOLD_FACTOR = 1.20  # Adjusted for better smile detection
SMOOTH_BUFFER = 6  # Increased buffer for smoother results
CONFIRM_FRAMES = 4  # Increased to reduce false triggers
COOLDOWN = 1.0  # Increased cooldown

# Eye tracking settings - OPTIMIZED
EYE_CLOSE_THRESHOLD = 0.20  # Fine-tuned
BLINK_THRESHOLD = 0.35  # Fine-tuned
BLINK_CONSEC_FRAMES = 3  # Increased for better accuracy
LONG_BLINK_DURATION = 1.2  # Slightly reduced
DOUBLE_BLINK_DELAY = 0.6  # Increased for better detection

# Face mesh settings - OPTIMIZED
FACE_DETECTION_CONFIDENCE = 0.8  # Increased for better accuracy
FACE_TRACKING_CONFIDENCE = 0.8

# Kalman filter for cursor smoothing
class KalmanFilter:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                               [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                              [0, 1, 0, 1],
                                              [0, 0, 1, 0],
                                              [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        
    def update(self, x, y):
        measured = np.array([[np.float32(x)], [np.float32(y)]])
        self.kf.correct(measured)
        predicted = self.kf.predict()
        return predicted[0][0], predicted[1][0]

# ---------------- Mediapipe setup ----------------
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize models with OPTIMIZED parameters
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,  # Increased
    min_tracking_confidence=0.8,   # Increased
    model_complexity=1  # Use more complex model for better accuracy
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=FACE_DETECTION_CONFIDENCE,
    min_tracking_confidence=FACE_TRACKING_CONFIDENCE
)

# ---------------- Webcam setup ----------------
cap = cv2.VideoCapture(0)
cap.set(3, cam_w)
cap.set(4, cam_h)
cap.set(cv2.CAP_PROP_FPS, 30)  # Set consistent frame rate
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency

# Initialize Kalman filter for cursor
kalman = KalmanFilter()

# Hand control variables
prev_x, prev_y = screen_w // 2, screen_h // 2  # Start from center
cursor_history = deque(maxlen=5)  # For additional smoothing
dragging = False
click_cooldown = 0
drag_counter = 0
release_counter = 0
pinch_counter = 0
pinch_history = deque(maxlen=5)  # Track pinch distances

# Screenshot variables
all_fingers_counter = 0
all_fingers_cooldown = 0

# Face control variables
buffer = deque(maxlen=SMOOTH_BUFFER)
baseline = None
last_trigger = 0
smile_counter = 0
calibrating = False
calib_values = []
calib_start = 0

# Eye tracking variables
blink_counter = 0
blink_start_time = 0
last_blink_time = 0
eye_status = "Open"
blink_history = deque(maxlen=5)
ear_history = deque(maxlen=5)  # Track EAR history for better accuracy

# Landmark indices
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
FACE_LEFT, FACE_RIGHT = 33, 263
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]

# ---------------- Functions ----------------
def clamp_cursor(x, y):
    """Clamp cursor position to safe screen area"""
    x = max(SAFETY_MARGIN, min(screen_w - SAFETY_MARGIN, x))
    y = max(SAFETY_MARGIN, min(screen_h - SAFETY_MARGIN, y))
    return int(x), int(y)

def euclidean_distance(point1, point2):
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def eye_aspect_ratio(eye_landmarks, face_landmarks, img_w, img_h):
    eye_points = []
    for idx in eye_landmarks:
        lm = face_landmarks.landmark[idx]
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        eye_points.append((x, y))
    
    # Calculate vertical distances
    vertical1 = euclidean_distance(eye_points[1], eye_points[5])
    vertical2 = euclidean_distance(eye_points[2], eye_points[4])
    horizontal = euclidean_distance(eye_points[0], eye_points[3])
    
    # Prevent division by zero
    if horizontal == 0:
        return 0, eye_points
    
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear, eye_points

def draw_eye_landmarks(frame, eye_points, color=(0, 255, 0)):
    for point in eye_points:
        cv2.circle(frame, point, 2, color, -1)
    
    for i in range(len(eye_points)-1):
        cv2.line(frame, eye_points[i], eye_points[i+1], color, 1)
    cv2.line(frame, eye_points[-1], eye_points[0], color, 1)

def get_gaze_ratio(eye_landmarks, iris_landmarks, face_landmarks, img_w, img_h):
    eye_points = []
    for idx in eye_landmarks:
        lm = face_landmarks.landmark[idx]
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        eye_points.append((x, y))
    
    iris_points = []
    for idx in iris_landmarks:
        lm = face_landmarks.landmark[idx]
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        iris_points.append((x, y))
    
    eye_center = np.mean(eye_points, axis=0)
    iris_center = np.mean(iris_points, axis=0)
    
    # Prevent division by zero
    horizontal_width = eye_points[3][0] - eye_points[0][0]
    if horizontal_width == 0:
        return 0, eye_center, iris_center
    
    gaze_ratio = (iris_center[0] - eye_center[0]) / horizontal_width
    
    return gaze_ratio, eye_center, iris_center

def fingers_up(hand_landmarks):
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []
    
    # Thumb - check if it's left or right hand
    if hand_landmarks.landmark[tips_ids[0]].x < hand_landmarks.landmark[tips_ids[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    
    # Other fingers - compare tip with PIP joint (2 joints below)
    for i in range(1, 5):
        if hand_landmarks.landmark[tips_ids[i]].y < hand_landmarks.landmark[tips_ids[i]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def distance(lm1, lm2, w, h):
    return math.hypot(lm2.x*w - lm1.x*w, lm2.y*h - lm1.y*h)

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

# ---------------- Main Loop ----------------
print("=" * 60)
print("GESTURE CONTROL SYSTEM - OPTIMIZED")
print("=" * 60)
print("Controls:")
print("  [c] - Calibrate neutral face for smile detection")
print("  [+] - Increase pinch threshold (less sensitive)")
print("  [-] - Decrease pinch threshold (more sensitive)")
print("  [ESC] - Exit program")
print()
print("Gestures:")
print("  Pinch (Thumb + Index) - Left Click")
print("  Index + Middle Up - Drag")
print("  All Fingers Up - Screenshot")
print("  Smile - Open Start Menu")
print("  Double Blink - Minimize Window")
print("  Long Blink (1.2s) - Maximize Window")
print("=" * 60)
print()

prev_time = time.time()
frame_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame. Retrying...")
            continue

        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time + 1e-6)
        prev_time = current_time
        frame_count += 1

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Apply slight blur to reduce noise
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process both hand and face
        hand_result = hands.process(rgb_frame)
        face_result = face_mesh.process(rgb_frame)
        
        # ---------------- Hand Gesture Control ----------------
        if hand_result.multi_hand_landmarks:
            hand_landmarks = hand_result.multi_hand_landmarks[0]

            # Finger tips
            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            # Cursor position with Kalman filtering
            index_x_cam = index_tip.x * cam_w
            index_y_cam = index_tip.y * cam_h
            
            # Apply Kalman filter
            filtered_x, filtered_y = kalman.update(index_x_cam, index_y_cam)
            
            # Additional exponential smoothing
            cursor_x = prev_x + (filtered_x - prev_x) * smooth_factor
            cursor_y = prev_y + (filtered_y - prev_y) * smooth_factor
            prev_x, prev_y = cursor_x, cursor_y

            # Map to screen coordinates
            screen_x = np.interp(cursor_x, [0, cam_w], [0, screen_w])
            screen_y = np.interp(cursor_y, [0, cam_h], [0, screen_h])
            
            # Apply safety clamping
            screen_x, screen_y = clamp_cursor(screen_x, screen_y)

            try:
                pyautogui.moveTo(screen_x, screen_y, duration=0)
            except Exception as e:
                print(f"Mouse move error: {e}")
                pass

            # Fingers
            fingers = fingers_up(hand_landmarks)
            thumb_up = fingers[0]
            index_up = fingers[1]
            middle_up = fingers[2]
            ring_up = fingers[3]
            pinky_up = fingers[4]

            # ---------------- Drag Logic (Index + Middle) ----------------
            if index_up and middle_up and not thumb_up and not ring_up and not pinky_up:
                drag_counter += 1
                release_counter = 0
                if drag_counter >= drag_confirm_frames and not dragging:
                    try:
                        pyautogui.mouseDown()
                        dragging = True
                        print("✓ Drag started")
                    except Exception as e:
                        print(f"Drag error: {e}")
            else:
                release_counter += 1
                drag_counter = 0
                if release_counter >= release_confirm_frames and dragging:
                    try:
                        pyautogui.mouseUp()
                        dragging = False
                        print("✓ Drag ended")
                    except Exception as e:
                        print(f"Release error: {e}")

            # ---------------- Pinch Left Click (Thumb + Index) ----------------
            pinch_dist = distance(index_tip, thumb_tip, cam_w, cam_h)
            pinch_history.append(pinch_dist)
            
            # Use average pinch distance for better stability
            avg_pinch_dist = np.mean(pinch_history)
            
            if avg_pinch_dist < pinch_threshold:
                pinch_counter += 1
            else:
                pinch_counter = 0

            if pinch_counter >= pinch_confirm_frames and click_cooldown == 0:
                try:
                    pyautogui.click()
                    click_cooldown = click_cooldown_frames
                    print("✓ Click!")
                except Exception as e:
                    print(f"Click error: {e}")

            if click_cooldown > 0:
                click_cooldown -= 1

            # ---------------- Screenshot Gesture (All Fingers Up) ----------------
            if sum(fingers) == 5:
                all_fingers_counter += 1
            else:
                all_fingers_counter = 0

            if all_fingers_cooldown > 0:
                all_fingers_cooldown -= 1

            if (all_fingers_counter >= all_fingers_confirm_frames and 
                all_fingers_cooldown == 0):
                try:
                    filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                    pyautogui.screenshot(filename)
                    print(f"✓ [SCREENSHOT] Saved as {filename}")
                    all_fingers_counter = 0
                    all_fingers_cooldown = all_fingers_cooldown_frames
                except Exception as e:
                    print(f"Screenshot error: {e}")

            # Draw hand landmarks & feedback
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())
            
            # Display hand status
            if dragging:
                cv2.putText(frame, "Dragging...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if pinch_counter >= pinch_confirm_frames:
                cv2.putText(frame, "Click!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # ---------------- Face Gesture Control ----------------
        face_text = "No face"
        if face_result.multi_face_landmarks:
            lm = face_result.multi_face_landmarks[0].landmark
            ml = (int(lm[MOUTH_LEFT].x * w), int(lm[MOUTH_LEFT].y * h))
            mr = (int(lm[MOUTH_RIGHT].x * w), int(lm[MOUTH_RIGHT].y * h))
            fl = (int(lm[FACE_LEFT].x * w), int(lm[FACE_LEFT].y * h))
            fr = (int(lm[FACE_RIGHT].x * w), int(lm[FACE_RIGHT].y * h))
            
            # Draw face landmarks
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_result.multi_face_landmarks[0],
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
            
            # Calculate mouth aspect ratio
            mouth_norm = dist(ml, mr) / max(dist(fl, fr), 1.0)
            buffer.append(mouth_norm)
            smooth = float(np.mean(buffer))
            face_text = f"m:{smooth:.3f}"

            # ----- Calibration collection -----
            if calibrating:
                calib_values.append(smooth)
                remaining = CALIBRATE_SECONDS - (time.time() - calib_start)
                face_text = f"Calibrating {remaining:.1f}s"
                if time.time() - calib_start >= CALIBRATE_SECONDS:
                    if calib_values:
                        baseline = float(np.median(calib_values))
                        print(f"✓ [CALIBRATE] Baseline set: {baseline:.3f}")
                    else:
                        print("✗ [CALIBRATE] Failed. Try again.")
                    calibrating = False
                    buffer.clear()
                    smile_counter = 0

            # ----- Smile detection -----
            elif baseline is not None:
                if smooth > baseline * THRESHOLD_FACTOR:
                    smile_counter += 1
                else:
                    smile_counter = 0

                if smile_counter >= CONFIRM_FRAMES and (time.time() - last_trigger) > COOLDOWN:
                    try:
                        pyautogui.press('win')
                        last_trigger = time.time()
                        smile_counter = 0
                        print("✓ [ACTION] Start menu opened")
                    except Exception as e:
                        print(f"Smile action error: {e}")
                face_text += f" thr:{baseline*THRESHOLD_FACTOR:.3f}"

            # ---------------- Eye Gesture Control ----------------
            # Calculate eye aspect ratio for both eyes
            left_ear, left_eye_points = eye_aspect_ratio(LEFT_EYE, face_result.multi_face_landmarks[0], w, h)
            right_ear, right_eye_points = eye_aspect_ratio(RIGHT_EYE, face_result.multi_face_landmarks[0], w, h)
            
            # Average the eye aspect ratio
            ear = (left_ear + right_ear) / 2.0
            ear_history.append(ear)
            
            # Use smoothed EAR for better accuracy
            smoothed_ear = np.mean(ear_history)
            
            # Detect blink
            if smoothed_ear < EYE_CLOSE_THRESHOLD:
                blink_counter += 1
                if blink_counter == 1:  # Just started blinking
                    blink_start_time = current_time
                    eye_status = "Closed"
            else:
                # Check if we just finished a blink
                if blink_counter >= BLINK_CONSEC_FRAMES:
                    blink_duration = current_time - blink_start_time
                    
                    # Check for double blink
                    if last_blink_time > 0 and (current_time - last_blink_time) < DOUBLE_BLINK_DELAY:
                        try:
                            print("✓ [ACTION] Double blink detected - Minimizing window")
                            pyautogui.hotkey('win', 'down')  # Minimize window
                            blink_history.clear()  # Reset blink history
                        except Exception as e:
                            print(f"Minimize error: {e}")
                    
                    # Check for long blink
                    elif blink_duration >= LONG_BLINK_DURATION:
                        try:
                            print("✓ [ACTION] Long blink detected - Maximizing window")
                            pyautogui.hotkey('win', 'up')  # Maximize window
                        except Exception as e:
                            print(f"Maximize error: {e}")
                    
                    # Record this blink time
                    last_blink_time = current_time
                    blink_history.append(current_time)
                
                blink_counter = 0
                eye_status = "Open"
            
            # Draw eye landmarks
            draw_eye_landmarks(frame, left_eye_points, (0, 255, 0))
            draw_eye_landmarks(frame, right_eye_points, (0, 255, 0))
            
            # Get gaze direction
            left_gaze, left_eye_center, left_iris_center = get_gaze_ratio(LEFT_EYE, LEFT_IRIS, face_result.multi_face_landmarks[0], w, h)
            right_gaze, right_eye_center, right_iris_center = get_gaze_ratio(RIGHT_EYE, RIGHT_IRIS, face_result.multi_face_landmarks[0], w, h)
            
            # Draw iris centers
            cv2.circle(frame, tuple(left_iris_center.astype(int)), 3, (0, 0, 255), -1)
            cv2.circle(frame, tuple(right_iris_center.astype(int)), 3, (0, 0, 255), -1)
            
            # Determine gaze direction
            avg_gaze = (left_gaze + right_gaze) / 2.0
            if avg_gaze < -0.1:
                gaze_direction = "Left"
            elif avg_gaze > 0.1:
                gaze_direction = "Right"
            else:
                gaze_direction = "Center"
            
            # Display gaze direction and EAR
            cv2.putText(frame, f"Gaze: {gaze_direction}", (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"EAR: {smoothed_ear:.2f}", (10, 210), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # ---------------- Display Information ----------------
        # Display FPS
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 100, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display face status
        cv2.putText(frame, face_text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Display eye status
        cv2.putText(frame, f"Eyes: {eye_status}", (10, 150), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display baseline if set
        if baseline is not None:
            cv2.putText(frame, f"Baseline: {baseline:.3f}", (10, 180), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Display instructions
        cv2.putText(frame, "Pinch: Click | Index+Middle: Drag", (10, h - 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "All fingers: Screenshot | Smile: Start Menu", (10, h - 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Double blink: Minimize | Long blink: Maximize", (10, h - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ---- Key Handling ----
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and not calibrating:
            print("[CALIBRATE] Hold neutral face...")
            calibrating = True
            calib_start = time.time()
            calib_values = []
        elif key == ord('+'):
            pinch_threshold += 5
            print(f"Increased pinch threshold to: {pinch_threshold}")
        elif key == ord('-'):
            pinch_threshold = max(5, pinch_threshold - 5)
            print(f"Decreased pinch threshold to: {pinch_threshold}")
        elif key == 27:  # ESC
            break

        cv2.imshow("Hand & Face & Eye Gesture Control", frame)

except KeyboardInterrupt:
    print("\n✓ Exiting gracefully...")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("✓ Application closed successfully")
