import mediapipe as mp
import cv2
import numpy as np
import base64
import collections
import time

class TrackingEngine:
    def __init__(self):
        # Initialize MediaPipe Solutions
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Smoothing State (EMA)
        self.yaw_ema = 0.0
        self.alpha = 0.4  # Smoothing factor (0.0 - 1.0)

        # Repetitive Movement History (30 frames ~ 1 second)
        self.history_len = 30
        self.body_x_history = collections.deque(maxlen=self.history_len)
        self.wrist_y_history = collections.deque(maxlen=self.history_len)

    def process_frame(self, image_data_base64, task_type="eye_contact"):
        """
        Processes a single frame and returns analysis results.
        """
        try:
            # 1. Decode Image
            if ',' in image_data_base64:
                image_data_base64 = image_data_base64.split(',')[1]
            
            image_bytes = base64.b64decode(image_data_base64)
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return None

            # Convert to RGB for MediaPipe
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = {}

            # =========================================================
            # TASK 1: GAZE TRACKING (Face Mesh)
            # =========================================================
            # Run for eye_contact, name_response, AND gestures (for combined view)
            if task_type in ["eye_contact", "name_response", "name_response_ml", "gestures"]:
                face_results = self.face_mesh.process(image_rgb)
                
                if face_results.multi_face_landmarks:
                    results["face_detected"] = True
                    lm = face_results.multi_face_landmarks[0].landmark

                    # Key Landmarks
                    nose = lm[1]
                    left_ear = lm[234]
                    right_ear = lm[454]

                    # Calculate Yaw (Nose relative to ear midpoint)
                    mid_ear_x = (left_ear.x + right_ear.x) / 2.0
                    raw_yaw = nose.x - mid_ear_x

                    # Apply EMA Smoothing
                    self.yaw_ema = (self.alpha * raw_yaw) + ((1 - self.alpha) * self.yaw_ema)
                    
                    # Determine Direction
                    # Thresholds: +/- 0.04
                    if self.yaw_ema > 0.04:
                        direction = "right"  # User looking to their right (screen right)
                    elif self.yaw_ema < -0.04:
                        direction = "left"   # User looking to their left (screen left)
                    else:
                        direction = "center"

                    results.update({
                        "gaze_direction": direction,
                        "yaw": float(self.yaw_ema),
                        "face_x": nose.x,
                        "face_y": nose.y,
                        "confidence": 1.0 if direction == "center" else min(abs(self.yaw_ema) * 20, 1.0)
                    })
                    
                    # Legacy support for name_response_ml
                    results["head_turn_detected"] = direction != "center"
                    results["turn_direction"] = direction
                    results["turn_confidence"] = results["confidence"]

                else:
                    results["face_detected"] = False
                    results["gaze_direction"] = "unknown"

            # =========================================================
            # TASK 2: GESTURES (Hands)
            # =========================================================
            if task_type == "gestures":
                hand_results = self.hands.process(image_rgb)
                
                hands_detected = False
                pointing_detected = False
                hand_count = 0

                if hand_results.multi_hand_landmarks:
                    hands_detected = True
                    hand_count = len(hand_results.multi_hand_landmarks)
                    
                    for hand_lm in hand_results.multi_hand_landmarks:
                        # Check Pointing Gesture: Index extended, others curled
                        # Landmarks: 8 (Index Tip), 6 (Index PIP)
                        # 12 (Middle Tip), 10 (Middle PIP)
                        
                        index_extended = hand_lm.landmark[8].y < hand_lm.landmark[6].y
                        middle_curled = hand_lm.landmark[12].y > hand_lm.landmark[10].y
                        ring_curled = hand_lm.landmark[16].y > hand_lm.landmark[14].y
                        pinky_curled = hand_lm.landmark[20].y > hand_lm.landmark[18].y
                        
                        # Thumb can be flexible, but usually not fully extended up for pointing
                        if index_extended and middle_curled and ring_curled:
                            pointing_detected = True
                            break

                results.update({
                    "hands_detected": hands_detected,
                    "pointing_detected": pointing_detected,
                    "hand_count": hand_count,
                    "confidence": 0.9 if pointing_detected else 0.5
                })

            # =========================================================
            # TASK 3: REPETITIVE MOVEMENTS (Pose)
            # =========================================================
            # Run for repetitive AND gestures (for combined view)
            if task_type in ["repetitive", "gestures"]:
                pose_results = self.pose.process(image_rgb)
                
                rocking = False
                flapping = False
                swaying = False
                score = 0.0

                if pose_results.pose_landmarks:
                    lm = pose_results.pose_landmarks.landmark
                    
                    # Body Center (Midpoint of Shoulders 11 & 12)
                    left_shoulder = lm[11]
                    right_shoulder = lm[12]
                    body_x = (left_shoulder.x + right_shoulder.x) / 2.0
                    
                    # Wrists (15 & 16)
                    left_wrist_y = lm[15].y
                    right_wrist_y = lm[16].y
                    avg_wrist_y = (left_wrist_y + right_wrist_y) / 2.0

                    # Update History
                    self.body_x_history.append(body_x)
                    self.wrist_y_history.append(avg_wrist_y)

                    # Analyze Patterns (needs sufficient history)
                    if len(self.body_x_history) >= self.history_len:
                        # Calculate Variance (Magnitude of movement)
                        body_var = np.var(self.body_x_history)
                        wrist_var = np.var(self.wrist_y_history)

                        # Zero Crossing Rate (Frequency approximation)
                        # Center data around mean
                        body_centered = np.array(self.body_x_history) - np.mean(self.body_x_history)
                        wrist_centered = np.array(self.wrist_y_history) - np.mean(self.wrist_y_history)
                        
                        body_zcr = ((body_centered[:-1] * body_centered[1:]) < 0).sum()
                        wrist_zcr = ((wrist_centered[:-1] * wrist_centered[1:]) < 0).sum()

                        # Thresholds
                        # Rocking: High body variance + rhythmic (moderate ZCR)
                        if body_var > 0.001 and body_zcr > 2:
                            rocking = True
                            score += 50

                        # Flapping: High wrist variance + high frequency (high ZCR)
                        if wrist_var > 0.002 and wrist_zcr > 5:
                            flapping = True
                            score += 50
                        
                        # Swaying: Very high body variance, low frequency
                        if body_var > 0.005 and body_zcr < 5:
                            swaying = True
                            score += 30

                results.update({
                    "pose_detected": bool(pose_results.pose_landmarks),
                    "rocking_detected": rocking,
                    "hand_flapping_detected": flapping,
                    "arm_swaying_detected": swaying,
                    "movement_score": min(score, 100)
                })

            return results

        except Exception as e:
            print(f"Tracking Error: {e}")
            return None
