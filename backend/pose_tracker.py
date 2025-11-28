import mediapipe as mp
import cv2
import numpy as np
import csv
from datetime import datetime
from collections import defaultdict
import os

class PoseTracker:
    """
    Advanced pose tracker for detecting repetitive behaviors
    using MediaPipe Pose landmarks.
    Integrates user-specific logic for movement counting and flipped labels.
    """
    
    # Define full list of landmarks to track
    # Note: When frame is flipped, LEFT and RIGHT are swapped from the person's perspective
    BODY_LANDMARKS = {
        0: "NOSE", 
        11: "LEFT_SHOULDER", 12: "RIGHT_SHOULDER",
        13: "LEFT_ELBOW", 14: "RIGHT_ELBOW", 
        15: "LEFT_WRIST", 16: "RIGHT_WRIST",
        23: "LEFT_HIP", 24: "RIGHT_HIP", 
        25: "LEFT_KNEE", 26: "RIGHT_KNEE",
        27: "LEFT_ANKLE", 28: "RIGHT_ANKLE"
    }

    # Create a mapping for flipped labels (what the person actually sees)
    FLIPPED_LABELS = {
        "NOSE": "NOSE",
        "LEFT_SHOULDER": "RIGHT_SHOULDER",
        "RIGHT_SHOULDER": "LEFT_SHOULDER",
        "LEFT_ELBOW": "RIGHT_ELBOW",
        "RIGHT_ELBOW": "LEFT_ELBOW",
        "LEFT_WRIST": "RIGHT_WRIST",
        "RIGHT_WRIST": "LEFT_WRIST",
        "LEFT_HIP": "RIGHT_HIP",
        "RIGHT_HIP": "LEFT_HIP",
        "LEFT_KNEE": "RIGHT_KNEE",
        "RIGHT_KNEE": "LEFT_KNEE",
        "LEFT_ANKLE": "RIGHT_ANKLE",
        "RIGHT_ANKLE": "LEFT_ANKLE"
    }

    def __init__(self, movement_threshold=0.02):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.movement_threshold = movement_threshold
        
        # Movement tracking
        self.movement_counters = {name: 0 for name in self.BODY_LANDMARKS.values()}
        self.prev_positions = {name: None for name in self.BODY_LANDMARKS.values()}
        
        # Pattern detection history
        self.hand_movement_history = []
        self.body_sway_history = []
        self.max_history_length = 30
        
        # CSV logging setup
        self.frame_count = 0
        self.csv_file = f"body_movements_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self.init_csv()
    
    def init_csv(self):
        """Initialize CSV file for logging movements"""
        try:
            with open(self.csv_file, mode='w', newline='') as file:
                writer = csv.writer(file)
                header = ["Timestamp"] + list(self.movement_counters.keys())
                writer.writerow(header)
            print(f"✓ CSV file created: {self.csv_file}")
        except Exception as e:
            print(f"CSV init error: {e}")
    
    def process_frame(self, image, draw=True):
        """
        Process a frame and detect pose landmarks and repetitive patterns
        
        Args:
            image: OpenCV image (BGR format)
            draw: Whether to draw landmarks on the image
            
        Returns:
            dict: Contains pose_detected, landmarks, movement_counters, repetitive_patterns, annotated_image
        """
        try:
            if image is None:
                return None
            
            self.frame_count += 1
            
            # Flip image for selfie view (mirror effect) - User requested this
            # Note: The frontend might already be flipping it, but the user's code explicitly does it.
            # If the input image is already mirror view from frontend, we might not need to flip again,
            # but let's stick to the user's logic for consistency with their script.
            # However, usually backend receives raw frame. Let's assume raw frame.
            frame = cv2.flip(image, 1)
            
            # Convert to RGB for MediaPipe
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(image_rgb)
            
            annotated_image = frame.copy() if draw else None
            
            if not results.pose_landmarks:
                if draw:
                    cv2.putText(annotated_image, "No pose detected - Show full body", (20, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                return {
                    "pose_detected": False,
                    "annotated_image": annotated_image
                }
            
            # Draw skeleton first if requested
            if draw:
                self.mp_drawing.draw_landmarks(
                    annotated_image, 
                    results.pose_landmarks, 
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )

            # Extract landmarks and detect movements
            landmarks_data = self._process_landmarks(results.pose_landmarks, annotated_image, draw)
            
            # Detect repetitive patterns
            patterns = self._detect_patterns(landmarks_data)
            
            # Log to CSV every 10 frames
            if self.frame_count % 10 == 0:
                self._log_to_csv()
            
            # Add info panel if drawing
            if draw:
                self._draw_info_panel(annotated_image)

            return {
                "pose_detected": True,
                "landmarks": landmarks_data,
                "movement_counters": dict(self.movement_counters),
                "repetitive_patterns": patterns,
                "annotated_image": annotated_image
            }
            
        except Exception as e:
            print(f"Pose tracking error: {e}")
            return None
    
    def _process_landmarks(self, pose_landmarks, frame, draw=False):
        """Extract landmarks and update movement counters"""
        landmarks_data = {}
        h, w = frame.shape[:2] if frame is not None else (0, 0)
        
        for i, name in self.BODY_LANDMARKS.items():
            try:
                landmark = pose_landmarks.landmark[i]
                cx, cy = landmark.x, landmark.y
                
                # Update movement counters
                if self.prev_positions[name] is not None:
                    dx = cx - self.prev_positions[name][0]
                    dy = cy - self.prev_positions[name][1]

                    # Threshold to avoid noise
                    if abs(dx) > self.movement_threshold or abs(dy) > self.movement_threshold:
                        self.movement_counters[name] += 1

                self.prev_positions[name] = (cx, cy)
                
                # Store landmark data
                landmarks_data[name] = {
                    "x": cx,
                    "y": cy,
                    "z": landmark.z,
                    "visibility": landmark.visibility,
                    "flipped_label": self.FLIPPED_LABELS[name]
                }
                
                # Draw on frame with corrected labels (flipped for mirror view)
                if draw and frame is not None:
                    x, y = int(cx * w), int(cy * h)
                    
                    # Use flipped label for display
                    display_label = self.FLIPPED_LABELS[name]
                    
                    # Color code: Green for detected, different colors for left/right
                    if "LEFT" in display_label:
                        color = (255, 0, 0)  # Blue for left (person's actual left)
                    elif "RIGHT" in display_label:
                        color = (0, 0, 255)  # Red for right (person's actual right)
                    else:
                        color = (0, 255, 0)  # Green for nose
                    
                    cv2.circle(frame, (x, y), 5, color, -1)
                    
                    # Add background to text for better visibility
                    label_text = f"{display_label}: {self.movement_counters[name]}"
                    (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                    cv2.rectangle(frame, (x + 5, y - text_height - 8), (x + text_width + 10, y - 3), (0, 0, 0), -1)
                    cv2.putText(frame, label_text, (x + 7, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
            except IndexError:
                continue
                
        return landmarks_data

    def _draw_info_panel(self, frame):
        """Draws the information panel at the bottom of the frame"""
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (10, h - 80), (400, h - 10), (0, 0, 0), -1)
        cv2.putText(frame, "Blue = Your LEFT side | Red = Your RIGHT side", 
                   (20, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Total Movements: {sum(self.movement_counters.values())}", 
                   (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Removed "Press ESC to quit" as this is a web app

    def _log_to_csv(self):
        """Write current counters to CSV"""
        try:
            with open(self.csv_file, mode='a', newline='') as file:
                writer = csv.writer(file)
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                row = [timestamp] + [self.movement_counters[name] for name in self.BODY_LANDMARKS.values()]
                writer.writerow(row)
        except Exception as e:
            print(f"CSV logging error: {e}")
    
    def _detect_patterns(self, landmarks):
        """Detect repetitive behavior patterns (Legacy logic preserved)"""
        patterns = {
            "hand_flapping": False,
            "rocking": False,
            "arm_swaying": False,
            "total_movements": sum(self.movement_counters.values())
        }
        
        # Hand flapping detection
        if "LEFT_WRIST" in landmarks and "RIGHT_WRIST" in landmarks:
            left_wrist_y = landmarks["LEFT_WRIST"]["y"]
            right_wrist_y = landmarks["RIGHT_WRIST"]["y"]
            
            # Track hand vertical movement
            current_hand_height = (left_wrist_y + right_wrist_y) / 2
            self.hand_movement_history.append(current_hand_height)
            
            if len(self.hand_movement_history) > self.max_history_length:
                self.hand_movement_history.pop(0)
            
            # Detect oscillation (hand flapping)
            if len(self.hand_movement_history) >= 10:
                recent_movements = self.hand_movement_history[-10:]
                movement_variance = np.var(recent_movements)
                
                # High variance indicates flapping
                if movement_variance > 0.01:
                    patterns["hand_flapping"] = True
        
        # Rocking detection (body sway)
        if "LEFT_SHOULDER" in landmarks and "RIGHT_SHOULDER" in landmarks:
            shoulder_center_x = (landmarks["LEFT_SHOULDER"]["x"] + 
                                landmarks["RIGHT_SHOULDER"]["x"]) / 2
            
            self.body_sway_history.append(shoulder_center_x)
            
            if len(self.body_sway_history) > self.max_history_length:
                self.body_sway_history.pop(0)
            
            # Detect side-to-side rocking
            if len(self.body_sway_history) >= 10:
                recent_sway = self.body_sway_history[-10:]
                sway_variance = np.var(recent_sway)
                
                # High variance indicates rocking
                if sway_variance > 0.005:
                    patterns["rocking"] = True
        
        # Arm swaying detection
        if ("LEFT_WRIST" in self.movement_counters and 
            "RIGHT_WRIST" in self.movement_counters):
            
            total_arm_movements = (self.movement_counters["LEFT_WRIST"] + 
                                  self.movement_counters["RIGHT_WRIST"])
            
            if total_arm_movements > 20:  # Threshold for repetitive arm movement
                patterns["arm_swaying"] = True
        
        return patterns
    
    def reset_counters(self):
        """Reset all movement counters for a new session"""
        self.movement_counters = {name: 0 for name in self.BODY_LANDMARKS.values()}
        self.prev_positions = {name: None for name in self.BODY_LANDMARKS.values()}
        self.hand_movement_history.clear()
        self.body_sway_history.clear()
        self.frame_count = 0
        
        # Create new CSV file
        self.csv_file = f"body_movements_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self.init_csv()
