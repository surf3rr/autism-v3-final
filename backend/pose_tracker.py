import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import math

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class PoseTracker:
    def __init__(self):
        # Initialize pose detection
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)

        # Parameters for repetitive behavior detection
        self.BUFFER_SIZE = 150  # 5 seconds at 30 FPS
        self.rocking_buffer = deque(maxlen=self.BUFFER_SIZE)
        self.flapping_buffer = deque(maxlen=self.BUFFER_SIZE)

        # Thresholds for detection
        self.ROCKING_THRESHOLD = 0.1  # Adjust based on testing
        self.FLAPPING_THRESHOLD = 0.15  # Adjust based on testing

    def calculate_angle(self, a, b, c):
        """Calculate the angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle

    def detect_rocking(self, landmarks):
        """Detect rocking motion using hip and shoulder positions"""
        if landmarks is None:
            return 0
        
        # Get relevant landmarks
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, 
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        
        # Calculate hip angle (for forward/backward rocking)
        hip_angle = self.calculate_angle(left_shoulder, left_hip, right_hip)
        
        # Calculate shoulder angle (for side-to-side rocking)
        shoulder_angle = self.calculate_angle(left_hip, left_shoulder, right_shoulder)
        
        rocking_score = (hip_angle + shoulder_angle) / 180.0  # Normalize
        
        return rocking_score

    def detect_flapping(self, landmarks):
        """Detect flapping motion using wrist and elbow positions"""
        if landmarks is None:
            return 0
        
        # Get relevant landmarks
        left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, 
                      landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, 
                       landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
        left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, 
                      landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, 
                       landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
        
        # Get shoulder landmarks
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        
        # Calculate angles for both arms
        left_arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_arm_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
        
        flapping_score = (abs(left_arm_angle - 160) + abs(right_arm_angle - 160)) / 100.0  # Normalize
        
        return flapping_score

    def analyze_repetitive_pattern(self, buffer, threshold):
        """Analyze if there's a repetitive pattern in the buffer"""
        if len(buffer) < self.BUFFER_SIZE:
            return False
        
        # Simple analysis: check if there are regular oscillations
        # In a real implementation, you might use FFT or autocorrelation
        oscillations = 0
        for i in range(1, len(buffer)-1):
            if (buffer[i] > buffer[i-1] and buffer[i] > buffer[i+1]) or \
               (buffer[i] < buffer[i-1] and buffer[i] < buffer[i+1]):
                oscillations += 1
        
        oscillation_rate = oscillations / len(buffer)
        
        return oscillation_rate > threshold

    def process_frame(self, frame):
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Pose
        results = self.pose.process(rgb_frame)
        
        rocking_detected = False
        flapping_detected = False
        rocking_score = 0
        flapping_score = 0
        
        # Draw pose landmarks on the frame
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
            
            # Detect behaviors
            rocking_score = self.detect_rocking(results.pose_landmarks.landmark)
            flapping_score = self.detect_flapping(results.pose_landmarks.landmark)
            
            # Add to buffers
            self.rocking_buffer.append(rocking_score)
            self.flapping_buffer.append(flapping_score)
            
            # Analyze for repetitive patterns
            rocking_detected = self.analyze_repetitive_pattern(self.rocking_buffer, self.ROCKING_THRESHOLD)
            flapping_detected = self.analyze_repetitive_pattern(self.flapping_buffer, self.FLAPPING_THRESHOLD)
            
        return frame, rocking_detected, flapping_detected, rocking_score, flapping_score
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import math

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class PoseTracker:
    def __init__(self):
        # Initialize pose detection
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)

        # Parameters for repetitive behavior detection
        self.BUFFER_SIZE = 150  # 5 seconds at 30 FPS
        self.rocking_buffer = deque(maxlen=self.BUFFER_SIZE)
        self.flapping_buffer = deque(maxlen=self.BUFFER_SIZE)

        # Thresholds for detection
        self.ROCKING_THRESHOLD = 0.1  # Adjust based on testing
        self.FLAPPING_THRESHOLD = 0.15  # Adjust based on testing

    def calculate_angle(self, a, b, c):
        """Calculate the angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle

    def detect_rocking(self, landmarks):
        """Detect rocking motion using hip and shoulder positions"""
        if landmarks is None:
            return 0
        
        # Get relevant landmarks
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, 
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        
        # Calculate hip angle (for forward/backward rocking)
        hip_angle = self.calculate_angle(left_shoulder, left_hip, right_hip)
        
        # Calculate shoulder angle (for side-to-side rocking)
        shoulder_angle = self.calculate_angle(left_hip, left_shoulder, right_shoulder)
        
        rocking_score = (hip_angle + shoulder_angle) / 180.0  # Normalize
        
        return rocking_score

    def detect_flapping(self, landmarks):
        """Detect flapping motion using wrist and elbow positions"""
        if landmarks is None:
            return 0
        
        # Get relevant landmarks
        left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, 
                      landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, 
                       landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
        left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, 
                      landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, 
                       landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
        
        # Get shoulder landmarks
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        
        # Calculate angles for both arms
        left_arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_arm_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
        
        flapping_score = (abs(left_arm_angle - 160) + abs(right_arm_angle - 160)) / 100.0  # Normalize
        
        return flapping_score

    def analyze_repetitive_pattern(self, buffer, threshold):
        """Analyze if there's a repetitive pattern in the buffer"""
        if len(buffer) < self.BUFFER_SIZE:
            return False
        
        # Simple analysis: check if there are regular oscillations
        # In a real implementation, you might use FFT or autocorrelation
        oscillations = 0
        for i in range(1, len(buffer)-1):
            if (buffer[i] > buffer[i-1] and buffer[i] > buffer[i+1]) or \
               (buffer[i] < buffer[i-1] and buffer[i] < buffer[i+1]):
                oscillations += 1
        
        oscillation_rate = oscillations / len(buffer)
        
        return oscillation_rate > threshold

    def process_frame(self, frame):
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Pose
        results = self.pose.process(rgb_frame)
        
        rocking_detected = False
        flapping_detected = False
        rocking_score = 0
        flapping_score = 0
        
        # Draw pose landmarks on the frame
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
            
            # Detect behaviors
            rocking_score = self.detect_rocking(results.pose_landmarks.landmark)
            flapping_score = self.detect_flapping(results.pose_landmarks.landmark)
            
            # Add to buffers
            self.rocking_buffer.append(rocking_score)
            self.flapping_buffer.append(flapping_score)
            
            # Analyze for repetitive patterns
            rocking_detected = self.analyze_repetitive_pattern(self.rocking_buffer, self.ROCKING_THRESHOLD)
            flapping_detected = self.analyze_repetitive_pattern(self.flapping_buffer, self.FLAPPING_THRESHOLD)
            
        return frame, rocking_detected, flapping_detected, rocking_score, flapping_score

    def close(self):
        """Release pose detection resources"""
        self.pose.close()


def main():
    print("Starting repetitive behavior detection...")
    print("Press 'q' to quit")

    # Initialize webcam
    cap = cv2.VideoCapture(0)

    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open camera")
        exit()

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = PoseTracker()

    try:
        while True:
            # Read frame from camera
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Flip frame horizontally for a mirror view
            frame = cv2.flip(frame, 1)
            
            frame, rocking_detected, flapping_detected, rocking_score, flapping_score = tracker.process_frame(frame)
            
            # Display results
            cv2.putText(frame, "Rocking: {:.2f}".format(rocking_score), (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Flapping: {:.2f}".format(flapping_score), (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if rocking_detected:
                cv2.putText(frame, "REPETITIVE ROCKING DETECTED!", (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if flapping_detected:
                cv2.putText(frame, "REPETITIVE FLAPPING DETECTED!", (10, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # If no pose detected, display a message
            if not (rocking_detected or flapping_detected or rocking_score > 0 or flapping_score > 0):
                cv2.putText(frame, "No pose detected", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display the frame
            cv2.imshow('Repetitive Behaviors Detection', frame)
            
            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except Exception as e:
        print("An error occurred: {}".format(e))
    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()