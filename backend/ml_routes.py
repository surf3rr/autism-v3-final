# backend/ml_routes.py
import json
import base64
import time
import numpy as np
import cv2
from flask import Blueprint, request, abort
from flask_sock import Sock
import mediapipe as mp

ml_bp = Blueprint('ml', _name_)
sock = Sock()

class MLPoseAnalyzer:
    """ML-based head pose analyzer using MediaPipe"""
    
    def _init_(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
    def analyze_pose(self, image):
        """Analyze head pose from image"""
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(image_rgb)
            
            if not results.multi_face_landmarks:
                return {
                    'pose_detected': False,
                    'landmarks': None,
                    'pose_angles': None
                }
            
            # Get face landmarks
            landmarks = results.multi_face_landmarks[0]
            
            # Calculate head pose angles
            pose_angles = self._calculate_head_pose(landmarks, image.shape)
            
            return {
                'pose_detected': True,
                'landmarks': landmarks,
                'pose_angles': pose_angles
            }
            
        except Exception as e:
            print(f"Error in pose analysis: {e}")
            return {'pose_detected': False, 'landmarks': None, 'pose_angles': None}
    
    def _calculate_head_pose(self, landmarks, image_shape):
        """Calculate yaw, pitch, roll from landmarks"""
        h, w = image_shape[:2]
        
        # Key facial landmarks for pose estimation
        nose_tip = landmarks.landmark[1]
        chin = landmarks.landmark[152]
        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]
        left_ear = landmarks.landmark[234]
        right_ear = landmarks.landmark[454]
        
        # Convert to pixel coordinates
        nose_x, nose_y = int(nose_tip.x * w), int(nose_tip.y * h)
        chin_x, chin_y = int(chin.x * w), int(chin.y * h)
        left_eye_x = int(left_eye.x * w)
        right_eye_x = int(right_eye.x * w)
        left_ear_x = int(left_ear.x * w)
        right_ear_x = int(right_ear.x * w)
        
        # Calculate yaw (horizontal rotation)
        face_center_x = (left_eye_x + right_eye_x) / 2
        yaw = (nose_x - face_center_x) / (w / 2) * 90  # Normalize to degrees
        
        # Calculate pitch (vertical rotation)
        pitch = (nose_y - chin_y) / (h / 2) * 45
        
        # Calculate roll (tilt)
        roll = np.arctan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x) * 180 / np.pi
        
        return {
            'yaw': yaw,
            'pitch': pitch,
            'roll': roll
        }


class HeadTurnDetector:
    """Detects significant head turns based on pose changes"""
    
    def _init_(self):
        self.previous_yaw = None
        self.previous_pitch = None
        self.baseline_yaw = None
        self.baseline_pitch = None
        self.turn_threshold = 15  # Degrees
        self.last_turn_time = 0
        self.turn_cooldown = 0.5  # seconds
        
    def detect_head_turn(self, pose_results, name_call_active):
        """Detect if a significant head turn occurred"""
        try:
            if not pose_results['pose_detected'] or not pose_results['pose_angles']:
                return {
                    'turn_detected': False,
                    'direction': None,
                    'confidence': 0.0
                }
            
            angles = pose_results['pose_angles']
            current_yaw = angles['yaw']
            current_pitch = angles['pitch']
            current_time = time.time()
            
            # Set baseline on first detection or when no name call is active
            if self.baseline_yaw is None or not name_call_active:
                self.baseline_yaw = current_yaw
                self.baseline_pitch = current_pitch
                self.previous_yaw = current_yaw
                self.previous_pitch = current_pitch
                return {
                    'turn_detected': False,
                    'direction': None,
                    'confidence': 0.0
                }
            
            # Check cooldown
            if current_time - self.last_turn_time < self.turn_cooldown:
                return {
                    'turn_detected': False,
                    'direction': None,
                    'confidence': 0.0
                }
            
            # Calculate change from baseline
            yaw_change = abs(current_yaw - self.baseline_yaw)
            pitch_change = abs(current_pitch - self.baseline_pitch)
            
            # Detect significant turn
            if yaw_change > self.turn_threshold or pitch_change > self.turn_threshold:
                # Determine direction
                direction = self._determine_direction(
                    current_yaw, current_pitch,
                    self.baseline_yaw, self.baseline_pitch
                )
                
                # Calculate confidence based on magnitude of change
                confidence = min(1.0, max(yaw_change, pitch_change) / 45.0)
                
                self.last_turn_time = current_time
                self.previous_yaw = current_yaw
                self.previous_pitch = current_pitch
                
                return {
                    'turn_detected': True,
                    'direction': direction,
                    'confidence': confidence
                }
            
            # Update previous pose
            self.previous_yaw = current_yaw
            self.previous_pitch = current_pitch
            
            return {
                'turn_detected': False,
                'direction': None,
                'confidence': 0.0
            }
            
        except Exception as e:
            print(f"Error in head turn detection: {e}")
            return {
                'turn_detected': False,
                'direction': None,
                'confidence': 0.0
            }
    
    def _determine_direction(self, current_yaw, current_pitch, baseline_yaw, baseline_pitch):
        """Determine the direction of head turn"""
        yaw_diff = current_yaw - baseline_yaw
        pitch_diff = current_pitch - baseline_pitch
        
        # Prioritize the larger movement
        if abs(yaw_diff) > abs(pitch_diff):
            return 'left' if yaw_diff < 0 else 'right'
        else:
            return 'towards' if pitch_diff > 0 else 'away'


@ml_bp.route('/ws/analyze_ml')
def handle_ml_analysis_ws():
    """WebSocket endpoint for real-time ML head turn analysis"""
    ws = request.environ.get('wsgi.websocket')
    if not ws:
        abort(400, 'Expected WebSocket request')
    
    # Initialize ML models
    pose_analyzer = MLPoseAnalyzer()
    head_turn_detector = HeadTurnDetector()
    
    print("ML WebSocket connection established")
    
    try:
        while True:
            message = ws.receive()
            if message is None:
                break
            
            try:
                data = json.loads(message)
                
                if data.get('task') == 'name_response_ml':
                    # Process image with ML
                    image_data = data['image'].split(',')[1]
                    image_bytes = base64.b64decode(image_data)
                    np_arr = np.frombuffer(image_bytes, np.uint8)
                    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    
                    if image is None:
                        print("Failed to decode image")
                        continue
                    
                    # ML Analysis Pipeline
                    pose_results = pose_analyzer.analyze_pose(image)
                    head_turn_results = head_turn_detector.detect_head_turn(
                        pose_results, 
                        data.get('name_call_active', False)
                    )
                    
                    # Send ML results back to frontend
                    response = {
                        'head_pose_detected': pose_results['pose_detected'],
                        'head_turn_detected': head_turn_results['turn_detected'],
                        'turn_direction': head_turn_results['direction'],
                        'turn_confidence': head_turn_results['confidence'],
                        'timestamp': time.time()
                    }
                    
                    ws.send(json.dumps(response))
                    
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
                ws.send(json.dumps({'error': 'Invalid JSON'}))
            except Exception as e:
                print(f"ML WebSocket processing error: {e}")
                ws.send(json.dumps({'error': str(e)}))
    
    except Exception as e:
        print(f"ML WebSocket error: {e}")
    finally:
        print("ML WebSocket connection closed")
    
    return ''


# Initialize sock with app in your main Flask app file
def init_ml_routes(app):
    """Initialize ML routes with Flask app"""
    sock.init_app(app)
    app.register_blueprint(ml_bp, url_prefix='/api/ml')
    print("ML routes initialized")