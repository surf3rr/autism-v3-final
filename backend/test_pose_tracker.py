import cv2
import numpy as np
import os
from pose_tracker import PoseTracker

def test_pose_tracker():
    print("Testing PoseTracker...")
    
    # Initialize tracker
    tracker = PoseTracker()
    print("✓ PoseTracker initialized")
    
    # Create dummy image (black frame)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # Process frame
    result = tracker.process_frame(img)
    print("✓ Frame processed")
    
    # Check result structure
    if result is None:
        print("! Result is None (Expected if no pose detected, but function should return dict with pose_detected=False)")
    elif not result["pose_detected"]:
        print("✓ Result returned pose_detected=False (Expected for blank image)")
        if "annotated_image" in result and result["annotated_image"] is not None:
             print("✓ Annotated image returned even when no pose detected")
        else:
             print("! Annotated image MISSING when no pose detected")
    else:
        print("! Unexpected pose detection on blank image")

    # Verify CSV creation
    csv_file = tracker.csv_file
    if os.path.exists(csv_file):
        print(f"✓ CSV file created: {csv_file}")
        # Clean up
        os.remove(csv_file)
        print("✓ CSV file cleaned up")
    else:
        print(f"! CSV file NOT found: {csv_file}")

    # Test with mock landmarks (Manually injecting to test logic if possible, 
    # but since process_frame relies on MediaPipe which needs a real image with a person, 
    # we can't easily mock internal MediaPipe results without mocking the library.
    # However, we can check if the class attributes are set correctly.)
    
    print("\nChecking Class Attributes:")
    print(f"✓ Movement Threshold: {tracker.movement_threshold}")
    print(f"✓ Landmarks Count: {len(tracker.BODY_LANDMARKS)}")
    print(f"✓ Flipped Labels Count: {len(tracker.FLIPPED_LABELS)}")
    
    # Verify Flipped Labels mapping
    if tracker.FLIPPED_LABELS["LEFT_SHOULDER"] == "RIGHT_SHOULDER":
        print("✓ Flipped Labels Logic Correct (LEFT -> RIGHT)")
    else:
        print("! Flipped Labels Logic Incorrect")

if __name__ == "__main__":
    test_pose_tracker()
