import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import os
import time
from collections import deque

class HandGestureRecognizer:
    def __init__(self):
        """Initialize MediaPipe Hands and OpenCV capture."""
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize the Hands model with two-hand support
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Initialize Face Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # 0 for short-range (within 2 meters), 1 for full-range
            min_detection_confidence=0.7
        )
        
        # Initialize Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # Includes iris landmarks
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Get assets directory
        self.assets_dir = Path(__file__).parent / "assets"
        
        # Store current gestures for both hands
        self.left_gesture = "none"
        self.right_gesture = "none"
        
        # Store hand landmarks for both hands
        self.left_landmarks = None
        self.right_landmarks = None
        
        # Track quit warning state
        self.quit_warning_start_time = None
        
        # Track hand positions for wave detection
        self.left_hand_positions = deque(maxlen=15)  # Store last 15 frames (~0.5 seconds)
        self.right_hand_positions = deque(maxlen=15)
        self.wave_detected_left = False
        self.wave_detected_right = False
        self.wave_display_time_left = None
        self.wave_display_time_right = None
        
        # Face tracking data
        self.face_detected = False
        self.face_landmarks = None
        self.iris_landmarks = None
        
        # Eye closure tracking
        self.eyes_closed = False
        self.eyes_closed_start_time = None
        self.EYE_CLOSURE_THRESHOLD = 0.2  # Threshold for EAR (Eye Aspect Ratio)
        
    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points."""
        radians = np.arctan2(point3[1] - point2[1], point3[0] - point2[0]) - \
                  np.arctan2(point1[1] - point2[1], point1[0] - point2[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def is_finger_extended(self, landmarks, finger_tip_id, finger_pip_id, finger_mcp_id):
        """Check if a finger is extended based on landmark positions."""
        tip = landmarks[finger_tip_id]
        pip = landmarks[finger_pip_id]
        mcp = landmarks[finger_mcp_id]
        
        # Check if tip is above pip (extended)
        return tip.y < pip.y
    
    def is_thumb_extended(self, landmarks):
        """Check if thumb is extended (uses different logic)."""
        thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
        thumb_ip = landmarks[self.mp_hands.HandLandmark.THUMB_IP]
        thumb_mcp = landmarks[self.mp_hands.HandLandmark.THUMB_MCP]
        
        # For thumb, check if tip is to the right/left of IP
        return abs(thumb_tip.x - thumb_ip.x) > abs(thumb_ip.x - thumb_mcp.x)
    
    def calculate_eye_aspect_ratio(self, eye_landmarks):
        """Calculate Eye Aspect Ratio (EAR) to detect eye closure.
        
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        where p1-p6 are the eye landmarks in clockwise order starting from the left corner.
        """
        # Calculate vertical distances
        vertical_1 = np.sqrt((eye_landmarks[1][0] - eye_landmarks[5][0])**2 + 
                            (eye_landmarks[1][1] - eye_landmarks[5][1])**2)
        vertical_2 = np.sqrt((eye_landmarks[2][0] - eye_landmarks[4][0])**2 + 
                            (eye_landmarks[2][1] - eye_landmarks[4][1])**2)
        
        # Calculate horizontal distance
        horizontal = np.sqrt((eye_landmarks[0][0] - eye_landmarks[3][0])**2 + 
                            (eye_landmarks[0][1] - eye_landmarks[3][1])**2)
        
        # Avoid division by zero
        if horizontal == 0:
            return 1.0
        
        # Calculate EAR
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def check_eyes_closed(self, face_landmarks):
        """Check if eyes are closed based on Eye Aspect Ratio."""
        if face_landmarks is None:
            return False
        
        # MediaPipe Face Mesh landmark indices for eyes
        # Left eye indices: [33, 160, 158, 133, 153, 144]
        # Right eye indices: [362, 385, 387, 263, 373, 380]
        left_eye_indices = [33, 160, 158, 133, 153, 144]
        right_eye_indices = [362, 385, 387, 263, 373, 380]
        
        # Extract landmark coordinates
        left_eye_points = []
        right_eye_points = []
        
        for idx in left_eye_indices:
            landmark = face_landmarks.landmark[idx]
            left_eye_points.append([landmark.x, landmark.y])
        
        for idx in right_eye_indices:
            landmark = face_landmarks.landmark[idx]
            right_eye_points.append([landmark.x, landmark.y])
        
        # Calculate EAR for both eyes
        left_ear = self.calculate_eye_aspect_ratio(left_eye_points)
        right_ear = self.calculate_eye_aspect_ratio(right_eye_points)
        
        # Average EAR
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Eyes are closed if EAR is below threshold
        return avg_ear < self.EYE_CLOSURE_THRESHOLD
    
    def recognize_gesture(self, hand_landmarks):
        """Recognize the hand gesture based on landmarks."""
        landmarks = hand_landmarks.landmark
        
        # Check each finger
        thumb_extended = self.is_thumb_extended(landmarks)
        index_extended = self.is_finger_extended(
            landmarks,
            self.mp_hands.HandLandmark.INDEX_FINGER_TIP,
            self.mp_hands.HandLandmark.INDEX_FINGER_PIP,
            self.mp_hands.HandLandmark.INDEX_FINGER_MCP
        )
        middle_extended = self.is_finger_extended(
            landmarks,
            self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            self.mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
            self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP
        )
        ring_extended = self.is_finger_extended(
            landmarks,
            self.mp_hands.HandLandmark.RING_FINGER_TIP,
            self.mp_hands.HandLandmark.RING_FINGER_PIP,
            self.mp_hands.HandLandmark.RING_FINGER_MCP
        )
        pinky_extended = self.is_finger_extended(
            landmarks,
            self.mp_hands.HandLandmark.PINKY_TIP,
            self.mp_hands.HandLandmark.PINKY_PIP,
            self.mp_hands.HandLandmark.PINKY_MCP
        )
        
        # Count extended fingers
        extended_fingers = [thumb_extended, index_extended, middle_extended, 
                           ring_extended, pinky_extended]
        num_extended = sum(extended_fingers)
        
        # Recognize specific gestures
        # Pointer finger: only index extended
        if index_extended and not thumb_extended and not middle_extended and not ring_extended and not pinky_extended:
            return "pointer"
        
        # Peace sign: index and middle extended
        if index_extended and middle_extended and not ring_extended and not pinky_extended:
            return "peace"
        
        # Fist: no fingers extended
        if num_extended == 0:
            return "fist"
        
        # Open palm: all fingers extended
        if num_extended >= 4:
            return "open_palm"
        
        # Rock on / Devil horns: index and pinky extended
        if index_extended and pinky_extended and not middle_extended and not ring_extended:
            return "rock_on"
        
        # OK sign: thumb and index forming circle
        thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
        index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        distance = np.sqrt((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)
        
        if distance < 0.05 and middle_extended and ring_extended and pinky_extended:
            return "ok"
        
        return "unknown"
    
    def detect_wave(self, hand_positions):
        """Detect waving motion based on hand position history."""
        if len(hand_positions) < 10:
            return False
        
        # Extract x-coordinates
        x_positions = [pos for pos in hand_positions]
        
        # Count direction changes (left-right-left or right-left-right)
        direction_changes = 0
        for i in range(1, len(x_positions) - 1):
            # Check if direction changed
            if (x_positions[i] > x_positions[i-1] and x_positions[i] > x_positions[i+1]) or \
               (x_positions[i] < x_positions[i-1] and x_positions[i] < x_positions[i+1]):
                direction_changes += 1
        
        # Calculate movement range
        movement_range = max(x_positions) - min(x_positions)
        
        # Wave detected if: at least 2 direction changes and significant horizontal movement
        return direction_changes >= 2 and movement_range > 0.15
    
    def check_timeout_gesture(self):
        """Check if both hands form a T-shape (perpendicular angle) for timeout gesture.
        
        The timeout gesture is formed when:
        - One hand is horizontal (the top of the T)
        - One hand is vertical (the stem of the T)
        - Both hands should have open palms or flat hands
        - The hands should intersect or be close to forming a T
        """
        if self.left_landmarks is None or self.right_landmarks is None:
            return False
        
        # Check if both hands have open palms or flat configuration
        if self.left_gesture not in ["open_palm", "fist"] or self.right_gesture not in ["open_palm", "fist"]:
            return False
        
        # Get key landmarks for both hands
        left_wrist = self.left_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
        left_middle_tip = self.left_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        left_middle_mcp = self.left_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        
        right_wrist = self.right_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
        right_middle_tip = self.right_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        right_middle_mcp = self.right_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        
        # Calculate hand orientation vectors (from wrist through middle of palm to fingers)
        left_vector = np.array([left_middle_tip.x - left_wrist.x, left_middle_tip.y - left_wrist.y])
        right_vector = np.array([right_middle_tip.x - right_wrist.x, right_middle_tip.y - right_wrist.y])
        
        # Normalize vectors
        left_norm = np.linalg.norm(left_vector)
        right_norm = np.linalg.norm(right_vector)
        
        if left_norm == 0 or right_norm == 0:
            return False
        
        left_vector = left_vector / left_norm
        right_vector = right_vector / right_norm
        
        # Calculate dot product to determine angle between hands
        dot_product = np.dot(left_vector, right_vector)
        
        # Calculate angle in degrees
        angle = np.arccos(np.clip(dot_product, -1.0, 1.0)) * 180.0 / np.pi
        
        # Check if hands are perpendicular (close to 90 degrees)
        # Allow tolerance of ±25 degrees for more flexible detection
        is_perpendicular = 65 <= angle <= 115
        
        if not is_perpendicular:
            return False
        
        # Determine which hand is horizontal and which is vertical
        # Horizontal hand: larger absolute x-component than y-component
        # Vertical hand: larger absolute y-component than x-component
        left_horizontal = abs(left_vector[0]) > abs(left_vector[1])
        right_horizontal = abs(right_vector[0]) > abs(right_vector[1])
        
        # For a proper T, one hand should be horizontal and one vertical
        one_horizontal_one_vertical = left_horizontal != right_horizontal
        
        # Check if hands are close enough to form a T intersection
        # Calculate distance between the two wrists or center points
        hands_distance = np.sqrt((left_wrist.x - right_wrist.x)**2 + (left_wrist.y - right_wrist.y)**2)
        
        # Also check distance between middle MCPs for better T detection
        mcp_distance = np.sqrt((left_middle_mcp.x - right_middle_mcp.x)**2 + (left_middle_mcp.y - right_middle_mcp.y)**2)
        
        # Hands should overlap or be very close (within reasonable distance)
        hands_close = hands_distance < 0.4 or mcp_distance < 0.3
        
        return is_perpendicular and one_horizontal_one_vertical and hands_close
    
    def load_gesture_image(self, gesture_name):
        """Load the corresponding gesture image from assets."""
        image_path = self.assets_dir / f"{gesture_name}.png"
        
        if image_path.exists():
            return cv2.imread(str(image_path))
        return None
    
    def overlay_image(self, background, overlay, position, size=(200, 200)):
        """Overlay an image on the background at the specified position."""
        if overlay is None:
            return background
        
        # Resize overlay image
        overlay_resized = cv2.resize(overlay, size)
        
        x, y = position
        h, w = overlay_resized.shape[:2]
        
        # Ensure overlay fits within background
        if x + w > background.shape[1]:
            w = background.shape[1] - x
        if y + h > background.shape[0]:
            h = background.shape[0] - y
        
        if w <= 0 or h <= 0:
            return background
        
        overlay_resized = overlay_resized[:h, :w]
        
        # Check if overlay has alpha channel
        if overlay_resized.shape[2] == 4:
            # Split the overlay into BGR and alpha channels
            overlay_bgr = overlay_resized[:, :, :3]
            overlay_alpha = overlay_resized[:, :, 3:] / 255.0
            
            # Blend the images
            background_region = background[y:y+h, x:x+w]
            blended = overlay_bgr * overlay_alpha + background_region * (1 - overlay_alpha)
            background[y:y+h, x:x+w] = blended.astype(np.uint8)
        else:
            # No alpha channel, just overlay directly
            background[y:y+h, x:x+w] = overlay_resized
        
        return background
    
    def run(self):
        """Main loop to capture video and recognize gestures."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot access webcam")
            return
        
        print("Hand Gesture Recognizer Started!")
        print("Two-hand detection enabled!")
        print("Press 'q' to quit")
        print("\nSupported gestures:")
        print("- Pointer Finger")
        print("- Peace Sign (Victory)")
        print("- Open Palm")
        print("- Fist")
        print("- Rock On (🤘)")
        print("- OK Sign")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Flip the frame horizontally for a mirror view
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame for hands
            results = self.hands.process(rgb_frame)
            
            # Process the frame for face detection
            face_detection_results = self.face_detection.process(rgb_frame)
            
            # Process the frame for face mesh (includes iris tracking)
            face_mesh_results = self.face_mesh.process(rgb_frame)
            
            # Draw hand landmarks and recognize gesture
            if results.multi_hand_landmarks and results.multi_handedness:
                # Reset gestures and landmarks
                self.left_gesture = "none"
                self.right_gesture = "none"
                self.left_landmarks = None
                self.right_landmarks = None
                
                # Process each detected hand
                for idx, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Recognize gesture
                    gesture = self.recognize_gesture(hand_landmarks)
                    
                    # Determine which hand (Left or Right)
                    hand_label = handedness.classification[0].label
                    
                    # Store gesture and landmarks based on hand
                    if hand_label == "Left":
                        self.left_gesture = gesture
                        self.left_landmarks = hand_landmarks
                        # Track hand position (wrist x-coordinate)
                        wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
                        self.left_hand_positions.append(wrist.x)
                    else:
                        self.right_gesture = gesture
                        self.right_landmarks = hand_landmarks
                        # Track hand position (wrist x-coordinate)
                        wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
                        self.right_hand_positions.append(wrist.x)
                    
                    # Load and overlay corresponding image
                    gesture_image = self.load_gesture_image(gesture)
                    if gesture_image is not None:
                        # Position images side by side based on hand
                        if hand_label == "Left":
                            frame = self.overlay_image(frame, gesture_image, (10, 10))
                        else:
                            frame = self.overlay_image(frame, gesture_image, (220, 10))
            else:
                self.left_gesture = "none"
                self.right_gesture = "none"
                self.left_landmarks = None
                self.right_landmarks = None
                self.left_hand_positions.clear()
                self.right_hand_positions.clear()
            
            # Check for wave gesture
            if self.detect_wave(self.left_hand_positions) and self.left_gesture == "open_palm":
                if not self.wave_detected_left:
                    self.wave_detected_left = True
                    self.wave_display_time_left = time.time()
            else:
                self.wave_detected_left = False
            
            if self.detect_wave(self.right_hand_positions) and self.right_gesture == "open_palm":
                if not self.wave_detected_right:
                    self.wave_detected_right = True
                    self.wave_display_time_right = time.time()
            else:
                self.wave_detected_right = False
            
            # Display "Hi!" if wave was recently detected (show for 2 seconds)
            if (self.wave_display_time_left and (time.time() - self.wave_display_time_left < 2.0)) or \
               (self.wave_display_time_right and (time.time() - self.wave_display_time_right < 2.0)):
                banner_text = "Hi!"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 2.0
                thickness = 4
                (tw, th), baseline = cv2.getTextSize(banner_text, font, scale, thickness)
                x = max(10, (frame.shape[1] - tw) // 2)
                y = 60
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 255, 255), thickness, cv2.LINE_AA)
            
            # Check for special two-hand gestures
            # If both hands show open palm, display "absolute cinema" prominently
            if self.left_gesture == "open_palm" and self.right_gesture == "open_palm":
                banner_text = "absolute cinema"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 1.4
                thickness = 3
                # Determine centered position near the top
                (tw, th), baseline = cv2.getTextSize(banner_text, font, scale, thickness)
                x = max(10, (frame.shape[1] - tw) // 2)
                y = 60
                # Outline for readability
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(frame, banner_text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            
            # If both hands show fist, display "grr" prominently
            if self.left_gesture == "fist" and self.right_gesture == "fist":
                banner_text = "grr"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 1.4
                thickness = 3
                # Determine centered position near the top
                (tw, th), baseline = cv2.getTextSize(banner_text, font, scale, thickness)
                x = max(10, (frame.shape[1] - tw) // 2)
                y = 60
                # Outline for readability
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(frame, banner_text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            
            # If both hands show peace sign, start quit warning countdown
            if self.left_gesture == "peace" and self.right_gesture == "peace":
                if self.quit_warning_start_time is None:
                    self.quit_warning_start_time = time.time()
                
                elapsed = time.time() - self.quit_warning_start_time
                
                # Display "quitting" warning prominently
                banner_text = "quitting"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 2.0
                thickness = 4
                # Determine centered position
                (tw, th), baseline = cv2.getTextSize(banner_text, font, scale, thickness)
                x = max(10, (frame.shape[1] - tw) // 2)
                y = frame.shape[0] // 2
                # Outline for readability
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 0, 255), thickness, cv2.LINE_AA)
                
                # After 1 second, exit
                if elapsed >= 1.0:
                    print("\nTwo peace signs detected - Exiting...")
                    break
            else:
                # Reset quit warning if gesture changes
                self.quit_warning_start_time = None
            
            # Check if hands form T-shape (timeout gesture)
            if self.check_timeout_gesture():
                banner_text = "timeout"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 1.4
                thickness = 3
                # Determine centered position near the top
                (tw, th), baseline = cv2.getTextSize(banner_text, font, scale, thickness)
                x = max(10, (frame.shape[1] - tw) // 2)
                y = 60
                # Outline for readability
                cv2.putText(frame, banner_text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(frame, banner_text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            
            # Track face detection
            if face_detection_results.detections:
                self.face_detected = True
                for detection in face_detection_results.detections:
                    # Draw bounding box for face detection
                    self.mp_drawing.draw_detection(frame, detection)
            else:
                self.face_detected = False
            
            # Track face mesh and iris
            if face_mesh_results.multi_face_landmarks:
                self.face_landmarks = face_mesh_results.multi_face_landmarks[0]
                # Draw face mesh
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=self.face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                # Draw contours
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=self.face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
                )
                # Draw iris landmarks
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=self.face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )
                
                # Check for eye closure
                self.eyes_closed = self.check_eyes_closed(self.face_landmarks)
                if self.eyes_closed:
                    if self.eyes_closed_start_time is None:
                        self.eyes_closed_start_time = time.time()
                else:
                    self.eyes_closed_start_time = None
            else:
                self.face_landmarks = None
                self.eyes_closed = False
                self.eyes_closed_start_time = None
            
            # Display "zzz" if eyes have been closed for at least 0.5 seconds
            if self.eyes_closed and self.eyes_closed_start_time and \
               (time.time() - self.eyes_closed_start_time >= 0.5):
                # Draw "zzz" text with increasing z's
                zzz_text = "zzz"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 2.0
                thickness = 4
                
                # Position near top center
                (tw, th), baseline = cv2.getTextSize(zzz_text, font, scale, thickness)
                x = max(10, (frame.shape[1] - tw) // 2)
                y = 100
                
                # Draw with outline for readability
                cv2.putText(frame, zzz_text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(frame, zzz_text, (x, y), font, scale, (100, 100, 255), thickness, cv2.LINE_AA)
            
            # Display current gesture text for both hands
            cv2.putText(frame, f"Left: {self.left_gesture.replace('_', ' ').title()}", 
                       (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Right: {self.right_gesture.replace('_', ' ').title()}", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Show the frame
            cv2.imshow('Hand Gesture Recognizer', frame)
            
            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        self.face_detection.close()
        self.face_mesh.close()

def main():
    recognizer = HandGestureRecognizer()
    recognizer.run()

if __name__ == "__main__":
    main()
