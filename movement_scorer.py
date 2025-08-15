import cv2
import mediapipe as mp
import numpy as np
from collections import deque

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

class MovementAnalyzer:
    def __init__(self):
        self.angle_history = deque(maxlen=30)  # Track last 30 frames
        self.rep_count = 0
        self.movement_phase = "down"  # "up" or "down"
        self.quality_scores = []
        self.frames_since_last_rep = 0
        self.last_peak_angle = 0
        
    def calculate_angle(self, a, b, c):
        """Calculate angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def analyze_movement_quality(self, landmarks):
        """Comprehensive movement analysis"""
        # Get key points
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                      landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
        right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                      landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
        
        # Calculate angles
        left_elbow_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_elbow_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
        
        # Add to history
        avg_angle = (left_elbow_angle + right_elbow_angle) / 2
        self.angle_history.append(avg_angle)
        
        # Movement quality metrics
        quality_score = 100
        feedback = []
        
        # 1. Symmetry check (left vs right arm)
        symmetry_diff = abs(left_elbow_angle - right_elbow_angle)
        if symmetry_diff > 20:
            quality_score -= 25
            feedback.append("Uneven arm movement")
        
        # 2. Range of motion check
        if len(self.angle_history) >= 10:
            angle_range = max(self.angle_history) - min(self.angle_history)
            if angle_range < 60:
                quality_score -= 20
                feedback.append("Limited range of motion")
        
        # 3. Movement smoothness
        if len(self.angle_history) >= 5:
            recent_angles = list(self.angle_history)[-5:]
            angle_changes = [abs(recent_angles[i] - recent_angles[i-1]) for i in range(1, len(recent_angles))]
            avg_change = np.mean(angle_changes)
            
            if avg_change > 15:
                quality_score -= 15
                feedback.append("Jerky movement")
        
        # 4. Simple rep counting based on angle changes
        if len(self.angle_history) >= 5:
            current_angle = self.angle_history[-1]
            
            # Simple peak/valley detection
            if len(self.angle_history) >= 8:
                last_8_angles = list(self.angle_history)[-8:]
                
                # Check if current angle is a local maximum
                is_peak = all(current_angle >= angle for angle in last_8_angles[:-1])
                # Check if current angle is a local minimum  
                is_valley = all(current_angle <= angle for angle in last_8_angles[:-1])
                
                if is_peak and self.movement_phase != "peak":
                    self.movement_phase = "peak"
                    self.last_peak_angle = current_angle
                    print(f"Peak: {current_angle:.1f}°")
                    
                elif is_valley and self.movement_phase == "peak":
                    range_motion = self.last_peak_angle - current_angle
                    if range_motion > 20:  # Minimum range
                        self.rep_count += 1
                        self.quality_scores.append(quality_score)
                        print(f"REP #{self.rep_count} completed - Range: {range_motion:.1f}°")
                    self.movement_phase = "valley"
        
        # 5. Overall consistency rating
        if len(self.quality_scores) >= 3:
            score_consistency = np.std(self.quality_scores[-3:])
            if score_consistency > 15:
                feedback.append("Inconsistent form between reps")
        
        return {
            'left_angle': left_elbow_angle,
            'right_angle': right_elbow_angle,
            'quality_score': max(0, quality_score),
            'feedback': feedback,
            'rep_count': self.rep_count,
            'movement_phase': self.movement_phase,
            'avg_quality': np.mean(self.quality_scores) if self.quality_scores else 0
        }

# Initialize analyzer
analyzer = MovementAnalyzer()

print("Loading video...")
cap = cv2.VideoCapture('/Users/daleconaghan/Downloads/Computer vision/Seated Dumbbell Shoulder Press Correct Movement Path.mp4')

if not cap.isOpened():
    print("Error: Could not open video file")
    exit()

print("Analyzing movement quality...")

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    if results.pose_landmarks:
        # Draw pose landmarks
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        # Analyze movement
        landmarks = results.pose_landmarks.landmark
        analysis = analyzer.analyze_movement_quality(landmarks)
        
        # Display comprehensive results
        cv2.putText(frame, f'Quality Score: {int(analysis["quality_score"])}%', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 
                   (0, 255, 0) if analysis["quality_score"] > 80 else 
                   (0, 165, 255) if analysis["quality_score"] > 60 else (0, 0, 255), 2)
        
        cv2.putText(frame, f'Reps: {analysis["rep_count"]}', 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f'Phase: {analysis["movement_phase"].upper()}', 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        if analysis["avg_quality"] > 0:
            cv2.putText(frame, f'Avg Quality: {int(analysis["avg_quality"])}%', 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display feedback
        for i, msg in enumerate(analysis["feedback"]):
            cv2.putText(frame, msg, (10, 160 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Angle display
        cv2.putText(frame, f'L: {int(analysis["left_angle"])}° R: {int(analysis["right_angle"])}°', 
                   (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow('Advanced Movement Analysis', frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Final summary
print(f"\nMovement Analysis Complete!")
print(f"Total Reps: {analyzer.rep_count}")
if analyzer.quality_scores:
    print(f"Average Quality: {np.mean(analyzer.quality_scores):.1f}%")
    print(f"Best Rep: {max(analyzer.quality_scores):.1f}%")
    print(f"Worst Rep: {min(analyzer.quality_scores):.1f}%")
    print(f"Consistency: {100-np.std(analyzer.quality_scores):.1f}%")