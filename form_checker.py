import cv2
import mediapipe as mp
import numpy as np
import math

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

def check_shoulder_press_form(landmarks):
    """Analyze shoulder press form"""
    # Get coordinates
    left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
    left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
    left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
    
    # Calculate elbow angle
    elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
    
    # Form analysis
    form_score = 100
    feedback = []
    
    # Check elbow position (should be 90-170 degrees)
    if elbow_angle < 90:
        form_score -= 30
        feedback.append("Elbows too close to body")
    elif elbow_angle > 170:
        form_score -= 20
        feedback.append("Arms too straight")
    
    return elbow_angle, form_score, feedback

print("Loading video...")
cap = cv2.VideoCapture('/Users/daleconaghan/Downloads/Computer vision/Seated Dumbbell Shoulder Press Correct Movement Path.mp4')

if not cap.isOpened():
    print("Error: Could not open video file")
    exit()

print("Video loaded! Analyzing form...")

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    if results.pose_landmarks:
        # Draw pose landmarks
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        # Analyze form
        landmarks = results.pose_landmarks.landmark
        elbow_angle, form_score, feedback = check_shoulder_press_form(landmarks)
        
        # Display results
        cv2.putText(frame, f'Elbow Angle: {int(elbow_angle)}°', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Form Score: {int(form_score)}%', 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if form_score > 80 else (0, 165, 255), 2)
        
        # Display feedback
        for i, msg in enumerate(feedback):
            cv2.putText(frame, msg, (10, 90 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    cv2.imshow('Exercise Form Checker', frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Analysis complete!")