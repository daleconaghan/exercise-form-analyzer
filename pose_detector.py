import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

print("Loading video...")
cap = cv2.VideoCapture('/Users/daleconaghan/Downloads/Computer vision/Seated Dumbbell Shoulder Press Correct Movement Path.mp4')

if not cap.isOpened():
    print("Error: Could not open video file")
    exit()

print("Video loaded successfully! Press 'q' to quit")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("End of video or could not read frame")
        break
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        print("Pose detected!")
    
    cv2.imshow('Pose Detection', frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):  # Slower playback
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")