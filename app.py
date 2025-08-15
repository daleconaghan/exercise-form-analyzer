import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import tempfile
import os

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

class MovementAnalyzer:
    def __init__(self):
        self.angle_history = deque(maxlen=30)
        self.rep_count = 0
        self.movement_phase = "down"
        self.quality_scores = []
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
        
        # 1. Symmetry check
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
        
        # 4. Rep counting
        if len(self.angle_history) >= 8:
            current_angle = self.angle_history[-1]
            last_8_angles = list(self.angle_history)[-8:]
            
            # Peak detection
            is_peak = all(current_angle >= angle for angle in last_8_angles[:-1])
            is_valley = all(current_angle <= angle for angle in last_8_angles[:-1])
            
            if is_peak and self.movement_phase != "peak":
                self.movement_phase = "peak"
                self.last_peak_angle = current_angle
                
            elif is_valley and self.movement_phase == "peak":
                range_motion = self.last_peak_angle - current_angle
                if range_motion > 20:
                    self.rep_count += 1
                    self.quality_scores.append(quality_score)
                self.movement_phase = "valley"
        
        return {
            'left_angle': left_elbow_angle,
            'right_angle': right_elbow_angle,
            'quality_score': max(0, quality_score),
            'feedback': feedback,
            'rep_count': self.rep_count,
            'avg_quality': np.mean(self.quality_scores) if self.quality_scores else 0
        }

def analyze_video(video_file):
    """Analyze uploaded video and return results"""
    # Save uploaded file temporarily
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    
    analyzer = MovementAnalyzer()
    cap = cv2.VideoCapture(tfile.name)
    
    results = []
    frame_count = 0
    
    # Create progress bar
    progress_bar = st.progress(0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        progress_bar.progress(frame_count / total_frames)
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_results = pose.process(rgb_frame)
        
        if pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks.landmark
            analysis = analyzer.analyze_movement_quality(landmarks)
            results.append(analysis)
    
    cap.release()
    os.unlink(tfile.name)  # Clean up temp file
    
    return results, analyzer

# Streamlit UI
st.set_page_config(page_title="Exercise Form Analyzer", page_icon="💪", layout="wide")

st.title("🏋️‍♂️ Exercise Form Analyzer")
st.subheader("AI-Powered Movement Analysis for Perfect Form")

# Sidebar
st.sidebar.header("Upload Video")
uploaded_file = st.sidebar.file_uploader("Choose a workout video", type=['mp4', 'avi', 'mov'])

if uploaded_file is not None:
    st.sidebar.success("Video uploaded successfully!")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📊 Analysis Results")
        
        with st.spinner("Analyzing your movement..."):
            results, analyzer = analyze_video(uploaded_file)
        
        if results:
            # Summary metrics
            final_results = results[-1]
            
            # Create metrics display
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.metric("Total Reps", final_results['rep_count'])
            
            with metric_col2:
                avg_quality = final_results['avg_quality']
                st.metric("Average Quality", f"{avg_quality:.1f}%")
            
            with metric_col3:
                if analyzer.quality_scores:
                    best_rep = max(analyzer.quality_scores)
                    st.metric("Best Rep", f"{best_rep:.1f}%")
                else:
                    st.metric("Best Rep", "N/A")
            
            with metric_col4:
                if len(analyzer.quality_scores) > 1:
                    consistency = 100 - np.std(analyzer.quality_scores)
                    st.metric("Consistency", f"{consistency:.1f}%")
                else:
                    st.metric("Consistency", "N/A")
            
            # Quality over time chart
            if len(analyzer.quality_scores) > 1:
                st.header("📈 Quality Progression")
                quality_data = {
                    'Rep': list(range(1, len(analyzer.quality_scores) + 1)),
                    'Quality Score': analyzer.quality_scores
                }
                st.line_chart(quality_data, x='Rep', y='Quality Score')
            
            # Feedback section
            if final_results['feedback']:
                st.header("⚠️ Form Feedback")
                for feedback in final_results['feedback']:
                    st.warning(feedback)
            else:
                st.success("✅ Excellent form! No issues detected.")
        
        else:
            st.error("No pose detected in video. Please ensure the person is clearly visible.")
    
    with col2:
        st.header("📋 Report Summary")
        
        if results:
            # Generate detailed report
            st.write("**Movement Analysis Report**")
            st.write(f"- **Total Repetitions:** {final_results['rep_count']}")
            st.write(f"- **Average Quality:** {final_results['avg_quality']:.1f}%")
            
            if analyzer.quality_scores:
                st.write(f"- **Best Performance:** {max(analyzer.quality_scores):.1f}%")
                st.write(f"- **Worst Performance:** {min(analyzer.quality_scores):.1f}%")
                
                if len(analyzer.quality_scores) > 1:
                    consistency = 100 - np.std(analyzer.quality_scores)
                    st.write(f"- **Consistency Score:** {consistency:.1f}%")
            
            # Recommendations
            st.write("**Recommendations:**")
            if final_results['avg_quality'] > 80:
                st.write("- Excellent form! Keep up the great work.")
            elif final_results['avg_quality'] > 60:
                st.write("- Good form with room for improvement.")
                st.write("- Focus on consistency between reps.")
            else:
                st.write("- Form needs attention.")
                st.write("- Consider reducing weight to focus on technique.")
                st.write("- Work with a trainer to improve movement pattern.")

else:
    # Landing page
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        ## 🎯 Features
        
        ✅ **Real-time pose detection**  
        ✅ **Movement quality scoring**  
        ✅ **Automatic rep counting**  
        ✅ **Symmetry analysis**  
        ✅ **Form feedback**  
        ✅ **Performance consistency tracking**  
        
        ## 🚀 How it works
        
        1. **Upload** your workout video
        2. **AI analyzes** your movement patterns
        3. **Get detailed** form feedback and scores
        4. **Improve** your technique with data-driven insights
        
        ---
        
        *Built with computer vision and sports science principles*
        """)

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** For best results, ensure good lighting and the full body is visible in the video.")