# 🏋️‍♂️ Exercise Form Analyzer

AI-powered exercise form analysis using computer vision and sports science principles.

![Demo](https://img.shields.io/badge/Status-Live%20Demo-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-MediaPipe-orange)

## 🎯 Features

- **Real-time pose detection** using MediaPipe
- **Movement quality scoring** with biomechanical analysis
- **Automatic rep counting** with range of motion validation
- **Symmetry analysis** (left vs right limb comparison)
- **Professional web interface** built with Streamlit
- **Performance analytics** and consistency tracking
- **Form feedback** and improvement recommendations

## 🚀 Live Demo

Run the web application locally:

```bash
pip install streamlit opencv-python mediapipe numpy
streamlit run app.py
```

Then upload a workout video to get instant form analysis!

## 📊 What It Analyzes

### Movement Quality Metrics
- **Elbow angle tracking** throughout full range of motion
- **Movement smoothness** detection (identifies jerky movements)
- **Range of motion** assessment
- **Inter-limb symmetry** analysis
- **Rep-to-rep consistency** scoring

### Exercise Support
Currently optimized for:
- ✅ Shoulder Press / Overhead Press
- ✅ Dumbbell Press variations
- 🔄 *More exercises coming soon*

## 🛠️ Technical Stack

- **Computer Vision**: MediaPipe pose estimation
- **Backend**: Python, OpenCV, NumPy
- **Frontend**: Streamlit web framework
- **Analytics**: Real-time movement analysis algorithms
- **Sports Science**: Biomechanical angle calculations

## 📱 Interface Preview

The web app provides:
- **Upload interface** for workout videos
- **Real-time analysis** with progress tracking
- **Metrics dashboard** showing reps, quality scores, consistency
- **Performance charts** tracking quality over time
- **Detailed feedback** with specific form recommendations

## 🏃‍♂️ Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/daleconaghan/exercise-form-analyzer.git
   cd exercise-form-analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install streamlit opencv-python mediapipe numpy
   ```

3. **Run the web app**
   ```bash
   streamlit run app.py
   ```

4. **Upload a video** and get instant form analysis!

## 📈 Sample Results

**Typical Analysis Output:**
- Total Reps: 8
- Average Quality: 85.6%
- Best Rep: 100.0%
- Consistency: 84.9%
- Feedback: "Excellent form! No issues detected."

## 🧠 How It Works

1. **Pose Detection**: MediaPipe identifies 33 body landmarks
2. **Angle Calculation**: Computes joint angles using vector mathematics
3. **Movement Analysis**: Tracks angle changes over time
4. **Quality Scoring**: Evaluates based on:
   - Range of motion
   - Movement smoothness
   - Left-right symmetry
   - Consistency between reps
5. **Feedback Generation**: Provides actionable form corrections

## 🔬 Sports Science Foundation

Built on established biomechanical principles:
- Joint angle analysis for movement assessment
- Range of motion standards for exercise evaluation
- Symmetry metrics for injury prevention
- Movement variability analysis for consistency tracking

## 🚀 Future Enhancements

- [ ] Support for more exercise types (squats, deadlifts, bench press)
- [ ] Real-time camera analysis
- [ ] Injury risk prediction algorithms
- [ ] Mobile app development
- [ ] Integration with fitness tracking platforms

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👤 Author

**Dale Conaghan**
- Combining machine learning expertise with sports science
- Building AI solutions for fitness and performance optimization

---

*Built with computer vision and sports science principles for accurate, actionable fitness feedback.*