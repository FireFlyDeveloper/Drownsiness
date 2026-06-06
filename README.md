# Driver Drowsiness Detector

Computer vision-based driver drowsiness detection system using MediaPipe FaceLandmarker with alarm system for safety monitoring.

## Features

- **Real-time Detection**: Monitors eye openness using Eye Aspect Ratio (EAR) algorithm
- **MediaPipe Integration**: FaceLandmarker for precise facial landmark detection
- **Adaptive Thresholding**: Configurable EAR threshold and consecutive frame counting
- **Multi-Status System**: OK / WARNING / ALARM states with visual indicators
- **Alarm System**: Audio alert playback when ALARM state triggered
- **Head-Up Display (HUD)**: Professional overlay with real-time statistics and status badges
- **Cross-Platform**: Compatible with PC and Raspberry Pi
- **High Performance**: Optimized for real-time video processing (30+ FPS)
- **Smooth Detection**: Alpha smoothing for consistent EAR values
- **Configurable**: Adjustable parameters via command-line arguments

## How It Works

### Eye Aspect Ratio (EAR)

The EAR algorithm calculates the ratio of distances between eye landmarks:

```
EAR = (||p2-p6|| + ||p3-p5||) / (2||p1-p4||)
```

- Low EAR value → Drowsy/closed eyes
- High EAR value → Alert/open eyes

### Detection Logic

1. **Face Detection**: MediaPipe FaceLandmarker detects 478 facial landmarks
2. **Landmark Extraction**: Extracts 6 points per eye (left: [362,385,387,263,373,380], right: [33,160,158,133,153,144])
3. **EAR Calculation**: Computes EAR for left and right eyes
4. **Smoothing**: Applies alpha smoothing (default: 0.25) to reduce noise
5. **Threshold Check**: Compares EAR against threshold (default: 0.22)
6. **Frame Counting**: Tracks consecutive frames below threshold (default: 20 frames)
7. **Status Determination**:
   - **OK**: EAR above threshold
   - **WARNING**: EAR below threshold < consecutive frames
   - **ALARM**: EAR below threshold for ≥ consecutive frames

## Hardware Requirements

### Minimum
- **CPU**: Modern processor with AVX/AVX2 support
- **Memory**: 4GB RAM (8GB recommended)
- **Camera**: Standard webcam (640x480 minimum)
- **OS**: Windows, Linux, or macOS (64-bit)

### Raspberry Pi (Optional)
- **Model**: Raspberry Pi 4B (8GB recommended)
- **Camera**: Pi Camera Module or USB webcam
- **OS**: Raspberry Pi OS 64-bit

## Software Requirements

- **Python**: 3.7+
- **MediaPipe**: 0.10.x or higher
- **OpenCV**: 4.x
- **NumPy**: Latest stable version

## Installation

### System Setup

1. Install Python dependencies:
```bash
pip install opencv-python mediapipe numpy pygame
```

2. Download MediaPipe model (automatic on first run):
   - Model URL: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
   - Downloads ~5MB model file on first execution
   - Stores in script directory

### Quick Start

Run with default settings:
```bash
python main.py
```

## Configuration

### Command-Line Arguments

```bash
python main.py --help
```

Available options:
- `--camera N` - Select camera device (default: 0)
- `--ear X` - Set EAR threshold (default: 0.22)
- `--consecutive N` - Frames below threshold before alarm (default: 20)
- `--no-sound` - Disable audio alarm (beep only)

### Code Configuration

Edit constants in `main.py`:

```python
EAR_THRESHOLD = 0.22        # Drowsiness threshold
EAR_CONSEC_FRAMES = 20      # Frames before alarm
EAR_SMOOTH_ALPHA = 0.25     # Smoothing factor (0.0-1.0)
```

**Threshold Tuning**:
- Lower EAR threshold → More sensitive detection
- Higher consecutive frames → Longer alarm delay
- Higher smooth alpha → Smoother但有延迟的EAR值

## Usage

### Basic Operation

1. Launch application:
```bash
python main.py
```

2. Position face in camera view (well-lit environment recommended)

3. Monitor HUD overlay:
   - **DRIVER MONITOR**: System status
   - **EAR**: Current eye openness value (0.00-0.45)
   - **FPS**: Frame processing rate
   - **Eye Openness Bar**: Visual EAR threshold indicator
   - **Status Badge**: OK (green) / WARNING (orange) / ALARM (red)

### Status Interpretation

| Status | EAR | Behavior |
|--------|-----|----------|
| OK | Above threshold (0.22) | Normal driving awareness |
| WARNING | Below threshold < 20 frames | Early drowsiness detected |
| ALARM | Below threshold ≥ 20 frames | **ALERT! Driver may be asleep** |

### Alarm Activation

When ALARM triggers:
- Audio alert playback (if `--no-sound` not enabled)
- System beep fallback if audio fails
- Status badge turns red with blinking effect

## Performance

### Expected Performance

- **FPS**: 30-60 (depends on CPU, camera resolution)
- **Detection Latency**: <100ms
- **Memory Usage**: ~200MB
- **CPU Usage**: 20-40% (Intel i5)

### Optimization Tips

- Reduce camera resolution (640x480) for Raspberry Pi
- Increase EAR smooth alpha for faster performance
- Lower MediaPipe accuracy if needed (not recommended for safety)

## Troubleshooting

### No Face Detection
- Ensure adequate lighting
- Face camera directly
- Check camera permissions

### False Alarms
- Increase EAR threshold (0.25-0.30)
- Increase consecutive frames (25-30)
- Adjust camera angle

### Missed Drowsiness
- Decrease EAR threshold (0.18-0.20)
- Decrease consecutive frames (15-18)
- Improve lighting conditions

### Low FPS
- Close background applications
- Reduce camera resolution
- Use more powerful computer
- On Raspberry Pi: Use Pi Camera, lower resolution

### Audio Issues
- Install pygame: `pip install pygame`
- Check system audio settings
- Use `--no-sound` flag as fallback

## Safety Disclaimers

⚠️ **IMPORTANT SAFETY NOTES**:

- This system is **NOT a substitute** for human vigilance
- **Do not rely solely** on this system for safety
- Always follow safe driving practices
- System limitations: lighting conditions, camera angle, user variations
- **Test thoroughly** before real-world deployment
- Integrate with other safety systems for redundancy

## Development

### Adding Features

- **Multi-face detection**: Modify `onPrediction` to track multiple faces
- **Custom alarm sounds**: Replace audio file path in `playAlarm()`
- **Integration examples**: Add WebSocket, HTTP API, or CAN bus interfaces
- **Data logging**: Save EAR values, timestamps, and alarm events

### Model Customization

MediaPipe FaceLandmarker model can be fine-tuned:
```python
options = mp_vision.FaceLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path='face_landmarker.task'),
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
```

## License

MIT License

## Credits

- MediaPipe Face Detection Framework by Google
- EAR Eye Aspect Ratio algorithm from research papers
- Built with OpenCV, MediaPipe, NumPy, and Pygame

## References

- [MediaPipe Face Landmarker](https://developers.google.com/mediapipe/solutions/vision/face_landmarker)
- [Eye Aspect Ratio Detection](https://www.mdpi.com/1424-8220/15/9/21892)
- [Driver Drowsiness Detection Research](https://arxiv.org/abs/2103.16224)
