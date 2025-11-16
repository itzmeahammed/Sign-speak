# SignSpeak

A real-time sign language recognition application using computer vision and machine learning.

## Features

- **Real-time Hand Detection**: Uses MediaPipe for accurate hand landmark detection
- **Custom Sign Recognition**: Train custom sign gestures with a simple KNN classifier
- **Text-to-Speech**: Offline TTS using pyttsx3 to speak recognized signs
- **Tkinter GUI**: Easy-to-use control interface for training and recognition
- **OpenCV Visualization**: Live webcam feed with hand landmarks and predictions

## Requirements

- Python 3.8+
- Windows (uses DirectShow for camera access)
- Webcam

## Installation

1. Clone the repository:
```bash
git clone git@github.com:itzmeahammed/Sign-speak.git
cd Sign-speak
```

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
python app.py
```

### Controls

- **Add Label**: Create a new sign gesture label
- **Record Sample**: Record multiple frames of a gesture for training
- **Start Recognition**: Begin real-time sign recognition
- **Save Samples**: Export trained samples to a file
- **Load Samples**: Import previously trained samples
- **Clear All Labels**: Reset all training data

### Tips for Best Results

- Use a plain background for better hand detection
- Record multiple samples (10+) per gesture for better accuracy
- Ensure good lighting conditions
- Keep hands clearly visible in the camera frame
- Maintain consistent gesture positioning during training

## Configuration

Edit the constants in `app.py` to customize:

- `VIDEO_WIDTH` / `VIDEO_HEIGHT`: Camera resolution (default: 640x480)
- `RECORD_FRAMES`: Frames to average per sample (default: 12)
- `RECORD_DELAY`: Delay between frames (default: 0.08s)
- `CONFIDENCE_THRESHOLD`: Minimum confidence to speak (default: 0.65)
- `speaking_cooldown`: Delay between speech events (default: 0.2s)

## How It Works

1. **Hand Detection**: MediaPipe detects hand landmarks (21 points per hand)
2. **Feature Extraction**: Landmarks are normalized relative to the wrist
3. **Training**: Samples are stored and a KNN classifier is built
4. **Recognition**: Live frames are classified and spoken if confidence is high
5. **Speech**: pyttsx3 speaks the recognized label with cooldown to prevent spam

## Project Structure

```
Sign-speak/
├── app.py              # Main application
├── requirements.txt    # Python dependencies
├── README.md          # This file
├── .gitignore         # Git ignore rules
└── snapshots/         # Saved gesture samples (auto-created)
```

## License

MIT License

## Author

Ahammed

## Support

For issues or feature requests, please visit the [GitHub repository](https://github.com/itzmeahammed/Sign-speak)
