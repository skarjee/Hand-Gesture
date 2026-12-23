# Hand Gesture Recognizer

A real-time hand gesture recognition system using MediaPipe and OpenCV that detects hand gestures from your Mac webcam and displays corresponding images.

## Features

- 🤚 Real-time hand detection and tracking using MediaPipe
- 👍 Recognizes multiple gestures:
  - Thumbs Up
  - Peace Sign (Victory)
  - Open Palm
  - Fist
  - Rock On (🤘)
  - OK Sign
- 📸 Displays corresponding images based on detected gestures
- 🎥 Uses Mac webcam for live video feed
- 💨 Fast and efficient processing with constant frame updates

## Requirements

- Python 3.7 or higher
- Mac with working webcam
- Required packages (see `requirements.txt`):
  - opencv-python
  - mediapipe
  - numpy
  - Pillow

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd hand-gesture-recognizer
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Mac/Linux
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Application

Simply run the main script:

```bash
python3 gesture_recognizer.py
```

### Controls

- Press **'q'** to quit the application

### How It Works

1. The application opens your Mac's webcam
2. MediaPipe detects your hand and tracks 21 hand landmarks in real-time
3. The gesture recognition algorithm analyzes finger positions to identify gestures
4. When a gesture is recognized, the corresponding image is displayed in the top-left corner
5. The current gesture name is shown at the bottom of the screen

## Customizing Gesture Images

The application uses placeholder images located in the `assets/` directory. To use your own custom images:

1. Create or find images for each gesture (PNG format recommended)
2. Name them according to the gesture:
   - `thumbs_up.png`
   - `peace.png`
   - `fist.png`
   - `open_palm.png`
   - `rock_on.png`
   - `ok.png`
   - `unknown.png`
3. Replace the placeholder images in the `assets/` directory

**Note:** Images will be resized to 200x200 pixels automatically.

## Gesture Recognition Guide

### Thumbs Up 👍
- Extend only your thumb
- Keep all other fingers closed

### Peace Sign ✌️
- Extend your index and middle fingers
- Keep other fingers closed

### Open Palm ✋
- Extend all fingers

### Fist ✊
- Close all fingers

### Rock On 🤘
- Extend your index finger and pinky
- Keep middle and ring fingers closed

### OK Sign 👌
- Form a circle with your thumb and index finger
- Keep other fingers extended

## Troubleshooting

### Webcam Not Working
- Make sure no other application is using the webcam
- Grant camera permissions to Terminal/Python in System Preferences > Security & Privacy > Camera

### Poor Gesture Recognition
- Ensure good lighting conditions
- Keep your hand clearly visible to the camera
- Try adjusting the distance from the camera (30-60 cm works best)
- Make gestures clear and hold them steady for a moment

### Performance Issues
- Close other applications that might be using the camera
- Ensure your Mac meets the minimum requirements

## Project Structure

```
hand-gesture-recognizer/
├── gesture_recognizer.py      # Main application
├── create_sample_images.py    # Script to generate placeholder images
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── .gitignore                # Git ignore rules
└── assets/                    # Gesture images directory
    ├── thumbs_up.png
    ├── peace.png
    ├── fist.png
    ├── open_palm.png
    ├── rock_on.png
    ├── ok.png
    └── unknown.png
```

## Technical Details

### Technologies Used

- **MediaPipe Hands**: Google's ML solution for hand tracking with 21 3D hand landmarks
- **OpenCV**: Computer vision library for camera capture and image processing
- **NumPy**: Numerical computations for gesture recognition algorithms

### Gesture Recognition Algorithm

The system uses a rule-based approach:
1. Detect hand landmarks using MediaPipe
2. Analyze finger positions (extended vs. closed)
3. Match patterns to predefined gestures
4. Handle thumb separately due to different orientation

## Future Enhancements

- Add more gesture types
- Train a custom ML model for better accuracy
- Support for two-hand gestures
- Gesture-to-action mapping (keyboard shortcuts, mouse control, etc.)
- Recording and playback functionality
- Mobile app version

## License

This project is open source and available for educational and personal use.

## Contributing

Feel free to fork this project and submit pull requests with improvements!

## Acknowledgments

- Built with [MediaPipe](https://google.github.io/mediapipe/) by Google
- Computer vision powered by [OpenCV](https://opencv.org/)
