================================================================================
REAL-TIME OBJECT DETECTION WITH OPENCV AND TENSORFLOW
Complete Guide and Instructions
================================================================================

TABLE OF CONTENTS:
1. Overview
2. System Requirements
3. Installation Instructions
4. File Structure
5. How to Run
6. Understanding the Code
7. Customization Guide
8. Troubleshooting
9. Performance Tips
10. FAQ

================================================================================
1. OVERVIEW
================================================================================

This project implements a real-time object detection system that uses:
- A trained TensorFlow/Keras deep learning model (sago_model.h5)
- OpenCV for webcam capture and image processing
- NumPy for numerical operations

The system can detect and classify objects from a live webcam feed in real-time
and displays the results with confidence scores and FPS metrics.

WHAT IT DOES:
✓ Captures video from your webcam in real-time
✓ Processes each frame through a trained deep learning model
✓ Displays predictions with confidence percentages
✓ Shows color-coded visual indicators for different classes
✓ Monitors performance (FPS - Frames Per Second)
✓ Prints detailed results to the console
✓ Allows graceful exit with 'q' key

================================================================================
2. SYSTEM REQUIREMENTS
================================================================================

HARDWARE:
- Computer with Python 3.11+ installed
- Working webcam (USB or built-in)
- At least 2GB RAM (4GB+ recommended for smooth performance)
- GPU is optional but recommended for faster inference

SOFTWARE:
- Python 3.11 or higher (NOT Python 3.12+ due to TensorFlow compatibility)
- pip (Python package manager)
- Windows, macOS, or Linux operating system

BANDWIDTH:
- Internet connection for installing packages (~500MB total)

================================================================================
3. INSTALLATION INSTRUCTIONS
================================================================================

STEP 1: Install Required Packages
----------------------------------
Open Command Prompt/PowerShell and run:

python -m pip install --upgrade pip
python -m pip install tensorflow opencv-python numpy


STEP 2: Verify Installation
----------------------------
Run the following commands to verify packages are installed:

python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "import numpy as np; print(f'NumPy: {np.__version__}')"

If all commands run without errors, installation is successful.


STEP 3: Prepare the Files
--------------------------
Make sure you have:
1. real_time_detection.py - The main script (fully commented)
2. sago_model.h5 - Your trained model file
3. Both files in the same directory

================================================================================
4. FILE STRUCTURE
================================================================================

Your project directory should look like:
    
    Myconsultancy/
    ├── sago_model.h5              (Your trained model)
    ├── real_time_detection.py     (Main script - fully commented)
    ├── myconslutance.ipynb        (Jupyter notebook with training code)
    └── SETUP_STATUS.txt           (This status file)

The script expects sago_model.h5 to be in the same directory or provide the full path.

================================================================================
5. HOW TO RUN
================================================================================

BASIC USAGE:
-----------
1. Open Command Prompt/PowerShell
2. Navigate to your project directory:
   cd e:\Myconsultancy

3. Run the script:
   python real_time_detection.py

4. A window will open showing your webcam feed with predictions
5. Press 'q' to quit the detection

EXPECTED OUTPUT:
---------------
Console Output Example:
    Loading model from sago_model.h5...
    Model loaded successfully!
    Camera initialized successfully!
    Resolution: 640x480, FPS: 30
    
    ======================================================================
    REAL-TIME DETECTION STARTED
    ======================================================================
    Press 'q' to quit
    ======================================================================
    
    Frame    1 | Class: food         | Confidence: 95.23% | FPS: 28.5
    Frame    2 | Class: food         | Confidence: 94.12% | FPS: 29.1
    Frame    3 | Class: animal       | Confidence: 87.45% | FPS: 29.8
    ...

Video Window:
    - Live webcam feed with your face/objects
    - Black rectangle with text at top-left
    - Class name in colored text (red/green/blue depending on prediction)
    - Confidence percentage and FPS counter
    - Colored border around the entire frame

================================================================================
6. UNDERSTANDING THE CODE
================================================================================

MAIN COMPONENTS:
----------------

1. CONFIGURATION SECTION (Lines 50-90)
   What it does: Defines all settings for the detection system
   Key variables:
   - MODEL_PATH: Path to your trained model
   - CLASSES: Names of objects the model can detect
   - CLASS_COLORS: Color mapping for visual output
   - CAMERA_INDEX: Which camera to use (0 = default)
   - FRAME_WIDTH/HEIGHT: Resolution of captured frames
   - FPS: Target frames per second

2. RealTimeDetector CLASS (Lines 100+)
   What it does: Main class that handles all detection operations
   
   Key Methods:
   
   a) __init__(model_path, classes, class_colors, confidence_threshold)
      - Loads the trained model from disk
      - Initializes configuration parameters
      - Validates that the model file exists
   
   b) initialize_camera(camera_index, width, height, fps)
      - Opens connection to the webcam
      - Configures camera resolution and frame rate
      - Validates camera is accessible
   
   c) preprocess_frame(frame)
      - Resizes frame to model's expected size (224x224)
      - Normalizes pixel values from 0-255 to 0-1
      - Adds batch dimension required by the model
   
   d) predict(frame)
      - Runs the model on the preprocessed frame
      - Returns predicted class and confidence score
      - Extracts the highest confidence prediction
   
   e) draw_predictions(frame, predicted_class, confidence, fps)
      - Draws predicted class name on the frame
      - Displays confidence percentage
      - Shows FPS counter
      - Adds colored border based on prediction
   
   f) run()
      - Main detection loop
      - Captures frames continuously
      - Processes and displays predictions
      - Handles keyboard input ('q' to quit)
      - Manages cleanup on exit
   
   g) cleanup()
      - Releases camera connection
      - Closes all windows
      - Prints summary statistics

3. MAIN FUNCTION (Lines 400+)
   What it does: Entry point that orchestrates the workflow
   - Creates detector instance
   - Initializes camera
   - Starts detection loop
   - Handles errors gracefully

EXECUTION FLOW:
---------------
1. main() is called when script starts
2. RealTimeDetector instance is created with configuration
3. Camera is initialized and configured
4. detector.run() starts the main loop:
   a. Capture frame from camera
   b. Preprocess frame (resize, normalize, batch)
   c. Run model prediction
   d. Draw results on frame
   e. Display frame in window
   f. Print results to console
   g. Check for 'q' key to exit
5. When 'q' is pressed, cleanup() is called
6. Camera and windows are released
7. Summary statistics are printed
8. Script exits

================================================================================
7. CUSTOMIZATION GUIDE
================================================================================

CHANGING THE MODEL:
-------------------
Edit line 54:
    MODEL_PATH = "path/to/your/model.h5"

CHANGING CLASS NAMES:
---------------------
Edit lines 57-58:
    CLASSES = ['class1', 'class2', 'class3']

CHANGING CLASS COLORS:
----------------------
Edit lines 60-65 (use BGR format, not RGB):
    CLASS_COLORS = {
        'class1': (0, 0, 255),      # Red
        'class2': (0, 255, 0),      # Green
        'class3': (255, 0, 0)       # Blue
    }

CHANGING CAMERA RESOLUTION:
---------------------------
Edit lines 75-76:
    FRAME_WIDTH = 1280          # Use 640, 1280, 1920, etc.
    FRAME_HEIGHT = 720          # Use 480, 720, 1080, etc.

CHANGING TARGET FPS:
--------------------
Edit line 79:
    FPS = 60                    # Can be 15, 30, 60, etc.

CHANGING CONFIDENCE THRESHOLD:
------------------------------
Edit line 71:
    CONFIDENCE_THRESHOLD = 0.7  # 0-1 range (0.7 = 70%)

USING DIFFERENT CAMERA:
-----------------------
Edit line 73:
    CAMERA_INDEX = 1            # 0=default, 1=second camera, etc.

CHANGING MODEL INPUT SIZE:
--------------------------
Edit line 81:
    MODEL_INPUT_SIZE = (256, 256)  # Must match your model training size

================================================================================
8. TROUBLESHOOTING
================================================================================

PROBLEM: "ModuleNotFoundError: No module named 'tensorflow'"
SOLUTION: Run: pip install tensorflow

PROBLEM: "Error: Failed to open camera. Check camera connection"
SOLUTION:
- Check if webcam is plugged in and detected by your system
- Close other applications using the camera (Zoom, Teams, Discord)
- Try changing CAMERA_INDEX from 0 to 1 or 2
- Restart the script
- Restart your computer

PROBLEM: Model file not found error
SOLUTION:
- Make sure sago_model.h5 is in the same directory as the script
- Or provide the full path: MODEL_PATH = "C:\\full\\path\\to\\sago_model.h5"

PROBLEM: Very slow FPS (< 10 FPS)
SOLUTION:
- Lower frame resolution: FRAME_WIDTH = 320, FRAME_HEIGHT = 240
- Lower target FPS: FPS = 15
- Check CPU usage (may need to close other applications)
- Use GPU if available (requires GPU-enabled TensorFlow)

PROBLEM: Script crashes with random errors
SOLUTION:
- Ensure you're using Python 3.11 (not 3.14 or newer)
- Uninstall and reinstall: pip uninstall tensorflow && pip install tensorflow
- Check available disk space (at least 1GB free)

PROBLEM: Predictions are always wrong
SOLUTION:
- Verify the model file is correct and matches your trained model
- Check that input frame preprocessing matches training preprocessing
- Ensure you're using the correct class names
- Test with different lighting conditions

PROBLEM: Text is unreadable in the output window
SOLUTION:
- The text position can be adjusted by changing the coordinates in draw_predictions()
- Modify (20, 50), (20, 80), (20, 110) to different positions

================================================================================
9. PERFORMANCE TIPS
================================================================================

TO IMPROVE FPS:
1. Lower frame resolution (e.g., 320x240 instead of 640x480)
2. Lower target FPS (e.g., 15 instead of 30)
3. Use a simpler model (fewer layers)
4. Close other applications to free up CPU/RAM
5. Enable GPU acceleration if available
6. Use a faster camera (some webcams are slow)

TO IMPROVE ACCURACY:
1. Ensure proper lighting in your environment
2. Keep objects at appropriate distance from camera
3. Use a higher resolution model if available
4. Retrain model with more diverse data if needed
5. Adjust confidence threshold (lower = more detections)

MONITORING PERFORMANCE:
- Watch the FPS counter in the output
- Check console output for any warnings
- Use Windows Task Manager to monitor CPU/GPU usage
- Profile the code to find bottlenecks

================================================================================
10. FAQ
================================================================================

Q: Can I use this with multiple cameras?
A: Yes, by setting CAMERA_INDEX to 0, 1, 2, etc. You can run multiple
   instances of the script with different CAMERA_INDEX values.

Q: What formats does it support for the model?
A: Primarily .h5 (HDF5) format for Keras/TensorFlow models.
   For other formats, you'll need to convert to .h5 first.

Q: Can I save the detected video to a file?
A: The current script only displays the video. To save it, you would need
   to add VideoWriter code (contact developers for modification).

Q: How do I use this with a video file instead of webcam?
A: Change VideoCapture(0) to VideoCapture('path/to/video.mp4')
   in the initialize_camera method.

Q: What's the maximum resolution this can handle?
A: Depends on your hardware. Typical max: 1920x1080 @ 30 FPS
   Higher resolutions require powerful GPU.

Q: Can I train my own model with this?
A: This script is for inference (prediction) only. Training code is in
   myconslutance.ipynb (Jupyter notebook version).

Q: How do I deploy this to production?
A: For production use, consider:
   - Converting to TensorFlow Lite for edge devices
   - Using REST API wrapper with Flask/FastAPI
   - Containerizing with Docker
   - GPU optimization for cloud deployment

Q: Why does my model give different results than during training?
A: Common causes:
   - Different preprocessing (normalization, resizing)
   - Lighting conditions
   - Camera quality differences
   - Model was trained on different data type/quality

Q: How can I improve accuracy?
A: Options:
   1. Retrain the model with more diverse training data
   2. Collect samples in your intended environment
   3. Use data augmentation during training
   4. Increase model complexity (more layers)
   5. Longer training time with more epochs

Q: Can I use this with online learning (updating model)?
A: Current script doesn't support online learning. You would need to
   add retraining logic or use online learning frameworks.

================================================================================

For more detailed documentation, refer to the code comments in:
real_time_detection.py

Each function and section is thoroughly commented explaining:
- What it does
- Why it's needed
- How to use it
- Common parameters
- Expected output/behavior

================================================================================
Last Updated: March 16, 2026
Version: 1.0 (Fully Commented)
================================================================================
