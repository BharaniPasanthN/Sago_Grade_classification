"""
===============================================================================
REAL-TIME OBJECT DETECTION WITH OPENCV AND TENSORFLOW
===============================================================================

PURPOSE:
This script performs real-time detection using a trained Keras model (sago_model.h5)
and displays predictions with confidence scores on your webcam feed.

WHAT IT DOES:
1. Loads your trained deep learning model
2. Captures frames from your webcam in real-time
3. Preprocesses each frame for the model
4. Makes predictions on each frame
5. Displays predictions with color-coded borders
6. Shows confidence scores and FPS metrics
7. Allows you to quit by pressing 'q'

REQUIREMENTS:
- Python 3.11+
- TensorFlow 2.21.0
- OpenCV 4.13.0+
- NumPy 2.4.3+
- A trained model file: sago_model.h5
- A working webcam

INSTALLATION:
pip install tensorflow opencv-python numpy

USAGE:
python real_time_detection.py

===============================================================================
"""

# ==========================================
# IMPORT REQUIRED LIBRARIES
# ==========================================

# tensorflow: Deep learning framework for loading and using the trained model
import tensorflow as tf

# numpy: Numerical computing library for array operations
import numpy as np

# cv2: OpenCV library for computer vision and image processing
import cv2

# time: Built-in module for timing and performance metrics
import time

# os: Built-in module for operating system operations (checking file existence)
import os

# ==========================================
# CONFIGURATION SECTION
# ==========================================
# This section contains all configurable parameters for the detection system.
# Modify these values based on your requirements.

# MODEL_PATH: Path to the trained Keras model file
# Make sure this file exists in the same directory as this script
# or provide the full path to the model
MODEL_PATH = "sago_model.h5"

# CLASSES: List of object classes your model was trained to detect
# These should match the classes used during model training
# Example: ['animal', 'food', 'industry']
CLASSES = ['animal', 'food', 'industry']

# CLASS_COLORS: Dictionary mapping class names to BGR color values
# OpenCV uses BGR format (not RGB), so colors are in B-G-R order
# Used to draw colored borders and text based on detected class
# Modify these colors if you prefer different visual indicators
CLASS_COLORS = {
    'animal': (0, 0, 255),      # Red color (BGR: 0 Blue, 0 Green, 255 Red)
    'food': (0, 255, 0),        # Green color (BGR: 0 Blue, 255 Green, 0 Red)
    'industry': (255, 0, 0)     # Blue color (BGR: 255 Blue, 0 Green, 0 Red)
}

# CONFIDENCE_THRESHOLD: Minimum confidence score (0-1) to consider a prediction valid
# Currently set to 0.5 (50%), adjust lower to be more lenient, higher to be strict
CONFIDENCE_THRESHOLD = 0.5

# CAMERA_INDEX: Index of the camera device to use
# 0 = default/built-in webcam
# 1, 2, etc. = other connected cameras
CAMERA_INDEX = 0

# FRAME_WIDTH: Width of the video frame captured from the camera (in pixels)
# Standard resolution: 640x480, 1280x720, 1920x1080
# Lower resolution = faster processing, higher = better quality
FRAME_WIDTH = 640

# FRAME_HEIGHT: Height of the video frame captured from the camera (in pixels)
FRAME_HEIGHT = 480

# FPS: Target frames per second for the video capture
# 30 FPS is standard, can go higher or lower based on camera capability
FPS = 30

# MODEL_INPUT_SIZE: The fixed size your model expects for input images
# This must match the input size used during model training
# Common sizes: (224, 224), (256, 256), (512, 512)
# Images will be resized to this dimension before prediction
MODEL_INPUT_SIZE = (224, 224)

# ==========================================
# MAIN DETECTION CLASS
# ==========================================

# ==========================================
# REAL-TIME DETECTOR CLASS
# ==========================================

class RealTimeDetector:
    """
    A professional-grade real-time object detector using OpenCV and TensorFlow.
    
    This class encapsulates all functionality needed for webcam-based real-time
    object detection using a pre-trained deep learning model.
    
    ATTRIBUTES:
        model_path (str): Path to the trained Keras model file (.h5 format)
        classes (list): List of class names that the model can detect
        class_colors (dict): Mapping of class names to BGR color values for visualization
        confidence_threshold (float): Minimum confidence score (0-1) to display predictions
        model: Loaded TensorFlow/Keras model object
        cap: OpenCV VideoCapture object for accessing the webcam
        frame_count (int): Number of frames processed so far
        start_time (float): Timestamp when detection started (for FPS calculation)
    """
    
    def __init__(self, model_path, classes, class_colors, confidence_threshold=0.5):
        """
        Initialize the RealTimeDetector instance.
        
        This method:
        1. Validates that the model file exists
        2. Loads the pre-trained Keras model into memory
        3. Sets up configuration parameters
        
        PARAMETERS:
            model_path (str): File path to the trained model (.h5 file)
            classes (list): List of class names (e.g., ['animal', 'food', 'industry'])
            class_colors (dict): Dictionary mapping class names to BGR color tuples
                                 Example: {'animal': (0, 0, 255)}
            confidence_threshold (float): Minimum confidence (0.0 to 1.0) for predictions
                                         Default: 0.5 (50%)
        
        RAISES:
            FileNotFoundError: If the model file doesn't exist at the specified path
        
        EXAMPLE:
            detector = RealTimeDetector(
                model_path="sago_model.h5",
                classes=['animal', 'food', 'industry'],
                class_colors={'animal': (0, 0, 255), 'food': (0, 255, 0)},
                confidence_threshold=0.6
            )
        """
        # Store configuration parameters as instance variables
        self.model_path = model_path
        self.classes = classes
        self.class_colors = class_colors
        self.confidence_threshold = confidence_threshold
        
        # Check if model file exists before attempting to load it
        # This prevents cryptic errors later in the execution
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load the pre-trained Keras model from disk into memory
        # The model is now ready to make predictions
        print(f"Loading model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        # Initialize camera-related variables
        # These will be properly set up in initialize_camera() method
        self.cap = None  # Will hold the OpenCV VideoCapture object
        self.frame_count = 0  # Counter for processed frames
        self.start_time = None  # Will store the start time for FPS calculation
        
    def initialize_camera(self, camera_index=0, width=640, height=480, fps=30):
        """
        Initialize and configure the webcam for video capture.
        
        This method:
        1. Opens a connection to the specified camera device
        2. Configures camera properties (resolution, frame rate)
        3. Validates that the camera is accessible
        
        PARAMETERS:
            camera_index (int): Index of the camera device
                               0 = built-in/default webcam
                               1, 2, ... = other connected cameras
            width (int): Frame width in pixels (e.g., 640, 1280, 1920)
            height (int): Frame height in pixels (e.g., 480, 720, 1080)
            fps (int): Target frames per second for capture (e.g., 30, 60)
        
        RAISES:
            RuntimeError: If the camera cannot be opened or is not accessible
        
        COMMON RESOLUTIONS:
            - 640x480: VGA (standard, fast)
            - 1280x720: HD Ready (good quality)
            - 1920x1080: Full HD (high quality, slower)
        
        EXAMPLE:
            detector.initialize_camera(
                camera_index=0,
                width=1280,
                height=720,
                fps=30
            )
        """
        # Create a VideoCapture object to access the camera
        # The parameter is the camera index (0 for default camera)
        # This opens a connection to the specified camera device
        self.cap = cv2.VideoCapture(camera_index)
        
        # Check if the camera was successfully opened
        # isOpened() returns False if the camera is not available
        # This can happen if: camera is in use, not connected, or no permissions
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera. Check camera connection and permissions.")
        
        # Configure camera resolution (width and height)
        # CAP_PROP_FRAME_WIDTH: Set the width of captured frames
        # Note: The camera may not support the exact resolution requested
        # If unsupported, it will use the closest available resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        
        # CAP_PROP_FRAME_HEIGHT: Set the height of captured frames
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        # Configure frame rate (frames per second)
        # CAP_PROP_FPS: Set how many frames per second to capture
        # Higher FPS = smoother video but more processing load
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        
        # Print confirmation message with camera settings
        print(f"Camera initialized successfully!")
        print(f"Resolution: {width}x{height}, FPS: {fps}")
        
    def preprocess_frame(self, frame):
        """
        Prepare a video frame for model prediction.
        
        The model expects images of a specific size (224x224) with proper preprocessing.
        This method handles all necessary preprocessing steps.
        
        PREPROCESSING STEPS:
        1. Convert BGR to RGB (if needed for model)
        2. Resize: Convert frame to model's expected input size (224x224)
        3. Ensure dtype is float32
        4. Batch: Add a batch dimension required by the model
        
        PARAMETERS:
            frame (numpy.ndarray): Input video frame from the camera
                                  Shape: (height, width, 3) with values 0-255
                                  Format: BGR (as used by OpenCV)
        
        RETURNS:
            numpy.ndarray: Preprocessed frame batch ready for model prediction
                          Shape: (1, 224, 224, 3) as float32
        
        WHY THESE STEPS?
        - Resize: Models have fixed input sizes (224x224)
        - dtype: Ensure numerical stability
        - Batch: Models expect batch of images, even if just one
        
        IMPORTANT: The Rescaling layer in the model handles normalization (0-1 conversion)
                   so we pass raw pixel values (0-255) to the model!
        
        EXAMPLE:
            img_batch = detector.preprocess_frame(frame)
            predictions = model.predict(img_batch)
        """
        # STEP 1: Resize the frame to the model's expected input size
        # cv2.resize() scales the image to match the model's input dimensions
        # This is CRUCIAL - the model was trained on 224x224 images
        # If you give it a different size, predictions will be inaccurate
        # Bilinear interpolation is used by default for resizing
        img_resized = cv2.resize(frame, MODEL_INPUT_SIZE)
        
        # STEP 2: Convert to float32 dtype
        # Ensure the image is in float32 format for model compatibility
        # The model's Rescaling(1./255) layer will handle normalization
        img_float = np.asarray(img_resized, dtype=np.float32)
        
        # STEP 3: Add batch dimension
        # TensorFlow models expect input shape: (batch_size, height, width, channels)
        # We only have one image, but we need to add a batch dimension
        # expand_dims adds a new dimension at position 0 (batch position)
        # Original shape: (224, 224, 3)
        # After expand_dims: (1, 224, 224, 3) where 1 = batch size of 1
        img_batch = np.expand_dims(img_float, axis=0)
        
        # Return the preprocessed image ready for prediction
        # NOTE: Pixel values are 0-255, NOT normalized to 0-1
        # The model's Rescaling layer converts them to 0-1 range
        return img_batch
    
    def predict(self, frame):
        """
        Make a prediction on a single video frame.
        
        This method performs inference (prediction) using the trained model.
        It uses the preprocessed frame to generate predictions for each class.
        
        PARAMETERS:
            frame (numpy.ndarray): Raw video frame from the camera
                                  Shape: (height, width, 3), values 0-255
        
        RETURNS:
            tuple: Contains three elements:
                - predicted_class (str): Name of the predicted class
                                        Example: 'animal'
                - confidence (float): Prediction confidence (0-1)
                                     Example: 0.95 means 95% confidence
                - all_predictions (numpy.ndarray): Raw prediction scores for all classes
                                                  Shape: (num_classes,)
                                                  Example: [0.05, 0.90, 0.05]
        
        OUTPUT INTERPRETATION:
            If all_predictions = [0.05, 0.90, 0.05] for classes ['animal', 'food', 'industry']:
            - Confidence for 'animal': 0.05 (5%)
            - Confidence for 'food': 0.90 (90%) <- HIGHEST = PREDICTION
            - Confidence for 'industry': 0.05 (5%)
            Result: predicted_class = 'food', confidence = 0.90
        
        EXAMPLE:
            predicted_class, confidence, scores = detector.predict(frame)
            print(f"Detected: {predicted_class} with {confidence:.2%} confidence")
        """
        # STEP 1: Preprocess the frame to make it suitable for the model
        # This handles resizing, normalization, and batch dimension addition
        img_batch = self.preprocess_frame(frame)
        
        # STEP 2: Run the model on the preprocessed frame
        # model.predict() takes the preprocessed input and returns raw prediction scores
        # verbose=0 suppresses the progress bar output to keep console clean
        # predictions shape: (1, num_classes) - one prediction per class
        # Example for 3 classes: [[0.05, 0.90, 0.05]]
        predictions = self.model.predict(img_batch, verbose=0)
        
        # STEP 3: Extract the prediction scores
        # predictions[0] gets the first (and only) element of the batch
        # This gives us the raw prediction scores for all classes
        # Result: [0.05, 0.90, 0.05]
        all_predictions = predictions[0]
        
        # DEBUG: Print all prediction scores to diagnose issues
        # Uncomment this to see confidence for ALL classes
        # print(f"DEBUG - All predictions: {all_predictions}")
        # print(f"DEBUG - Predictions by class: {dict(zip(self.classes, all_predictions))}")
        
        # STEP 4: Find the highest prediction score
        # np.max() returns the maximum value in the predictions array
        # This represents the confidence of the most likely class
        # Example: max([0.05, 0.90, 0.05]) = 0.90
        confidence = np.max(all_predictions)
        
        # STEP 5: Find which class has the highest prediction score
        # np.argmax() returns the INDEX of the maximum value
        # Example: argmax([0.05, 0.90, 0.05]) = 1 (index of 0.90)
        predicted_class_idx = np.argmax(all_predictions)
        
        # STEP 6: Convert the class index to the class name
        # Use the index to look up the corresponding class name from self.classes
        # Example: classes[1] = 'food'
        predicted_class = self.classes[predicted_class_idx]
        
        # STEP 7: Return the results
        # The calling code will use these values to display the prediction
        return predicted_class, confidence, all_predictions
    
    def draw_predictions(self, frame, predicted_class, confidence, fps):
        """
        Draw prediction results on the video frame for visualization.
        
        This method adds visual indicators to the frame including:
        - Predicted class name
        - Confidence percentage
        - Current FPS (frames per second)
        - Colored border based on the prediction
        
        PARAMETERS:
            frame (numpy.ndarray): Video frame to draw on
                                  Shape: (height, width, 3)
                                  Will be modified in-place
            predicted_class (str): Name of the predicted class
                                  Example: 'animal'
            confidence (float): Prediction confidence (0-1)
                               Example: 0.95
            fps (float): Current frames per second
                        Example: 30.5
        
        RETURNS:
            numpy.ndarray: The frame with drawn predictions and annotations
        
        VISUAL OUTPUT:
            - Black background rectangle with text at top-left
            - Class name in color matching the class (red/green/blue)
            - Confidence percentage in white
            - FPS counter in white
            - Colored border around entire frame indicating prediction
        
        EXAMPLE:
            frame = detector.draw_predictions(frame, 'food', 0.92, 29.5)
        """
        # STEP 1: Get the frame dimensions
        # h = height, w = width, c = number of color channels (3 for BGR)
        # These are needed to know where to draw the border
        h, w, c = frame.shape
        
        # STEP 2: Get the color for the predicted class
        # Look up the color from self.class_colors dictionary
        # If the class isn't found, use white as a fallback color
        # Example: class_colors['food'] = (0, 255, 0) = green
        color = self.class_colors.get(predicted_class, (255, 255, 255))
        
        # STEP 3: Prepare the text strings to display
        # Format the predicted class name
        text_prediction = f"Class: {predicted_class}"
        
        # Format the confidence as a percentage with 2 decimal places
        # Example: 0.92 becomes "92.00%"
        text_confidence = f"Confidence: {confidence:.2%}"
        
        # Format the FPS counter
        # Example: 29.5 becomes "FPS: 29.5"
        text_fps = f"FPS: {fps:.1f}"
        
        # STEP 4: Draw a black rectangle as background for the text
        # This makes the text readable even on bright backgrounds
        # cv2.rectangle(image, top-left corner, bottom-right corner, color, thickness)
        # -1 thickness means fill the rectangle with the color
        # (10, 30) and (400, 100) create a rectangle in the top-left area
        cv2.rectangle(frame, (10, 30), (400, 100), (0, 0, 0), -1)
        
        # STEP 5: Draw the predicted class name on the frame
        # cv2.putText(image, text, position, font, fontScale, color, thickness)
        # Position (20, 50) is near top-left (below the rectangle)
        # cv2.FONT_HERSHEY_SIMPLEX is a simple, readable font
        # fontScale 1 = normal size
        # thickness 2 = moderately bold text
        # Color is class-specific (red for animal, green for food, etc.)
        cv2.putText(frame, text_prediction, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # STEP 6: Draw the confidence percentage
        # Position (20, 80) is below the class name
        # fontScale 0.8 is slightly smaller than the class name
        # Color is white (255, 255, 255) for consistent readability
        cv2.putText(frame, text_confidence, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # STEP 7: Draw the FPS counter
        # Position (20, 110) is below the confidence
        # This helps monitor real-time performance
        cv2.putText(frame, text_fps, (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # STEP 8: Draw a colored border around the entire frame
        # This provides a visual indicator of the prediction at a glance
        # cv2.rectangle with thickness 3 creates a 3-pixel thick border
        # (0, 0) = top-left corner
        # (w-1, h-1) = bottom-right corner
        # Color matches the predicted class
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, 3)
        
        # STEP 9: Return the annotated frame
        return frame
    
    def run(self):
        """
        Start the real-time detection loop.
        
        This is the main execution method that:
        1. Continuously captures frames from the webcam
        2. Runs predictions on each frame
        3. Displays results with visual annotations
        4. Monitors performance metrics (FPS)
        5. Handles user input (quit on 'q' key)
        6. Gracefully cleans up resources on exit
        
        FLOW:
        1. Initialize timing for FPS calculation
        2. Print status message
        3. Main loop:
           - Capture frame from webcam
           - Run prediction on frame
           - Calculate FPS
           - Draw predictions on frame
           - Display frame in window
           - Print results to console
           - Check for 'q' key press to exit
        4. Cleanup resources (release camera, close windows)
        
        KEYBOARD CONTROLS:
            q = Quit the detection and exit the program
        
        PERFORMANCE NOTES:
            - FPS will depend on camera, model complexity, and hardware
            - Typical FPS: 20-30 on modern hardware
            - Lower FPS indicates bottleneck (CPU, GPU, or camera)
        
        EXCEPTION HANDLING:
            - Handles KeyboardInterrupt (Ctrl+C) gracefully
            - Ensures cleanup happens even if errors occur
        """
        # Validate that camera was initialized before running
        if self.cap is None:
            raise RuntimeError("Camera not initialized. Call initialize_camera() first.")
        
        # Reset frame counter to 0 for this session
        self.frame_count = 0
        
        # Record the start time for FPS calculation
        # FPS = frames_count / elapsed_time
        self.start_time = time.time()
        
        # Print status header to console
        print("\n" + "="*70)
        print("REAL-TIME DETECTION STARTED")
        print("="*70)
        print("Press 'q' to quit")
        print("="*70 + "\n")
        
        # Main detection loop
        # This loop runs continuously until interrupted or 'q' is pressed
        try:
            while True:
                # STEP 1: Capture a frame from the webcam
                # cap.read() returns (success, frame)
                # success = True if frame was successfully captured
                # frame = the actual video frame (numpy array)
                ret, frame = self.cap.read()
                
                # Check if frame capture was successful
                # ret=False usually means camera disconnected or end of video
                if not ret:
                    print("Error: Failed to read frame from camera")
                    break
                
                # STEP 2: Flip the frame horizontally (optional)
                # This creates a "mirror" or "selfie" view
                # Many users expect this behavior from webcam applications
                # cv2.flip(image, flipCode) - 1 means flip horizontally
                frame = cv2.flip(frame, 1)
                
                # STEP 3: Make a prediction on this frame
                # Returns: (class_name, confidence_score, all_prediction_scores)
                predicted_class, confidence, all_predictions = self.predict(frame)
                
                # STEP 4: Calculate performance metrics
                # Increment the frame counter for this session
                self.frame_count += 1
                
                # Calculate elapsed time since detection started (in seconds)
                elapsed_time = time.time() - self.start_time
                
                # Calculate current frames per second
                # FPS = total_frames / total_time
                # Check for division by zero (shouldn't happen but be safe)
                fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
                
                # STEP 5: Draw predictions and annotations on the frame
                # This adds text and borders showing the prediction results
                frame = self.draw_predictions(frame, predicted_class, confidence, fps)
                
                # STEP 6: Display the annotated frame in a window
                # Creates or updates a window named "Real-Time Model Detection"
                # The frame will be displayed until closed or replaced
                cv2.imshow("Real-Time Model Detection", frame)
                
                # STEP 7: Print the prediction results to the console
                # This creates a log of all predictions for the session
                # Format: Frame # | Class | Confidence | FPS
                print(f"Frame {self.frame_count:4d} | Class: {predicted_class:12s} | "
                      f"Confidence: {confidence:.2%} | FPS: {fps:.1f}")
                
                # STEP 8: Check for user input (keyboard press)
                # cv2.waitKey(1) waits 1 millisecond for a key press
                # & 0xFF masks to the lowest 8 bits (for compatibility)
                # ord('q') gets the ASCII value of 'q' key (113)
                # If 'q' is pressed, break out of the loop and exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        # Handle Ctrl+C interrupt gracefully
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        
        # Ensure cleanup happens regardless of how the loop exits
        # This is crucial to avoid hanging processes or locked cameras
        finally:
            self.cleanup()
    
    def cleanup(self):
        """
        Clean up and release all resources.
        
        This method is called when the detection ends to properly close:
        - The camera connection
        - All OpenCV windows
        - File handles and other resources
        
        WHY CLEANUP IS IMPORTANT:
        - Prevents camera from being locked for other applications
        - Closes memory-consuming OpenCV windows
        - Allows the script to be run again without restarting Python
        - Prevents resource leaks in long-running processes
        
        PRINTS:
        - Summary statistics (frames processed, elapsed time, average FPS)
        - Confirmation that cleanup was successful
        """
        # Calculate total elapsed time since detection started
        # Only calculate if start_time was set (detection ran)
        elapsed_time = time.time() - self.start_time if self.start_time else 0
        
        # Release the camera connection
        # This is IMPORTANT - it frees up the camera for other applications
        # Without this, the camera may remain locked until Python exits
        if self.cap:
            self.cap.release()
        
        # Close all OpenCV display windows
        # cv2.destroyAllWindows() closes ALL windows created by OpenCV
        # This frees up graphical resources
        cv2.destroyAllWindows()
        
        # Print summary statistics to console
        print("\n" + "="*70)
        print("DETECTION STOPPED")
        print("="*70)
        print(f"Total frames processed: {self.frame_count}")
        print(f"Total time elapsed: {elapsed_time:.2f} seconds")
        
        # Calculate and print average FPS if detection ran
        if elapsed_time > 0:
            avg_fps = self.frame_count / elapsed_time
            print(f"Average FPS: {avg_fps:.1f}")
        
        print("="*70 + "\n")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():
    """
    Main entry point for the real-time detection system.
    
    This function orchestrates the entire workflow:
    1. Create a detector instance with configuration
    2. Initialize the camera
    3. Start the detection loop
    4. Handle any errors that occur
    
    ERROR HANDLING:
    - FileNotFoundError: Model file not found
    - RuntimeError: Camera not accessible
    - General exceptions: Unexpected errors
    
    CONFIGURATION POINT:
    Modify the parameters here to change:
    - Model path
    - Classes
    - Colors
    - Camera settings
    - Confidence threshold
    
    TYPICAL USAGE:
    python real_time_detection.py
    """
    try:
        # Create a detector instance with the configuration from above
        # This loads the model and prepares the system
        # If model doesn't exist, FileNotFoundError will be raised here
        detector = RealTimeDetector(
            model_path=MODEL_PATH,
            classes=CLASSES,
            class_colors=CLASS_COLORS,
            confidence_threshold=CONFIDENCE_THRESHOLD
        )
        
        # Initialize the camera with the specified settings
        # This opens a connection to the webcam
        # If camera isn't available, RuntimeError will be raised here
        detector.initialize_camera(
            camera_index=CAMERA_INDEX,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            fps=FPS
        )
        
        # Start the main detection loop
        # This runs until the user presses 'q' or an error occurs
        detector.run()
    
    # Handle the case where the model file doesn't exist
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"Make sure {MODEL_PATH} exists in the current directory")
    
    # Handle the case where the camera isn't accessible
    except RuntimeError as e:
        print(f"Error: {e}")
    
    # Handle any other unexpected errors
    except Exception as e:
        print(f"Unexpected error: {e}")


# ==========================================
# ENTRY POINT
# ==========================================

# This code runs when the script is executed directly (not imported)
# It ensures main() is only called when running as a script
if __name__ == "__main__":
    main()
