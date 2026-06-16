import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

print("Imports successful.")

# Load the trained model
print("Loading model...")
model = tf.keras.models.load_model('sago_model.h5')
print("Model loaded successfully.")

# Directory containing the test dataset (unzipped from dataset.zip)
data_dir = 'dataset'

# Class names corresponding to the model's output
classes = ['animal', 'food', 'industry']

# Lists to store predictions and true labels
predictions = []
true_labels = []

# Iterate through each class folder
for class_idx, class_name in enumerate(classes):
    class_dir = os.path.join(data_dir, class_name)
    if not os.path.exists(class_dir):
        print(f"Warning: Directory {class_dir} does not exist. Skipping.")
        continue

    print(f"Processing class: {class_name}")

    # Iterate through each image in the class folder
    count = 0
    for img_name in os.listdir(class_dir):
        # Process all images (removed limit)
        img_path = os.path.join(class_dir, img_name)
        if not os.path.isfile(img_path):
            continue

        # Load and preprocess the image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not load image {img_path}. Skipping.")
            continue

        # Resize to the model's expected input size (224x224)
        img_resized = cv2.resize(img, (224, 224))

        # Convert to float32, keeping pixel values in 0-255 range
        # The model's Rescaling layer will handle normalization to 0-1
        img_float = np.asarray(img_resized, dtype=np.float32)

        # Add batch dimension
        img_batch = np.expand_dims(img_float, axis=0)

        # Make prediction
        pred = model.predict(img_batch, verbose=0)
        pred_class = np.argmax(pred, axis=1)[0]

        # Store prediction and true label
        predictions.append(pred_class)
        true_labels.append(class_idx)
        count += 1

    print(f"Processed {count} images for {class_name}")

# Calculate accuracy
if len(predictions) > 0:
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nTest Results:")
    print(f"Total images processed: {len(predictions)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
else:
    print("No images were processed. Check the dataset structure.")