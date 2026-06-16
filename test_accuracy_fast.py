import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time

print("=" * 60)
print("MODEL ACCURACY TEST - Complete Dataset Evaluation")
print("=" * 60)

# Load the model
print("\n[1/4] Loading model...")
model = tf.keras.models.load_model('sago_model.h5')
print("[OK] Model loaded successfully")

# Class names
classes = ['animal', 'food', 'industry']
data_dir = 'dataset'

# Storage for results
predictions = []
true_labels = []
results_per_class = {cls: {'correct': 0, 'total': 0} for cls in classes}

print("\n[2/4] Processing images...")
start_time = time.time()

# Process images efficiently using call() instead of predict()
for class_idx, class_name in enumerate(classes):
    class_dir = os.path.join(data_dir, class_name)
    if not os.path.exists(class_dir):
        print(f"[ERROR] Directory {class_dir} not found")
        continue

    image_files = [f for f in os.listdir(class_dir) if f.endswith('.jpg')]
    print(f"\n  Processing {class_name}: {len(image_files)} images...")

    for i, img_name in enumerate(image_files):
        img_path = os.path.join(class_dir, img_name)
        
        # Load and preprocess image
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_resized = cv2.resize(img, (224, 224))
        img_float = np.asarray(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_float, axis=0)

        # Make prediction using call() directly instead of predict()
        pred = model(img_batch, training=False)
        pred_class = np.argmax(pred.numpy(), axis=1)[0]

        # Store results
        predictions.append(pred_class)
        true_labels.append(class_idx)
        
        # Track per-class accuracy
        results_per_class[class_name]['total'] += 1
        if pred_class == class_idx:
            results_per_class[class_name]['correct'] += 1

        # Progress indicator
        if (i + 1) % 50 == 0:
            print(f"    Processed {i + 1}/{len(image_files)}")

    class_acc = results_per_class[class_name]['correct'] / results_per_class[class_name]['total']
    print(f"  [OK] {class_name}: {results_per_class[class_name]['correct']}/{results_per_class[class_name]['total']} correct ({class_acc*100:.2f}%)")

elapsed = time.time() - start_time

# Calculate overall accuracy
print("\n[3/4] Calculating metrics...")
overall_accuracy = accuracy_score(true_labels, predictions)

print("\n[4/4] Results Summary")
print("=" * 60)
print(f"Total images processed: {len(predictions)}")
print(f"Overall Accuracy: {overall_accuracy * 100:.2f}%")
print(f"Processing time: {elapsed:.2f} seconds")
print(f"Average time per image: {elapsed/len(predictions)*1000:.2f} ms")
print("=" * 60)

# Detailed per-class results
print("\nPer-Class Accuracy:")
for cls in classes:
    acc = results_per_class[cls]['correct'] / results_per_class[cls]['total']
    print(f"  {cls.capitalize()}: {acc*100:.2f}% ({results_per_class[cls]['correct']}/{results_per_class[cls]['total']})")

# Classification report
print("\nDetailed Classification Report:")
print(classification_report(true_labels, predictions, target_names=classes))

# Confusion matrix
cm = confusion_matrix(true_labels, predictions)
print("Confusion Matrix:")
print(cm)
print("\n" + "=" * 60)
print("[OK] Accuracy test completed successfully!")
print("=" * 60)
