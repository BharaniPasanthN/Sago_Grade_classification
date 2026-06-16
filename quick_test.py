import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model('sago_model.h5')

img = cv2.imread('dataset/animal/animal_0.jpg')
img_resized = cv2.resize(img, (224, 224))
img_float = np.asarray(img_resized, dtype=np.float32)
img_batch = np.expand_dims(img_float, axis=0)

pred = model.predict(img_batch, verbose=0)
pred_class = np.argmax(pred, axis=1)[0]

classes = ['animal', 'food', 'industry']
print(f"Predicted class: {classes[pred_class]}")
print(f"Prediction scores: {pred}")