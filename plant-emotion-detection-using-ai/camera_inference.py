import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("plant_emotion_model.h5")

class_labels = ["Healthy", "Stressed", "Diseased"]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (128,128))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    label = class_labels[np.argmax(prediction)]

    cv2.putText(frame, f"Emotion: {label}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Plant Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()