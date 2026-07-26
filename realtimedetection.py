import cv2
from keras.models import model_from_json
import numpy as np
import os

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construct paths to model files
json_path = os.path.join(script_dir, "emotiondetector.json")
weights_path = os.path.join(script_dir, "emotiondetector.h5")

# Check if files exist before trying to load them
if not os.path.exists(json_path):
    print(f"Error: Could not find emotiondetector.json at {json_path}")
    exit(1)

if not os.path.exists(weights_path):
    print(f"Error: Could not find emotiondetector.h5 at {weights_path}")
    exit(1)

# Load the model architecture
try:
    with open(json_path, "r") as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json)
except Exception as e:
    print(f"Error loading model architecture: {str(e)}")
    exit(1)

# Load model weights
try:
    model.load_weights(weights_path)
except Exception as e:
    print(f"Error loading model weights: {str(e)}")
    exit(1)

# Load OpenCV's Haar Cascade
try:
    haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(haar_file)
except Exception as e:
    print(f"Error loading face cascade: {str(e)}")
    exit(1)

# Function to preprocess image
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0  # Normalize pixel values

# Emotion labels
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 
          4: 'neutral', 5: 'sad', 6: 'surprise'}

# Initialize webcam
try:
    webcam = cv2.VideoCapture(0)
    if not webcam.isOpened():
        raise Exception("Could not open webcam")
except Exception as e:
    print(f"Error initializing webcam: {str(e)}")
    exit(1)

print("Emotion detection started. Press 'q' to quit.")

# Main loop
while True:
    ret, im = webcam.read()
    if not ret:
        print("Error reading frame from webcam")
        break

    try:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (p, q, r, s) in faces:
            # Extract face region
            image = gray[q:q+s, p:p+r]
            cv2.rectangle(im, (p, q), (p+r, q+s), (255, 0, 0), 2)
            
            # Resize and preprocess
            image = cv2.resize(image, (48, 48))
            img = extract_features(image)

            # Predict emotion
            pred = model.predict(img)
            prediction_label = labels[pred.argmax()]

            # Display result
            cv2.putText(im, prediction_label, (p-10, q-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Emotion Detection", im)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print(f"Error during processing: {str(e)}")
        break

# Cleanup
webcam.release()
cv2.destroyAllWindows()
print("Emotion detection stopped.")