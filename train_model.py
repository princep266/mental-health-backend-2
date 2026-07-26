import os
import pandas as pd
import numpy as np
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D
from  keras.preprocessing.image import load_img
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

def createdataframe(dir_path):
    image_paths = []
    labels = []
    if not os.path.exists(dir_path):
        print(f"Directory not found: {dir_path}")
        return image_paths, labels
        
    for label in os.listdir(dir_path):
        label_dir = os.path.join(dir_path, label)
        if os.path.isdir(label_dir):
            for imagename in os.listdir(label_dir):
                image_paths.append(os.path.join(label_dir, imagename))
                labels.append(label)
            print(label, "completed")
    return image_paths, labels

def extract_features(images):
    features = []
    for image in tqdm(images):
        try:
            img = load_img(image, color_mode='grayscale', target_size=(48, 48))
            img = np.array(img)
            features.append(img)
        except Exception as e:
            print(f"Error loading image {image}: {e}")
    
    features = np.array(features)
    # Check if features is empty
    if len(features) == 0:
        return np.array([])
        
    features = features.reshape(len(features), 48, 48, 1)
    return features

def train_model():
    TRAIN_DIR = 'images/train'
    TEST_DIR = 'images/test'

    print("Loading training data...")
    train = pd.DataFrame()
    image_paths, labels = createdataframe(TRAIN_DIR)
    if not image_paths:
        print("No training images found. Please check 'images/train' directory.")
        return
        
    train['image'] = image_paths
    train['label'] = labels

    print("\nLoading test data...")
    test = pd.DataFrame()
    test_image_paths, test_labels = createdataframe(TEST_DIR)
    test['image'] = test_image_paths
    test['label'] = test_labels

    print("\nExtracting features for training data...")
    train_features = extract_features(train['image'])
    
    print("\nExtracting features for test data...")
    test_features = extract_features(test['image'])

    if len(train_features) == 0:
        print("Failed to extract features from training data.")
        return

    # Normalize
    x_train = train_features / 255.0
    x_test = test_features / 255.0

    # Encode labels
    le = LabelEncoder()
    le.fit(train['label'])
    y_train = le.transform(train['label'])
    y_test = le.transform(test['label'])
    
    num_classes = len(le.classes_)
    y_train = to_categorical(y_train, num_classes=num_classes)
    y_test = to_categorical(y_test, num_classes=num_classes)

    # Model Architecture
    model = Sequential()
    # Convolutional layers
    model.add(Conv2D(128, kernel_size=(3,3), activation='relu', input_shape=(48,48,1)))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.4))

    model.add(Conv2D(256, kernel_size=(3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.4))

    model.add(Conv2D(512, kernel_size=(3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.4))

    model.add(Conv2D(512, kernel_size=(3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.4))

    model.add(Flatten())
    # Fully connected layers
    model.add(Dense(512, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.3))
    # Output layer
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train
    print("\nStarting training...")
    # Reduced epochs for demonstration/quick run. Adjust as needed (e.g., 100)
    EPOCHS = 30 
    BATCH_SIZE = 128
    
    model.fit(x=x_train, y=y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, validation_data=(x_test, y_test))

    # Save model
    print("\nSaving model...")
    model_json = model.to_json()
    with open("emotiondetector.json", 'w') as json_file:
        json_file.write(model_json)
    model.save("emotiondetector.h5")
    print("Model saved as 'emotiondetector.json' and 'emotiondetector.h5'")

if __name__ == "__main__":
    train_model()
