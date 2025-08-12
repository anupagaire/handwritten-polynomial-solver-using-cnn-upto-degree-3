import numpy as np
try:
    import cv2
except ImportError as e:
    print(f"Error importing cv2: {e}")
    print("Try downgrading NumPy with: pip install 'numpy<2.0' or reinstalling OpenCV with: pip install opencv-python")
    exit(1)
import keras
from keras.models import model_from_json
import io
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
import os
import pandas as pd

# Function to preprocess a single image
def preprocess_image(image_data):
    # Decode image from bytes (for uploaded files)
    img_array = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not load image")
    
    # Resize to 28x28 (same as training data)
    img = cv2.resize(img, (28, 28))
    
    # Normalize pixel values to [0, 1]
    img = img.astype('float32') / 255.0
    
    # Reshape to (1, 28, 28, 1) for model input
    img = img.reshape(1, 28, 28, 1)
    
    return img, image_data

# Load the model architecture from JSON
MODEL_JSON_PATH = "/Users/anupagaire/Documents/equation_solver/Models/solver_model.json"
try:
    if not os.path.exists(MODEL_JSON_PATH):
        print(f"Error: '{MODEL_JSON_PATH}' not found. Please check the file path.")
        exit(1)
    with open(MODEL_JSON_PATH, "r") as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json)
except Exception as e:
    print(f"Error loading model JSON: {e}")
    exit(1)

# Load the model weights
MODEL_WEIGHTS_PATH = "/Users/anupagaire/Documents/equation_solver/Models/solver_model_weights.h5"
try:
    if not os.path.exists(MODEL_WEIGHTS_PATH):
        print(f"Error: '{MODEL_WEIGHTS_PATH}' not found. Please check the file path.")
        exit(1)
    model.load_weights(MODEL_WEIGHTS_PATH)
except Exception as e:
    print(f"Error loading model weights: {e}")
    exit(1)

# Compile the model (same as during training)
model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])

# Option: Test with validation data (uncomment to use)
print("Testing with validation data...")
df_train = pd.read_csv('/Users/anupagaire/Documents/equation_solver/Preprocessing/solver_train_data.csv')
df_train = df_train.sample(frac=1)
labels = df_train.pop('784')
y_val = keras.utils.to_categorical(labels, num_classes=16).astype('float32')
x_val = df_train.to_numpy().reshape((-1, 28, 28, 1)).astype('float32') / 255
val_predictions = model.predict(x_val[:5])
for i in range(5):
    pred_class = np.argmax(val_predictions[i])
    true_class = np.argmax(y_val[i])
    print(f"Validation Sample {i+1}: True: {true_class}, Predicted: {pred_class}")
    plt.figure(figsize=(2, 2))
    plt.imshow(x_val[i].reshape(28, 28), cmap='gray')
    plt.title(f"True: {true_class}, Predicted: {pred_class}")
    plt.axis('off')
    plt.show()

# Upload images using file dialog
root = Tk()
root.withdraw()
print("Select your PNG or JPEG images:")
image_files = filedialog.askopenfilenames(filetypes=[("Image files", "*.png *.jpg *.jpeg")])
if not image_files:
    print("No images selected. Exiting.")
    exit(1)

uploaded = {f: open(f, 'rb').read() for f in image_files}

# List to store predictions
predictions = []

# Process each uploaded image and predict
for image_name in image_files:
    image_data = uploaded[image_name]
    
    try:
        # Preprocess the image
        processed_image, raw_image_data = preprocess_image(image_data)
        
        # Make prediction
        pred = model.predict(processed_image)
        predicted_class = np.argmax(pred, axis=1)[0]
        probabilities = pred[0]
        
        # Store result
        predictions.append((image_name, predicted_class))
        
        # Display raw and preprocessed images
        img_raw = cv2.imdecode(np.frombuffer(raw_image_data, np.uint8), cv2.IMREAD_GRAYSCALE)
        plt.figure(figsize=(4, 2))
        plt.subplot(1, 2, 1)
        plt.imshow(img_raw, cmap='gray')
        plt.title(f"Raw: {image_name.split('/')[-1]}")
        plt.axis('off')
        plt.subplot(1, 2, 2)
        plt.imshow(processed_image.reshape(28, 28), cmap='gray')
        plt.title(f"Preprocessed\nPredicted: {predicted_class}")
        plt.axis('off')
        plt.show()
        
        # Print probability distribution
        print(f"\nImage: {image_name.split('/')[-1]}")
        print("Probability distribution:", [f"{p:.4f}" for p in probabilities])
        print(f"Predicted Class: {predicted_class}")
        
    except ValueError as e:
        print(f"Error processing {image_name.split('/')[-1]}: {e}")

# Print final predictions
print("\nPredictions for uploaded images:")
for image_name, pred_class in predictions:
    print(f"Image: {image_name.split('/')[-1]} -> Predicted Class: {pred_class}")