import os
import cv2
import numpy as np
import pandas as pd

def show_image(img):
    cv2.imshow("preview", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def load_symbol_dataset(folder):
    data = list()
    print(f"Loading images from: {folder}")
    
    if not os.path.exists(folder):
        print(f"[ERROR] Folder not found: {folder}")
        return data

    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"[WARNING] Could not read image: {file_path}")
            continue
        
        img = ~img  # Bitwise invert
        _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        img_resize = cv2.resize(thresh, (28, 28))
        _, img_resize_thresh = cv2.threshold(img_resize, 30, 255, cv2.THRESH_BINARY)
        img_flattened = np.reshape(img_resize_thresh, (784,))
        data.append(img_flattened)

    return np.array(data)

# ===== Load symbols =====
base_path = r"D:\equation_solver\Data"

data_plus = load_symbol_dataset(os.path.join(base_path, "+"))
data_plus = np.insert(data_plus, 784, 10, axis=1)
print(data_plus.shape)

data_minus = load_symbol_dataset(os.path.join(base_path, "-"))
data_minus = np.insert(data_minus, 784, 11, axis=1)
print(data_minus.shape)

data_times = load_symbol_dataset(os.path.join(base_path, "times"))
data_times = np.insert(data_times, 784, 12, axis=1)
print(data_times.shape)

data_equal = load_symbol_dataset(os.path.join(base_path, "="))
data_equal = np.insert(data_equal, 784, 13, axis=1)
print(data_equal.shape)

data_x = load_symbol_dataset(os.path.join(base_path, "X"))
data_x = np.insert(data_x, 784, 14, axis=1)
print(data_x.shape)

data_y = load_symbol_dataset(os.path.join(base_path, "y"))
data_y = np.insert(data_y, 784, 15, axis=1)
print(data_y.shape)

# ===== Combine all symbol data =====
train_data = np.concatenate((data_plus, data_minus, data_times, data_equal, data_x, data_y))

# ===== Load digit data (0–9) =====
for num in range(10):
    digit_folder = os.path.join(base_path, str(num))
    print(f"Trying to load digit {num} from: {digit_folder}")
    
    data_num = load_symbol_dataset(digit_folder)
    if data_num.size == 0:
        print(f"[WARNING] No data found for digit {num}, skipping.")
        continue
    
    data_num = np.insert(data_num, 784, num, axis=1)
    train_data = np.concatenate((train_data, data_num))

# ===== Save to CSV =====
df = pd.DataFrame(train_data, index=None)
output_path = os.path.join(os.getcwd(), 'solver_train_data.csv')
df.to_csv(output_path, index=False)
print(f"CSV saved to: {output_path}")
