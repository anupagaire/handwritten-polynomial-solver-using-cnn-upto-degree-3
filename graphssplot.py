import re
import matplotlib.pyplot as plt
import os
import numpy as np

file_path = r'output1(40epoch).txt'

if not os.path.exists(file_path):
    raise FileNotFoundError(f"❌ File not found: {file_path}")

with open(file_path, 'r', encoding='utf-8') as file:
    lines = file.readlines()

epochs = []
loss = []
accuracy = []
val_loss = []
val_accuracy = []

pattern = re.compile(
    r"(?:Epoch\s+(\d+)/\d+)?[^\n]*?loss:\s*([\d.]+)\s*-\s*accuracy:\s*([\d.]+)\s*-\s*val_loss:\s*([\d.]+)\s*-\s*val_accuracy:\s*([\d.]+)"
)

seen_epochs = set()

for line in lines:
    match = pattern.search(line)
    if match:
        epoch_num = match.group(1)
        epoch = int(epoch_num) if epoch_num else len(epochs) + 1
        if epoch in seen_epochs:
            continue
        seen_epochs.add(epoch)

        epochs.append(epoch)
        loss.append(float(match.group(2)))
        accuracy.append(float(match.group(3)))
        val_loss.append(float(match.group(4)))
        val_accuracy.append(float(match.group(5)))

assert len(epochs) > 0, "❌ No training data found."
print(f"✅ Parsed {len(epochs)} epochs.")

# ========== PLOTS ========== (Only 2: Loss & Accuracy over Epochs)
plt.figure(figsize=(12, 6))

# 1. Loss over Epochs
plt.subplot(1, 2, 1)
plt.plot(epochs, loss, label='Training Loss', color='blue', marker='o')
plt.plot(epochs, val_loss, label='Validation Loss', color='orange', marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss over Epochs')
plt.legend()
plt.grid(True)

# 2. Accuracy over Epochs
plt.subplot(1, 2, 2)
plt.plot(epochs, accuracy, label='Training Accuracy', color='green', marker='o')
plt.plot(epochs, val_accuracy, label='Validation Accuracy', color='red', marker='o')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy over Epochs')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("metrics_only_loss_accuracy(40epoch).png")
plt.show()
