import matplotlib.pyplot as plt
import re
import os

# Path to your log file
log_path = "/Users/anupagaire/Documents/equation_solver/Models/model outputs/40epoch.txt"

# Read the log file
with open(log_path, "r") as f:
    log_data = f.read()

# Lists to store metrics
epochs = []
loss = []
val_loss = []
accuracy = []
val_accuracy = []

# Regex to extract data from each epoch line
pattern = re.compile(
    r"Epoch\s+(\d+)/\d+.*?loss:\s+([\d.]+)\s+-\s+accuracy:\s+([\d.]+)\s+-\s+val_loss:\s+([\d.]+)\s+-\s+val_accuracy:\s+([\d.]+)",
    re.S
)

for match in pattern.finditer(log_data):
    ep = int(match.group(1))
    epochs.append(ep)
    loss.append(float(match.group(2)))
    accuracy.append(float(match.group(3)))
    val_loss.append(float(match.group(4)))
    val_accuracy.append(float(match.group(5)))

# Plot Loss
plt.figure(figsize=(10, 5))
plt.plot(epochs, loss, linestyle='-', label='Training Loss')      # solid
plt.plot(epochs, val_loss, linestyle=':', label='Validation Loss') # dotted
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

# Plot Accuracy
plt.figure(figsize=(10, 5))
plt.plot(epochs, accuracy, linestyle='-', label='Training Accuracy')   # solid
plt.plot(epochs, val_accuracy, linestyle=':', label='Validation Accuracy') # dotted
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()
