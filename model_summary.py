from tensorflow.keras.models import model_from_json

# Load model architecture
with open("Models/solver_model.json", "r") as json_file:
    loaded_model_json = json_file.read()
model = model_from_json(loaded_model_json)

# Load weights
model.load_weights("Models/solver_model_weights.h5")

# Show summary
model.summary()

with open('model_summary.txt', 'w') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))

