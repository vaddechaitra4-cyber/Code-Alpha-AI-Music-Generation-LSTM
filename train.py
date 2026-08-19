import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint

# -----------------------------
# Settings
# -----------------------------
NOTES_FILE = "data/notes.pkl"
MODEL_FILE = "models/music_lstm.keras"

SEQUENCE_LENGTH = 100
EPOCHS = 30
BATCH_SIZE = 64

# -----------------------------
# Load notes
# -----------------------------
print("Loading processed music data...")

with open(NOTES_FILE, "rb") as file:
    notes = pickle.load(file)

print(f"Total notes/chords: {len(notes)}")

# -----------------------------
# Create vocabulary
# -----------------------------
unique_notes = sorted(set(notes))

print(f"Unique notes/chords: {len(unique_notes)}")

note_to_int = {
    note: number for number, note in enumerate(unique_notes)
}

int_to_note = {
    number: note for note, number in note_to_int.items()
}

# -----------------------------
# Create training sequences
# -----------------------------
network_input = []
network_output = []

for i in range(len(notes) - SEQUENCE_LENGTH):
    sequence = notes[i:i + SEQUENCE_LENGTH]
    target = notes[i + SEQUENCE_LENGTH]

    network_input.append(
        [note_to_int[note] for note in sequence]
    )

    network_output.append(
        note_to_int[target]
    )

X = np.array(network_input, dtype=np.int32)
y = np.array(network_output, dtype=np.int32)

print(f"Training sequences: {len(X)}")
print(f"Input shape: {X.shape}")
print(f"Output shape: {y.shape}")

# -----------------------------
# Build LSTM model
# -----------------------------
model = Sequential([
    Embedding(
        input_dim=len(unique_notes),
        output_dim=128
    ),

    LSTM(256, return_sequences=True),

    Dropout(0.3),

    LSTM(256),

    Dropout(0.3),

    Dense(len(unique_notes), activation="softmax")
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Save best model
# -----------------------------
os.makedirs("models", exist_ok=True)

checkpoint = ModelCheckpoint(
    MODEL_FILE,
    monitor="loss",
    save_best_only=True,
    verbose=1
)

# -----------------------------
# Train model
# -----------------------------
print("\nStarting LSTM training...\n")

history = model.fit(
    X,
    y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint],
    verbose=1
)

# -----------------------------
# Save vocabulary
# -----------------------------
with open("data/vocabulary.pkl", "wb") as file:
    pickle.dump(
        {
            "note_to_int": note_to_int,
            "int_to_note": int_to_note
        },
        file
    )

print("\n" + "=" * 60)
print("LSTM TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"Model saved to: {MODEL_FILE}")
print("Vocabulary saved to: data/vocabulary.pkl")