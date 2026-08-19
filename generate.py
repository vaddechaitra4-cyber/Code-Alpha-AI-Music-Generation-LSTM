import os
import pickle
import numpy as np
import tensorflow as tf
from music21 import stream, note, chord, instrument

# ---------------------------------
# File paths
# ---------------------------------
MODEL_FILE = "models/music_lstm.keras"
VOCABULARY_FILE = "data/vocabulary.pkl"
OUTPUT_FILE = "output/generated_music.mid"

# ---------------------------------
# Generation settings
# ---------------------------------
SEQUENCE_LENGTH = 100
GENERATE_NOTES = 200

# ---------------------------------
# Load trained model
# ---------------------------------
print("Loading trained LSTM model...")

model = tf.keras.models.load_model(MODEL_FILE)

print("Model loaded successfully.")

# ---------------------------------
# Load vocabulary
# ---------------------------------
with open(VOCABULARY_FILE, "rb") as file:
    vocabulary = pickle.load(file)

note_to_int = vocabulary["note_to_int"]
int_to_note = vocabulary["int_to_note"]

# ---------------------------------
# Load original notes
# ---------------------------------
with open("data/notes.pkl", "rb") as file:
    notes = pickle.load(file)

# ---------------------------------
# Select random starting sequence
# ---------------------------------
start_index = np.random.randint(
    0,
    len(notes) - SEQUENCE_LENGTH - 1
)

pattern = [
    note_to_int[n]
    for n in notes[start_index:start_index + SEQUENCE_LENGTH]
]

print(f"Starting position: {start_index}")
print(f"Generating {GENERATE_NOTES} notes...")

# ---------------------------------
# Generate new notes
# ---------------------------------
prediction_output = []

for _ in range(GENERATE_NOTES):

    input_pattern = np.array(pattern[-SEQUENCE_LENGTH:])
    input_pattern = input_pattern.reshape(1, SEQUENCE_LENGTH)

    prediction = model.predict(
        input_pattern,
        verbose=0
    )[0]

    # Add randomness using temperature
    temperature = 1.0

    prediction = np.log(
        prediction + 1e-8
    ) / temperature

    exp_prediction = np.exp(prediction)

    probabilities = (
        exp_prediction /
        np.sum(exp_prediction)
    )

    index = np.random.choice(
        len(probabilities),
        p=probabilities
    )

    result = int_to_note[index]

    prediction_output.append(result)

    pattern.append(index)

print("Note generation completed.")

# ---------------------------------
# Convert notes to MIDI
# ---------------------------------
output_stream = stream.Stream()

# Add piano instrument
output_stream.append(
    instrument.Piano()
)

for pattern_note in prediction_output:

    try:

        # Chord
        if "." in pattern_note:

            notes_in_chord = pattern_note.split(".")

            chord_notes = [
                note.Note(int(n))
                for n in notes_in_chord
            ]

            new_chord = chord.Chord(chord_notes)

            output_stream.append(new_chord)

        # Single note
        else:

            new_note = note.Note(pattern_note)

            output_stream.append(new_note)

    except Exception:
        continue

# ---------------------------------
# Save MIDI
# ---------------------------------
os.makedirs("output", exist_ok=True)

output_stream.write(
    "midi",
    fp=OUTPUT_FILE
)

print("\n" + "=" * 60)
print("AI MUSIC GENERATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Generated notes: {len(prediction_output)}")
print(f"MIDI saved to: {OUTPUT_FILE}")