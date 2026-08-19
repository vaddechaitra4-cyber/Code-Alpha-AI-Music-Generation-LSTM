import os
import pickle
from music21 import converter, instrument, note, chord

# -----------------------------
# Paths
# -----------------------------
MIDI_FOLDER = "dataset/midi_files"
OUTPUT_FILE = "data/notes.pkl"

# -----------------------------
# Extract notes from MIDI files
# -----------------------------
notes = []

midi_files = [
    file for file in os.listdir(MIDI_FOLDER)
    if file.lower().endswith((".mid", ".midi"))
]

print(f"Found {len(midi_files)} MIDI files.")

if len(midi_files) == 0:
    print("ERROR: No MIDI files found in dataset/midi_files/")
    exit()

for file_name in midi_files:
    file_path = os.path.join(MIDI_FOLDER, file_name)

    print(f"\nProcessing: {file_name}")

    try:
        midi = converter.parse(file_path)

        # Flatten the musical score
        elements = midi.flatten().notes

        for element in elements:

            # Single note
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))

            # Chord
            elif isinstance(element, chord.Chord):
                chord_name = ".".join(
                    str(pitch.pitchClass) for pitch in element.pitches
                )
                notes.append(chord_name)

        print(f"Extracted notes/chords: {len(elements)}")

    except Exception as e:
        print(f"Could not process {file_name}")
        print("Error:", e)

# -----------------------------
# Save extracted notes
# -----------------------------
if len(notes) == 0:
    print("\nERROR: No notes were extracted.")
    exit()

os.makedirs("data", exist_ok=True)

with open(OUTPUT_FILE, "wb") as file:
    pickle.dump(notes, file)

print("\n" + "=" * 50)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 50)
print(f"Total notes/chords: {len(notes)}")
print(f"Saved to: {OUTPUT_FILE}")