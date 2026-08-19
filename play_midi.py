from music21 import converter
import os

MIDI_FILE = "output/generated_music.mid"

if not os.path.exists(MIDI_FILE):
    print("ERROR: Generated MIDI file not found.")
    exit()

print("Loading generated music...")

score = converter.parse(MIDI_FILE)

print("MIDI file loaded successfully.")
print("Opening MIDI playback...")

try:
    score.show("midi")
except Exception as e:
    print("\nPlayback could not start automatically.")
    print("MIDI file is still successfully generated.")
    print("File:", MIDI_FILE)
    print("Reason:", e)