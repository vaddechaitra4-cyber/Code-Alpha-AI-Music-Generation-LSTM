# AI Music Generation using LSTM

## Project Overview

This project is an AI-based music generation system that uses a Long Short-Term Memory (LSTM) neural network to learn patterns from MIDI music sequences and generate new musical compositions.

The system processes symbolic MIDI music data, extracts notes and chords, converts them into numerical sequences, and trains an LSTM model to predict the next musical element. The generated sequence is then converted back into a MIDI file that can be played as music.

## Objectives

- Collect and process MIDI music data.
- Extract musical notes and chords from MIDI files.
- Convert musical sequences into numerical representations.
- Train an LSTM neural network to learn musical patterns.
- Generate new musical sequences using the trained model.
- Convert generated sequences into a MIDI file.
- Play the generated AI music.

## Project Workflow

MIDI Dataset
    ↓
Data Preprocessing
    ↓
Note and Chord Extraction
    ↓
Sequence Creation
    ↓
LSTM Model Training
    ↓
Next Note Prediction
    ↓
AI Music Generation
    ↓
MIDI File Creation
    ↓
Music Playback

## Model Architecture

The project uses a sequence-based LSTM neural network consisting of:

- Embedding Layer
- LSTM Layer
- Dropout Layer
- LSTM Layer
- Dropout Layer
- Dense Softmax Output Layer

The model predicts the next musical note or chord based on previously learned sequences.

## Technologies Used

- Python
- TensorFlow
- Keras
- Music21
- NumPy
- Matplotlib
- LSTM Neural Networks
- MIDI

## Project Structure

AI_Music_Generation/
│
├── dataset/
│   └── midi_files/
│
├── data/
│   ├── notes.pkl
│   └── vocabulary.pkl
│
├── models/
│   └── music_lstm.keras
│
├── output/
│   └── generated_music.mid
│
├── preprocess.py
├── train.py
├── generate.py
├── play_midi.py
├── requirements.txt
└── README.md

## Installation

Create and activate a Python virtual environment:

    python -m venv venv

Activate the environment on Windows:

    venv\Scripts\activate

Install the required packages:

    pip install -r requirements.txt

## How to Run

### 1. Preprocess MIDI Data

    python preprocess.py

This extracts notes and chords from the MIDI dataset and saves the processed data to:

    data/notes.pkl

### 2. Train the LSTM Model

    python train.py

The trained model is saved as:

    models/music_lstm.keras

### 3. Generate New Music

    python generate.py

The generated composition is saved as:

    output/generated_music.mid

### 4. Play the Generated Music

    python play_midi.py

## Results

The trained LSTM model successfully learned sequential patterns from the MIDI dataset and generated a new musical sequence.

The generated composition was successfully converted into a MIDI file and played using the MIDI playback process.

## Key Learning Outcomes

- Understanding symbolic music representation.
- MIDI data preprocessing.
- Sequential data preparation.
- LSTM neural network implementation.
- Model training and prediction.
- AI-based music generation.
- MIDI file generation and playback.

## Future Improvements

- Train the model using a larger and more diverse MIDI dataset.
- Experiment with different LSTM architectures.
- Add temperature-based sampling controls.
- Generate longer musical compositions.
- Add automatic MIDI-to-audio conversion.
- Develop a web interface for interactive music generation.

## Conclusion

This project demonstrates how deep learning and sequence modeling can be applied to symbolic music generation. By learning patterns from MIDI sequences using an LSTM neural network, the system can generate new musical compositions and save them as playable MIDI files.