import sounddevice as sd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import datetime
import os
import tensorflow as tf
import soundfile as sf  # To save recorded audio as a WAV file

# Define class labels
CLASS_LABELS = ["Busy street", "Construction", "Park"]

# Audio parameters
SAMPLE_RATE = 44100  # Adjust based on microphone
DURATION = 20  # 20 seconds total recording
CHUNK_DURATION = 5  # 5 seconds per chunk

# Directories for saving files
OUTPUT_DIR = "spectrograms"
AUDIO_DIR = "audio_files"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
if not os.path.exists(AUDIO_DIR):
    os.makedirs(AUDIO_DIR)

# Load the TensorFlow Lite model
MODEL_PATH = 'model.tflite'
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

def record_audio(duration, sample_rate=SAMPLE_RATE):
    """Records audio for the specified duration and saves it as a .wav file."""
    print(f"Recording for {duration} seconds...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype=np.float32)
    sd.wait()  # Wait until recording is finished
    print("Recording finished")

    # Save the recorded audio file
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_filename = os.path.join(AUDIO_DIR, f"recorded_audio_{timestamp}.wav")
    sf.write(audio_filename, audio, sample_rate)
    print(f"Audio saved: {audio_filename}")

    return np.squeeze(audio), audio_filename

def generate_spectrogram(audio, sr=SAMPLE_RATE, filename=None):
    """Generates a mel spectrogram from audio and saves it as an image."""
    spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, fmax=8000)
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

    fig, ax = plt.subplots(figsize=(3, 3))
    ax.set_axis_off()
    librosa.display.specshow(spectrogram_db, sr=sr, x_axis=None, y_axis=None)

    if filename:
        plt.savefig(filename, format='png', bbox_inches='tight', pad_inches=0)
        plt.close(fig)  # Close plot to free memory

def split_and_generate_spectrograms(audio_data, sample_rate=SAMPLE_RATE, chunk_duration=CHUNK_DURATION):
    """Splits audio into chunks and generates spectrograms for each chunk."""
    num_chunks = int(len(audio_data) / (chunk_duration * sample_rate))

    filenames = []
    for i in range(num_chunks):
        start = i * chunk_duration * sample_rate
        end = (i + 1) * chunk_duration * sample_rate
        chunk_audio = audio_data[start:end]

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(OUTPUT_DIR, f"spectrogram_{timestamp}_{i+1}.png")
        filenames.append(filename)

        generate_spectrogram(chunk_audio, sr=sample_rate, filename=filename)
        print(f"Spectrogram saved: {filename}")
    
    return filenames

def load_and_preprocess_spectrogram(file_path):
    """Loads and preprocesses the spectrogram for model input."""
    img = tf.keras.preprocessing.image.load_img(file_path, target_size=(128, 128))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Normalize image
    return img_array

def run_inference_on_spectrograms(filenames):
    """Runs inference on the generated spectrograms."""
    for filename in filenames:
        input_data = load_and_preprocess_spectrogram(filename)

        # Run inference
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        # Get model predictions
        predictions = interpreter.get_tensor(output_details[0]['index'])

        # Get the class with the highest probability
        predicted_index = np.argmax(predictions)
        predicted_class = CLASS_LABELS[predicted_index]
        confidence = np.max(predictions) * 100

        print(f"Predicted Noise Category for {filename}: {predicted_class} ({confidence:.2f}%)")

def main():
    # Record audio and save it as a .wav file
    audio_data, audio_filename = record_audio(DURATION)

    # Split the audio into 5-second chunks and generate spectrograms
    filenames = split_and_generate_spectrograms(audio_data)

    # Run inference on spectrograms
    run_inference_on_spectrograms(filenames)

    print("Processing complete!")

if __name__ == "__main__":
    main()
