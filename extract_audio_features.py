import glob
import os
import warnings

import librosa
import numpy as np
import tqdm

warnings.filterwarnings("ignore", category=Warning)

def get_audio_feature(path):

    # Load audio
    y, sr = librosa.load(path, sr=None)

    features = []

    # ---------------------------
    # 1. Mel Spectrogram
    # ---------------------------
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    mel_mean = np.mean(mel_db, axis=1)
    mel_std = np.std(mel_db, axis=1)

    features.append(mel_mean)
    features.append(mel_std)

    # ---------------------------
    # 2. Zero Crossing Rate
    # ---------------------------
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append([np.mean(zcr), np.std(zcr)])

    # ---------------------------
    # 3. Spectral Centroid
    # ---------------------------
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append([np.mean(centroid), np.std(centroid)])

    # ---------------------------
    # 4. Spectral Bandwidth
    # ---------------------------
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features.append([np.mean(bandwidth), np.std(bandwidth)])

    # ---------------------------
    # 5. Spectral Rolloff
    # ---------------------------
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features.append([np.mean(rolloff), np.std(rolloff)])

    # Combine all features
    feature_vector = np.hstack(features)

    return feature_vector


if __name__ == "__main__":

    DATA_DIR = "Data/preprocessed/audio"
    SAVE_DIR = "Data/features"

    os.makedirs(SAVE_DIR, exist_ok=True)

    audio_list = sorted(glob.glob(os.path.join(DATA_DIR, "*.wav")))

    X = []
    Y = []

    for a_path in tqdm.tqdm(audio_list, desc="[INFO] Extracting Audio Features :"):

        a_name = os.path.basename(a_path)

        X.append(get_audio_feature(a_path))
        Y.append(a_name.split(".")[0].split("_")[-1])

    X = np.array(X)
    Y = np.array(Y)

    sp = os.path.join(SAVE_DIR, "audio.npz")

    print("[INFO] Audio Features Shape :: {0}".format(X.shape))
    print("[INFO] Saving Audio Features :: {0}".format(sp))

    np.savez(sp, audio_x=X, audio_y=Y)