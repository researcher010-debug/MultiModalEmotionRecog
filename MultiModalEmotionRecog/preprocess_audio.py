import glob
import librosa
import pywt
import soundfile
import tqdm
from matplotlib import pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore', category=Warning)
plt.rcParams["font.family"] = "Roboto Mono"


def preprocess(dat):
    pad_ = False
    w = pywt.Wavelet("sym4")
    threshold = 0.1666
    try:
        maxlev = pywt.swt_max_level(len(dat))
        coeffs = pywt.swt(dat, w, level=maxlev)
    except ValueError:
        dat = dat.tolist() + [0]
        maxlev = pywt.swt_max_level(len(dat))
        coeffs = pywt.swt(dat, w, level=maxlev)
        pad_ = True
    for i in range(len(coeffs)):
        ca = []
        for j in range(len(coeffs[i])):
            ca.append(pywt.threshold(coeffs[i][j], threshold * max(coeffs[i][j])))
        coeffs[i] = ca
    recon = pywt.iswt(coeffs, w)
    return recon[:-1] if pad_ else recon


def plot_data(dat1, dat2, path):
    plt.figure()
    plt.plot(range(len(dat1)), dat1, label="Source")
    plt.plot(range(len(dat2)), dat2, label="NoiseRemoved")
    plt.xlabel("Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.cla()
    plt.close()


if __name__ == "__main__":
    DATA_DIR = "Data/data/audio"
    SAVE_DIR = "Data/preprocessed/audio"
    os.makedirs(SAVE_DIR, exist_ok=True)
    audio_list = sorted(glob.glob(os.path.join(DATA_DIR, "*.wav")))
    for a_path in tqdm.tqdm(audio_list, desc="[INFO] Preprocessing Audio :"):
        a_name = os.path.basename(a_path)
        t, sr = librosa.load(a_path, sr=None, mono=True)
        rt = preprocess(t)
        plot_data(t, rt, os.path.join(SAVE_DIR, a_name.replace(".wav", ".png")))
        soundfile.write(os.path.join(SAVE_DIR, a_name), rt, sr)
