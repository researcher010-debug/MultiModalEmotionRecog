import os
import subprocess

import pandas as pd
import tqdm

VIDEO_DIR = "Data/data/video"
AUDIO_DIR = "Data/data/audio"
TEXT_DIR = "Data/data/text"
for d in [VIDEO_DIR, AUDIO_DIR, TEXT_DIR]:
    os.makedirs(d, exist_ok=True)


def prepare_single(path, text, sentiment):
    print(v_path)
    save_name = "{0}_{1}".format(
        os.path.basename(path).split(".")[0], sentiment.lower()
    )
    vp = os.path.join(VIDEO_DIR, "{0}.mp4".format(save_name))
    ap = os.path.join(AUDIO_DIR, "{0}.wav".format(save_name))
    tp = os.path.join(TEXT_DIR, "{0}.txt".format(save_name))
    if os.path.isfile(vp) and os.path.isfile(ap) and os.path.isfile(tp):
        return
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "quiet",
                "-y",
                "-i",
                path,
                "-q:a",
                "0",
                "-map",
                "a",
                ap,
            ]
        )
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "quiet",
                "-y",
                "-i",
                path,
                "-an",
                "-c:v",
                "copy",
                vp,
            ]
        )
        with open(tp, "w", encoding="utf8") as f:
            f.write(text)
    except Exception as e:
        print(e)


if __name__ == "__main__":
    df = pd.read_csv("Data/source/dev_sent_emo.csv")
    for v in tqdm.tqdm(df.values, desc="[INFO] Preparing Multi Modal Data :"):
        v_path = "Data/source/videos/dia{0}_utt{1}.mp4".format(v[5], v[6])
        prepare_single(v_path, v[1], v[4])
