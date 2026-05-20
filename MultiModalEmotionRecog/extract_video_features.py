import glob
import os
import warnings

import cv2
import numpy as np
import torch
import tqdm
from transformers import ViTModel, ViTImageProcessor

warnings.filterwarnings("ignore", category=Warning)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_video_feature(path, model, processor):

    cap = cv2.VideoCapture(path)
    frames = []

    while True:
        ret, img = cap.read()

        if ret:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img)
        else:
            break

    cap.release()

    if len(frames) == 0:
        return np.zeros(768)

    inputs = processor(images=frames, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    # CLS token representation
    features = outputs.last_hidden_state[:, 0, :]

    features = features.cpu().numpy()

    # average all frame embeddings
    return features.mean(axis=0)


if __name__ == "__main__":

    DATA_DIR = "Data/preprocessed/video"
    SAVE_DIR = "Data/features"

    os.makedirs(SAVE_DIR, exist_ok=True)

    video_list = sorted(glob.glob(os.path.join(DATA_DIR, "*.mp4")))

    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = ViTModel.from_pretrained("google/vit-base-patch16-224").to(DEVICE)

    X = []
    Y = []

    for v_path in tqdm.tqdm(video_list, desc="[INFO] Extracting Video Features"):

        v_name = os.path.basename(v_path)

        feature = get_video_feature(v_path, model, processor)

        X.append(feature)
        Y.append(v_name.split(".")[0].split("_")[-1])

    X = np.array(X)
    Y = np.array(Y)

    sp = os.path.join(SAVE_DIR, "video.npz")

    print("[INFO] Video Features Shape :: {}".format(X.shape))
    print("[INFO] Saving Video Features :: {}".format(sp))

    np.savez(sp, video_x=X, video_y=Y)