import glob
import os
import warnings
import pandas as pd
import numpy as np
import torch
import tqdm
from transformers import BertModel, BertTokenizer

csv_path = "Data/source/dev_sent_emo.csv"
df = pd.read_csv(csv_path)

warnings.filterwarnings("ignore", category=Warning)

MAX_LEN = 128

def get_text_feature(text, tokenizer, model):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length"
    )

    try:
        with torch.no_grad():
            outputs = model(**inputs)

        # CLS token embedding (recommended for sentence features)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        features = cls_embedding.cpu().numpy()

        return features[0].flatten()

    except:
        return np.zeros(768)


if __name__ == "__main__":

    DATA_DIR = "Data/preprocessed/text"
    SAVE_DIR = "Data/features"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load BERT
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")

    X = []
    Y = []
    
    # -------------------------
    # Remove mismatched files
    # -------------------------

    TEXT_DIR = "Data/preprocessed/text"
    VIDEO_DIR = "Data/preprocessed/video"
    AUDIO_DIR = "Data/preprocessed/audio"


    text_list = sorted(glob.glob(os.path.join(DATA_DIR, "*.txt")))

    count=0
    for t_path in tqdm.tqdm(text_list, desc="[INFO] Extracting Text Features"):
        t_name = os.path.basename(t_path)
        v_name = t_name.replace('.txt', '.mp4')
        a_name = t_name.replace('.txt', '.wav')
        if not os.path.isfile(f'{VIDEO_DIR}/{v_name}'):
            continue
        if not os.path.isfile(f'{AUDIO_DIR}/{a_name}'):
            continue
        name = t_name.split(".")[0]
        parts = name.split("_")
        dialogue_id = int(parts[0].replace("dia",""))
        utterance_id = int(parts[1].replace("utt",""))
        sentiment = parts[2]
        
        row = df[
            (df["Dialogue_ID"] == dialogue_id) &
            (df["Utterance_ID"] == utterance_id) &
            (df["Sentiment"] == sentiment)
        ]
        emotion = row["Emotion"].values[0]
        print(t_name, emotion)
        t_name = os.path.basename(t_path)

        with open(t_path) as f:
            feature = get_text_feature(f.read(), tokenizer, model)

        X.append(feature)
        Y.append(emotion)
        count+=1
    print(count)
    X = np.array(X)
    Y = np.array(Y)

    sp = os.path.join(SAVE_DIR, "text.npz")

    print("[INFO] Text Features Shape :: {}".format(X.shape))
    print("[INFO] Saving Text Features :: {}".format(sp))

    np.savez(sp, text_x=X, text_y=Y)