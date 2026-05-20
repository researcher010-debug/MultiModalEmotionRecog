import glob
import os
import warnings
import tqdm
import cv2

from utils import do_multi_process, get_chunks

warnings.filterwarnings("ignore", category=Warning)


def preprocess(img, clip_limit=2.0, tile_size=(8, 8)):
    img = cv2.medianBlur(img, 3)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_equalized = clahe.apply(l_)
    equalized_lab = cv2.merge((l_equalized, a, b))
    equalized_image = cv2.cvtColor(equalized_lab, cv2.COLOR_LAB2BGR)
    return equalized_image


def preprocess_video(path, sd):
    try:
        cap = cv2.VideoCapture(path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        ocap = cv2.VideoWriter(
            os.path.join(sd, os.path.basename(path)),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_width, frame_height),
        )
        while True:
            ret, img = cap.read()
            if ret:
                img = preprocess(img)
                ocap.write(img)
            else:
                break
        cap.release()
        ocap.release()
    except:
        print(path)


if __name__ == "__main__":
    DATA_DIR = "Data/data/video"
    SAVE_DIR = "Data/preprocessed/video"
    os.makedirs(SAVE_DIR, exist_ok=True)
    video_list = sorted(glob.glob(os.path.join(DATA_DIR, "*.mp4")))
    video_list = get_chunks(video_list, 8)
    for v_path in tqdm.tqdm(video_list, desc="[INFO] Preprocessing Videos :: {0} :"):
        do_multi_process(preprocess_video, v_path, SAVE_DIR)
