"""
this process the frames and actions and makes them suitable for training and then saves then to a .npy file

datastructure:
data/
    - annotations.json # contains the actions for all frames
    - frames-00xxx.png/ # contains the frames
    
thanks to my minecraft mod
"""
import os
import json
import cv2
import numpy as np
from tqdm import tqdm 
from agent import resize_image, AGENT_RESOLUTION #TODO: maybe optimise this?

FRAMES_DIR = "data/"
ACTIONS_JSON = "data/annotations.json"
OUTPUT_FN = "data"
# ===============
KEYBOARD_BUTTON_MAPPING = {
    "key.keyboard.escape" :"ESC",
    "key.keyboard.s" :"back",
    "key.keyboard.q" :"drop",
    "key.keyboard.w" :"forward",
    "key.keyboard.1" :"hotbar.1",
    "key.keyboard.2" :"hotbar.2",
    "key.keyboard.3" :"hotbar.3",
    "key.keyboard.4" :"hotbar.4",
    "key.keyboard.5" :"hotbar.5",
    "key.keyboard.6" :"hotbar.6",
    "key.keyboard.7" :"hotbar.7",
    "key.keyboard.8" :"hotbar.8",
    "key.keyboard.9" :"hotbar.9",
    "key.keyboard.e" :"inventory",
    "key.keyboard.space" :"jump",
    "key.keyboard.a" :"left",
    "key.keyboard.d" :"right",
    "key.keyboard.left.shift" :"sneak",
    "key.keyboard.left.control" :"sprint",
    "key.keyboard.f" :"swapHands",
}

NOOP_ACTION = {
    "ESC": 0,
    "back": 0,
    "drop": 0,
    "forward": 0,
    "hotbar.1": 0,
    "hotbar.2": 0,
    "hotbar.3": 0,
    "hotbar.4": 0,
    "hotbar.5": 0,
    "hotbar.6": 0,
    "hotbar.7": 0,
    "hotbar.8": 0,
    "hotbar.9": 0,
    "inventory": 0,
    "jump": 0,
    "left": 0,
    "right": 0,
    "sneak": 0,
    "sprint": 0,
    "swapHands": 0,
    "camera": np.array([0, 0]),
    "attack": 0,
    "use": 0,
    "pickItem": 0,
}
RELEVANT_KEYS = [k for k in NOOP_ACTION.keys() if k != "camera"]
#=====
def normalize_action(raw_action):
    full_action = NOOP_ACTION.copy()
    full_action.update(raw_action)
    return full_action

def process():
    with open(ACTIONS_JSON) as f:
        actions = json.load(f)
    sorted_frames = sorted(actions.keys())
    data = []

    for i in tqdm(range(len(sorted_frames) - 1)):
        f0 = sorted_frames[i]
        f1 = sorted_frames[i + 1]

        path0 = os.path.join(FRAMES_DIR, f0)
        path1 = os.path.join(FRAMES_DIR, f1)

        if not os.path.exists(path0) or not os.path.exists(path1):
            print(f"Missing frame: {f0} or {f1}, skipping...")
            continue

        img0 = cv2.cvtColor(cv2.imread(path0), cv2.COLOR_BGR2RGB)
        img1 = cv2.cvtColor(cv2.imread(path1), cv2.COLOR_BGR2RGB)

        img0 = resize_image(img0, AGENT_RESOLUTION)
        img1 = resize_image(img1, AGENT_RESOLUTION)

        act = normalize_action(actions[f0])
        buttons = [act[k] for k in RELEVANT_KEYS]
        camera = np.array(act["camera"], dtype=np.float32)

        data.append({
            "obs_t": img0.astype(np.uint8),
            "obs_tp1": img1.astype(np.uint8),
            "buttons": np.array(buttons, dtype=np.int64),
            "camera": camera,
        })

    np.save(OUTPUT_FN, data)
    print(f"Saved {len(data)} samples to {OUTPUT_FN}")

if __name__ == "__main__":
    process()
