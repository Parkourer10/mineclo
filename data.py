import pickle
import cv2
import numpy as np
import os

from inverse_dynamics_model import IDMAgent

CAMERA_SCALER = 640.0 / 360.0
DEVICE = "cuda"
RESOLUTION = (640, 360)  # width, height

def make_noop():
    return {
        "ESC": 0, "back": 0, "drop": 0, "forward": 0,
        "hotbar.1": 0, "hotbar.2": 0, "hotbar.3": 0,
        "hotbar.4": 0, "hotbar.5": 0, "hotbar.6": 0,
        "hotbar.7": 0, "hotbar.8": 0, "hotbar.9": 0,
        "inventory": 0, "jump": 0, "left": 0, "right": 0,
        "sneak": 0, "sprint": 0, "swapHands": 0,
        "camera": np.array([0.0, 0.0], dtype=np.float32),
        "attack": 0, "use": 0, "pickItem": 0,
    }

def load_idm(model_path, weights_path):
    with open(model_path, "rb") as f:
        agent_parameters = pickle.load(f)
    net_kwargs = agent_parameters["model"]["args"]["net"]["args"]
    pi_head_kwargs = agent_parameters["model"]["args"]["pi_head_opts"]
    pi_head_kwargs["temperature"] = float(pi_head_kwargs["temperature"])
    agent = IDMAgent(idm_net_kwargs=net_kwargs, pi_head_kwargs=pi_head_kwargs, device=DEVICE)
    agent.load_weights(weights_path)
    return agent

def generate_actions_from_video(video_path, model_path, weights_path, output_dir, n_frames=128):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"Failed to open video {video_path}"

    agent = load_idm(model_path, weights_path)
    idx = 0

    while True:
        frames = []
        for _ in range(n_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, RESOLUTION)
            rgb = frame[..., ::-1]
            frames.append(rgb)
        if not frames:
            break
        frames = np.stack(frames)
        print(f"Processing batch of {len(frames)} frames...")

        actions = agent.predict_actions(frames)

        for i in range(len(frames)):
            obs = {"pov": frames[i].tolist()}  # Convert numpy array to list for JSON serialization
            act = make_noop()
            for k in actions:
                act[k] = actions[k][0, i]
            # Yield a dict with obs and act
            yield {"obs": obs, "action": act}
            idx += 1

    cap.release()
    print("Done.")
