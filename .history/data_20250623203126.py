from argparse import ArgumentParser
import pickle
import cv2
import numpy as np
import os
import torch as th

from inverse_dynamics_model import IDMAgent

CAMERA_SCALER = 360.0 / 2400.0
DEVICE = "cuda"
RESOLUTION = (360, 240)  # width, height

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

    all_obs, all_actions = [], []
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
            obs = {"pov": frames[i]}
            act = make_noop()
            for k in actions:
                act[k] = actions[k][0, i]
            all_obs.append(obs)
            all_actions.append(act)
            idx += 1

    cap.release()

    print(f"Saving {len(all_obs)} frames to {output_dir}")
    for i, (obs, act) in enumerate(zip(all_obs, all_actions)):
        np.savez_compressed(os.path.join(output_dir, f"{i}.npz"), obs=obs, action=act)

    print("Done.")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--video", required=True, help="Input .mp4 video path")
    parser.add_argument("--model", required=True, help=".model file (pickle)")
    parser.add_argument("--weights", required=True, help=".weights file (Torch)")
    parser.add_argument("--output-dir", required=True, help="Directory to save MineRL-style .npz data")
    parser.add_argument("--n-frames", type=int, default=128)

    args = parser.parse_args()
    generate_actions_from_video(args.video, args.model, args.weights, args.output_dir, args.n_frames)
