import os
import cv2
import numpy as np
import pickle
import torch
from inverse_dynamics_model import IDMAgent
from data import make_noop

DEVICE = "cuda"  # or "cpu"
RESOLUTION = (640, 360)
VPT_RESOLUTION = (64, 64)

def load_idm(model_path, weights_path, device):
    with open(model_path, "rb") as f:
        agent_parameters = pickle.load(f)
    net_kwargs = agent_parameters["model"]["args"]["net"]["args"]
    pi_head_kwargs = agent_parameters["model"]["args"]["pi_head_opts"]
    pi_head_kwargs["temperature"] = float(pi_head_kwargs["temperature"])
    agent = IDMAgent(idm_net_kwargs=net_kwargs, pi_head_kwargs=pi_head_kwargs, device=device)
    agent.load_weights(weights_path)
    return agent

def process_video(video_path, agent, out_dir, episode_idx, frames_per_episode=1024):
    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"Failed to open video {video_path}"
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    while True:
        camera_frames = []
        actions_list = []

        for _ in range(frames_per_episode):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, RESOLUTION)
            rgb = frame[..., ::-1]
            camera_frames.append(rgb)

        if not camera_frames:
            break

        stacked = np.stack(camera_frames)
        pred_actions = agent.predict_actions(stacked)

        for i in range(len(stacked)):
            resized = cv2.resize(stacked[i], VPT_RESOLUTION)
            camera_frames[i] = resized.astype(np.uint8)

            act = make_noop()
            for key in pred_actions:
                val = pred_actions[key][0, i]
                act[key] = val.item() if isinstance(val, (np.generic, np.ndarray)) else val
            actions_list.append(act)

        episode_dir = os.path.join(out_dir, f"{video_name}_ep{episode_idx:04d}")
        os.makedirs(episode_dir, exist_ok=True)
        np.save(os.path.join(episode_dir, "camera.npy"), np.array(camera_frames, dtype=np.uint8))
        np.save(os.path.join(episode_dir, "actions.npy"), np.array(actions_list, dtype=object))
        print(f"Saved {episode_dir} with {len(camera_frames)} frames")

        del stacked, camera_frames, actions_list, pred_actions
        if "cuda" in DEVICE:
            torch.cuda.empty_cache()

        episode_idx += 1

    cap.release()
    return episode_idx

def main(video_dir, model_path, weights_path, out_dir, frames_per_episode=1024):
    video_paths = sorted([
        os.path.join(video_dir, f)
        for f in os.listdir(video_dir)
        if f.endswith(".mp4")
    ])
    assert video_paths, "No video files found in input directory."

    agent = load_idm(model_path, weights_path, device=DEVICE)
    episode_idx = 0
    for video_path in video_paths:
        episode_idx = process_video(video_path, agent, out_dir, episode_idx, frames_per_episode)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", required=True, help="Directory containing .mp4 videos")
    parser.add_argument("--model", required=True, help="Path to .model file")
    parser.add_argument("--weights", required=True, help="Path to .weights file")
    parser.add_argument("--out-dir", required=True, help="Output dataset directory")
    parser.add_argument("--frames-per-episode", type=int, default=1024)
    args = parser.parse_args()

    main(args.video_dir, args.model, args.weights, args.out_dir, args.frames_per_episode)
