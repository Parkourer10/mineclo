import os
import json
import argparse
import cv2
import torch as th
import numpy as np

from inverse_dynamics_model import MineRLInverseDynamicsAgent  # Make sure this is imported correctly

DEVICE = "cuda" if th.cuda.is_available() else "cpu"
N_FRAMES = 10000  # Stop after these many frames

def extract_frames(video_path, max_frames=10000):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        # Resize to 360x640 (expected input)
        frame = cv2.resize(frame, (640, 360))
        frame = frame[..., ::-1]  # BGR to RGB
        frames.append(frame)
    cap.release()
    return frames

def generate_actions(video_path, model_path, weights_path, output_dir):
    print("Loading video...")
    frames = extract_frames(video_path, max_frames=N_FRAMES)
    print(f"Loaded {len(frames)} frames.")

    print("Loading IDM model...")
    agent = MineRLInverseDynamicsAgent(model_path, weights_path, device=DEVICE)

    print("Predicting actions...")
    actions = agent.predict_actions(frames)

    # Save frames as mp4
    os.makedirs(output_dir, exist_ok=True)
    out_video_path = os.path.join(output_dir, "rgb.mp4")
    out_jsonl_path = os.path.join(output_dir, "actions.jsonl")

    print("Saving video...")
    out = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 20, (640, 360))
    for frame in frames:
        frame_bgr = frame[..., ::-1]
        out.write(cv2.resize(frame_bgr, (640, 360)))
    out.release()

    print("Saving actions.jsonl...")
    with open(out_jsonl_path, "w") as f:
        for action in actions:
            json.dump(action, f)
            f.write("\n")

    print(f"Saved data to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to the input video (.mp4)")
    parser.add_argument("--model", required=True, help="Path to the .model file")
    parser.add_argument("--weights", required=True, help="Path to the .weights file")
    parser.add_argument("--output-dir", required=True, help="Directory to save generated rgb.mp4 and actions.jsonl")
    args = parser.parse_args()

    generate_actions(args.video, args.model, args.weights, args.output_dir)
