import subprocess
from data import generate_actions_from_video
import os
import json


def download_playlist(playlist_url, output_dir):
    try:
        subprocess.run([
            'yt-dlp', '-o', f'{output_dir}/%(title)s.%(ext)s',
            '--format', '134+140',
            playlist_url, '--cookies', 'cookies.txt',
            '--merge-output-format', 'mp4',
        ], check=True)
        print(f"playlist downloaded successfully to {output_dir}")
    except subprocess.CalledProcessError as e:
        print(e)
        
def download_video(video_url, output_dir):
    try:
        subprocess.run([
            'yt-dlp', '-o', f'{output_dir}/%(title)s.%(ext)s',
            '--format', '134+140',
            video_url, '--cookies', 'cookies.txt',
            '--merge-output-format', 'mp4',
        ], check=True)
        print(f"video downloaded successfully to {output_dir}")
    except subprocess.CalledProcessError as e:
        print(e)

def flush_frames_to_json(frames, output_json):
    with open(output_json, 'a') as f:
        for frame_set in frames:
            json.dump(frame_set, f)
            f.write('\n')  # Each set on a new line

def make_data(video_path, model_path, weights_path, dataset_dir, n_frames=1024):
    output_json = os.path.join(dataset_dir, "frames.jsonl")
    # function to generate data fr6om either a playlist or a video (if playlist then propagate video step by step)
    if os.path.isdir(video_path):
        # If video_path is a directory, process all videos in the directory
        for video_file in os.listdir(video_path):
            if video_file.endswith(".mp4"):
                video_full_path = os.path.join(video_path, video_file)
                for frame_set in generate_actions_from_video(video_full_path, model_path, weights_path, dataset_dir, n_frames):
                    flush_frames_to_json([frame_set], output_json)
    else:
        for frame_set in generate_actions_from_video(video_path, model_path, weights_path, dataset_dir, n_frames):
            flush_frames_to_json([frame_set], output_json)


if __name__ == "__main__":
    option = input("Enter 'playlist' to download a playlist or 'video' to download a single video: ").strip().lower()
    output_dir = input("Enter the output directory: ").strip()
    success = False
    if option == 'playlist':
        playlist_url = input("Enter the YouTube playlist URL: ").strip()
        try:
            download_playlist(playlist_url, output_dir)
            success = True
        except Exception as e:
            print(e)
    elif option == 'video':
        video_url = input("Enter the YouTube video URL: ").strip()
        try:
            download_video(video_url, output_dir)
            success = True
        except Exception as e:
            print(e)
    else:
        print("Invalid option. Please enter 'playlist' or 'video'.")
    
    # Only proceed if download was successful and .mp4 files exist
    if success and any(f.endswith('.mp4') for f in os.listdir(output_dir)):
        make_data(output_dir, '4x_idm.model', '4x_idm.weights', 'dataset')
        print("Data generation completed.")
    else:
        print("No videos found to process.")


