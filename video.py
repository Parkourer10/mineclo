import yt_dlp

def download_playlist(playlist_url, output_path):
    # downloads a playlist in 360p resolution
    ydl_opts = {
        'format': 'bestvideo[height<=360]+bestaudio/best[height<=360]',
        'outtmpl': f'{output_path}/%(playlist_index)s - %(title)s.%(ext)s',
        '--cookies': 'cookies.txt',
        'noplaylist': False,
        'quiet': True,
        'postprocessors': [{
            'key': 'FFmpegVideoConvertor',
            'preferedformat': 'mp4',
        }],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([playlist_url])
        
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download YouTube playlist in 360p resolution.")
    parser.add_argument('url', type=str, help='URL of the YouTube playlist to download')
    parser.add_argument('path', type=str, help='Directory to save the downloaded videos')
    
    args = parser.parse_args()
    
    download_playlist(args.playlist_url, args.output_path)
    print(f"Downloaded playlist from {args.playlist_url} to {args.output_path}")