import argparse
import logging
import os
import subprocess
import warnings
from pathlib import Path
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def dump_frames(args):
    video_dir = Path(args.video_dir)
    frame_dir = Path(args.frame_dir)
    annotation_dir = Path(args.annotation_dir)
    all_frames = args.all_frames

    # Load the list of annotated frames
    frame_list_path = annotation_dir / 'frame_list.txt'
    if not frame_list_path.exists():
        logger.error(f"frame_list.txt not found in {annotation_dir}")
        return

    frame_list = []
    with open(frame_list_path, 'r') as f:
        for line in f:
            frame_list.append(line.strip())

    # Create video to frames mapping
    video2frames = {}
    for path in frame_list:
        v_name, f_name = path.split('/')
        if v_name not in video2frames:
            video2frames[v_name] = []
        video2frames[v_name].append(f_name)

    # For each video, dump frames.
    video_names = list(video2frames.keys())
    for v_name in tqdm(video_names, desc="Dumping frames"):
        curr_video_path = video_dir / v_name
        curr_frame_out_dir = frame_dir / v_name
        
        if not curr_video_path.exists():
            logger.warning(f"Video file {curr_video_path} not found. Skipping.")
            continue

        if not curr_frame_out_dir.exists():
            curr_frame_out_dir.mkdir(parents=True, exist_ok=True)
            
            # Use ffmpeg to extract frames.
            # -loglevel panic for quiet operation
            # -i input_file
            # output_pattern
            cmd = [
                'ffmpeg', '-loglevel', 'panic', 
                '-i', str(curr_video_path), 
                str(curr_frame_out_dir / '%06d.png')
            ]
            
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                logger.error(f"FFmpeg failed for {v_name}: {e}")
                continue
            except FileNotFoundError:
                logger.error("FFmpeg not found. Please ensure it is installed and in your PATH.")
                return

            # if not keeping all frames, only keep the annotated frames included in frame_list.txt
            if not all_frames:
                keep_frames = set(video2frames[v_name])
                all_extracted = set(p.name for p in curr_frame_out_dir.glob('*.png'))
                frames_to_delete = all_extracted - keep_frames
                
                for f_to_del in frames_to_delete:
                    (curr_frame_out_dir / f_to_del).unlink()
        else:
            logger.info(f"Frame directory {curr_frame_out_dir} already exists. Skipping.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Modernized ActionGenome frame dumper")
    parser.add_argument("--video_dir", default="dataset/ag/videos",
                        help="Folder containing videos.")
    parser.add_argument("--frame_dir", default="dataset/ag/frames",
                        help="Root folder to save extracted frames.")
    parser.add_argument("--annotation_dir", default="dataset/ag/annotations",
                        help="Folder containing annotation files (frame_list.txt).")
    parser.add_argument("--all_frames", action="store_true",
                        help="Dump all frames instead of only those specified in frame_list.txt.")
    args = parser.parse_args()
    dump_frames(args)
