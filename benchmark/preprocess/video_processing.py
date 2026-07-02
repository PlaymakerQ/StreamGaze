"""
Video processing functions for loading and handling video files.
"""

import traceback
from pathlib import Path

import cv2
import pandas as pd

from constants import Const
from .action_mapping import map_actions_to_gaze, create_segment_dataset_with_actions, seconds_to_timestamp
from .gaze_processing import (
    parse_gtea_gaze,
    parse_ego4d_gaze,
    parse_egoexo_gaze,
    parse_holoassist_gaze,
    extract_fixation_segments,
    extract_confusion_segments,
)
from .visualization import plot_gaze_segments, visualize_gaze_green_dot_red_fov


GAZE_TYPE_MAP = {
    0: 'untracked',
    1: 'fixation',
    2: 'saccade',
    3: 'unknown',
    4: 'truncated',
}


def print_processing_header(video_name, viz_only=False):
    print(f"\n{'='*60}")
    if viz_only:
        print(f"Processing (VIZ-ONLY): {video_name}")
    else:
        print(f"Processing: {video_name}")
    print(f"{'='*60}")


def make_video_output_dir(output_dir, video_name):
    video_output_dir = Path(output_dir) / video_name
    Path(video_output_dir).mkdir(parents=True, exist_ok=True)
    return video_output_dir


def load_existing_fixation_dataset(video_output_dir, video_name):
    fixation_csv = Path(video_output_dir) / f"{video_name}_fixation_dataset.csv"
    if not Path(fixation_csv).exists():
        print(f"   Fixation data not found: {fixation_csv}")
        return None

    print("Loading existing fixation data...")
    fixation_df = pd.read_csv(fixation_csv)
    print(f"   Loaded {len(fixation_df)} fixation segments")
    return fixation_df


def get_video_resolution(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return frame_width, frame_height


def load_video_frames(video_path, include_resolution=False):
    cap = cv2.VideoCapture(video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if Const.TEST == True and len(frames) >= 10:
            break

    cap.release()
    if include_resolution:
        return frames, frame_width, frame_height
    return frames


def gaze_data_to_dataframe(gaze_data, fps=None, with_time_columns=False):
    gaze_text_data = [
        [gaze_data[i, 0], gaze_data[i, 1], GAZE_TYPE_MAP[int(gaze_data[i, 2])]]
        for i in range(len(gaze_data))
    ]
    df = pd.DataFrame(gaze_text_data, columns=["px", "py", "gaze_type"])
    df['frame_idx'] = df.index

    if with_time_columns:
        df['time_seconds'] = df['frame_idx'] / fps
        df['time_ms'] = df['time_seconds'] * 1000
        df['timestamp'] = df['time_seconds'].apply(seconds_to_timestamp)

    return df


def create_fixation_dataset(fixations, df, action_data, video_name):
    if action_data is not None and fixations:
        return create_segment_dataset_with_actions(fixations, df, action_data, video_name)
    return pd.DataFrame(fixations) if fixations else pd.DataFrame()


def create_confusion_dataframe(confusion_segments, df, action_data, video_name):
    if not confusion_segments:
        return pd.DataFrame()
    if action_data is not None:
        return create_segment_dataset_with_actions(confusion_segments, df, action_data, video_name)
    return pd.DataFrame(confusion_segments)


def save_metadata_outputs(video_output_dir, video_name, df, fixation_dataset):
    df_path = Path(video_output_dir) / f"{video_name}_total_metadata.csv"
    df.to_csv(df_path, index=False)
    print(f"   Gaze dataframe saved: {df_path}")

    if not fixation_dataset.empty:
        fixation_path = Path(video_output_dir) / f"{video_name}_fixation_dataset.csv"
        fixation_dataset.to_csv(fixation_path, index=False)
        print(f"   Fixation dataset saved: {fixation_path}")


def create_timeline_visualization(
    video_output_dir,
    video_name,
    df,
    fixation_dataset,
    confusion_segments,
    action_data,
    skip_viz=False,
):
    if skip_viz:
        print("8. Skipping timeline visualization (--no-viz)")
        return

    print("8. Creating timeline visualization...")
    if not fixation_dataset.empty or confusion_segments:
        confusion_df_for_plot = create_confusion_dataframe(confusion_segments, df, action_data, video_name)
        video_duration = df['time_seconds'].max() if len(df) > 0 else None
        timeline_path = Path(video_output_dir) / f"{video_name}_timeline.png"
        plot_gaze_segments(fixation_dataset, confusion_df_for_plot, video_duration, timeline_path)
    else:
        print("   No fixation or confusion data to visualize")


def create_gaze_visualization_video(
    video_path,
    video_output_dir,
    video_name,
    df,
    fov_radius,
    fps,
    skip_viz=False,
):
    if skip_viz:
        print("9. Skipping visualization video (--no-viz)")
        return

    if len(df) == 0:
        print("9. Skipping visualization video (no valid gaze data)")
        return

    print("9. Creating visualization video with green dot + red FOV...")
    print("   Loading video frames...")
    frames = load_video_frames(video_path)
    print(f"   Total frames loaded: {len(frames)}")

    if len(frames) > 0:
        viz_path = Path(video_output_dir) / f"{video_name}_gaze_visualization.mp4"
        visualize_gaze_green_dot_red_fov(frames, df, viz_path, fov_radius=fov_radius, fps=fps)
    else:
        print("9. Skipping visualization video (no valid gaze data)")


def create_viz_only_video(video_output_dir, video_name, frames, gaze_data, fov_radius, fps):
    if gaze_data is None or gaze_data.size == 0:
        print("   Failed to parse gaze data")
        return

    df = gaze_data_to_dataframe(gaze_data)
    print("Generating visualization...")
    viz_path = Path(video_output_dir) / f"{video_name}_gaze_visualization.mp4"
    visualize_gaze_green_dot_red_fov(frames, df, viz_path, fov_radius=fov_radius, fps=fps)
    print(f"   Visualization saved: {viz_path}")


def extract_segments_and_save_outputs(
    video_output_dir,
    video_name,
    df,
    action_data,
    fixation_radius_thresh,
    fixation_duration_thresh=2,
    fixation_gap_thresh=0.01,
    confusion_duration_thresh=0.5,
):
    print("4. Extracting fixations...")
    if len(df) == 0:
        print("   Empty dataframe, skipping fixation extraction")
        fixations = []
    else:
        fixations = extract_fixation_segments(
            df,
            radius_thresh=fixation_radius_thresh,
            duration_thresh=fixation_duration_thresh,
            gap_thresh=fixation_gap_thresh,
        )

    print("5. Extracting confusion segments...")
    if len(df) == 0:
        print("   Empty dataframe, skipping confusion extraction")
        confusion_segments = []
    else:
        confusion_segments = extract_confusion_segments(df, duration_thresh=confusion_duration_thresh)

    print("6. Creating fixation dataset...")
    fixation_dataset = create_fixation_dataset(fixations, df, action_data, video_name)

    print("7. Saving results...")
    save_metadata_outputs(video_output_dir, video_name, df, fixation_dataset)
    return fixation_dataset, confusion_segments


def map_actions_if_needed(df, action_data, video_name, always_map=False):
    if always_map or action_data is not None:
        return map_actions_to_gaze(df, action_data, video_name)
    return df


def process_single_video(video_path, gaze_path, output_dir, action_data=None, skip_viz=False, viz_only=False):
    """Process a single EGTEA video."""
    video_name = Path(video_path).stem
    fps = 24
    print_processing_header(video_name, viz_only)
    video_output_dir = make_video_output_dir(output_dir, video_name)

    if viz_only:
        if load_existing_fixation_dataset(video_output_dir, video_name) is None:
            return
        print("Loading video frames...")
        frames = load_video_frames(video_path)
        print(f"   Loaded {len(frames)} frames")
        print("Parsing gaze data...")
        gaze_data = parse_gtea_gaze(gaze_path)
        create_viz_only_video(video_output_dir, video_name, frames, gaze_data, fov_radius=100, fps=fps)
        return

    try:
        print("1. Preparing video frames...")
        if skip_viz:
            print("   Skipping frame loading (--no-viz)")
        else:
            print("   Frames will be loaded only when creating visualization video")

        print("2. Parsing gaze data...")
        if not Path(gaze_path).exists():
            print(f"   Gaze file not found: {gaze_path}")
            return

        gaze_data = parse_gtea_gaze(gaze_path)
        if gaze_data.size == 0:
            print(f"   No valid gaze data found, skipping {video_name}")
            return

        print("3. Creating dataframe...")
        df = gaze_data_to_dataframe(gaze_data, fps=fps, with_time_columns=True)
        df = map_actions_if_needed(df, action_data, video_name, always_map=True)
        print('Columns: ', df.columns)

        fixation_dataset, confusion_segments = extract_segments_and_save_outputs(
            video_output_dir,
            video_name,
            df,
            action_data,
            fixation_radius_thresh=0.15,
        )

        create_timeline_visualization(
            video_output_dir,
            video_name,
            df,
            fixation_dataset,
            confusion_segments,
            action_data,
            skip_viz=skip_viz,
        )
        create_gaze_visualization_video(
            video_path,
            video_output_dir,
            video_name,
            df,
            fov_radius=100,
            fps=fps,
            skip_viz=skip_viz,
        )

        print(f"{video_name} processing completed!")

    except Exception as e:
        print(f"Error processing {video_name}: {str(e)}")
        traceback.print_exc()


def process_single_video_ego4d(video_path, gaze_path, output_dir, action_data=None, fps=30, skip_viz=False, viz_only=False):
    """Process a single Ego4D video."""
    video_name = Path(video_path).stem
    print_processing_header(video_name, viz_only)
    video_output_dir = make_video_output_dir(output_dir, video_name)

    if viz_only:
        if load_existing_fixation_dataset(video_output_dir, video_name) is None:
            return
        print("Loading video frames...")
        frames = load_video_frames(video_path)
        print(f"   Loaded {len(frames)} frames")
        print("Parsing gaze data...")
        gaze_data = parse_ego4d_gaze(gaze_path, fps=fps)
        create_viz_only_video(video_output_dir, video_name, frames, gaze_data, fov_radius=100, fps=fps)
        return

    try:
        print("1. Preparing video frames...")
        if skip_viz:
            print("   Skipping frame loading (--no-viz)")
        else:
            print("   Frames will be loaded only when creating visualization video")

        print("2. Parsing Ego4D gaze data...")
        if not Path(gaze_path).exists():
            print(f"   Gaze file not found: {gaze_path}")
            return

        gaze_data = parse_ego4d_gaze(gaze_path, fps=fps)
        if gaze_data.size == 0:
            print(f"   No valid gaze data found, skipping {video_name}")
            return

        print("3. Creating dataframe...")
        df = gaze_data_to_dataframe(gaze_data, fps=fps, with_time_columns=True)
        df = map_actions_if_needed(df, action_data, video_name)
        print('Columns: ', df.columns)

        fixation_dataset, confusion_segments = extract_segments_and_save_outputs(
            video_output_dir,
            video_name,
            df,
            action_data,
            fixation_radius_thresh=0.088,
        )

        create_timeline_visualization(
            video_output_dir,
            video_name,
            df,
            fixation_dataset,
            confusion_segments,
            action_data,
            skip_viz=skip_viz,
        )
        create_gaze_visualization_video(
            video_path,
            video_output_dir,
            video_name,
            df,
            fov_radius=170,
            fps=fps,
            skip_viz=skip_viz,
        )

        print(f"{video_name} processing completed!")

    except Exception as e:
        print(f"Error processing {video_name}: {str(e)}")
        traceback.print_exc()


def process_single_video_egoexo(video_path, gaze_path, output_dir, action_data=None, fps=30, skip_viz=False, viz_only=False):
    """Process a single EgoExoLearn video."""
    video_name = Path(video_path).stem
    print_processing_header(video_name, viz_only)
    video_output_dir = make_video_output_dir(output_dir, video_name)

    if viz_only:
        if load_existing_fixation_dataset(video_output_dir, video_name) is None:
            return
        print("Loading video frames...")
        frames, frame_width, frame_height = load_video_frames(video_path, include_resolution=True)
        print(f"   Loaded {len(frames)} frames ({frame_width}x{frame_height})")
        print("Parsing gaze data...")
        gaze_data = parse_egoexo_gaze(gaze_path, fps=fps)
        create_viz_only_video(video_output_dir, video_name, frames, gaze_data, fov_radius=100, fps=fps)
        return

    try:
        print("1. Reading video metadata...")
        frame_width, frame_height = get_video_resolution(video_path)
        print(f"   Video resolution: {frame_width}x{frame_height}")
        if skip_viz:
            print("   Skipping frame loading (--no-viz)")
        else:
            print("   Frames will be loaded only when creating visualization video")

        print("2. Parsing EgoExoLearn gaze data...")
        if not Path(gaze_path).exists():
            print(f"   Gaze file not found: {gaze_path}")
            return

        gaze_data = parse_egoexo_gaze(gaze_path, fps=fps)
        if gaze_data.size == 0:
            print(f"   No valid gaze data found, skipping {video_name}")
            return

        print("3. Creating dataframe...")
        df = gaze_data_to_dataframe(gaze_data, fps=fps, with_time_columns=True)
        df = map_actions_if_needed(df, action_data, video_name)
        print('Columns: ', df.columns)

        target_pixels = 96
        radius_thresh = target_pixels / frame_width
        print(f"   Calculated radius_thresh: {radius_thresh:.4f} ({target_pixels} pixels for {frame_width}px width)")
        fixation_dataset, confusion_segments = extract_segments_and_save_outputs(
            video_output_dir,
            video_name,
            df,
            action_data,
            fixation_radius_thresh=radius_thresh,
        )

        create_timeline_visualization(
            video_output_dir,
            video_name,
            df,
            fixation_dataset,
            confusion_segments,
            action_data,
            skip_viz=skip_viz,
        )

        fov_radius = int(0.156 * frame_width)
        if not skip_viz:
            print(f"   Using FOV radius: {fov_radius} pixels")
        create_gaze_visualization_video(
            video_path,
            video_output_dir,
            video_name,
            df,
            fov_radius=fov_radius,
            fps=fps,
            skip_viz=skip_viz,
        )

        print(f"{video_name} processing completed!")

    except Exception as e:
        print(f"Error processing {video_name}: {str(e)}")
        traceback.print_exc()


def process_single_video_holoassist(video_path, gaze_path, output_dir, action_data=None, fps=24.46, skip_viz=False, viz_only=False, video_name=None):
    """Process a single HoloAssist video."""
    if video_name is None:
        video_name = Path(video_path).parent.parent.name

    print_processing_header(video_name, viz_only)
    video_output_dir = make_video_output_dir(output_dir, video_name)

    if viz_only:
        if load_existing_fixation_dataset(video_output_dir, video_name) is None:
            return
        print("Loading video frames...")
        frames, frame_width, frame_height = load_video_frames(video_path, include_resolution=True)
        print(f"   Loaded {len(frames)} frames ({frame_width}x{frame_height})")
        print("Parsing gaze data...")
        gaze_data = parse_holoassist_gaze(gaze_path, fps=fps, video_resolution=(frame_width, frame_height))
        create_viz_only_video(video_output_dir, video_name, frames, gaze_data, fov_radius=100, fps=fps)
        return

    try:
        print("1. Reading video metadata...")
        frame_width, frame_height = get_video_resolution(video_path)
        print(f"   Video resolution: {frame_width}x{frame_height}")
        if skip_viz:
            print("   Skipping frame loading (--no-viz)")
        else:
            print("   Frames will be loaded only when creating visualization video")

        print("2. Parsing HoloAssist gaze data...")
        if not Path(gaze_path).exists():
            print(f"   Gaze file not found: {gaze_path}")
            return

        gaze_data = parse_holoassist_gaze(gaze_path, fps=fps, video_resolution=(frame_width, frame_height))
        if gaze_data.size == 0:
            print(f"   No valid gaze data found, skipping {video_name}")
            return

        print("3. Creating dataframe...")
        df = gaze_data_to_dataframe(gaze_data, fps=fps, with_time_columns=True)
        df = map_actions_if_needed(df, action_data, video_name)
        print('Columns: ', df.columns)

        target_pixels = 96
        radius_thresh = target_pixels / frame_width
        print(f"   Calculated radius_thresh: {radius_thresh:.4f} ({target_pixels} pixels for {frame_width}px width)")
        fixation_dataset, confusion_segments = extract_segments_and_save_outputs(
            video_output_dir,
            video_name,
            df,
            action_data,
            fixation_radius_thresh=radius_thresh,
        )

        create_timeline_visualization(
            video_output_dir,
            video_name,
            df,
            fixation_dataset,
            confusion_segments,
            action_data,
            skip_viz=skip_viz,
        )

        fov_radius = int(0.156 * frame_width)
        if not skip_viz:
            print(f"   Using FOV radius: {fov_radius} pixels")
        create_gaze_visualization_video(
            video_path,
            video_output_dir,
            video_name,
            df,
            fov_radius=fov_radius,
            fps=fps,
            skip_viz=skip_viz,
        )

        print(f"{video_name} processing completed!")

    except Exception as e:
        print(f"Error processing {video_name}: {str(e)}")
        traceback.print_exc()


def main():
    """Main processing function"""
    base_dir = "path/to/EGTEA_gaze"
    video_dir = Path(base_dir) / "downloaded_videos"
    gaze_dir = Path(base_dir) / "gaze_data" / "gaze_data"
    output_dir = Path(base_dir) / "processed_results_v2"

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    action_data = None
    action_file_path = Path(base_dir) / "raw_annotations/action_labels.csv"
    if Path(action_file_path).exists():
        print("Loading action data...")
        action_data = pd.read_csv(action_file_path, sep=';')
        print(f"Action data loaded: {action_data.shape}")
    else:
        print("Action data not found, proceeding without action information")

    video_files = list(Path(video_dir).glob("*.mp4"))
    print(f"\nFound {len(video_files)} video files")

    for i, video_path in enumerate(video_files, 1):
        video_name = Path(video_path).stem
        gaze_path = Path(gaze_dir) / f"{video_name}.txt"

        print(f"\n[{i}/{len(video_files)}] Processing {video_name}...")

        if not Path(gaze_path).exists():
            print(f"Gaze file not found for {video_name}, skipping...")
            continue

        process_single_video(video_path, gaze_path, output_dir, action_data)

    print(f"\n{'='*60}")
    print("All videos processed!")
    print(f"Results saved in: {output_dir}")
    print(f"{'='*60}")
