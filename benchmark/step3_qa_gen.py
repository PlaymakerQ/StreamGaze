"""
Step 3: QA Generation for Egocentric Videos
Generate QA tasks (Present, Past, Future) from fixation data with object annotations

Usage:

    python step3_qa_gen_v2.py --dataset egoexo \
        --metadata-file path/to/metadata.csv \
        --video-base-dir path/to/EgoExoLearn \
        --save-path os.path.join(PIPELINE_DIR, 'processed_data') + '/'egoexo/qa/FINAL_afterhuma_egokitchen2 \
        --action-file path/to/EgoExoLearn/annotation
    

    # ===== Egoexo with custom paths (all tasks) =====
    CUDA_VISIBLE_DEVICES=0,1,2 python step3_qa_gen_v2.py --dataset egoexo \
        --metadata-file os.path.join(PIPELINE_DIR, 'processed_data') + '/'egoexo/total_metadata_after_human_all_omithuman_FINAL.csv \
        --video-base-dir path/to/EgoExoLearn \
        --save-path os.path.join(PIPELINE_DIR, 'processed_data') + '/'egoexo/qa/FINAL_afterhuman \
        --action-file path/to/EgoExoLearn/annotation
    
    CUDA_VISIBLE_DEVICES=3,4,5 python step3_qa_gen_v2.py --dataset egoexo \
        --metadata-file os.path.join(PIPELINE_DIR, 'processed_data') + '/'egoexo/total_metadata_before_human_all_omithuman_FINAL.csv \
        --video-base-dir path/to/EgoExoLearn \
        --save-path os.path.join(PIPELINE_DIR, 'processed_data') + '/'egoexo/qa/FINAL_beforehuman \
        --action-file path/to/EgoExoLearn/annotation
    
    CUDA_VISIBLE_DEVICES=6,7 python step3_qa_gen_v2.py --dataset ego4d 

    CUDA_VISIBLE_DEVICES=0,1,2,3 python step3_qa_gen_v2.py --dataset holoassist 


"""

from constants import Const

import pandas as pd
import nncore
import json
from pathlib import Path
from datetime import datetime
# ours
from qa_generation.past import (
    generate_next_after_group_qa,
    generate_never_gazed_qa,
    generate_transition_pattern_qa,
    generate_scene_reconstruction_qa
)
from qa_generation.future import (
    configure_qwen_model as configure_future_qwen_model,
    generate_future_action_qa,
    generate_object_remind_qa
)
from qa_generation.present import (
    configure_qwen_model as configure_present_qwen_model,
    Present_object_identity_attribute
)
from step_utils.qwen_model import DEFAULT_QWEN_MODEL, Qwen3VLModel
from step_utils.qa_generation_adapter import get_qa_generation_adapter_class
from utils.config import load_dataset_configs


def make_json_safe(value):
    """Convert common Python runtime objects to JSON-serializable values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, set):
        return [make_json_safe(item) for item in value]

    if hasattr(value, 'item'):
        try:
            return make_json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, 'tolist') and not isinstance(value, (str, bytes)):
        try:
            return make_json_safe(value.tolist())
        except Exception:
            pass

    return value


def dump_json_safe(obj, path, indent=2):
    nncore.dump(make_json_safe(obj), path, indent=indent)


# Helper function for safe JSON parsing
def safe_json_parse_from_csv(json_str):
    if pd.isna(json_str) or not json_str:
        return None
        
    try:
        # First try JSON
        return json.loads(json_str)
    except:
        try:
            # Try JSON after converting single quotes to double quotes
            if isinstance(json_str, str):
                json_str_fixed = json_str.replace("'", '"')
                # Remove newline characters and clean spaces
                json_str_fixed = json_str_fixed.replace('\n', ' ').replace('\r', ' ')
                import re
                json_str_fixed = re.sub(r'\s+', ' ', json_str_fixed).strip()
                return json.loads(json_str_fixed)
        except:
            try:
                # Try evaluating as Python literal with ast.literal_eval
                import ast
                return ast.literal_eval(json_str)
            except:
                return None

# Extract representative object names and create a new column
def extract_representative_object_names(fixation_df, dataset='egtea'):
    """
    Extract only object_identity from representative_object to create new column
    Supports different column names per dataset
    """
    object_names = []
    
    # Determine column name based on dataset
    if dataset in ['ego4d', 'egoexo', 'holoassist']:
        col_name = 'exact_gaze_object'
    else:  # egtea
        col_name = 'representative_object'
    
    for _, row in fixation_df.iterrows():
        if pd.notna(row.get(col_name)):
            try:
                rep_obj = safe_json_parse_from_csv(row[col_name])
                if rep_obj and rep_obj.get("object_identity"):
                    object_names.append(rep_obj["object_identity"].strip())
                else:
                    object_names.append(None)
            except Exception as e:
                print(f"Error parsing {col_name}: {e}")
                object_names.append(None)
        else:
            object_names.append(None)
    
    return object_names

# Filter rows to keep only the longest duration for each representative_object_name
def filter_duplicate_objects_by_duration(fixation_df):
    """
    Keep only the row with longest duration among rows with same representative_object_name
    """
    print("Filtering duplicate objects by duration...")
    
    # Filter only rows with duration
    valid_rows = fixation_df[fixation_df['duration'].notna()].copy()
    print(f"Rows with valid duration: {len(valid_rows)}")
    
    # Group by representative_object_name
    object_groups = {}
    for idx, row in valid_rows.iterrows():
        obj_name = row.get('representative_object_name')
        if pd.notna(obj_name):
            if obj_name not in object_groups:
                object_groups[obj_name] = []
            object_groups[obj_name].append((idx, row))
    
    print(f"Unique objects: {len(object_groups)}")
    
    # Check duplicate objects
    duplicates = {obj: rows for obj, rows in object_groups.items() if len(rows) > 1}
    if duplicates:
        print(f"Objects with duplicates: {len(duplicates)}")
        for obj, rows in duplicates.items():
            print(f"  {obj}: {len(rows)} rows")
    
    # Select row with longest duration for each object
    selected_indices = []
    for object_name, rows in object_groups.items():
        if len(rows) == 1:
            # Add as is if no duplicate
            selected_indices.append(rows[0][0])
        else:
            # If duplicate, select one with longest duration
            longest_row = max(rows, key=lambda x: x[1]['duration'])
            selected_indices.append(longest_row[0])
            
            # Print duration info of selected row
            selected_duration = longest_row[1]['duration']
            print(f"  {object_name}: Selected row with duration {selected_duration}")
    
    # Create new dataframe with selected rows
    filtered_df = fixation_df.loc[selected_indices].copy()
    
    print(f"Original rows: {len(fixation_df)}")
    print(f"Filtered rows: {len(filtered_df)}")
    print(f"Removed: {len(fixation_df) - len(filtered_df)} duplicate rows")
    
    return filtered_df

def create_scanpath_dictionaries(fixation_dataset, video_actions, dataset='egtea'):
    """
    Create scanpath dictionary with 2D list structure: [FOV objects, Outside objects]
    Returns: scanpath_obj_dict (2D list structure)
    Key format: (start_time, end_time) tuple to preserve duration information
    """
    import ast
    
    # Determine column names based on dataset
    if dataset in ['ego4d', 'egoexo', 'holoassist']:
        gaze_obj_col = 'exact_gaze_object'
        time_col = 'start_time'
        end_time_col = 'end_time'
    else:  # egtea
        gaze_obj_col = 'representative_object'
        time_col = 'episode_start_time'
        end_time_col = 'episode_end_time'
    
    # Initialize scanpath dictionary with 2D list: [inside FOV, outside FOV]
    scanpath_obj_dict = {}
    
    # Collect objects from fixation dataset
    for idx, row in fixation_dataset.iterrows():
        start_time = row[time_col]
        end_time = row[end_time_col]
        time_key = (start_time, end_time)  # Use (start, end) tuple as key
        
        # Initialize: [inside FOV, outside FOV]
        if time_key not in scanpath_obj_dict:
            scanpath_obj_dict[time_key] = [[], []]
        
        # Parse representative_object (inside FOV)
        rep_obj = row[gaze_obj_col]
        if isinstance(rep_obj, str) and rep_obj:
            try:
                rep_obj_dict = ast.literal_eval(rep_obj)
                if isinstance(rep_obj_dict, dict) and 'object_identity' in rep_obj_dict:
                    obj_name = rep_obj_dict['object_identity'].lower()  # Normalize to lowercase
                    if obj_name not in scanpath_obj_dict[time_key][0]:  # Prevent duplicates
                        scanpath_obj_dict[time_key][0].append(obj_name)
            except:
                pass
        
        # Parse other_objects_in_cropped_area (other objects inside FOV)
        other_objs = row['other_objects_in_cropped_area']
        if isinstance(other_objs, str) and other_objs and other_objs != '[]':
            try:
                other_objs_list = ast.literal_eval(other_objs)
                if isinstance(other_objs_list, list):
                    for obj in other_objs_list:
                        if isinstance(obj, dict) and 'object_identity' in obj:
                            obj_name = obj['object_identity'].lower()  # Normalize to lowercase
                            if obj_name not in scanpath_obj_dict[time_key][0]:  # Prevent duplicates
                                scanpath_obj_dict[time_key][0].append(obj_name)
            except:
                pass
        
        # Parse other_objects_outside_fov (outside FOV)
        outside_objs = row['other_objects_outside_fov']
        if isinstance(outside_objs, str) and outside_objs and outside_objs != '[]':
            try:
                outside_objs_list = ast.literal_eval(outside_objs)
                if isinstance(outside_objs_list, list):
                    for obj in outside_objs_list:
                        if isinstance(obj, dict) and 'object_identity' in obj:
                            obj_name = obj['object_identity'].lower()  # Normalize to lowercase
                            if obj_name not in scanpath_obj_dict[time_key][1]:  # Prevent duplicates
                                scanpath_obj_dict[time_key][1].append(obj_name)
            except:
                pass
    
    # Add action labels as string entries (not 2D lists)
    if video_actions is not None and len(video_actions) > 0:
        for _, action_row in video_actions.iterrows():
            # Use (start, end) tuple as key for actions too
            action_start = action_row['start_time_sec']
            action_end = action_row['end_time_sec']
            action_time_key = (action_start, action_end)
            action_label = action_row['Action Label'].strip()
            
            # Add action label directly as string (different from object lists)
            if action_time_key not in scanpath_obj_dict:
                scanpath_obj_dict[action_time_key] = action_label
            else:
                # If timestamp exists with objects, keep objects and log warning
                # Actions should have unique timestamps in practice
                pass
    
    return scanpath_obj_dict


def main(args):
    ''' 
    Generate QA tasks for all videos
    '''

    pipeline_dir = Const.processed_data_root
    dataset_cfg = load_dataset_configs(args.dataset)
    adapter_cls = get_qa_generation_adapter_class(args.dataset)
    adapter = adapter_cls(pipeline_dir, Const.data_root)
    
    # Process task selection
    if 'all' in args.tasks:
        generate_present = True
        generate_past = True
        generate_future = True
    else:
        generate_present = 'present' in args.tasks
        generate_past = 'past' in args.tasks
        generate_future = 'future' in args.tasks
    
    qwen_model_name = args.qwen_model_name or dataset_cfg.data.qwen_model_name
    qwen_model = Qwen3VLModel(qwen_model_name)
    resolved_qwen_model_name = qwen_model.model_name
    if generate_present or generate_future:
        qwen_model.prepare()
        if generate_future:
            configure_future_qwen_model(
                resolved_qwen_model_name, qwen_model.generate
            )
        if generate_present:
            configure_present_qwen_model(
                resolved_qwen_model_name, qwen_model.generate
            )
    else:
        print("[INFO] Qwen3-VL model not loaded because only past tasks were requested")
    
    # Use human-verified metadata if flag is set
    if args.use_human_verified:
        human_verified_path = adapter.human_verified_metadata_file()
        print(f"[INFO] Using human-verified metadata: {human_verified_path}")
        metadata_file = human_verified_path
    else:
        # Use auto-generated metadata from Step 2.5
        auto_metadata_path = adapter.default_metadata_file()
        metadata_file = args.metadata_file if args.metadata_file else auto_metadata_path
    
    video_base_dir = args.video_base_dir if args.video_base_dir else adapter.default_video_base_dir()
    save_path = args.save_path if args.save_path else adapter.default_save_path()
    action_file = args.action_file if args.action_file else adapter.default_action_file()
    
    print(f"\n{'='*60}")
    print(f"Configuration for {args.dataset}:")
    print(f"  Metadata type: {'Human-verified' if args.use_human_verified else 'Auto-generated (Step 2.5)'}")
    print(f"  Metadata file: {metadata_file}")
    print(f"  Video base dir: {video_base_dir}")
    print(f"  Save path: {save_path}")
    print(f"  Action file: {action_file}")
    print(f"  Qwen model: {resolved_qwen_model_name}")
    print(f"  Force regeneration: {args.force}")
    print(f"  Task types: {', '.join(args.tasks)}")
    print(f"    - Generate Present: {generate_present}")
    print(f"    - Generate Past: {generate_past}")
    print(f"    - Generate Future: {generate_future}")
    print(f"{'='*60}\n")
    
    # Load unified metadata file
    print(f"Loading unified metadata from: {metadata_file}")
    if not Path(metadata_file).exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
    
    all_fixation_data = pd.read_csv(metadata_file,
                                     sep=',',
                                     quotechar='"',
                                     skipinitialspace=True,
                                     on_bad_lines='skip',
                                     engine='python')
    print(f"Loaded metadata with {len(all_fixation_data)} rows")
    print(f"Columns: {list(all_fixation_data.columns)}")
    
    # Get unique video sources (tasks)
    # Handle different column names: prioritize 'video_name', then others
    if 'video_name' in all_fixation_data.columns:
        video_col = 'video_name'
    elif 'video_source' in all_fixation_data.columns:
        video_col = 'video_source'
    elif 'video_id' in all_fixation_data.columns:
        video_col = 'video_id'
    else:
        video_col = 'source_file'
    
    tasks = sorted(all_fixation_data[video_col].unique())

    if Const.TEST == True:
        target_task_num = min(Const.target_test_num, len(tasks))
        tasks = tasks[:target_task_num]
        print(f"[TEST MODE] Processing only the first {target_task_num} task(s).")

    fixation_groups = all_fixation_data.groupby(video_col, sort=False)
    
    # Apply start_pct slicing
    if args.start_pct > 0:
        start_idx = int(len(tasks) * args.start_pct / 100)
        tasks = tasks[start_idx:]
        print(f"[INFO] Starting from {args.start_pct}% position (index {start_idx}/{len(tasks) + start_idx})")
    
    # Create save directory if it doesn't exist
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Load action labels once for all videos when the dataset provides them.
    action_source = adapter.load_action_source(action_file)
    
    # Initialize aggregated task lists (across all videos)
    all_present_ident_tasks_easy = []
    all_present_ident_tasks_hard = []
    all_present_attr_tasks = []
    all_past_next_after_group_tasks = []
    all_past_never_gazed_tasks = []
    all_past_transition_pattern_tasks = []
    all_past_scene_reconstruction_tasks = []
    all_future_action_tasks = []
    all_future_remind_easy_tasks = []
    all_future_remind_hard_tasks = []
    
    # Load checkpoint if exists
    checkpoint_file = f"{save_path}/{args.dataset}_checkpoint.json"
    processed_videos = set()
    if args.force and Path(checkpoint_file).exists():
        Path(checkpoint_file).unlink()
        print(f"[INFO] Force mode enabled; removed checkpoint: {checkpoint_file}")
    elif Path(checkpoint_file).exists():
        print(f"[INFO] Loading checkpoint from {checkpoint_file}")
        checkpoint = nncore.load(checkpoint_file)
        processed_videos = set(checkpoint.get('processed_videos', []))
        all_present_ident_tasks_easy = checkpoint.get('present_ident_easy', [])
        all_present_ident_tasks_hard = checkpoint.get('present_ident_hard', [])
        all_present_attr_tasks = checkpoint.get('present_attr', [])
        all_past_next_after_group_tasks = checkpoint.get('past_next_after_group', [])
        all_past_never_gazed_tasks = checkpoint.get('past_never_gazed', [])
        all_past_transition_pattern_tasks = checkpoint.get('past_transition_pattern', [])
        all_past_scene_reconstruction_tasks = checkpoint.get('past_scene_reconstruction', [])
        all_future_action_tasks = checkpoint.get('future_action', [])
        all_future_remind_easy_tasks = checkpoint.get('future_remind_easy', [])
        all_future_remind_hard_tasks = checkpoint.get('future_remind_hard', [])
        print(f"[OK] Loaded checkpoint with {len(processed_videos)} processed videos")
        print(f"[OK] Resuming from video {len(processed_videos) + 1}/{len(tasks)}")
    
    print(f"Found {len(tasks)} videos to process")
    print(f"Results will be saved to: {save_path}")
    print(f"Dataset: {args.dataset}")
    
    # Checkpoint save interval
    CHECKPOINT_INTERVAL = 10

    for video_idx, video_name in enumerate(tasks):
        print(f"\n{'='*60}")
        print(f"Processing video {video_idx + 1}/{len(tasks)}: {video_name}")
        print(f"{'='*60}")
        
        # Skip if already processed
        if video_name in processed_videos:
            print(f"[SKIP]  SKIPPING: Already processed in checkpoint")
            continue
        
        video_categories = adapter.video_categories
        video_path = adapter.build_video_path(video_name, video_base_dir)
        
        # Check if video path exists
        if video_path is None or not Path(video_path).exists():
            print(f"[ERROR] Video file not found: {video_path}")
            print(f"[SKIP]  Skipping video {video_name}...")
            continue
        video_json_path = str(video_path)

        # Filter fixation data for this video from unified metadata
        fixation_dataset = fixation_groups.get_group(video_name).copy()
        
        if len(fixation_dataset) == 0:
            print(f"[ERROR] No fixation data found for video: {video_name}")
            print(f"[SKIP]  Skipping video {video_name}...")
            continue
        
        print(f"Fixation dataset shape: {fixation_dataset.shape}")
        
        # Unified metadata file already uses EGTEA column format (video_source, episode_start_time, etc.)
        # Check if required columns exist
        required_cols = ['episode_start_time', 'episode_end_time', 'duration', 'representative_object']
        missing_cols = [col for col in required_cols if col not in fixation_dataset.columns]
        if missing_cols:
            print(f"[ERROR] Missing required columns: {missing_cols}")
            print(f"[SKIP]  Skipping video {video_name}...")
            continue
        
        print(f"[OK] Using unified metadata with EGTEA column format")
        
        video_actions = adapter.load_video_actions(video_name, action_source)


        '''
        QA Generation
        '''
        # After normalization, all datasets use 'episode_start_time' and 'representative_object'
        fixation_dataset['representative_object_name'] = extract_representative_object_names(fixation_dataset, dataset='egtea')
        fixation_for_present_tasks = filter_duplicate_objects_by_duration(fixation_dataset)
        
        # Only sort if rows exist
        if len(fixation_for_present_tasks) > 0:
            fixation_for_present_tasks = fixation_for_present_tasks.sort_values(by='episode_start_time')
        else:
            print(f"[WARN] No valid fixation data after filtering for {video_name}")
            print(f"[SKIP] Skipping QA generation for this video...")
            continue

        # Create scanpath dictionary with 2D list structure
        scanpath_obj_dict = create_scanpath_dictionaries(
            fixation_dataset,
            video_actions,
            dataset='egtea'
        )
        
        # Debug: Check scanpath_obj_dict structure
        total_timestamps = len(scanpath_obj_dict)
        action_timestamps = sum(1 for v in scanpath_obj_dict.values() if isinstance(v, str))
        object_timestamps = sum(1 for v in scanpath_obj_dict.values() if isinstance(v, list))
        print(f"  Scanpath dict: {total_timestamps} total timestamps")
        print(f"    - {action_timestamps} action timestamps")
        print(f"    - {object_timestamps} object timestamps")
        
        # Present tasks (conditional)
        if generate_present:
            present_ident_tasks_easy, present_ident_tasks_hard, present_attr_tasks = Present_object_identity_attribute(
                fixation_for_present_tasks,
                video_json_path
            )
        else:
            present_ident_tasks_easy, present_ident_tasks_hard, present_attr_tasks = [], [], []
        
        # Past tasks (conditional)
        if generate_past:
            past_next_after_group_tasks = generate_next_after_group_qa(scanpath_obj_dict, video_json_path)
            past_never_gazed_tasks = generate_never_gazed_qa(scanpath_obj_dict, video_json_path)
            past_transition_pattern_tasks = generate_transition_pattern_qa(scanpath_obj_dict, video_json_path, num_samples=5)
            past_scene_reconstruction_tasks = generate_scene_reconstruction_qa(scanpath_obj_dict, video_json_path)
        else:
            past_next_after_group_tasks = []
            past_never_gazed_tasks = []
            past_transition_pattern_tasks = []
            past_scene_reconstruction_tasks = []
        
        # Future tasks (conditional)
        if generate_future:
            print(f"\n  [Future Task Generation]")
            # future_action_tasks = []
            future_action_tasks = generate_future_action_qa(scanpath_obj_dict, video_json_path, video_categories=video_categories)
            print(f"    -> Generated {len(future_action_tasks)} action prediction tasks")
            
            future_remind_easy_tasks, future_remind_hard_tasks = generate_object_remind_qa(
                scanpath_obj_dict=scanpath_obj_dict,
                video_path=video_json_path,
                video_categories=video_categories
            )
            print(f"    -> Generated {len(future_remind_easy_tasks)} easy remind tasks")
            print(f"    -> Generated {len(future_remind_hard_tasks)} hard remind tasks")
        else:
            future_action_tasks = []
            future_remind_easy_tasks = []
            future_remind_hard_tasks = []

        print(f"\n  [Summary] Generated tasks for {video_name}:")
        print(f"  Present identification tasks (easy): {len(present_ident_tasks_easy)}")
        print(f"  Present identification tasks (hard): {len(present_ident_tasks_hard)}")
        print(f"  Present attribute tasks: {len(present_attr_tasks)}")
        print(f"  Past next after group tasks: {len(past_next_after_group_tasks)}")
        print(f"  Past never gazed tasks: {len(past_never_gazed_tasks)}")
        print(f"  Past transition pattern tasks: {len(past_transition_pattern_tasks)}")
        print(f"  Past scene reconstruction tasks: {len(past_scene_reconstruction_tasks)}")
        print(f"  Future action tasks: {len(future_action_tasks)}")
        print(f"  Future remind easy tasks: {len(future_remind_easy_tasks)}")
        print(f"  Future remind hard tasks: {len(future_remind_hard_tasks)}")

        # Aggregate tasks from this video to the global lists
        all_present_ident_tasks_easy.extend(present_ident_tasks_easy)
        all_present_ident_tasks_hard.extend(present_ident_tasks_hard)
        all_present_attr_tasks.extend(present_attr_tasks)
        all_past_next_after_group_tasks.extend(past_next_after_group_tasks)
        all_past_never_gazed_tasks.extend(past_never_gazed_tasks)
        all_past_transition_pattern_tasks.extend(past_transition_pattern_tasks)
        all_past_scene_reconstruction_tasks.extend(past_scene_reconstruction_tasks)
        all_future_action_tasks.extend(future_action_tasks)
        all_future_remind_easy_tasks.extend(future_remind_easy_tasks)
        all_future_remind_hard_tasks.extend(future_remind_hard_tasks)
        
        # Mark video as processed
        processed_videos.add(video_name)
        
        # Save checkpoint every CHECKPOINT_INTERVAL videos
        if len(processed_videos) % CHECKPOINT_INTERVAL == 0:
            print(f"\n[INFO] Saving checkpoint ({len(processed_videos)} videos processed)...")
            checkpoint_data = {
                'processed_videos': list(processed_videos),
                'present_ident_easy': all_present_ident_tasks_easy,
                'present_ident_hard': all_present_ident_tasks_hard,
                'present_attr': all_present_attr_tasks,
                'past_next_after_group': all_past_next_after_group_tasks,
                'past_never_gazed': all_past_never_gazed_tasks,
                'past_transition_pattern': all_past_transition_pattern_tasks,
                'past_scene_reconstruction': all_past_scene_reconstruction_tasks,
                'future_action': all_future_action_tasks,
                'future_remind_easy': all_future_remind_easy_tasks,
                'future_remind_hard': all_future_remind_hard_tasks,
                'timestamp': datetime.now().isoformat()
            }
            dump_json_safe(checkpoint_data, checkpoint_file, indent=2)
            print(f"[OK] Checkpoint saved to {checkpoint_file}")
            
            # Save intermediate JSON files as well
            print("[INFO] Saving intermediate JSON files...")
            if generate_present:
                dump_json_safe(all_present_ident_tasks_easy, f"{save_path}/{args.dataset}_present_ident_tasks.json", indent=2)
                dump_json_safe(all_present_ident_tasks_hard, f"{save_path}/{args.dataset}_present_ident_tasks_hard.json", indent=2)
                dump_json_safe(all_present_attr_tasks, f"{save_path}/{args.dataset}_present_attr_tasks.json", indent=2)
            if generate_past:
                dump_json_safe(all_past_next_after_group_tasks, f"{save_path}/{args.dataset}_past_next_after_group_tasks.json", indent=2)
                dump_json_safe(all_past_never_gazed_tasks, f"{save_path}/{args.dataset}_past_never_gazed_tasks.json", indent=2)
                dump_json_safe(all_past_transition_pattern_tasks, f"{save_path}/{args.dataset}_past_transition_pattern_tasks.json", indent=2)
                dump_json_safe(all_past_scene_reconstruction_tasks, f"{save_path}/{args.dataset}_past_scene_reconstruction_tasks.json", indent=2)
            if generate_future:
                dump_json_safe(all_future_action_tasks, f"{save_path}/{args.dataset}_future_action_tasks.json", indent=2)
                dump_json_safe(all_future_remind_easy_tasks, f"{save_path}/{args.dataset}_future_remind_easy_tasks.json", indent=2)
                dump_json_safe(all_future_remind_hard_tasks, f"{save_path}/{args.dataset}_future_remind_hard_tasks.json", indent=2)
            print(f"[OK] Intermediate JSON files saved")
            
            if generate_future:
                print(f"  -> Accumulated future action tasks: {len(all_future_action_tasks)}")
                print(f"  -> Accumulated future remind easy tasks: {len(all_future_remind_easy_tasks)}")
                print(f"  -> Accumulated future remind hard tasks: {len(all_future_remind_hard_tasks)}")

    # Save aggregated tasks after processing all videos
    print(f"\n{'='*60}")
    print("Saving aggregated results from all videos...")
    print(f"{'='*60}")
    
    print(f"\nTotal task counts across all videos:")
    if generate_present:
        print(f"  Present identification tasks (easy): {len(all_present_ident_tasks_easy)}")
        print(f"  Present identification tasks (hard): {len(all_present_ident_tasks_hard)}")
        print(f"  Present attribute tasks: {len(all_present_attr_tasks)}")
    if generate_past:
        print(f"  Past next after group tasks: {len(all_past_next_after_group_tasks)}")
        print(f"  Past never gazed tasks: {len(all_past_never_gazed_tasks)}")
        print(f"  Past transition pattern tasks: {len(all_past_transition_pattern_tasks)}")
        print(f"  Past scene reconstruction tasks: {len(all_past_scene_reconstruction_tasks)}")
    if generate_future:
        print(f"  Future action tasks: {len(all_future_action_tasks)}")
        print(f"  Future remind easy tasks: {len(all_future_remind_easy_tasks)}")
        print(f"  Future remind hard tasks: {len(all_future_remind_hard_tasks)}")
    
    # Save Present tasks (conditional)
    if generate_present:
        dump_json_safe(all_present_ident_tasks_easy, f"{save_path}/{args.dataset}_present_ident_tasks.json", indent=2)
        dump_json_safe(all_present_ident_tasks_hard, f"{save_path}/{args.dataset}_present_ident_tasks_hard.json", indent=2)
        dump_json_safe(all_present_attr_tasks, f"{save_path}/{args.dataset}_present_attr_tasks.json", indent=2)
    
    # Save Past tasks (conditional)
    if generate_past:
        dump_json_safe(all_past_next_after_group_tasks, f"{save_path}/{args.dataset}_past_next_after_group_tasks.json", indent=2)
        dump_json_safe(all_past_never_gazed_tasks, f"{save_path}/{args.dataset}_past_never_gazed_tasks.json", indent=2)
        dump_json_safe(all_past_transition_pattern_tasks, f"{save_path}/{args.dataset}_past_transition_pattern_tasks.json", indent=2)
        dump_json_safe(all_past_scene_reconstruction_tasks, f"{save_path}/{args.dataset}_past_scene_reconstruction_tasks.json", indent=2)
    
    # Save Future tasks (conditional)
    if generate_future:
        print("\n[INFO] Saving Future tasks:")
        print(f"  -> Action tasks: {len(all_future_action_tasks)} tasks -> {save_path}/{args.dataset}_future_action_tasks.json")
        dump_json_safe(all_future_action_tasks, f"{save_path}/{args.dataset}_future_action_tasks.json", indent=2)
        
        print(f"  -> Remind easy tasks: {len(all_future_remind_easy_tasks)} tasks -> {save_path}/{args.dataset}_future_remind_easy_tasks.json")
        dump_json_safe(all_future_remind_easy_tasks, f"{save_path}/{args.dataset}_future_remind_easy_tasks.json", indent=2)
        
        print(f"  -> Remind hard tasks: {len(all_future_remind_hard_tasks)} tasks -> {save_path}/{args.dataset}_future_remind_hard_tasks.json")
        dump_json_safe(all_future_remind_hard_tasks, f"{save_path}/{args.dataset}_future_remind_hard_tasks.json", indent=2)
    
    # Save summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "dataset": args.dataset,
        "start_pct": args.start_pct,
        "total_videos_processed": len(tasks),
        "task_types_generated": args.tasks,
        "task_counts": {}
    }
    
    # Add task counts conditionally
    if generate_present:
        summary["task_counts"]["present_ident_easy"] = len(all_present_ident_tasks_easy)
        summary["task_counts"]["present_ident_hard"] = len(all_present_ident_tasks_hard)
        summary["task_counts"]["present_attr"] = len(all_present_attr_tasks)
    if generate_past:
        summary["task_counts"]["past_next_after_group"] = len(all_past_next_after_group_tasks)
        summary["task_counts"]["past_never_gazed"] = len(all_past_never_gazed_tasks)
        summary["task_counts"]["past_transition_pattern"] = len(all_past_transition_pattern_tasks)
        summary["task_counts"]["past_scene_reconstruction"] = len(all_past_scene_reconstruction_tasks)
    if generate_future:
        summary["task_counts"]["future_action"] = len(all_future_action_tasks)
        summary["task_counts"]["future_remind_easy"] = len(all_future_remind_easy_tasks)
        summary["task_counts"]["future_remind_hard"] = len(all_future_remind_hard_tasks)
    
    dump_json_safe(summary, f"{save_path}/task_summary.json", indent=2)
    
    # Remove checkpoint file after successful completion
    if Path(checkpoint_file).exists():
        Path(checkpoint_file).unlink()
        print(f"[OK] Checkpoint file removed: {checkpoint_file}")
    
    print(f"\n{'='*60}")
    print("All videos processed successfully!")
    print(f"Results saved in: {save_path}")
    print(f"{'='*60}")
    print(f"\nSaved files:")
    if generate_present:
        print(f"  - {args.dataset}_present_ident_tasks.json")
        print(f"  - {args.dataset}_present_ident_tasks_hard.json")
        print(f"  - {args.dataset}_present_attr_tasks.json")
    if generate_past:
        print(f"  - {args.dataset}_past_next_after_group_tasks.json")
        print(f"  - {args.dataset}_past_never_gazed_tasks.json")
        print(f"  - {args.dataset}_past_transition_pattern_tasks.json")
        print(f"  - {args.dataset}_past_scene_reconstruction_tasks.json")
    if generate_future:
        print(f"  - {args.dataset}_future_action_tasks.json")
        print(f"  - {args.dataset}_future_remind_easy_tasks.json")
        print(f"  - {args.dataset}_future_remind_hard_tasks.json")
    print("  - task_summary.json")


if __name__ == "__main__":
    import argparse

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate QA tasks for egocentric videos')
    parser.add_argument('--dataset', type=str,
                        default="egtea",
                        choices=['egtea', 'ego4d', 'egoexo', 'holoassist'],
                        help='Dataset to process')
    parser.add_argument('--metadata-file', type=str, default=None,
                        help='Path to unified metadata CSV file')
    parser.add_argument('--video-base-dir', type=str, default=None,
                        help='Base directory containing video files')
    parser.add_argument('--save-path', type=str, default=None,
                        help='Directory to save QA results')
    parser.add_argument('--action-file', type=str, default=None,
                        help='Path to action labels file (CSV or JSON)')
    parser.add_argument('--use-human-verified', action='store_true',
                        help='Use human-verified metadata from dataset/metadata/{dataset}.csv')
    parser.add_argument('--force', action='store_true',
                        help='Ignore existing checkpoint and regenerate outputs')
    parser.add_argument('--start-pct', type=int, default=0,
                        help='Start processing from this percentage (0-100)')
    parser.add_argument('--tasks', type=str, nargs='+',
                        choices=['present', 'past', 'future', 'all'],
                        default=['all'],
                        help='Task types to generate: present, past, future, or all (default: all)')
    default_qwen_model = Qwen3VLModel(DEFAULT_QWEN_MODEL)
    parser.add_argument('--qwen_model_name', '--qwen-model-name',
                        default=None,
                        choices=list(default_qwen_model.model_choices.keys()) + list(
                            default_qwen_model.model_choices.values()),
                        help='Qwen3-VL model alias or full model name to use (default: dataset config qwen_model_name)')
    args = parser.parse_args()

    args.force = True

    args.use_human_verified = True

    main(args)
