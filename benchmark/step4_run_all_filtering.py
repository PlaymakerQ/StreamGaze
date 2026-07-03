#!/usr/bin/env python3
"""
Run All QA Filtering Pipeline

This script applies all filtering functions to QA JSON files.

Input/Output for each filter function:
- Input: data (list of dicts), log_file (optional file handle)
- Output: (filtered_data, stats)
  - filtered_data: list of filtered QA items
  - stats: dict with filtering statistics

Usage:
    python run_all_filtering.py --input_dir <qa_json_dir> --output_dir <output_dir>
"""

import argparse
import importlib
import json
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

from constants import Const
from filtering.utils import (
    DEFAULT_QWEN_MODEL,
    QWEN3_VL_MODELS,
    configure_qwen_model,
    resolve_qwen_model_name,
)
from step_utils.qa_filtering_adapter import get_qa_filtering_adapter_class
from utils.config import get_dataset_choices


@dataclass(frozen=True)
class FilterTask:
    name: str
    aliases: tuple
    module_name: str
    function_name: str
    needs_qwen: bool


FILTER_TASKS = (
    FilterTask(
        'future_action',
        ('future_action', 'action_prediction'),
        'future_action',
        'filter_future_action',
        True,
    ),
    FilterTask(
        'future_remind_hard',
        ('remind_hard',),
        'future_remind_hard',
        'filter_future_remind_hard',
        False,
    ),
    FilterTask(
        'future_remind_easy',
        ('remind_easy', 'gaze_triggered'),
        'future_remind_easy',
        'filter_future_remind_easy',
        True,
    ),
    FilterTask(
        'present_attr',
        ('present_attr', 'attribute_recognition'),
        'present_attr',
        'filter_present_attr',
        True,
    ),
    FilterTask(
        'present_ident',
        ('present_ident', 'identification'),
        'present_ident',
        'filter_present_ident',
        False,
    ),
    FilterTask(
        'past_next_after_group',
        ('next_after_group', 'gaze_sequence'),
        'past_next_after_group',
        'filter_past_next_after_group',
        True,
    ),
    FilterTask(
        'past_scene_reconstruction',
        ('scene_reconstruction', 'scene_recall'),
        'past_scene_reconstruction',
        'filter_past_scene_reconstruction',
        True,
    ),
    FilterTask(
        'past_transition_pattern',
        ('transition_pattern', 'object_transition'),
        'past_transition_pattern',
        'filter_past_transition_pattern',
        True,
    ),
)

TASK_SPECS = {task.name: task for task in FILTER_TASKS}
QWEN_REQUIRED_TASKS = {task.name for task in FILTER_TASKS if task.needs_qwen}


def detect_task_type(filename):
    """Detect task type from filename"""
    filename_lower = filename.lower()

    for task in FILTER_TASKS:
        if any(alias in filename_lower for alias in task.aliases):
            return task.name
    
    return None


def get_filter_func(task_type):
    task = TASK_SPECS.get(task_type)
    if task is None:
        return None

    module = importlib.import_module(f'filtering.{task.module_name}')
    return getattr(module, task.function_name)


def load_json(json_path):
    """Load JSON data"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, output_path):
    """Save JSON data"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_filtering(input_file, output_file, log_file, task_type=None):
    """Run filtering on a single file"""
    print(f"\n{'='*80}")
    print(f"Processing: {input_file}")
    print(f"{'='*80}")
    
    # Load data
    data = load_json(input_file)
    print(f"  [INFO] Loaded {len(data)} items")
    
    # Detect task type if not provided
    if task_type is None:
        task_type = detect_task_type(Path(input_file).name)
    
    if task_type is None:
        print(f"  [WARN]  Could not detect task type. Skipping.")
        return None
    
    print(f"  [INFO] Task type: {task_type}")
    
    # Get filter function
    filter_func = get_filter_func(task_type)
    if filter_func is None:
        print(f"  [WARN]  No filter function for task type: {task_type}")
        return None
    
    # Open log file
    with open(log_file, 'w', encoding='utf-8') as log:
        log.write(f"Filtering Log: {input_file}\n")
        log.write(f"Task Type: {task_type}\n")
        log.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.write(f"{'='*80}\n\n")
        
        # Run filtering
        print(f"  [INFO] Running {filter_func.__name__}...")
        filtered_data, stats = filter_func(data, log)
        
        # Write stats to log
        log.write(f"\n{'='*80}\n")
        log.write(f"Filtering Statistics:\n")
        log.write(f"{'='*80}\n")
        for key, value in stats.items():
            log.write(f"{key}: {value}\n")
    
    # Print stats
    print(f"\n  [INFO] Statistics:")
    for key, value in stats.items():
        print(f"    - {key}: {value}")
    
    # Save filtered data
    save_json(filtered_data, output_file)
    print(f"  [INFO] Saved {len(filtered_data)} filtered items to: {output_file}")
    print(f"  [INFO] Log saved to: {log_file}")
    
    return stats


def task_needs_qwen(task_type):
    return task_type in QWEN_REQUIRED_TASKS


def process_dataset(dataset, input_dir=None, output_dir=None, log_dir=None,
                    file_pattern='*.json', qwen_model_name=None):
    adapter_cls = get_qa_filtering_adapter_class(dataset)
    adapter = adapter_cls(Const.processed_data_root)
    selected_qwen_model = qwen_model_name or adapter.qwen_model_name or DEFAULT_QWEN_MODEL
    return run_dataset(
        adapter,
        input_dir=input_dir,
        output_dir=output_dir,
        log_dir=log_dir,
        file_pattern=file_pattern,
        qwen_model_name=selected_qwen_model,
    )


def run_dataset(adapter, input_dir=None, output_dir=None, log_dir=None,
                file_pattern='*.json', qwen_model_name=DEFAULT_QWEN_MODEL):
    input_dir, output_dir, log_dir = adapter.resolve_paths(
        input_dir=input_dir,
        output_dir=output_dir,
        log_dir=log_dir,
    )
    resolved_qwen_model_name = resolve_qwen_model_name(qwen_model_name)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(adapter.title)
    print(f"{'='*80}")
    print(f"Input Directory:  {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Log Directory:    {log_dir}")
    print(f"Qwen Model:       {resolved_qwen_model_name}")
    print(f"{'='*80}\n")
    
    # Find all JSON files
    json_files = sorted(input_dir.glob(file_pattern))
    
    if not json_files:
        print(f"[ERROR] No JSON files found in {input_dir}")
        return
    
    print(f"Found {len(json_files)} JSON files\n")

    detected_task_types = {
        json_file: detect_task_type(json_file.name)
        for json_file in json_files
    }
    if any(task_needs_qwen(task_type) for task_type in detected_task_types.values()):
        resolved_qwen_model_name = configure_qwen_model(qwen_model_name)
    else:
        print("[INFO] Qwen3-VL model not loaded because detected filters do not need it")
    
    # Process each file
    all_stats = {}
    success_count = 0
    skip_count = 0
    
    for json_file in json_files:
        filename = json_file.name
        output_file = output_dir / filename
        log_file = log_dir / f"{json_file.stem}.log"
        
        try:
            stats = run_filtering(
                json_file,
                output_file,
                log_file,
                task_type=detected_task_types[json_file],
            )
            if stats is not None:
                all_stats[filename] = stats
                success_count += 1
            else:
                skip_count += 1
        except Exception as e:
            print(f"  [ERROR] Error processing {filename}: {e}")
            skip_count += 1
    
    # Summary
    print(f"\n{'='*80}")
    print(f"Summary")
    print(f"{'='*80}")
    print(f"Total files:      {len(json_files)}")
    print(f"Successfully processed: {success_count}")
    print(f"Skipped:          {skip_count}")
    print(f"{'='*80}\n")
    
    # Save summary
    summary_file = output_dir / 'filtering_summary.json'
    summary = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'qwen_model': resolved_qwen_model_name,
        'total_files': len(json_files),
        'success_count': success_count,
        'skip_count': skip_count,
        'per_file_stats': all_stats
    }
    save_json(summary, summary_file)
    print(f"[INFO] Summary saved to: {summary_file}")
    return summary


def build_arg_parser():
    parser = argparse.ArgumentParser(description='Run QA filtering pipeline')
    parser.add_argument('--dataset', type=str,
                        default='egtea',
                        choices=get_dataset_choices(),
                        help='Dataset to process')
    parser.add_argument('--input_dir', type=str,
                        help='Directory containing input QA JSON files')
    parser.add_argument('--output_dir', type=str,
                        help='Directory to save filtered QA JSON files')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Directory to save log files')
    parser.add_argument('--file_pattern', type=str, default='*.json',
                        help='File pattern to match (default: *.json)')
    parser.add_argument('--qwen_model_name', '--qwen-model-name',
                        default=None,
                        choices=list(QWEN3_VL_MODELS.keys()) + list(QWEN3_VL_MODELS.values()),
                        help='Qwen3-VL model size or full model name to use (default: dataset config)')
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    process_dataset(
        args.dataset,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        file_pattern=args.file_pattern,
        qwen_model_name=args.qwen_model_name,
    )


if __name__ == '__main__':
    main()

