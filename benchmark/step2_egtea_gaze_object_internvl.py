import argparse
from collections import Counter
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tqdm import tqdm

from preprocess import (
    count_total_fixations,
    save_frequency_analysis,
)
from step_utils.internvl_model import InternVLModel
from step_utils.internvl_object_adapter import get_internvl_object_adapter_class
from utils.config import get_dataset_choices, load_dataset_configs


def create_output_dataset(fixation_dataset):
    fixation_dataset_with_scene = fixation_dataset.copy()
    fixation_dataset_with_scene['exact_gaze_object'] = None
    fixation_dataset_with_scene['other_objects_in_cropped_area'] = None
    fixation_dataset_with_scene['other_objects_outside_fov'] = None
    fixation_dataset_with_scene['internvl_caption'] = None
    fixation_dataset_with_scene['processing_status'] = None
    fixation_dataset_with_scene['processing_error'] = None
    return fixation_dataset_with_scene


def add_result_objects_to_pool(result, object_pool, adapter):
    exact_obj = result.get('exact_gaze_object', {})
    if isinstance(exact_obj, dict) and 'object_identity' in exact_obj:
        object_pool.add(adapter.object_name(exact_obj['object_identity']))

    for obj in result.get('other_objects_in_cropped_area', []):
        if isinstance(obj, dict) and 'object_identity' in obj:
            object_pool.add(adapter.object_name(obj['object_identity']))

    for obj in result.get('other_objects_outside_fov', []):
        if isinstance(obj, dict) and 'object_identity' in obj:
            object_pool.add(adapter.object_name(obj['object_identity']))


def apply_internvl_results(fixation_dataset_with_scene, results, object_pool, adapter):
    for idx, result in enumerate(results):
        if "error" in result:
            fixation_dataset_with_scene.at[idx, 'processing_status'] = 'error'
            fixation_dataset_with_scene.at[idx, 'processing_error'] = result['error']
            continue

        fixation_dataset_with_scene.at[idx, 'exact_gaze_object'] = result.get('exact_gaze_object', {})
        fixation_dataset_with_scene.at[idx, 'other_objects_in_cropped_area'] = (
            result.get('other_objects_in_cropped_area', [])
        )
        fixation_dataset_with_scene.at[idx, 'other_objects_outside_fov'] = (
            result.get('other_objects_outside_fov', [])
        )
        fixation_dataset_with_scene.at[idx, 'internvl_caption'] = (
            result.get(adapter.caption_result_key, '')
        )
        fixation_dataset_with_scene.at[idx, 'processing_status'] = 'success'
        add_result_objects_to_pool(result, object_pool, adapter)


def save_object_pool(adapter, video_name, object_pool):
    object_pool_path = adapter.object_pool_path(video_name)
    object_pool_path.parent.mkdir(parents=True, exist_ok=True)

    with open(object_pool_path, 'w', encoding='utf-8') as f:
        if adapter.write_object_pool_header:
            f.write(f"OBJECT POOL - {video_name}\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total unique objects found: {len(object_pool)}\n\n")
            f.write("Object names (alphabetically sorted):\n")
            f.write("-" * 30 + "\n")
        for obj in sorted(object_pool):
            f.write(f"{obj}\n")

    if adapter.write_object_pool_header:
        print(f"[OK] Object pool saved to: {object_pool_path}")
        print(f" Final object pool size: {len(object_pool)} objects")


def save_frequency_if_enabled(adapter, video_name, fixation_dataset_with_scene):
    if not adapter.write_frequency_analysis:
        return

    print(" OTHER OBJECTS OCCURRENCE ANALYSIS")
    print("=" * 60)

    other_object_counter = Counter()
    successful_rows = fixation_dataset_with_scene[
        fixation_dataset_with_scene['processing_status'] == 'success'
    ]

    for _, row in successful_rows.iterrows():
        cropped_objects = row['other_objects_in_cropped_area']
        if cropped_objects and isinstance(cropped_objects, list):
            for obj in cropped_objects:
                if isinstance(obj, dict) and 'object_identity' in obj:
                    other_object_counter[obj['object_identity']] += 1

        outside_objects = row['other_objects_outside_fov']
        if outside_objects and isinstance(outside_objects, list):
            for obj in outside_objects:
                if isinstance(obj, dict) and 'object_identity' in obj:
                    other_object_counter[obj['object_identity']] += 1

    output_path = adapter.frequency_analysis_path(video_name)
    save_frequency_analysis(other_object_counter, output_path, video_name)
    print(f"\n[OK] Frequency analysis results saved to: {output_path}")


def run_dataset(adapter, internvl_model, reverse=False, start_pct=0, force=False):
    print(f" Starting {adapter.title}")
    print("=" * 60)

    tasks = adapter.list_tasks()

    if start_pct > 0:
        start_idx = int(len(tasks) * start_pct / 100)
        tasks = tasks[start_idx:]
        print(f" Starting from {start_pct}% position (index {start_idx}/{len(tasks) + start_idx})")

    if reverse:
        tasks = tasks[::-1]
        print("[REVERSE] Processing videos in REVERSE order")

    print(f" Counting total fixations across {adapter.count_scope_label}...")
    total_fixations, _ = count_total_fixations(adapter.base_dir)
    print(f" Total videos: {len(tasks)}")
    print(f" Total fixations to process: {total_fixations}")
    print(f" Estimated total time: {(total_fixations * 5) / 3600:.1f} hours")
    print("=" * 60)

    processed_fixations = 0
    overall_start_time = time.time()

    for video_name in tqdm(tasks, desc=adapter.progress_desc, unit="video"):
        adapter.print_task_header(video_name)

        if not adapter.should_process_task(video_name):
            continue

        output_csv_check = adapter.output_csv_path(video_name)
        if adapter.check_existing_output and output_csv_check.exists() and not force:
            print(f"[SKIP]  SKIPPING: Already processed (found {output_csv_check.name})")
            continue

        try:
            print("Loading fixation dataset...")
            csv_path = adapter.fixation_csv_path(video_name)

            if not csv_path.exists():
                if adapter.data_name == 'egoexo-lab':
                    print(f"[ERROR] Fixation file not found: {csv_path}")
                else:
                    print(f"[ERROR] Fixation filtered CSV not found: {csv_path}")
                    print(f"[SKIP]  SKIPPING: {video_name} (run step1.5 first)")
                continue

            fixation_dataset = adapter.load_fixation_dataset(csv_path, video_name)
            if fixation_dataset is None:
                continue

            video_path = adapter.build_video_path(video_name)
            if adapter.check_video_exists and not Path(video_path).exists():
                print(f"[ERROR] Video file not found: {video_path}")
                continue

            adapter.print_pre_processing_details(video_name, video_path, fixation_dataset)

            fixation_dataset_with_scene = create_output_dataset(fixation_dataset)
            object_pool = set()
            print(f" Initialized empty object pool for {video_name}")

            video_start_time = time.time()
            current_video_fixations = len(fixation_dataset)

            requests_data = adapter.prepare_requests(fixation_dataset, video_path)
            adapter.print_processing_mode(requests_data)
            internvl_model.print_gpu_details()
            print(" Using sequential processing (no threading) for 38B model safety...")

            fov_radius = adapter.calculate_fov_radius(video_path)
            results = internvl_model.get_or_create_results(
                cache_path=adapter.results_cache_path(video_name),
                force=force,
                requests_data=requests_data,
                fov_radius=fov_radius,
                object_pool=list(object_pool) if object_pool else None,
                **adapter.internvl_kwargs(),
            )

            print(results)

            processed_fixations += len(requests_data)
            apply_internvl_results(
                fixation_dataset_with_scene,
                results,
                object_pool,
                adapter,
            )

            if adapter.write_frequency_analysis:
                print("\n" + "=" * 60)
                print(" ENHANCED PROCESSING COMPLETED!")
                print("=" * 60)

            save_object_pool(adapter, video_name, object_pool)
            save_frequency_if_enabled(adapter, video_name, fixation_dataset_with_scene)

            output_csv = adapter.output_csv_path(video_name)
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            fixation_dataset_with_scene.to_csv(output_csv, index=False)

            if adapter.write_frequency_analysis:
                print(f"[OK] Processed dataset saved to: {output_csv}")
            else:
                video_elapsed = time.time() - video_start_time
                processed_fixations += current_video_fixations
                _ = time.time() - overall_start_time
                adapter.print_after_save(
                    video_name,
                    output_csv,
                    object_pool,
                    video_elapsed,
                    processed_fixations,
                    total_fixations,
                    current_video_fixations,
                )

        except Exception as e:
            if adapter.data_name == 'egoexo-lab':
                print(f"[ERROR] Error processing {video_name}: {e}")
                import traceback
                traceback.print_exc()
            else:
                print(f"[ERROR] Error processing video {video_name}: {str(e)}")
                print(f"[SKIP]  SKIPPING: {video_name} and continuing to next video...")
            continue

    print("\n" + "=" * 60)
    print(f" {adapter.completion_message}")
    print("=" * 60)


def process_dataset(dataset, internvl_model, reverse=False, start_pct=0, force=False):
    adapter_cls = get_internvl_object_adapter_class(dataset)()
    return run_dataset(
        adapter_cls,
        internvl_model=internvl_model,
        reverse=reverse,
        start_pct=start_pct,
        force=force
    )


def main():
    dataset_choices = get_dataset_choices()
    default_internvl_model = InternVLModel("1B")

    parser = argparse.ArgumentParser(
        description='Process gaze object extraction with InternVL for different datasets'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        choices=dataset_choices,
        default='egtea',
        help=f'Dataset to process: {", ".join(dataset_choices)}',
    )
    parser.add_argument(
        '--reverse',
        action='store_true',
        help='Process videos in reverse order (useful for parallel processing)',
    )
    parser.add_argument(
        '--start-pct',
        type=int,
        default=0,
        help='Start processing from this percentage point (0-100)',
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Reprocess items even when outputs already exist',
    )
    parser.add_argument(
        '--internvl_model_name',
        '--internvl-model-name',
        default=None,
        help=(
            f'InternVL model alias or full Hugging Face model name to use '
            f'(default: dataset config internvl_model_name; '
            f'aliases: {default_internvl_model.alias_help()})'
        ),
    )

    args = parser.parse_args()
    dataset_cfg = load_dataset_configs(args.dataset)
    internvl_model_name = args.internvl_model_name or dataset_cfg.data.internvl_model_name
    internvl_model = InternVLModel(internvl_model_name)
    internvl_model.prepare()

    process_dataset(
        args.dataset,
        internvl_model=internvl_model,
        reverse=args.reverse,
        start_pct=args.start_pct,
        force=args.force,
    )


if __name__ == "__main__":
    main()
