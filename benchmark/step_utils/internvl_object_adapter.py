"""Step 2 dataset adapters for InternVL object extraction."""

import json
import math
from pathlib import Path

import cv2
import pandas as pd

from constants import Const
from utils.config import get_dataset_step_config



STEP2_LABELS = {
    'egtea': {
        'title': 'EGTEA Object Extraction with InternVL',
        'completion_message': 'ALL EGTEA VIDEOS PROCESSED!',
        'task_label': 'video',
        'progress_desc': 'Processing videos',
        'count_scope_label': 'all videos',
    },
    'ego4d': {
        'title': 'Ego4D Object Extraction with InternVL',
        'completion_message': 'ALL EGO4D VIDEOS PROCESSED!',
        'task_label': 'video',
        'progress_desc': 'Processing videos',
        'count_scope_label': 'all videos',
    },
    'egoexo': {
        'title': 'EgoExoLearn Object Extraction with InternVL',
        'completion_message': 'ALL EGOEXOLEARN VIDEOS PROCESSED!',
        'task_label': 'video',
        'progress_desc': 'Processing videos',
        'count_scope_label': 'all videos',
    },
    'egoexo-lab': {
        'title': 'EgoExoLearn Lab Object Extraction with InternVL',
        'completion_message': 'EgoExoLearn Lab Processing Complete!',
        'task_label': 'lab video',
        'progress_desc': 'Processing lab videos',
        'count_scope_label': 'all lab videos',
    },
    'kitchen': {
        'title': 'EgoExoLearn Kitchen Object Extraction with InternVL',
        'completion_message': 'ALL EGOEXO KITCHEN VIDEOS PROCESSED!',
        'task_label': 'kitchen video',
        'progress_desc': 'Processing kitchen videos',
        'count_scope_label': 'all kitchen videos',
    },
    'holoassist': {
        'title': 'HoloAssist Object Extraction with InternVL',
        'completion_message': 'ALL HOLOASSIST VIDEOS PROCESSED!',
        'task_label': 'video',
        'progress_desc': 'Processing videos',
        'count_scope_label': 'all videos',
    },
}


class BaseInternVLObjectAdapter:

    def __init__(self, data_name):
        self.data_name = data_name
        if not data_name:
            raise ValueError(f"{self.__class__.__name__} must define data_name")
        cfg = get_dataset_step_config(data_name, 'step2')
        labels = STEP2_LABELS[data_name]
        self.title = labels['title']
        if not self.title:
            raise ValueError(f"{self.__class__.__name__} must define title")

        self.completion_message = labels['completion_message']
        self.task_label = labels['task_label']
        self.progress_desc = labels['progress_desc']
        self.count_scope_label = labels['count_scope_label']
        self.start_time_column = cfg.start_time_column
        self.end_time_column = cfg.end_time_column
        self.add_action_caption = cfg.add_action_caption
        self.save_images = cfg.save_images
        self.dataset_type = cfg.dataset_type
        self.caption_result_key = cfg.caption_result_key
        self.normalize_object_names = cfg.normalize_object_names
        self.write_frequency_analysis = cfg.write_frequency_analysis
        self.write_object_pool_header = cfg.write_object_pool_header
        self.check_existing_output = cfg.check_existing_output
        self.check_video_exists = cfg.check_video_exists
        self.debug_video_name = cfg.debug_video_name
        self.base_dir = self.build_base_dir()
        self.video_base_dir = self.build_video_base_dir()

    def build_base_dir(self):
        return Path(Const.processed_data_root) / 'processed_data' / self.data_name / 'metadata'

    def build_video_base_dir(self):
        return Path(Const.processed_data_root) / 'raw_gaze_dataset' / self.data_name

    def build_video_path(self, video_name):
        return Path(self.video_base_dir) / f'{video_name}.mp4'

    def list_tasks(self):
        tasks = sorted([
            task for task in [p.name for p in Path(self.base_dir).iterdir()]
            if (Path(self.base_dir) / task).is_dir()
        ])
        return self.filter_tasks(tasks)

    def filter_tasks(self, tasks):
        return tasks

    def should_process_task(self, video_name):
        return True

    def output_csv_path(self, video_name):
        return Path(self.base_dir) / video_name / f'{video_name}_fixation_with_internvl_v2_scene.csv'

    def fixation_csv_path(self, video_name):
        return Path(self.base_dir) / video_name / f'{video_name}_fixation_filtered.csv'

    def results_cache_path(self, video_name):
        return Path(self.base_dir) / video_name / f'{video_name}_internvl_results.pkl'

    def object_pool_path(self, video_name):
        return Path(self.base_dir) / video_name / f'{video_name}_object_pool.txt'

    def frequency_analysis_path(self, video_name):
        return Path(self.base_dir) / video_name / f'{video_name}_object_frequency_analysis.txt'

    def load_fixation_dataset(self, csv_path, video_name):
        try:
            fixation_dataset = pd.read_csv(csv_path)
            print("[OK] Fixation dataset loaded successfully with standard approach")
            return fixation_dataset
        except pd.errors.ParserError as e:
            print(f"[WARN] Standard CSV parsing failed: {e}")
            try:
                fixation_dataset = pd.read_csv(
                    csv_path,
                    sep=',',
                    quotechar='"',
                    skipinitialspace=True,
                    on_bad_lines='skip',
                    engine='python',
                )
                print("[OK] Successfully parsed fixation dataset with flexible options")
                return fixation_dataset
            except Exception as e2:
                print(f"[WARN] Flexible parsing also failed: {e2}")
                try:
                    fixation_dataset = pd.read_csv(
                        csv_path,
                        error_bad_lines=False,
                        warn_bad_lines=True,
                    )
                    print("[OK] Successfully parsed fixation dataset with error_bad_lines=False")
                    return fixation_dataset
                except Exception as e3:
                    print(f"[ERROR] All fixation dataset parsing attempts failed: {e3}")
                    print(f"[SKIP]  SKIPPING: {video_name}")
                    return None

    def prepare_requests(self, fixation_dataset, video_path):
        requests_data = []
        for idx, row in fixation_dataset.iterrows():
            request = {
                'video_path': video_path,
                'gaze_x': row['center_x'],
                'gaze_y': row['center_y'],
                'start_time': row[self.start_time_column],
                'end_time': row[self.end_time_column],
                'request_id': f'fixation_{idx}',
            }

            if self.add_action_caption and 'action_caption' in row and pd.notna(row['action_caption']):
                request['action_caption'] = row['action_caption']

            requests_data.append(request)
        return requests_data

    def calculate_fov_radius(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()

        hfov_deg = self.get_hfov_degrees(video_path)
        r_deg = 13.0
        px_per_deg = frame_width / hfov_deg
        fov_radius = int(r_deg * px_per_deg)

        self.print_fov_details(frame_width, hfov_deg, fov_radius, r_deg)
        return fov_radius

    def get_hfov_degrees(self, video_path):
        return 90.0

    def print_fov_details(self, frame_width, hfov_deg, fov_radius, r_deg):
        print(f"   Video resolution: {frame_width}px width, HFOV: {hfov_deg} deg")
        print(f"   Using perifovea radius: {fov_radius} px (~{r_deg} deg)")

    def internvl_kwargs(self):
        kwargs = {
            'save_images': self.save_images,
            'show_images': False,
            'temperature': 0.3,
            'output_dir': None,
        }
        if self.dataset_type is not None:
            kwargs['dataset_type'] = self.dataset_type
        return kwargs

    def object_name(self, value):
        if self.normalize_object_names:
            return value.strip().lower()
        return value

    def print_pre_processing_details(self, video_name, video_path, fixation_dataset):
        print(" Starting InternVL-38B v2 two-stage object extraction for ALL fixations...")
        print(f"Total fixations to process: {len(fixation_dataset)}")
        print("=" * 60)

    def print_task_header(self, video_name):
        print(f"\n{'='*60}")
        print(f"Processing {self.task_label}: {video_name}")
        print(f"{'='*60}")

    def print_loaded_dataset_details(self, fixation_dataset):
        return

    def print_processing_mode(self, requests_data):
        suffix = " with action context" if self.add_action_caption else " multi-threading"
        print(f" Processing {len(requests_data)} fixations using InternVL v2{suffix}...")

    def print_after_save(self, video_name, output_csv_path, object_pool, video_elapsed,
                         processed_fixations, total_fixations, current_video_fixations):
        return


class EgteaInternVLObjectAdapter(BaseInternVLObjectAdapter):
    def __init__(self):
        super().__init__('egtea')

    def build_video_base_dir(self):
        return Path(Const.processed_data_root) / 'raw_gaze_dataset' / self.data_name / 'videos'


class Ego4DInternVLObjectAdapter(BaseInternVLObjectAdapter):
    def __init__(self):
        super().__init__('ego4d')

    def build_video_base_dir(self):
        return (
            Path(Const.processed_data_root)
            / 'raw_gaze_dataset'
            / self.data_name
            / 'v2'
            / 'gaze_videos'
            / 'v2'
            / 'full_scale'
        )


class EgoExoInternVLObjectAdapter(BaseInternVLObjectAdapter):
    def __init__(self, data_name='egoexo'):
        super().__init__(data_name)

    def build_video_base_dir(self):
        return Path(Const.processed_data_root) / 'raw_gaze_dataset' / 'egoexolearn' / 'full'


class HoloAssistInternVLObjectAdapter(BaseInternVLObjectAdapter):
    def __init__(self):
        super().__init__('holoassist')

    def build_video_base_dir(self):
        return Path(Const.processed_data_root) / 'raw_gaze_dataset' / self.data_name / 'full'

    def build_video_path(self, video_name):
        return Path(self.video_base_dir) / video_name / 'Export_py' / 'Video_pitchshift.mp4'

    def filter_tasks(self, tasks):
        annotation_file = Path(self.video_base_dir) / 'data-annnotation-trainval-v1_1.json'
        annotated_video_names = set()
        if Path(annotation_file).exists():
            print("Loading annotation data to filter sessions...")
            with open(annotation_file, 'r') as f:
                annotation_data_filter = json.load(f)
            annotated_video_names = {
                v.get('video_name') for v in annotation_data_filter if 'video_name' in v
            }
            print(f"Found {len(annotated_video_names)} videos with annotations")

        filtered_tasks = [task for task in tasks if task in annotated_video_names]
        skipped_no_annotation = len(tasks) - len(filtered_tasks)

        if skipped_no_annotation > 0:
            print(f"[SKIP]  Filtered out {skipped_no_annotation} sessions without annotations")
        print(f"Processing {len(filtered_tasks)} sessions with annotations")
        return filtered_tasks

    def get_hfov_degrees(self, video_path):
        intrinsics_path = Path(video_path).parent / 'Video' / 'Intrinsics.txt'
        hfov_deg = 90.0

        if Path(intrinsics_path).exists():
            try:
                with open(intrinsics_path, 'r') as f:
                    intrinsic_data = f.readline().strip().split('\t')
                fx = float(intrinsic_data[0])
                width = int(intrinsic_data[-2])
                hfov_rad = 2 * math.atan(width / (2 * fx))
                hfov_deg = math.degrees(hfov_rad)
                print(f"   [OK] Loaded camera intrinsics: fx={fx:.2f}, width={width}px")
            except Exception as e:
                print(f"   [WARN] Failed to read intrinsics: {e}, using default HFOV")
        else:
            print("   [WARN] Intrinsics not found, using default HFOV")

        return hfov_deg

    def print_fov_details(self, frame_width, hfov_deg, fov_radius, r_deg):
        print(f"   Video resolution: {frame_width}px width, HFOV: {hfov_deg:.1f} deg")
        print(f"   Using perifovea radius: {fov_radius} px (~{r_deg} deg)")


class EgoExoLabInternVLObjectAdapter(EgoExoInternVLObjectAdapter):
    def __init__(self):
        super().__init__('egoexo-lab')

    def build_base_dir(self):
        return Path(Const.processed_data_root) / 'processed_data' / 'egoexo' / 'metadata' / 'lab'

    def load_fixation_dataset(self, csv_path, video_name):
        fixation_dataset = pd.read_csv(
            csv_path,
            sep=',',
            quotechar='"',
            skipinitialspace=True,
            on_bad_lines='skip',
            engine='python',
        )
        print(f"Loaded fixation dataset with {len(fixation_dataset)} fixations")
        print(f"Columns: {list(fixation_dataset.columns)[:10]}...")
        return fixation_dataset

    def print_pre_processing_details(self, video_name, video_path, fixation_dataset):
        print(f"Video path: {video_path}")
        print(f"Frame count: {len(fixation_dataset)}")
        print(f"Total fixations to process: {len(fixation_dataset)}")
        print("=" * 60)

    def print_processing_mode(self, requests_data):
        print(f" Processing {len(requests_data)} fixations using InternVL v2 with action context...")

    def print_after_save(self, video_name, output_csv_path, object_pool, video_elapsed,
                         processed_fixations, total_fixations, current_video_fixations):
        if total_fixations:
            progress_pct = processed_fixations / total_fixations * 100
        else:
            progress_pct = 0
        eta_hours = 0
        if current_video_fixations:
            eta_hours = (
                (total_fixations - processed_fixations)
                * video_elapsed
                / current_video_fixations
            ) / 3600

        print(f"\n[OK] Completed {video_name}")
        print(f"  Saved to: {output_csv_path}")
        print(f"  Object pool size: {len(object_pool)}")
        print(f"  Video processing time: {video_elapsed:.1f}s")
        print(
            f"  Overall progress: {processed_fixations}/{total_fixations} "
            f"fixations ({progress_pct:.1f}%)"
        )
        print(f"  Remaining: {total_fixations - processed_fixations} fixations")
        print(f"  ETA: {eta_hours:.1f} hours")


class EgoExoKitchenInternVLObjectAdapter(EgoExoInternVLObjectAdapter):
    def __init__(self):
        super().__init__('kitchen')

    def build_base_dir(self):
        return Path(Const.processed_data_root) / 'processed_data' / 'egoexo' / 'metadata' / 'kitchen_160'

    def should_process_task(self, video_name):
        return video_name == self.debug_video_name


INTERNVL_OBJECT_ADAPTER_CLASSES = (
    EgteaInternVLObjectAdapter,
    Ego4DInternVLObjectAdapter,
    EgoExoInternVLObjectAdapter,
    EgoExoLabInternVLObjectAdapter,
    EgoExoKitchenInternVLObjectAdapter,
    HoloAssistInternVLObjectAdapter,
)

INTERNVL_OBJECT_ADAPTER_REGISTRY = {
    adapter_cls().data_name: adapter_cls
    for adapter_cls in INTERNVL_OBJECT_ADAPTER_CLASSES
}


def get_internvl_object_adapter_class(dataset):
    try:
        return INTERNVL_OBJECT_ADAPTER_REGISTRY[dataset]
    except KeyError as exc:
        choices = ", ".join(INTERNVL_OBJECT_ADAPTER_REGISTRY.keys())
        raise KeyError(
            f"Unknown Step 2 dataset adapter: {dataset}. Available datasets: {choices}"
        ) from exc
