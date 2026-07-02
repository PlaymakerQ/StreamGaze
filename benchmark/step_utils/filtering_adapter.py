"""Step 1.5 dataset adapters for fixation filtering."""

import json
from pathlib import Path

import pandas as pd

from constants import Const
from funcs.path_funcs import build_output_dir
from utils.config import get_dataset_step_config


PIPELINE_DIR = Const.processed_data_root

STEP1_5_LABELS = {
    'egtea': {
        'title': 'EGTEA Fixation Filtering and Merging',
        'task_label': 'video',
    },
    'ego4d': {
        'title': 'Ego4D Fixation Filtering',
        'task_label': 'video',
    },
    'egoexo': {
        'title': 'EgoExoLearn Fixation Filtering',
        'task_label': 'video',
    },
    'egoexo-lab': {
        'title': 'EgoExo Lab Fixation Filtering',
        'task_label': 'lab video',
    },
    'kitchen': {
        'title': 'EgoExo Kitchen Fixation Filtering',
        'task_label': 'kitchen video',
    },
    'holoassist': {
        'title': 'HoloAssist Fixation Filtering',
        'task_label': 'video',
    },
}


def load_csv_safely(file_path):
    """Safely load CSV with error handling."""
    try:
        return pd.read_csv(
            file_path,
            sep=',',
            quotechar='"',
            skipinitialspace=True,
            on_bad_lines='skip',
            engine='python'
        )
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None


class BaseFilteringAdapter:
    """Dataset-specific Step 1.5 configuration with a shared batch interface."""

    def __init__(self, data_name):
        self.processed_root = Path(PIPELINE_DIR) / 'processed_data'
        self.raw_root = Path(PIPELINE_DIR) / 'raw_gaze_dataset'
        self.data_name = data_name
        if not data_name:
            raise ValueError(f"{self.__class__.__name__} must define data_name")
        cfg = get_dataset_step_config(data_name, 'step1_5')
        labels = STEP1_5_LABELS[data_name]
        self.title = labels['title']
        if not self.title:
            raise ValueError(f"{self.__class__.__name__} must define title")

        self.processing_dataset = cfg.processing_dataset or self.data_name
        self.task_label = labels['task_label']
        self.hist_threshold = cfg.hist_threshold
        self.base_data_path = self.build_base_data_path()
        self.video_base_path = self.build_video_base_path()
        self.output_base_path = self.build_output_base_path()

    def build_base_data_path(self):
        return self.processed_root / self.data_name / 'metadata'

    def build_video_base_path(self):
        return self.raw_root / self.data_name

    def build_output_base_path(self):
        return self.processed_root / self.data_name / 'metadata'

    def build_video_path(self, video_name):
        return Path(self.video_base_path) / f'{video_name}.mp4'

    def output_check_path(self, video_name):
        return Path(self.output_base_path) / video_name / f'{video_name}_fixation_filtered.csv'

    def list_tasks(self):
        tasks = sorted([
            task for task in [p.name for p in Path(self.base_data_path).iterdir()]
            if (Path(self.base_data_path) / task).is_dir()
        ])
        return self.filter_tasks(tasks)

    def filter_tasks(self, tasks):
        return tasks

    def load_video_data(self, video_name):
        """Load Step 1 output data needed by the shared filtering pipeline."""
        print(f"\n{'='*60}")
        print(f"Processing video: {video_name}")
        print(f"{'='*60}")

        data_dir = Path(self.base_data_path) / video_name
        required_files = [
            f'{video_name}_fixation_dataset.csv'
        ]

        missing_files = []
        for file in required_files:
            if not (Path(data_dir) / file).exists():
                missing_files.append(file)

        if missing_files:
            print(f"Missing files for {video_name}: {missing_files}")
            return None

        fixation_df = load_csv_safely(data_dir / f'{video_name}_fixation_dataset.csv')

        if fixation_df is None:
            print(f"Failed to load fixation dataset for {video_name}")
            return None

        return {
            'video_name': video_name,
            'video_path': self.build_video_path(video_name),
            'fixation_df': fixation_df,
            'dataset': self.processing_dataset,
        }


class EgteaFilteringAdapter(BaseFilteringAdapter):
    def __init__(self):
        super().__init__('egtea')

    def build_video_base_path(self):
        return self.raw_root / self.data_name / 'videos'

    def build_output_base_path(self):
        return build_output_dir(data_name=self.data_name)


class Ego4DFilteringAdapter(BaseFilteringAdapter):
    def __init__(self):
        super().__init__('ego4d')

    def build_video_base_path(self):
        return self.raw_root / self.data_name / 'v2' / 'gaze_videos' / 'v2' / 'full_scale'


class EgoExoFilteringAdapter(BaseFilteringAdapter):
    def __init__(self, data_name='egoexo'):
        super().__init__(data_name)

    def build_video_base_path(self):
        return self.raw_root / 'egoexolearn' / 'full'


class EgoExoLabFilteringAdapter(EgoExoFilteringAdapter):
    def __init__(self):
        super().__init__('egoexo-lab')

    def build_base_data_path(self):
        return self.processed_root / 'egoexo' / 'metadata' / 'lab'

    def build_output_base_path(self):
        return self.processed_root / 'egoexo' / 'metadata' / 'lab'


class EgoExoKitchenFilteringAdapter(EgoExoFilteringAdapter):
    def __init__(self):
        super().__init__('kitchen')

    def build_base_data_path(self):
        return self.processed_root / 'egoexo' / 'metadata' / 'kitchen_160'

    def build_output_base_path(self):
        return self.processed_root / 'egoexo' / 'metadata' / 'kitchen_160'


class HoloAssistFilteringAdapter(BaseFilteringAdapter):
    def __init__(self):
        super().__init__('holoassist')

    def build_video_base_path(self):
        return self.raw_root / self.data_name / 'full'

    def build_video_path(self, video_name):
        return Path(self.video_base_path) / video_name / 'Export_py' / 'Video_pitchshift.mp4'

    def filter_tasks(self, tasks):
        annotated_video_names = self.load_annotated_video_names()
        before = len(tasks)
        tasks = [task for task in tasks if task in annotated_video_names]
        filtered = before - len(tasks)
        if filtered > 0:
            print(f"[SKIP] Filtered out {filtered} sessions without annotations")
        return tasks

    def load_annotated_video_names(self):
        annotation_file = Path(self.video_base_path) / 'data-annnotation-trainval-v1_1.json'
        annotated_video_names = set()

        if Path(annotation_file).exists():
            print("Loading annotation data to filter sessions...")
            with open(annotation_file, 'r') as f:
                annotation_data = json.load(f)
            annotated_video_names = {v.get('video_name') for v in annotation_data if 'video_name' in v}
            print(f"Found {len(annotated_video_names)} videos with annotations")

        return annotated_video_names


FILTERING_ADAPTER_CLASSES = (
    EgteaFilteringAdapter,
    Ego4DFilteringAdapter,
    EgoExoFilteringAdapter,
    EgoExoLabFilteringAdapter,
    EgoExoKitchenFilteringAdapter,
    HoloAssistFilteringAdapter,
)

FILTERING_ADAPTER_REGISTRY = {
    adapter_cls().data_name: adapter_cls
    for adapter_cls in FILTERING_ADAPTER_CLASSES
}


def get_filtering_adapter_class(dataset):
    try:
        return FILTERING_ADAPTER_REGISTRY[dataset]
    except KeyError as exc:
        choices = ", ".join(FILTERING_ADAPTER_REGISTRY.keys())
        raise KeyError(f"Unknown Step 1.5 dataset adapter: {dataset}. Available datasets: {choices}") from exc
