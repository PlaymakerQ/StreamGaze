"""Step 2.5 dataset adapters for sequence filtering."""

from pathlib import Path


STEP2_5_LABELS = {
    'egtea': {
        'title': 'EGTEA Sequence Filtering',
        'task_label': 'video',
        'completion': 'EGTEA BATCH PROCESSING COMPLETE',
    },
    'ego4d': {
        'title': 'Ego4D Sequence Filtering',
        'task_label': 'video',
        'completion': 'EGO4D BATCH PROCESSING COMPLETE',
    },
    'egoexo': {
        'title': 'EgoExoLearn Sequence Filtering',
        'task_label': 'video',
        'completion': 'EGOEXOLEARN BATCH PROCESSING COMPLETE',
    },
    'egoexo-lab': {
        'title': 'EgoExoLearn Lab Sequence Filtering',
        'task_label': 'lab video',
        'completion': 'EGOEXO LAB BATCH PROCESSING COMPLETE',
    },
    'kitchen': {
        'title': 'EgoExoLearn Kitchen Sequence Filtering',
        'task_label': 'kitchen video',
        'completion': 'EGOEXO KITCHEN BATCH PROCESSING COMPLETE',
    },
    'holoassist': {
        'title': 'HoloAssist Sequence Filtering',
        'task_label': 'video',
        'completion': 'HOLOASSIST BATCH PROCESSING COMPLETE',
    },
}


def load_csv_safely(file_path):
    """Safely load CSV with error handling."""
    try:
        import pandas as pd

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


class BaseSequenceFilteringAdapter:
    """Dataset-specific Step 2.5 paths with a shared batch interface."""

    def __init__(self, data_name, pipeline_dir=None):
        self.data_name = data_name
        if not data_name:
            raise ValueError(f"{self.__class__.__name__} must define data_name")

        labels = STEP2_5_LABELS[data_name]
        self.title = labels['title']
        self.task_label = labels['task_label']
        self.completion_message = labels['completion']
        self.processing_dataset = self.data_name
        self.merge_dataset = self.data_name

        self.pipeline_dir = Path(pipeline_dir) if pipeline_dir is not None else None
        self.base_data_path = None
        self.video_base_path = None
        self.output_base_path = None
        if self.pipeline_dir is not None:
            self.base_data_path = self.build_base_data_path()
            self.video_base_path = self.build_video_base_path()
            self.output_base_path = self.build_output_base_path()

    @property
    def merge_base_path(self):
        return self.base_data_path

    def build_base_data_path(self):
        return self.pipeline_dir / 'final_data' / self.data_name / 'metadata'

    def build_video_base_path(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name

    def build_output_base_path(self):
        return self.pipeline_dir / 'final_data' / self.data_name / 'metadata'

    def build_video_path(self, video_name):
        return Path(self.video_base_path) / f'{video_name}.mp4'

    def build_gaze_visualization_path(self, video_name):
        return Path(self.output_base_path) / video_name / f'{video_name}_gaze_visualization.mp4'

    def output_check_path(self, video_name):
        return Path(self.output_base_path) / video_name / f'{video_name}_fixation_merged_filtered_v2.csv'

    def list_tasks(self):
        return sorted([
            task for task in [p.name for p in Path(self.base_data_path).iterdir()]
            if (Path(self.base_data_path) / task).is_dir()
        ])

    def load_video_data(self, video_name):
        """Load Step 2 output data needed by the shared sequence filtering pipeline."""
        print(f"\n{'='*60}")
        print(f"Processing video: {video_name}")
        print(f"{'='*60}")

        data_dir = Path(self.base_data_path) / video_name
        required_file = f'{video_name}_fixation_with_internvl_v2_scene.csv'

        if not (Path(data_dir) / required_file).exists():
            print(f"Missing files for {video_name}: {[required_file]}")
            return None

        internvl = load_csv_safely(data_dir / required_file)
        if internvl is None:
            print(f"Failed to load internvl dataset for {video_name}")
            return None

        return {
            'video_name': video_name,
            'video_path': self.build_video_path(video_name),
            'gaze_viz_path': self.build_gaze_visualization_path(video_name),
            'internvl': internvl,
            'dataset': self.processing_dataset,
        }


class EgteaSequenceFilteringAdapter(BaseSequenceFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('egtea', pipeline_dir)

    def build_video_base_path(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'videos'


class Ego4DSequenceFilteringAdapter(BaseSequenceFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('ego4d', pipeline_dir)

    def build_video_base_path(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'v2' / 'gaze_videos' / 'v2' / 'full_scale'


class EgoExoSequenceFilteringAdapter(BaseSequenceFilteringAdapter):
    def __init__(self, data_name='egoexo', pipeline_dir=None):
        super().__init__(data_name, pipeline_dir)
        self.merge_dataset = 'egoexo'

    def build_video_base_path(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / 'egoexolearn' / 'full'


class EgoExoLabSequenceFilteringAdapter(EgoExoSequenceFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('egoexo-lab', pipeline_dir)
        self.processing_dataset = 'egoexo'

    def build_base_data_path(self):
        return self.pipeline_dir / 'final_data' / 'egoexo' / 'metadata' / 'lab'

    def build_output_base_path(self):
        return self.pipeline_dir / 'final_data' / 'egoexo' / 'metadata' / 'lab'


class EgoExoKitchenSequenceFilteringAdapter(EgoExoSequenceFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('kitchen', pipeline_dir)
        self.merge_dataset = 'egoexo'

    def build_base_data_path(self):
        return self.pipeline_dir / 'final_data' / 'egoexo' / 'metadata' / 'kitchen_160'

    def build_output_base_path(self):
        return self.pipeline_dir / 'final_data' / 'egoexo' / 'metadata' / 'kitchen_160'


class HoloAssistSequenceFilteringAdapter(BaseSequenceFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('holoassist', pipeline_dir)

    def build_video_base_path(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'full'

    def build_video_path(self, video_name):
        return Path(self.video_base_path) / video_name / 'Export_py' / 'Video_pitchshift.mp4'


SEQUENCE_FILTERING_ADAPTER_CLASSES = (
    EgteaSequenceFilteringAdapter,
    Ego4DSequenceFilteringAdapter,
    EgoExoSequenceFilteringAdapter,
    EgoExoLabSequenceFilteringAdapter,
    EgoExoKitchenSequenceFilteringAdapter,
    HoloAssistSequenceFilteringAdapter,
)

SEQUENCE_FILTERING_ADAPTER_REGISTRY = {
    adapter_cls().data_name: adapter_cls
    for adapter_cls in SEQUENCE_FILTERING_ADAPTER_CLASSES
}


def get_sequence_filtering_adapter_class(dataset):
    try:
        return SEQUENCE_FILTERING_ADAPTER_REGISTRY[dataset]
    except KeyError as exc:
        choices = ", ".join(SEQUENCE_FILTERING_ADAPTER_REGISTRY.keys())
        raise KeyError(f"Unknown Step 2.5 dataset adapter: {dataset}. Available datasets: {choices}") from exc
