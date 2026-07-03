"""Step 3 dataset adapters for QA generation."""

import json
from pathlib import Path

import pandas as pd


class BaseQAGenerationAdapter:
    """Dataset-specific paths and annotation loading for Step 3."""

    def __init__(self, data_name, pipeline_dir, data_root):
        self.data_name = data_name
        self.pipeline_dir = Path(pipeline_dir)
        self.data_root = Path(data_root)
        self.video_categories = data_name.upper()

    def default_metadata_file(self):
        return self.pipeline_dir / 'processed_data' / self.data_name / 'total_metadata.csv'

    def default_video_base_dir(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name

    def default_save_path(self):
        return self.pipeline_dir / 'processed_data' / self.data_name / 'qa_raw'

    def default_action_file(self):
        return None

    def human_verified_metadata_file(self):
        return self.data_root / 'metadata' / f'{self.data_name}.csv'

    def build_video_path(self, video_name, video_base_dir):
        return Path(video_base_dir) / f'{video_name}.mp4'

    def load_action_source(self, action_file):
        if action_file:
            print(f"No action labels file for {self.data_name}")
        return None

    def load_video_actions(self, video_name, action_source):
        print(f"No action labels available for {self.data_name}")
        return pd.DataFrame()


class EgteaQAGenerationAdapter(BaseQAGenerationAdapter):
    def __init__(self, pipeline_dir, data_root):
        super().__init__('egtea', pipeline_dir, data_root)

    def default_video_base_dir(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'videos'

    def default_action_file(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'raw_annotations' / 'action_labels.csv'

    def build_video_path(self, video_name, video_base_dir):
        video_path = Path(video_base_dir) / f'{video_name}.avi'
        if not video_path.exists():
            video_path = Path(video_base_dir) / f'{video_name}.mp4'
        return video_path

    def load_action_source(self, action_file):
        if not action_file or not Path(action_file).exists():
            print(f"No action labels file for {self.data_name}")
            return None

        print(f"Loading action labels from: {action_file}")
        action_labels = pd.read_csv(
            action_file,
            sep=';',
            skipinitialspace=True,
            skiprows=1,
            names=[
                'Clip ID',
                'Clip Prefix',
                'Video Session',
                'Starting Time (ms)',
                'Ending Time (ms)',
                'Action Label',
                'Verb Label',
                'Noun Label(s)',
            ],
        )
        action_labels.columns = action_labels.columns.str.strip()
        action_labels['Video Session Stripped'] = action_labels['Video Session'].str.strip()
        action_labels['start_time_sec'] = action_labels['Starting Time (ms)'] / 1000.0
        action_labels['end_time_sec'] = action_labels['Ending Time (ms)'] / 1000.0
        print(f"[OK] Loaded {len(action_labels)} action labels")
        return action_labels

    def load_video_actions(self, video_name, action_source):
        if action_source is None:
            print(f"No action labels available for {self.data_name}")
            return pd.DataFrame()

        video_actions = action_source[action_source['Video Session Stripped'] == video_name].copy()
        print(f"Found {len(video_actions)} actions for {video_name}")
        return video_actions


class Ego4DQAGenerationAdapter(BaseQAGenerationAdapter):
    def __init__(self, pipeline_dir, data_root):
        super().__init__('ego4d', pipeline_dir, data_root)

    def default_video_base_dir(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'v2' / 'gaze_videos' / 'v2' / 'full_scale'

    def build_video_path(self, video_name, video_base_dir):
        video_id = video_name.split('_fixation_')[0] if '_fixation_' in video_name else video_name.replace('.csv', '')
        return Path(video_base_dir) / f'{video_id}.mp4'


class EgoExoQAGenerationAdapter(BaseQAGenerationAdapter):
    def __init__(self, pipeline_dir, data_root):
        super().__init__('egoexo', pipeline_dir, data_root)

    def default_video_base_dir(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / 'egoexolearn' / 'full'

    def default_action_file(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / 'egoexolearn' / 'annotations'

    def build_video_path(self, video_name, video_base_dir):
        video_id = video_name.split('_fixation_')[0] if '_fixation_' in video_name else video_name.replace('.csv', '')
        return Path(video_base_dir) / f'{video_id}.mp4'

    def load_action_source(self, action_file):
        if not action_file or not Path(action_file).exists():
            print(f"No action labels file for {self.data_name}")
            return None

        print(f"EgoExo annotation directory: {action_file}")
        print(f"[OK] Will load per-video JSON annotations from {action_file}")
        return Path(action_file)

    def load_video_actions(self, video_name, action_source):
        if action_source is None:
            print(f"No action labels available for {self.data_name}")
            return pd.DataFrame()

        annotation_path = Path(action_source) / f"{video_name}.json"
        if not annotation_path.exists():
            print(f"   [WARN] No annotation file found: {annotation_path}")
            return pd.DataFrame()

        try:
            with open(annotation_path, 'r') as f:
                action_data = json.load(f)
            print(f"   [OK] Loaded {len(action_data)} annotations from {video_name}.json")
        except Exception as e:
            print(f"   [WARN] Failed to load annotation for {video_name}: {e}")
            return pd.DataFrame()

        action_list = []
        for annot in action_data:
            start_sec = annot.get('start', 0)
            end_sec = annot.get('end', 0)
            action_label = annot.get('textAttribute_en', '')
            if action_label:
                action_list.append({
                    'start_time_sec': start_sec,
                    'end_time_sec': end_sec,
                    'Action Label': action_label,
                })
        video_actions = pd.DataFrame(action_list)
        print(f"Found {len(video_actions)} actions for {video_name}")
        return video_actions


class HoloAssistQAGenerationAdapter(BaseQAGenerationAdapter):
    def __init__(self, pipeline_dir, data_root):
        super().__init__('holoassist', pipeline_dir, data_root)

    def default_video_base_dir(self):
        return self.pipeline_dir / 'raw_gaze_dataset' / self.data_name / 'full'

    def default_action_file(self):
        return self.default_video_base_dir() / 'data-annnotation-trainval-v1_1.json'

    def build_video_path(self, video_name, video_base_dir):
        return Path(video_base_dir) / video_name / 'Export_py' / 'Video_pitchshift.mp4'

    def load_action_source(self, action_file):
        if not action_file or not Path(action_file).exists():
            print(f"No action labels file for {self.data_name}")
            return None

        print(f"Loading HoloAssist annotations from: {action_file}")
        with open(action_file, 'r') as f:
            annotations = json.load(f)
        indexed_annotations = {
            video_anno.get('video_name'): [
                event for event in video_anno.get('events', [])
                if event.get('label') == 'Fine grained action'
            ]
            for video_anno in annotations
            if video_anno.get('video_name') is not None
        }
        print("[OK] Loaded HoloAssist annotations")
        return indexed_annotations

    def load_video_actions(self, video_name, action_source):
        if action_source is None:
            print(f"No action labels available for {self.data_name}")
            return pd.DataFrame()

        video_action_data = action_source.get(video_name)
        if video_action_data is not None:
            print(f"   [OK] Found {len(video_action_data)} fine-grained actions")

        if not video_action_data:
            print(f"   [WARN] No fine-grained action annotations found for {video_name}")
            return pd.DataFrame()

        action_list = []
        for event in video_action_data:
            if 'attributes' not in event:
                continue
            attrs = event['attributes']
            start_sec = event.get('start', 0)
            end_sec = event.get('end', 0)
            verb = attrs.get('Verb', '')
            noun = attrs.get('Noun', '')
            if verb and verb != 'none' and noun and noun != 'none':
                action_list.append({
                    'start_time_sec': start_sec,
                    'end_time_sec': end_sec,
                    'Action Label': f"{verb} {noun}",
                })

        video_actions = pd.DataFrame(action_list)
        print(f"Found {len(video_actions)} actions for {video_name}")
        return video_actions


QA_GENERATION_ADAPTER_REGISTRY = {
    'egtea': EgteaQAGenerationAdapter,
    'ego4d': Ego4DQAGenerationAdapter,
    'egoexo': EgoExoQAGenerationAdapter,
    'holoassist': HoloAssistQAGenerationAdapter,
}


def get_qa_generation_adapter_class(dataset):
    try:
        return QA_GENERATION_ADAPTER_REGISTRY[dataset]
    except KeyError as exc:
        choices = ", ".join(QA_GENERATION_ADAPTER_REGISTRY.keys())
        raise KeyError(f"Unknown Step 3 dataset adapter: {dataset}. Available datasets: {choices}") from exc
