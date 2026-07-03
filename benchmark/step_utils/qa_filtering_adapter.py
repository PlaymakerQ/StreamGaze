"""Step 4 dataset adapters for QA filtering."""

from pathlib import Path

from utils.config import load_dataset_configs


STEP4_LABELS = {
    'egtea': {'title': 'EGTEA QA Filtering'},
    'ego4d': {'title': 'Ego4D QA Filtering'},
    'egoexo': {'title': 'EgoExoLearn QA Filtering'},
    'egoexo-lab': {'title': 'EgoExoLearn Lab QA Filtering'},
    'kitchen': {'title': 'EgoExoLearn Kitchen QA Filtering'},
    'holoassist': {'title': 'HoloAssist QA Filtering'},
}


class BaseQAFilteringAdapter:
    """Dataset-specific defaults for Step 4 QA filtering."""

    def __init__(self, data_name, pipeline_dir=None):
        self.data_name = data_name
        if not data_name:
            raise ValueError(f"{self.__class__.__name__} must define data_name")

        labels = STEP4_LABELS[data_name]
        dataset_cfg = load_dataset_configs(data_name)
        self.title = labels['title']
        self.qwen_model_name = dataset_cfg.data.qwen_model_name
        self.pipeline_dir = Path(pipeline_dir) if pipeline_dir is not None else None

    def default_input_dir(self):
        return self.final_data_dir() / 'qa_raw'

    def default_output_dir(self):
        return self.final_data_dir() / 'qa_filtered'

    def default_log_dir(self):
        return self.final_data_dir() / 'logs'

    def final_data_dir(self):
        if self.pipeline_dir is None:
            raise ValueError(f"{self.__class__.__name__} requires pipeline_dir for path defaults")
        return self.pipeline_dir / 'final_data' / self.data_name

    def resolve_paths(self, input_dir=None, output_dir=None, log_dir=None):
        input_path = Path(input_dir) if input_dir else self.default_input_dir()
        output_path = Path(output_dir) if output_dir else self.default_output_dir()

        if log_dir:
            log_path = Path(log_dir)
        elif output_dir:
            log_path = output_path / 'logs'
        else:
            log_path = self.default_log_dir()

        return input_path, output_path, log_path


class EgteaQAFilteringAdapter(BaseQAFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('egtea', pipeline_dir)


class Ego4DQAFilteringAdapter(BaseQAFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('ego4d', pipeline_dir)


class EgoExoQAFilteringAdapter(BaseQAFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('egoexo', pipeline_dir)


class EgoExoLabQAFilteringAdapter(BaseQAFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('egoexo-lab', pipeline_dir)


class EgoExoKitchenQAFilteringAdapter(BaseQAFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('kitchen', pipeline_dir)


class HoloAssistQAFilteringAdapter(BaseQAFilteringAdapter):
    def __init__(self, pipeline_dir=None):
        super().__init__('holoassist', pipeline_dir)


QA_FILTERING_ADAPTER_CLASSES = (
    EgteaQAFilteringAdapter,
    Ego4DQAFilteringAdapter,
    EgoExoQAFilteringAdapter,
    EgoExoLabQAFilteringAdapter,
    EgoExoKitchenQAFilteringAdapter,
    HoloAssistQAFilteringAdapter,
)


QA_FILTERING_ADAPTER_REGISTRY = {
    adapter_cls().data_name: adapter_cls
    for adapter_cls in QA_FILTERING_ADAPTER_CLASSES
}


def get_qa_filtering_adapter_class(dataset):
    try:
        return QA_FILTERING_ADAPTER_REGISTRY[dataset]
    except KeyError as exc:
        choices = ", ".join(QA_FILTERING_ADAPTER_REGISTRY.keys())
        raise KeyError(f"Unknown Step 4 dataset adapter: {dataset}. Available datasets: {choices}") from exc
