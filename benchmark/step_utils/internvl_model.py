"""InternVL model wrapper for Step 2 object extraction."""

import gc
from pathlib import Path
import pickle

import torch

from preprocess.internvl_processor import (
    extract_objects_and_scene_from_video_clip_internvl_v2_sequential,
)


class InternVLModel:
    """Owns InternVL model selection, cache handling, and inference calls."""

    def __init__(self, model_name, gpu_id=None):
        self.model_alias = model_name
        self.model_choices = self.build_model_choices()
        self.model_name = self.resolve_model_name(model_name)
        self.gpu_id = gpu_id

    def build_model_choices(self):
        return {
            "1B": "OpenGVLab/InternVL3_5-1B",
            "2B": "OpenGVLab/InternVL3_5-2B",
            "4B": "OpenGVLab/InternVL3_5-4B",
            "8B": "OpenGVLab/InternVL3_5-8B",
            "14B": "OpenGVLab/InternVL3_5-14B",
            "26B": "OpenGVLab/InternVL3_5-26B",
            "38B": "OpenGVLab/InternVL3_5-38B",
        }

    def resolve_model_name(self, model_name):
        """Resolve a size alias or pass through a full Hugging Face model name."""
        return self.model_choices.get(model_name, model_name)

    def alias_help(self):
        return ", ".join(self.model_choices.keys())

    def prepare(self):
        """Run lightweight setup before the first lazy model load."""
        self.clear_accelerator_cache()
        self.print_selection()

    def clear_accelerator_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def print_selection(self):
        print("[OK] Enhanced function with scene caption loaded!")
        print("[OK] Multi-threaded function loaded!")
        print("InternVL processor ready!")
        print(f"InternVL model v2 selected: {self.model_alias} -> {self.model_name}")
        if torch.cuda.is_available():
            print(f"GPU memory before model loading: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def print_gpu_details(self):
        if torch.cuda.is_available():
            print(f" GPU available: {torch.cuda.device_count()} devices")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"   Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
        else:
            print("[ERROR] No GPU available, using CPU")

    def get_or_create_results(self, cache_path, force=False, **kwargs):
        """Load cached InternVL results or run inference and save them as pickle."""
        cache_path = Path(cache_path)
        if cache_path.exists() and not force:
            print(f"[CACHE] Loading InternVL results from: {cache_path}")
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        if cache_path.exists() and force:
            print(f"[CACHE] Force enabled; regenerating InternVL results: {cache_path}")
        else:
            print(f"[CACHE] InternVL results cache not found; generating: {cache_path}")

        results = extract_objects_and_scene_from_video_clip_internvl_v2_sequential(
            model_name=self.model_name,
            gpu_id=self.gpu_id,
            **kwargs,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(results, f)
        print(f"[CACHE] Saved InternVL results to: {cache_path}")
        return results
