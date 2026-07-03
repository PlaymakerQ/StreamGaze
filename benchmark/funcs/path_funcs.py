from pathlib import Path

from constants import Const


def build_output_dir(data_name):
    output_dir = Path(Const.processed_data_root) / "processed_data" / data_name / "metadata"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
