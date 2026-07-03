# Benchmark Step Rebuild Guidance

This document records the refactoring rules used for `step1_extract_fixation.py`
and `step1.5_filtering_fixation.py`. Use it as the default guidance when
rebuilding later benchmark steps.

## Goals

- Keep each step readable as a high-level pipeline.
- Preserve all dataset-specific runtime behavior unless a change is explicitly requested.
- Move repeated dataset branching into adapters.
- Keep the code easy to trace in a debugger: prefer explicit methods over callbacks passed through several layers.
- Make adding a new dataset a local change: define an adapter, register it by name, and let the shared runner handle the rest.

## Directory Roles

- `benchmark/utils/`
  - Shared utilities used across multiple steps.
  - `config.py` owns config loading, dataset choices, and common CLI helpers such as `str2bool`.
  - `dataset_adapter.py` owns shared dataset adapters that may be reused by later steps.

- `benchmark/step_utils/`
  - Step-specific helper modules.
  - Put helpers that are not clearly shared by all steps here.
  - Example: `step_utils/filtering_adapter.py` contains Step 1.5 filtering adapters.

- `benchmark/configs/dataset.yaml`
  - Default dataset config file.
  - Dataset choices should come from this file where possible.
  - Do not store adapter class names in YAML. Adapter registration should be determined by dataset name in Python.

## Adapter Pattern

For a step that handles multiple datasets, define a dedicated base adapter class for that step.

Do not put dataset settings as class-level defaults on adapter classes. Keep only real
runtime behavior settings in `configs/dataset.yaml`, such as thresholds, time-column
names, output-skip switches, caption keys, and booleans. Do not put display text such
as titles, completion messages, progress labels, or task labels in YAML; keep that in
module-level Python constants and assign it to instance attributes in `__init__`.

The base class should initialize common fields in `__init__` by loading config, for example:

```python
STEP_LABELS = {
    'egtea': {'title': 'EGTEA Fixation Filtering'},
}

class BaseStepAdapter:
    def __init__(self, data_name):
        self.data_name = data_name
        if not data_name:
            raise ValueError(f"{self.__class__.__name__} must define data_name")

        cfg = get_dataset_step_config(data_name, 'step_name')
        labels = STEP_LABELS[data_name]
        self.title = labels['title']
        self.hist_threshold = cfg.hist_threshold
```

Each dataset-specific adapter should inherit from the base class and keep all dataset-specific content together:

- dataset name
- input/output paths
- filename patterns
- annotation filtering
- source video path rules
- per-dataset processing method

Prefer this shape:

```python
class EgteaStepAdapter(BaseStepAdapter):
    def __init__(self):
        super().__init__('egtea')

    def build_video_base_path(self):
        ...
```

Avoid scattering dataset-specific checks throughout the shared runner:

```python
if dataset == 'holoassist':
    ...
elif dataset == 'egoexo':
    ...
```

Some dataset-specific conditions inside pure algorithm functions may remain if they are part of the algorithm contract, but prefer moving configurable values into `dataset.yaml` and adapter instance attributes initialized from it.

## Dataset Names

- Every adapter must have `self.data_name`.
- `data_name` must match the dataset choices used by config/CLI:
  - `egtea`
  - `ego4d`
  - `egoexo`
  - `egoexo-lab`
  - `kitchen`
  - `holoassist`
- Use `self.data_name` instead of repeating string literals when it refers to the canonical dataset name.
- Be careful when physical directory names differ from canonical dataset names.
  - Example: `egoexo-lab` and `kitchen` may still read/write under `egoexo/...`.
  - Do not mechanically replace every path segment with `self.data_name`.

## Registration

When adapter classes no longer expose class-level `data_name`, register adapters from
lightweight initialized instances:

```python
ADAPTER_CLASSES = (
    EgteaAdapter,
    Ego4DAdapter,
)

ADAPTER_REGISTRY = {
    adapter_cls().data_name: adapter_cls
    for adapter_cls in ADAPTER_CLASSES
}
```

Do not store adapter class names in YAML. Adapter registration should remain a Python
choice determined by dataset name.

Expose a small lookup function:

```python
def get_adapter_class(dataset):
    try:
        return ADAPTER_REGISTRY[dataset]
    except KeyError as exc:
        choices = ", ".join(ADAPTER_REGISTRY.keys())
        raise KeyError(f"Unknown dataset adapter: {dataset}. Available datasets: {choices}") from exc
```

## Step Entrypoint Shape

The main step file should mostly contain:

- CLI parsing
- shared runner
- step-specific algorithm functions
- concise imports from adapter modules

For multi-dataset execution, prefer one public function:

```python
def process_dataset(dataset, ...):
    adapter_cls = get_adapter_class(dataset)
    return run_dataset(adapter_cls(), ...)
```

Avoid separate public functions like:

```python
process_egtea()
process_ego4d()
process_egoexo()
```

unless there is a strong external API compatibility reason.

## Runtime State

- Do not use module-level global variables for runtime state, paths, selected dataset,
  parsed CLI arguments, counters, model/cache handles, or intermediate results.
- Resolve runtime roots such as `Const.processed_data_root` at the CLI boundary or
  adapter initialization boundary, then pass them explicitly through function
  parameters or instance attributes.
- Keep `if __name__ == "__main__"` minimal:

```python
if __name__ == "__main__":
    main()
```

- Final summaries, metadata merging, cleanup, and other post-processing should happen
  inside `main()` or a function called by `main()`, not in module-level code after
  `main()` returns.
- Module-level imports, function/class definitions, and static display-label constants
  are fine. Runtime values that change by invocation are not.

## Callback Guidance

Avoid passing callbacks through the shared runner for dataset-specific behavior.

Prefer explicit adapter methods:

- `adapter.prepare()`
- `adapter.iter_tasks()`
- `adapter.load_action_data(task)`
- `adapter.load_video_data(video_name)`
- `adapter.run_task(...)`
- `adapter.filter_tasks(tasks)`
- `adapter.output_check_path(video_name)`

This makes debugger traces and code search much clearer than anonymous lambdas or callback parameters.

## Config And CLI

- Default config path should be `configs/dataset.yaml`.
- Dataset CLI choices should come from config via `get_dataset_choices()`.
- `--dataset` should select dataset name only.
- Do not expose adapter class names as CLI/config values.
- Use `get_dataset_step_config(dataset, step_name)` to load step-specific adapter
  settings from `dataset.yaml`. Pass code defaults only for transitional migrations;
  finished rebuilt steps should keep behavior defaults in YAML.
- Put common values under top-level `default`, then put only dataset-specific
  differences under each dataset. The config loader should merge `default` first and
  then merge the selected dataset's values over it.
- Keep YAML focused on real behavior:
  - `default_fps`, `internvl_model_name`, and other cross-step runtime defaults go under `default`.
  - `step1` may contain existence checks and output-directory behavior.
  - `step1_5` may contain filtering behavior such as `processing_dataset` and `hist_threshold`.
  - `step2` may contain InternVL behavior such as time-column names, action-caption usage, caption keys, object-pool formatting, image saving, existing-output checks, and intentionally preserved debug filters.
- Do not duplicate default values under every dataset. A dataset section should contain
  only values that differ from `default`.
- Keep path-building and real dataset logic in adapter methods when it depends on directory layout or annotations.
- Use shared helpers such as `str2bool` when boolean CLI flags need explicit values:

```bash
--no-viz true
```

- For rerun behavior, use an explicit flag such as `--force`.
  - Default behavior should preserve existing skip logic.
  - With `--force`, bypass every existing-output skip guard in that step.

## Force Rerun Implementation

When adding `--force`, the default behavior must remain unchanged.

The flag should only affect skip checks caused by existing output files. It should not bypass missing input checks, invalid data checks, annotation filters, or dataset-specific validity checks.

Add the argument at the CLI boundary:

```python
parser.add_argument(
    '--force',
    action='store_true',
    help='Reprocess items even when outputs already exist',
)
```

Thread it explicitly through the public entrypoint and shared runner:

```python
def process_dataset(dataset, reverse=False, force=False):
    adapter_cls = get_adapter_class(dataset)
    return run_dataset(adapter_cls(), reverse=reverse, force=force)
```

Apply it to every existing-output skip guard in the step:

```python
if Path(output_check).exists() and not force:
    skipped += 1
    continue
```

If the step has both an outer batch-level skip and an inner single-item output guard, both must check `not force`. Otherwise `--force` may appear to run but still return `skipped` inside the per-item function.

When `force=True`, existing output files may be overwritten by the normal save path. Do not delete directories or remove unrelated files as part of `--force`.

## TEST Mode

- `Const.TEST` belongs to Step 1 sample extraction behavior.
- Step 1 may limit task count with `Const.target_test_num`.
- Later steps should not depend on `Const.TEST`.
- Rationale: later steps depend on Step 1 outputs, so their scope should be determined by available Step 1 data, not by a global TEST switch.

## Behavior Safety Review

The refactoring rules in this document are intended to be behavior-preserving by default. Before applying them, classify each change as either structural or behavioral.

Structural changes are allowed by default:

- moving adapters to another module;
- replacing repeated `if/elif dataset == ...` branches with adapter methods;
- replacing class-level adapter settings with `__init__` initialization from merged `default` config, YAML behavior settings, and Python label constants;
- moving behavior constants such as thresholds, column names, and skip switches into step-specific YAML settings without changing their values;
- replacing callback parameters with explicit adapter methods that do the same work.

Behavioral changes require explicit user approval:

- changing thresholds, frame counts, durations, fps values, or sampling policy;
- changing input/output directories or filenames;
- changing default CLI values;
- changing skip rules, except for adding an explicit opt-in flag such as `--force`;
- changing task ordering;
- changing which videos/sessions are included;
- changing visualization generation behavior;
- changing how missing files, missing annotations, or invalid rows are handled.

When moving logic into adapters, verify these invariants:

- the same task list is produced for each dataset;
- the same input files are read;
- the same output files are written;
- the same dataset-specific thresholds are used;
- the same missing-file checks happen before expensive processing;
- default CLI execution produces the same skip/reprocess behavior.

If a refactor uncovers a bug, fix it only when the user explicitly asks or when the fix has already been approved. Otherwise, document it separately and keep the rebuild behavior-preserving.

## Logic Preservation

When refactoring existing steps:

- Do not change algorithm thresholds unless explicitly requested.
- Do not change output filenames unless explicitly requested.
- Do not change source/output directory semantics unless explicitly requested.
- Keep existing skip behavior by default.
- Preserve dataset-specific path differences.
- Preserve dataset-specific statistics and logging unless the refactor makes them clearly redundant.

If a suspected bug is found during refactoring, isolate the fix and call it out separately instead of burying it inside structure cleanup.

## Performance Guidance

- Avoid eager expensive work when it may not be needed.
- Do existence/skip checks before reading large videos or data files.
- Do not read video frames unless visualization or an algorithm explicitly needs frames.
- Keep task listing lightweight: collect task names/paths first, then load per-task data only inside the processing loop after skip checks.

## Verification Checklist

After refactoring a step:

- Run syntax checks:

```bash
python -m py_compile <changed files>
```

- Run CLI help if dependencies are available:

```bash
python benchmark/<step>.py --help
```

- Search for old branching or stale names:

```bash
rg "def process_egtea|def process_ego4d|Const\\.TEST|old_adapter_name" benchmark/<step>.py
```

- Check formatting/whitespace:

```bash
git diff --check -- <changed files>
```

- If runtime dependencies are missing in the current shell, report that clearly and keep the successful static checks.

## When To Split Files

Start with same-file refactoring when the change is risky or the file is still unstable.

Move adapters out when:

- the main step file is hard to read;
- adapter classes are large;
- multiple dataset classes are present;
- later work will likely reuse the adapter module;
- the user asks for step-specific helpers under `step_utils`.

Shared adapters that are intended for multiple steps should go under `utils/`.
Step-specific adapters should go under `step_utils/`.
