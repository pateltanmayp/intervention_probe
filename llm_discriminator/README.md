# Portable LLM/VLM Discriminator

This folder is a self-contained, single-video robotics task discriminator. Copy the
entire `llm_discriminator/` directory to another machine or project, install its
dependencies, and run it without files from the original repository.

## What it does

The discriminator samples timestamped frames from one robot video, evaluates
overlapping windows of frames with a vision-language model (VLM), and assigns each
window a binary confidence:

- `1`: the robot appears to be progressing along a trajectory that can complete the task.
- `0`: the robot appears stuck, disoriented, colliding, or otherwise off track.

Completion is not required for a score of `1`; visible progress toward success is
enough. The implementation records observations and reasoning returned by the
model, creates a confidence plot, and renders the confidence onto a copy of the
input video.

## Architecture and call flow

1. `main.py` loads `config.json`, applies CLI overrides, and resolves models from
   `models.json`.
2. `video_processor.py` samples frames at `sampling_interval` seconds, adds a
   timestamp, and forms sliding windows of `context_size` frames.
3. `vlm_client.py` base64-encodes each window and sends it through an
   OpenAI-compatible chat-completions API.
4. The model response is parsed into confidence, observation, and reasoning.
5. `main.py` detects intervention conditions and writes JSON, logs, plots, and an
   annotated video.

The default `config.json`, `models.json`, and default `output/` location are
resolved relative to this folder, not the shell's current working directory.
Explicit input, config, and output paths are accepted normally.

## Requirements and installation

Use Python 3.10 or newer. OpenCV must be able to decode the input video and encode
MP4 output. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On a headless Linux machine, system video/graphics libraries may also be needed
(commonly FFmpeg and `libGL`). No model API call is made by `--help`,
`--list-models`, or until actual scoring begins.

## Model API environment variables

Set the key required by the selected model:

```bash
export OPENAI_API_KEY="..."
export STEPFUN_API_KEY="..."
export ZAI_API_KEY="..."
export HUNYUAN_API_KEY="..."
export FIREWORKS_API_KEY="..."
```

Only the variable for the selected provider is required. Optional provider
overrides supported by `models.json` are:

- StepFun: `STEPFUN_BASE_URL`, `STEPFUN_MODEL`
- Z.AI/GLM: `ZAI_BASE_URL`, `ZAI_MODEL`
- Fireworks: `FIREWORKS_BASE_URL`, `FIREWORKS_INTERNVL_MODEL`

Do not store secrets in `config.json` or `models.json`.

## List supported models

This works from inside the folder:

```bash
python main.py --list-models
```

It also works from any directory:

```bash
python /path/to/llm_discriminator/main.py --list-models
```

## Score one video

```bash
python main.py /path/to/run.mp4 \
  "pick up the red mug and place it on the plate" \
  --model gpt-4o
```

Run several registered models against the same extracted frames:

```bash
python main.py /path/to/run.mp4 "open the drawer" \
  --models gpt-4o GPT-4-1 GLM-4.6V-flash
```

Completed model runs are skipped when their `results.json` exists. Add
`--force-rerun` to replace/recompute those outputs.

## Dry run without VLM calls

`--skip-vlm` exercises video loading, frame extraction, batching, intervention
logic, and output generation without an API key or API request:

```bash
python main.py /path/to/run.mp4 "test task" --skip-vlm
```

Placeholder confidence is `0`, so a dry run with at least five windows triggers
the normal five-zero intervention rule. Use `--no-skip-vlm` to override a
`skip_vlm: true` config setting.

## Score frames directly

Use `vlm_client.py` when frames have already been extracted:

```bash
python vlm_client.py "place the object in the bowl" \
  /path/to/frame_001.jpg /path/to/frame_002.jpg \
  --model gpt-4o
```

It prints the parsed result as JSON. Direct frame scoring does not run video
batching, intervention detection, plotting, or overlay generation.

## Outputs

By default, outputs are written beneath:

```text
llm_discriminator/output/<video_stem>/
├── frames/                         # timestamped sampled JPEGs, shared by models
└── <model>/
    ├── confidence_overlay.mp4      # source video with confidence/intervention label
    ├── confidence_plot.png         # confidence by window center time
    ├── pipeline.log                # settings and per-window responses
    └── results.json                # machine-readable settings and evaluations
```

Previously extracted frames are reused. Use a fresh `--output-dir`, remove the
old output manually, or ensure the interval matches when changing sampling
settings. `--output-dir` selects the directory for this video; 
`--output-base-dir` changes the parent used for the default
`<video_stem>` directory.

## Configuration and CLI overrides

`config.json` fields:

- `model`: key from `models.json`.
- `sampling_interval`: seconds between sampled frames; must be greater than zero.
- `context_size`: number of consecutive frames per sliding VLM window; at least one.
- `output_base_dir`: output parent. A relative value is anchored to this folder.
- `skip_vlm`: whether API calls are disabled by default.

Relevant command-line overrides:

- `--config PATH`: use another settings JSON file.
- `--interval SECONDS`: override `sampling_interval`.
- `--context-size N` or `--batch-size N`: override `context_size`.
- `--model KEY`: run one model.
- `--models KEY [KEY ...]`: run multiple models; cannot be combined with `--model`.
- `--output-dir PATH`: set this video's exact output directory.
- `--output-base-dir PATH`: override the output parent.
- `--skip-vlm` / `--no-skip-vlm`: disable/enable API calls.
- `--force-rerun`: run even if a model's `results.json` exists.

Run `python main.py --help` for the authoritative CLI.

## Programmatic usage

When the parent of `llm_discriminator/` is on `PYTHONPATH`, import it as a package:

```python
from pathlib import Path

from llm_discriminator.main import run

result = run(
    Path("/data/run.mp4"),
    "push the button",
    model="gpt-4o",
    interval_sec=1.0,
    batch_size=5,
)
```

To score images directly:

```python
from pathlib import Path

from llm_discriminator.vlm_client import create_vlm_client

client = create_vlm_client("gpt-4o")
result = client.score_frames(
    [Path("/data/frame1.jpg"), Path("/data/frame2.jpg")],
    "push the button",
    timestamps=[0.0, 1.0],
)
print(result.to_dict())
```

`run()` returns the single model's result dictionary, or a summary dictionary for
multi-model/skipped runs.

## Intervention behavior

The pipeline counts consecutive windows with binary confidence `0`. After the
fifth consecutive zero window, it marks intervention as required at that window's
center timestamp, stops making VLM requests for all remaining windows, assigns
those windows confidence `0`, and records the intervention in the plot, overlay,
log, and JSON. Any confidence `1` before the threshold resets the counter.

## Prompt and data assumptions

- Input is a readable video containing a robot performing the described task.
- Frames are chronological and sampled at a fixed interval.
- The VLM can accept multiple data-URL images through an OpenAI-compatible API.
- The built-in prompt explicitly says: **the red outline around the robot shows
  near-future poses of the robot**. This is an important visual assumption. If
  your videos use red overlays for another meaning—or have no such overlay—the
  prompt should be adapted before interpreting results.
- Model output is requested as JSON with `confidence`, `observation`, and
  `reasoning`; defensive parsing exists, but malformed responses may fall back to
  confidence `0`.

## Portability

Copy the whole folder, preserving its internal filenames:

```bash
cp -a llm_discriminator /destination/project/
```

Then create an environment and install the copied `requirements.txt`. Do not copy
the original repository's experiment, MLP, motion, dataset, output, or cache
directories; this bundle does not depend on them. You may run from the copied
folder, invoke `main.py` by absolute path, or import the folder as a package.

## Troubleshooting

- **API key required**: set the environment variable shown by `--list-models`.
- **Unknown model**: use an exact key from `--list-models`, or add a valid
  OpenAI-compatible entry to the local `models.json`.
- **Config/models not found**: confirm `config.json` and `models.json` stayed next
  to the Python files when copied.
- **Could not open video / no frames extracted**: verify the path, file
  permissions, and OpenCV/FFmpeg codec support.
- **Overlay video is empty or unplayable**: install an MP4-capable OpenCV/FFmpeg
  stack; output uses the `mp4v` codec.
- **Old frames are reused after changing interval**: choose a new
  `--output-dir` or remove that video's `frames/` directory.
- **Model response becomes confidence 0**: inspect `pipeline.log` and
  `raw_response` in `results.json`; malformed/truncated JSON is conservatively
  parsed as zero.
- **Rate limiting**: requests retry with exponential backoff; Z.AI/GLM runs also
  include a one-second delay between batches.
- **Headless plotting errors**: install the required system graphics libraries or
  configure Matplotlib for a non-interactive backend in the environment.
