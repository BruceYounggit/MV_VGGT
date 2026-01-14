# Repository Guidelines

## Project Structure & Module Organization
Core Gaussian-splatting logic lives in `scene/` (`gaussian_model_yf.py`, `dataset_readers.py`) and is orchestrated by CLI helpers in `arguments/__init__.py`. Shared utilities such as losses, IO, and visualization reside in `utils/` and `my_utils/`. Model backbones are under `vggt/` and `streamvggt/`, while dataset loaders sit in `datasets/`. Example assets and TensorBoard runs are kept in `examples/`, and third-party CUDA code plus tests are vendored in `compared/gsplat` and `submodules/`.

## Build, Test, and Development Commands
Create an isolated environment: `python -m venv .venv` then PowerShell `.\.venv\Scripts\Activate`. Install editable dependencies with `pip install -e compared/gsplat[dev]` and add optional demos via `pip install -r compared/gsplat/examples/requirements.txt`. Launch a reconstruction run using `python recon.py --source_path <dataset_root> --model_path <log_dir> --expname <run>`. Verify inference checkpoints through `python demo_vggt.py` after setting `pretrained_dir` and `image_root`. When hacking CUDA kernels, set `BUILD_NO_CUDA=1` before reinstalling to trigger incremental JIT compilation.

## Coding Style & Naming Conventions
Adhere to PEP 8 with four-space indentation, `snake_case` functions, and `CamelCase` classes. Document tensor shapes in docstrings for exported APIs (see `vggt/models/vggt.py`). Keep configuration keys lowercase with underscores, and store logs under `<model_path>/<expname>/<timestamp>` to match `recon.py` expectations. Run `black . streamvggt vggt utils scene` prior to committing to preserve formatting.

## Testing Guidelines
Primary tests live in `compared/gsplat/tests` and use `pytest`. Run `pytest compared/gsplat/tests -m "not slow"` for CPU-only smoke checks, graduating to `pytest compared/gsplat/tests` on CUDA hosts¡ªGPU requirements are guarded with `@pytest.mark.skipif`. Name new test files `test_*.py` and keep fixtures lightweight. Track training regressions via the TensorBoard logs emitted to `examples/*/result/tb`.

## Commit & Pull Request Guidelines
Craft short, imperative commit subjects (`Increase densification threshold`) with detail in the body about configs, metrics, and datasets touched. Work on feature branches, ensure formatters and tests pass, and avoid bundling unrelated changes. Pull requests should link issues, summarize data sources (`source_path`, `configs`), and attach PSNR/SSIM deltas or representative renders when visual output changes.

## Configuration & Data Management
Shared runtime defaults are defined in `arguments/__init__.py`; override them via CLI flags or `--configs` YAMLs parsed with `mmengine`. Keep large datasets outside the repo and reference them through absolute paths. Store generated checkpoints and renders under `model_path` to keep the workspace clean, and document any new directory layout in `examples/` if you publish reusable assets.
