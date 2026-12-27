# Whisper GPU (CUDA) setup

## Packaged Windows builds

In the installer and portable builds, **Home → Model** starts with bundled
Whisper Base on CPU. On a compatible NVIDIA system, select **GPU-enhanced
recognition**. Read the terms, sources, destinations and space estimates
before accepting the offer.

An empty profile requires up to 572,383,685 runtime bytes from PyPI and
486,098,798 model bytes from Systran on Hugging Face, with a reviewed
GitHub fallback for Small. The app keeps both under the personal data
root. A partial download may restart if the server cannot resume it.
Cancelling retains verified files. If acceleration is already active,
cancelling the Small upgrade leaves Base running on the GPU. **Retry**
checks local files first and asks before transferring any remaining bytes.

During a transfer you can continue using the active model. During
**Initializing recognition model**, commands and dictation pause. The app
tests Base first and releases its GPU process before testing Small.
**HOME → MODEL** shows the working model after each switch. If Small
fails, Voice Muffin tries to restore GPU Base, with CPU Base as fallback.
Clearing **GPU-enhanced recognition** keeps the downloads. Restart checks
compatible local files without contacting the download hosts. A material change to
the terms requires fresh consent. See **DEBUG → Downloads** for transfers
and **DEBUG → Acceleration** for test words, module paths and errors.

Automatic promotion requires the packaged defaults and bundled Base.
An explicit model, device or compute choice disables automatic selection.
An explicit CUDA/float16 choice can enable the runtime for the selected
pinned local model alone. Immediate recognition remains available until
that test succeeds. The packaged decoder uses the local pipe protocol.
Installing Python packages beside the executable has no effect.

## Source checkout

Voice Muffin uses faster-whisper with CTranslate2. The Windows x64 PyPI
wheel for CTranslate2 4.8.1 includes CUDA support and loads
`cublas64_12.dll` and `cublasLt64_12.dll` from `nvidia-cublas-cu12`.
The driver can report a GPU and the model can load successfully even when
the first decode fails with this error.

```text
RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
```

Use a compatible NVIDIA driver. This decoding path needs no system CUDA
Toolkit or PyTorch. The stock wheel includes a small cuDNN preload
library. The tested path requires CUDA 12 cuBLAS. Full cuDNN is optional.

### Install

From the repository root, in the project venv:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,whisper-cuda]"
```

The source extra pins faster-whisper 1.2.1, CTranslate2 4.8.1 and
`nvidia-cublas-cu12` 12.9.2.10. Pip resolves the wheel dependencies.
The diagnostic also lists cuDNN and NVRTC directories if installed.

The DLLs land under `.venv\Lib\site-packages\nvidia\<component>\bin`.

### Verify

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.whisper_cuda_check --model-dir models\whisper\base.en
```

Expected on a working machine (values vary):

```text
package ctranslate2: 4.8.1
package nvidia-cublas-cu12: 12.9.2.10
package nvidia-cudnn-cu12: 9.25.1.1
runtime cublas: D:\...\.venv\Lib\site-packages\nvidia\cublas\bin
runtime cudnn: D:\...\.venv\Lib\site-packages\nvidia\cudnn\bin
registered_on_path: True
cuda_device_count: 1
cuda_compute_types: bfloat16, float16, float32, int8, int8_bfloat16, int8_float16, int8_float32
decode probe: model=... compute_type=float16 load_ms=257.8 first_decode_ms=194.8 text=' The quick brown fox jumps over the lazy dog'
result: OK, GPU decoding works.
```

Exit codes are `0` for the requested checks passing, `2` for CUDA or
runtime unavailable and `1` for decode failure. Without `--model-dir` the
tool stops after the environment report. With a model it requires the
ordered words of the fixed recording and a CUDA backend.

### GUI from a source checkout

`.\.venv\Scripts\python.exe -m voice_muffin.gui` offers the same **HOME →
MODEL** acceleration controls as the packaged build (see above), starting
from the checkout's Whisper Base on CPU. Instead of the frozen
`VoiceMuffinGPU.exe` it runs the `muffin_whisper` decoder module under the
venv's interpreter. That decoder still loads CTranslate2 and cuBLAS from the
downloaded, verified runtime in the personal data folder, not from the venv
or the `whisper-cuda` extra. Its origin check covers only those runtime
modules; the venv supplies Python, the C runtime and the other packages.
The checkout and any installed copy share that folder, its downloads and the
consent saved in `settings.toml`. A complete `models/whisper/small.en` in the
checkout is reused when it matches the pinned files.

The GUI never loads CUDA in-process. An explicit `device = "cuda"` limits
acceleration to the selected model.

### In-process CUDA outside the GUI

The command-line runtime (`voice_muffin.devtools.run_commands`) and the
other developer tools still load CUDA in-process. Give them a copy of
`config/default.toml` with the CUDA pair under `[whisper]` through
`--config`:

```toml
[whisper]
device = "cuda"
compute_type = "float16"
```

`build_release` always uses CPU/int8 in the packaged copy of the
configuration.

`compute_type` on CUDA may be `float16`, `int8_float16`, `int8`,
`int8_float32`, or `float32`. `float16` and `int8_float16` are refused with
`device = "cpu"` at config load so a mistake fails before any model loads.
`float16` is the natural first choice on an RTX-class card; `int8_float16`
halves weight memory with little quality change.

At start-up the quality provider calls `prepare_cuda_runtime()` when
`device = "cuda"`, then loads and warms the model. If warm-up fails, the error
keeps the original CTranslate2 text and appends the install and check-tool hint.

### Benchmark on GPU

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.whisper_benchmark --audio-dir PATH --model-dir models\whisper\small.en --device cuda --compute-type float16 --compute-type int8_float16 --json debug_runs\gpu.json
```

`--device` applies to every model in the matrix. The JSON `run.device` field
records it. `--cpu-threads` still controls CPU-side work.

### How the source runtime is found

Implemented in `src/voice_muffin/recognition/cuda_runtime.py`.

- `nvidia_runtime_directories()` scans every site-packages root for
  `nvidia/cublas`, `nvidia/cudnn`, and `nvidia/cuda_nvrtc`, using `bin` on
  Windows and `lib` elsewhere.
- `prepare_cuda_runtime()` **prepends** those folders to `PATH` on Windows.
  `os.add_dll_directory()` is not sufficient: CTranslate2 calls `LoadLibrary`
  with the bare name `cublas64_12.dll`, which searches `PATH` but ignores
  directories added through the newer API. This was verified on 2026-09-05:
  `add_dll_directory` alone still failed, a `PATH` prepend succeeded.
- Prepending rather than appending makes the venv wheels win over any
  system-wide CUDA Toolkit that might be on `PATH` with a different version.
- The call is idempotent and only runs for `device = "cuda"`; CPU users see no
  change to their environment.
- On Linux the dynamic loader reads `LD_LIBRARY_PATH` at process start, so the
  helper only reports directories. Set the variable before launching
  (untested; Linux GPU support has not been exercised yet):

  ```bash
  SP=.venv/lib/python3.12/site-packages/nvidia
  export LD_LIBRARY_PATH="$PWD/$SP/cublas/lib:$PWD/$SP/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  ```

## Verified Windows wheel combination

The frozen child uses a verified subset of the same Windows wheels.
It preloads both cuBLAS DLLs by absolute path and omits the stock
`cudnn64_9.dll` preload shim, the separate cuDNN distribution, NVRTC and
`nvblas64_12.dll`. The GUI retains the R1 CPU wheel.

A missing `cublas64_12.dll` during a source decode warrants checking the
pinned extra and the printed runtime directories. A device count of zero
warrants checking the driver with `nvidia-smi`. A successful device query
can still precede a failed first decode. For an out-of-memory error, close
other GPU workloads and retry.
