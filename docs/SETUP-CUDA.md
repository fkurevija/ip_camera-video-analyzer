# CUDA / GPU Setup

GPU acceleration is **optional** — `base` on CPU works without it (~2 hours for 265 clips). With CUDA + `large-v3`, the same batch takes ~45–130 minutes.

## 1. Install CUDA Toolkit

Download and install from NVIDIA. **Important:** faster-whisper/ctranslate2 requires CUDA 12 runtime DLLs (`cublas64_12.dll`), so install CUDA Toolkit **12.x**, not the latest 13.x:

```powershell
# Universal — works on any Windows machine with an NVIDIA GPU
winget install Nvidia.CUDA --accept-package-agreements --accept-source-agreements
```

If winget installs CUDA 13.x and you get `cublas64_12.dll` errors, download the CUDA 12.x Toolkit directly from NVIDIA's archive instead:

https://developer.nvidia.com/cuda-12-x-archive

## 2. Verify CUDA runtime DLLs are present

After installation, confirm `cublas64_12.dll` exists somewhere on your system:

```powershell
Get-ChildItem -Path C:\\ -Filter 'cublas64_12.dll' -Recurse -ErrorAction SilentlyContinue | Select-Object FullName
```

Common locations:

- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin\`
- `C:\Program Files\NVIDIA Corporation\CudaExtras\` (varies by install)

## 3. Add CUDA runtime directory to PATH

Add the directory containing `cublas64_12.dll` to your system PATH (replace `<path>` with the actual directory from step 2):

```powershell
# Permanent (Machine level)
[Environment]::SetEnvironmentVariable("PATH", $env:PATH + ";<path-to-cuda-bin>", [EnvironmentVariableTarget]::Machine)

# Current session only
$env:PATH = "<path-to-cuda-bin>;" + $env:PATH
```

## 4. Verify CUDA is accessible

```powershell
python3 -c "import ctranslate2; print('CUDA devices:', ctranslate2.get_cuda_device_count())"
```

Should print `CUDA devices: 1`.

## 5. Switch Whisper to large-v3 on CUDA

Edit `WhisperModel(...)` in `src/video_analyzer_mcp.py`:

```python
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
```

Then restart any running transcription jobs.

## 6. Fall back to CPU

If CUDA isn't available, `base` on CPU is the default:

```python
model = WhisperModel("base", device="cpu", compute_type="int8")
```
