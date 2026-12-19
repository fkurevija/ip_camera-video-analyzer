@echo off
setlocal

rem Add CUDA runtime DLLs to PATH (cublas64_12.dll etc.)
set CUDA_REDIST=C:\Program Files\Corsair\Nvidia Maxine Redist
if exist "%CUDA_REDIST%" (
    set PATH=%CUDA_REDIST%;%PATH%
)

cd /d "%~dp0"

if "%~1"=="" (
    echo Usage: run_transcribe.bat --dir "D:\Your\Folder" [--subtitles] [--resume-from checkpoint.json]
    echo    or: run_transcribe.bat --default
    if not exist "%~dp0transcriptions.txt" (
        echo Defaulting to D:\Backups\Dickhead Fucking Around Next Door
        python3 src\transcribe_all.py --dir "D:\Backups\Dickhead Fucking Around Next Door" --output "transcriptions.txt"
    ) else (
        python3 src\transcribe_all.py --dir "D:\Backups\Dickhead Fucking Around Next Door" --output "transcriptions.txt"
    )
) else (
    python3 src\transcribe_all.py %*
)

endlocal
