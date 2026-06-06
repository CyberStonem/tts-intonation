# TTS Intonation

Ukrainian StyleTTS2 demo with punctuation-aware pauses, lightweight intonation shaping, and a long-text mode that writes audio directly to a WAV file.

## Requirements

- Windows 10/11
- Python 3.10
- NVIDIA GPU with CUDA 12.1-compatible driver is recommended
- Git

The dependency file is configured for `torch==2.2.0+cu121`. If the target PC has no NVIDIA GPU, install CPU PyTorch manually from the official PyTorch instructions and then install the rest of the requirements.

## Setup On A New PC

```powershell
git clone <repo-url>
cd tts-intonation

py -3.10 -m venv venv310
venv310\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run The Web App

```powershell
venv310\Scripts\activate
python app.py
```

Open the local Gradio URL printed in the terminal, usually `http://127.0.0.1:7860`.

## Long Single-Speaker Synthesis

Put a UTF-8 text file named `input.txt` in the project folder, then run:

```powershell
venv310\Scripts\activate
python app.py --input input.txt --output outputs\input_single.wav --speed 1.0
```

This mode is best for large texts because it writes audio directly to disk in chunks instead of sending a huge audio array through the browser.

You can also use the Single speaker tab in the web app and click `Синтезувати input.txt у WAV`.

## Notes

- `input.txt`, `outputs/`, and generated audio files are ignored by git.
- Single-speaker and multi-speaker models are loaded lazily to reduce RAM use.
- Multi-speaker style files in `voices/` are small `.pt` files and are kept in the repository.
