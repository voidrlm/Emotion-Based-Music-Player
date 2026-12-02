# 🎭 Emotion-Based Music Player 🎵

Detects your facial emotion in real time with [DeepFace](https://github.com/serengil/deepface) and plays music that matches your mood, with smooth crossfades between tracks.

![Preview](https://github.com/user-attachments/assets/670e0fef-7fee-48b2-916e-0cadd9c85bd7)

📊 Presentation: [Emotion-Based-Music-Player.pptx](https://github.com/user-attachments/files/19274325/Emotion-Based-Music-Player.pptx)

## 🚀 Features

- **Real-time emotion detection** from your webcam (angry, disgust, fear, happy, sad, surprise, neutral)
- **Smooth video**: emotion analysis runs on a background thread, so the camera feed never freezes
- **Mood smoothing**: scores are averaged over a time window so the music doesn't flip on every blink
- **Non-blocking crossfades** between songs, and automatic next-track when a song ends (no back-to-back repeats)
- **Live HUD** with per-emotion score bars, current vibe, now-playing track and countdown to the next mood check
- **Keyboard controls** to skip, pause and toggle the overlay
- Optional **age / gender / race** estimation
- Supports `.mp3`, `.wav`, `.ogg` and `.flac`

## 📂 Setup

```bash
git clone https://github.com/voidrlm/Emotion-Based-Music-Player.git
cd Emotion-Based-Music-Player
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Create a `music_db` folder with one sub-folder per emotion and drop songs into them:

```
music_db/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

Missing folders are fine — the player just keeps the current song if there's nothing for a mood.

## ▶️ Run

```bash
python emotion-detection-from-webcam.py
```

The first run downloads the DeepFace model weights, so give it a moment.

### Options

| Flag | Default | Description |
| --- | --- | --- |
| `--camera` | `0` | Webcam index |
| `--music-dir` | `music_db` | Folder containing the emotion sub-folders |
| `--interval` | `10` | Seconds of averaging before a mood is chosen |
| `--crossfade` | `3` | Crossfade length in seconds (`0` disables) |
| `--volume` | `1.0` | Music volume, 0–1 |
| `--detector` | `opencv` | DeepFace detector backend (`opencv`, `ssd`, `mtcnn`, `retinaface`, …) |
| `--attributes` | off | Also estimate age, gender and race (slower) |

Example:

```bash
python emotion-detection-from-webcam.py --interval 6 --crossfade 2 --detector ssd
```

### Controls (with the video window focused)

| Key | Action |
| --- | --- |
| `q` / `Esc` | Quit |
| `n` | Skip to another song for the current mood |
| `Space` | Pause / resume music |
| `a` | Toggle age / gender / race overlay |

## 🧪 Extra scripts

- `face-detect-from-webcam.py` – simple Haar-cascade face detection from the webcam
- `face-detect-from-image.py [image]` – detect faces in an image (defaults to `test.jpg`)
