# gesture-audio-controller

A real-time, webcam-based audio playback controller driven entirely by hand gestures — no keyboard or mouse needed. Built with OpenCV, MediaPipe, and Pygame.

---

## Features

- Hand gesture recognition via MediaPipe Hands (single hand, low latency)
- Gesture-based track selection — raise 1, 2, or 3 fingers to load and play a track
- Pinch-to-volume — adjust audio level by varying thumb-to-index distance
- Thumbs-up to toggle pause / resume
- Real-time CV pipeline preview (Gaussian blur, Sobel, Canny, Otsu, morphological close, histogram equalization)
- Stable contour overlay with frame persistence to reduce flicker
- Live FPS counter and volume bar HUD

---

## Gesture Reference

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Play Track 1 |
| ✌️ Two fingers up | Play Track 2 |
| 🤟 Three fingers up | Play Track 3 |
| 👍 Thumbs up | Toggle play / stop |
| 🤏 Pinch (thumb + index) | Adjust volume |

---

## Requirements

- Python 3.9–3.11
- A working webcam
- Audio files in `.mp3`, `.wav`, `.ogg`, or `.flac` format

---

## How It Works

The window is split into two sections:

**Top — CV Pipeline Preview:** Eight tiles showing each stage of the image processing pipeline used for background segmentation and contour detection (original, Gaussian blur, Sobel edge, Canny edge, Otsu threshold, morphological close, histogram equalization).

**Bottom — Live Feed HUD:** Webcam feed with MediaPipe hand landmarks, smoothed contour overlay, current track name, volume bar, gesture status, and FPS.

MediaPipe runs on a downscaled frame for speed. The heavy CV pipeline (blur → edge → threshold → morphology → mask blend) runs every N frames with results persisted across frames to keep CPU usage manageable.

---

## Configuration

All tunable constants are at the top of `gesture-audio-controller.py`:

| Constant | Default | Description |
|---|---|---|
| `TRACKS_FOLDER` | `'YOUR FOLDER PATH'` | Path to your audio files |
| `FRAME_W / FRAME_H` | `720 / 540` | Capture resolution |
| `PROCESS_SCALE` | `0.45` | Downscale factor for MediaPipe |
| `PREVIEW_EVERY_N` | `10` | CV pipeline recompute interval (frames) |
| `GESTURE_COOLDOWN` | `0.8` | Seconds between gesture triggers |
| `MIN_D / MAX_D` | `0.02 / 0.35` | Pinch distance range for volume mapping |
| `PERSIST_FRAMES` | `6` | Frames to hold last detected contour |

---

## Project Structure

```
gesture-audio-controller/
├── gesture-audio-controller.py       # Main application
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

---

## Dependencies

- [OpenCV](https://opencv.org/) — video capture and image processing
- [MediaPipe](https://mediapipe.dev/) — hand landmark detection
- [NumPy](https://numpy.org/) — array operations
- [Pygame](https://www.pygame.org/) — audio playback engine

---

## Notes

-The tracks in `TRACKS_FOLDER` are gesture-accessible. Additional tracks can be added by extending the gesture map.
- Tracks are copied to a temp directory at startup to avoid file-lock issues on some systems.
- Tested on Python 3.11, Intel Mac (macOS Ventura). Windows and Linux should work with no changes.
