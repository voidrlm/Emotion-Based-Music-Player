"""Emotion-Based Music Player.

Detects facial emotions from a webcam in real time with DeepFace and plays
music from ``music_db/<emotion>/`` that matches the prevailing mood, with
smooth crossfades between tracks.

Controls (focus the video window):
    q / Esc   quit
    n         skip to another song for the current mood
    space     pause / resume music
    a         toggle age / gender / race overlay
"""

import argparse
import os
import random
import sys
import threading
import time
from collections import defaultdict

import cv2

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from pygame import mixer  # noqa: E402

AUDIO_EXTENSIONS = (".mp3", ".wav", ".ogg", ".flac")
EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")

# BGR colours used for the overlay.
EMOTION_COLORS = {
    "angry": (40, 40, 220),
    "disgust": (40, 140, 40),
    "fear": (150, 60, 150),
    "happy": (40, 210, 250),
    "sad": (200, 120, 40),
    "surprise": (40, 160, 255),
    "neutral": (190, 190, 190),
}


# --------------------------------------------------------------------------- #
# Emotion analysis (runs on a background thread so the video stays smooth)
# --------------------------------------------------------------------------- #
class EmotionAnalyzer(threading.Thread):
    def __init__(self, detector_backend="opencv", with_attributes=False):
        super().__init__(daemon=True)
        self.detector_backend = detector_backend
        self.with_attributes = with_attributes
        self._frame = None
        self._results = []
        self._result_id = 0
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop = threading.Event()

    def submit(self, frame):
        with self._lock:
            self._frame = frame
        self._new_frame.set()

    def latest(self):
        with self._lock:
            return self._result_id, self._results

    def stop(self):
        self._stop.set()
        self._new_frame.set()

    def run(self):
        from deepface import DeepFace  # heavy import, keep it off the UI path

        while not self._stop.is_set():
            self._new_frame.wait()
            self._new_frame.clear()
            if self._stop.is_set():
                break
            with self._lock:
                frame = self._frame
            if frame is None:
                continue

            actions = ["emotion"]
            if self.with_attributes:
                actions += ["age", "gender", "race"]
            try:
                analysis = DeepFace.analyze(
                    frame,
                    actions=actions,
                    detector_backend=self.detector_backend,
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(analysis, dict):
                    analysis = [analysis]
                # With enforce_detection=False DeepFace returns the whole frame
                # when no face is found; drop those results.
                faces = [a for a in analysis if a.get("face_confidence", 1) > 0]
            except Exception as exc:  # keep the app alive on analysis errors
                print(f"[analyzer] {exc}")
                faces = []

            with self._lock:
                self._results = faces
                self._result_id += 1


# --------------------------------------------------------------------------- #
# Music playback with non-blocking crossfades
# --------------------------------------------------------------------------- #
class MusicPlayer:
    def __init__(self, music_dir, crossfade=3.0, volume=1.0):
        mixer.init()
        mixer.set_num_channels(2)
        self.music_dir = music_dir
        self.crossfade = max(0.0, crossfade)
        self.volume = max(0.0, min(1.0, volume))
        self.channels = [mixer.Channel(0), mixer.Channel(1)]
        self.active = 0
        self.fade_start = None
        self.paused = False
        self.emotion = None
        self.track = None
        self._last_track = {}

    def _tracks_for(self, emotion):
        folder = os.path.join(self.music_dir, emotion.lower())
        if not os.path.isdir(folder):
            return folder, []
        files = sorted(
            f for f in os.listdir(folder) if f.lower().endswith(AUDIO_EXTENSIONS)
        )
        return folder, files

    def play_for(self, emotion):
        folder, files = self._tracks_for(emotion)
        if not files:
            print(f"No music found for '{emotion}' (looked in {folder})")
            return False

        # Avoid repeating the same track back-to-back when possible.
        last = self._last_track.get(emotion)
        choices = [f for f in files if f != last] or files
        track = random.choice(choices)
        try:
            sound = mixer.Sound(os.path.join(folder, track))
        except Exception as exc:
            print(f"Could not load '{track}': {exc}")
            return False

        self._last_track[emotion] = track
        self.emotion, self.track = emotion, track

        # Fade the currently active channel out and a fresh one in.
        self.active = 1 - self.active
        new = self.channels[self.active]
        new.stop()
        new.set_volume(0.0 if self.crossfade else self.volume)
        new.play(sound)
        if self.paused:
            mixer.unpause()
            self.paused = False
        if self.crossfade:
            self.fade_start = time.time()
        else:
            self.channels[1 - self.active].stop()
        print(f"Now playing [{emotion.upper()}]: {track}")
        return True

    def toggle_pause(self):
        if self.paused:
            mixer.unpause()
        else:
            mixer.pause()
        self.paused = not self.paused

    def update(self):
        """Advance crossfades and auto-advance finished tracks. Call each frame."""
        if self.fade_start is not None:
            t = min(1.0, (time.time() - self.fade_start) / self.crossfade)
            self.channels[self.active].set_volume(t * self.volume)
            self.channels[1 - self.active].set_volume((1 - t) * self.volume)
            if t >= 1.0:
                self.channels[1 - self.active].stop()
                self.fade_start = None

        if (
            self.emotion
            and not self.paused
            and self.fade_start is None
            and not self.channels[self.active].get_busy()
        ):
            self.play_for(self.emotion)

    def close(self):
        mixer.quit()


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def draw_text(img, text, org, color=(255, 255, 255), scale=0.6, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def draw_faces(frame, faces, show_attributes):
    for face in faces:
        region = face.get("region", {})
        x, y, w, h = (region.get(k, 0) for k in ("x", "y", "w", "h"))
        emotion = face.get("dominant_emotion", "unknown")
        color = EMOTION_COLORS.get(emotion, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        score = face.get("emotion", {}).get(emotion, 0)
        draw_text(frame, f"{emotion} {score:.0f}%", (x, max(20, y - 10)), color, 0.7, 2)
        if show_attributes and "age" in face:
            lines = [
                f"Age: {face.get('age')}",
                f"Gender: {face.get('dominant_gender')}",
                f"Race: {face.get('dominant_race')}",
            ]
            for i, line in enumerate(lines):
                draw_text(frame, line, (x, y + h + 22 + 22 * i), color)


def draw_hud(frame, scores, mood, player, seconds_left):
    overlay = frame.copy()
    panel_w, panel_h = 250, 40 + 22 * len(EMOTIONS) + 70
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    draw_text(frame, f"Vibe: {(mood or '...').upper()}", (20, 35),
              EMOTION_COLORS.get(mood, (255, 255, 255)), 0.7, 2)

    for i, emotion in enumerate(EMOTIONS):
        y = 58 + 22 * i
        value = scores.get(emotion, 0.0)
        draw_text(frame, emotion, (20, y + 12), scale=0.45)
        cv2.rectangle(frame, (100, y), (100 + int(min(value, 100)), y + 14),
                      EMOTION_COLORS[emotion], -1)
        draw_text(frame, f"{value:3.0f}%", (208, y + 12), scale=0.45)

    y = 58 + 22 * len(EMOTIONS) + 10
    track = player.track or "nothing yet"
    if len(track) > 28:
        track = track[:25] + "..."
    status = "Paused" if player.paused else "Playing"
    draw_text(frame, f"{status}: {track}", (20, y), scale=0.45)
    draw_text(frame, f"Next mood check in {seconds_left:.0f}s", (20, y + 22), scale=0.45)
    draw_text(frame, "q quit  n next  space pause  a attrs",
              (10, frame.shape[0] - 12), (200, 200, 200), 0.45)


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Play music that matches your facial emotion.")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    p.add_argument("--music-dir", default="music_db",
                   help="folder with one sub-folder per emotion (default: music_db)")
    p.add_argument("--interval", type=float, default=10.0,
                   help="seconds of emotion averaging before picking a mood (default: 10)")
    p.add_argument("--crossfade", type=float, default=3.0,
                   help="crossfade duration in seconds, 0 to disable (default: 3)")
    p.add_argument("--volume", type=float, default=1.0, help="music volume 0-1 (default: 1)")
    p.add_argument("--detector", default="opencv",
                   help="DeepFace detector backend: opencv, ssd, mtcnn, retinaface, ... "
                        "(default: opencv)")
    p.add_argument("--attributes", action="store_true",
                   help="also estimate age, gender and race (slower)")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.isdir(args.music_dir):
        print(f"Warning: music folder '{args.music_dir}' not found. "
              f"Create it with sub-folders: {', '.join(EMOTIONS)}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: could not open webcam #{args.camera}.")
        return 1

    analyzer = EmotionAnalyzer(args.detector, args.attributes)
    analyzer.start()
    player = MusicPlayer(args.music_dir, args.crossfade, args.volume)

    accumulator = defaultdict(float)
    samples = 0
    last_result_id = 0
    window_start = time.time()
    mood = None
    display_scores = {}
    print("Loading emotion model... (first run downloads weights)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: failed to capture frame.")
                break
            frame = cv2.flip(frame, 1)  # mirror view feels more natural
            analyzer.submit(frame.copy())

            result_id, faces = analyzer.latest()
            if result_id != last_result_id:
                last_result_id = result_id
                if faces:
                    # Use the largest face as "the listener".
                    main_face = max(faces, key=lambda f: f["region"]["w"] * f["region"]["h"])
                    display_scores = main_face.get("emotion", {})
                    for emotion, score in display_scores.items():
                        accumulator[emotion] += score
                    samples += 1

            now = time.time()
            if now - window_start >= args.interval:
                if samples:
                    averages = {e: s / samples for e, s in accumulator.items()}
                    new_mood = max(averages, key=averages.get)
                    print("\nAverage scores: " + ", ".join(
                        f"{e}={v:.1f}" for e, v in sorted(averages.items(), key=lambda kv: -kv[1])))
                    print(f"Vibe: {new_mood.upper()}")
                    if new_mood != mood:
                        mood = new_mood
                        player.play_for(mood)
                else:
                    print("\nNo face detected in the last window; keeping current music.")
                accumulator.clear()
                samples = 0
                window_start = now

            player.update()

            draw_hud(frame, display_scores, mood, player,
                     max(0.0, args.interval - (now - window_start)))
            draw_faces(frame, faces, analyzer.with_attributes)
            cv2.imshow("Emotion-Based Music Player", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n") and mood:
                player.play_for(mood)
            elif key == ord(" "):
                player.toggle_pause()
            elif key == ord("a"):
                analyzer.with_attributes = not analyzer.with_attributes
    except KeyboardInterrupt:
        pass
    finally:
        analyzer.stop()
        cap.release()
        cv2.destroyAllWindows()
        player.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
