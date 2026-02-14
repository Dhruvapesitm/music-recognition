#!/usr/bin/env python3
"""
webcam_music_recommender.py
Real-time webcam emotion -> music recommendation demo.

Features:
- Captures webcam frames with OpenCV.
- Runs DeepFace emotion analysis in a background thread (non-blocking).
- Plays a mapped song when the detected (dominant) emotion changes.
- Only analyzes every Nth frame to stay responsive.
- Safe handling if DeepFace returns list or dict, or if no face detected.

Usage:
  python webcam_music_recommender.py
  python webcam_music_recommender.py --nth 4 --scale 0.75 --enforce_detection

Notes:
- Put your mp3 files in the same folder or use absolute paths in the music_map.
- Requires DeepFace, OpenCV, pygame, pandas (you already installed these).
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path

import cv2
from deepface import DeepFace
import pygame
import pandas as pd

# -------------------------
# Configure arguments
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
parser.add_argument("--nth", type=int, default=5, help="Analyze every nth frame (default 5)")
parser.add_argument("--scale", type=float, default=1.0, help="Display scale (0.5-1.0)")
parser.add_argument("--enforce_detection", action="store_true",
                    help="Pass enforce_detection=True to DeepFace (may skip frames with no faces)")
args = parser.parse_args()

# -------------------------
# Music database (edit paths to real files)
# -------------------------
# You can replace these names with absolute paths if needed.
music_data = pd.DataFrame({
    "emotion": ["happy", "sad", "angry", "surprise", "neutral"],
    "song": [
        "happy_song.mp3",
        "sad_song.mp3",
        "angry_song.mp3",
        "surprised_song.mp3",
        "neutral_song.mp3"
    ]
})

# Convert to dict for quick lookup
music_map = dict(zip(music_data["emotion"], music_data["song"]))

# -------------------------
# Helper functions
# -------------------------
def map_emotion_to_song(emotion: str):
    """Return song path for emotion or None if not found."""
    if emotion is None:
        return None
    return music_map.get(emotion.lower())

def safe_analyze(img_bgr):
    """
    Run DeepFace.analyze on a BGR image (OpenCV frame).
    We convert to RGB before sending to DeepFace (safer).
    Return a list of face-results or None on failure.
    """
    try:
        # DeepFace accepts numpy arrays; convert BGR->RGB
        import numpy as np
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resp = DeepFace.analyze(img_path=img_rgb, actions=["emotion"], enforce_detection=args.enforce_detection)
        # resp may be a dict (single face) or a list (multiple faces)
        if isinstance(resp, list):
            return resp
        return [resp]
    except Exception as e:
        # Return a single-element list with an error dict so caller can log/display it
        return [{"error": str(e)}]

# -------------------------
# Initialize pygame (audio)
# -------------------------
pygame.mixer.init()
current_playing_emotion = None

def play_song_for_emotion(emotion):
    """Play or switch song for the given emotion. Non-blocking."""
    global current_playing_emotion
    song = map_emotion_to_song(emotion)
    if song is None:
        # no mapping
        return False

    song_path = Path(song)
    if not song_path.exists():
        print(f"[WARN] Song file not found: {song_path.resolve()}")
        return False

    # If same emotion still playing, do nothing
    if current_playing_emotion == emotion and pygame.mixer.music.get_busy():
        return True

    # Stop any current music and play new
    try:
        pygame.mixer.music.stop()
        pygame.mixer.music.unload()  # may raise on some pygame versions, safe to ignore
    except Exception:
        pass

    try:
        pygame.mixer.music.load(str(song_path))
        pygame.mixer.music.play()  # non-blocking
        current_playing_emotion = emotion
        print(f"[PLAY] {song_path.name} for emotion '{emotion}'")
        return True
    except Exception as e:
        print("[ERROR] Failed to play:", e)
        return False

# -------------------------
# Main loop: capture + background analyze
# -------------------------
def main():
    global current_playing_emotion
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    executor = ThreadPoolExecutor(max_workers=1)
    future: Future | None = None
    last_result = None
    frame_count = 0
    fps = 0.0
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            # scale display
            h, w = frame.shape[:2]
            if args.scale != 1.0 and 0 < args.scale <= 1.0:
                display = cv2.resize(frame, (int(w * args.scale), int(h * args.scale)))
            else:
                display = frame.copy()

            # Submit analysis every nth frame when worker is idle
            if frame_count % args.nth == 0 and (future is None or future.done()):
                # send a copy to the worker
                future = executor.submit(safe_analyze, frame.copy())

            if future is not None and future.done():
                last_result = future.result()
                future = None

                # Decide emotion to act on:
                # If multiple faces, pick the face with largest box area (most likely primary)
                chosen_emotion = None
                chosen_conf = None

                if last_result:
                    # last_result is a list of dicts
                    best_area = -1
                    for r in last_result:
                        if r is None:
                            continue
                        if "error" in r:
                            # show error on frame later
                            continue
                        region = r.get("region", {})
                        w_box = region.get("w", 0) or 0
                        h_box = region.get("h", 0) or 0
                        area = (w_box or 0) * (h_box or 0)
                        # choose face with biggest area
                        if area > best_area:
                            best_area = area
                            chosen_emotion = r.get("dominant_emotion")
                            emodict = r.get("emotion", {})
                            chosen_conf = None
                            if isinstance(emodict, dict) and chosen_emotion in emodict:
                                chosen_conf = float(emodict.get(chosen_emotion, 0.0))
                # If we found a new emotion, act on it
                if chosen_emotion:
                    # only switch when actual change
                    if chosen_emotion != current_playing_emotion:
                        play_song_for_emotion(chosen_emotion)

            # draw visualization for last_result
            if last_result:
                for idx, r in enumerate(last_result):
                    if not r:
                        continue
                    if "error" in r:
                        cv2.putText(display, "DeepFace error", (10, 30 + 20 * idx),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        continue
                    region = r.get("region", {})
                    x = int(region.get("x", 0) * args.scale)
                    y = int(region.get("y", 0) * args.scale)
                    w_box = int(region.get("w", 0) * args.scale)
                    h_box = int(region.get("h", 0) * args.scale)
                    x, y = max(0, x), max(0, y)
                    w_box, h_box = max(0, w_box), max(0, h_box)
                    cv2.rectangle(display, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                    emo = r.get("dominant_emotion", "unknown")
                    label = emo
                    cv2.putText(display, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # fps calc & show
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / (now - last_time)) if now != last_time else fps
            last_time = now
            cv2.putText(display, f"FPS: {fps:.1f}", (10, display.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

            cv2.imshow("Emotion -> Music (press q to quit)", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        executor.shutdown(wait=False)
        # stop audio
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

if __name__ == "__main__":
    print("Starting webcam emotion->music recommender")
    main()
