#!/usr/bin/env python3
"""
webcam_music_recommender_saved.py

- Auto-detects songs in ./songs/ or loads music_map.csv (emotion,file).
- Plays a mapped song when dominant emotion changes.
- Optionally copies each played song to --save-dir and logs to CSV (--save-played).
- Uses a background thread and processes every Nth frame for responsiveness.

Usage example:
  python webcam_music_recommender_saved.py --nth 4 --scale 0.8 --save-played --save-dir saved_songs --log-file played_songs_log.csv
"""

import argparse
import csv
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, Future
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from deepface import DeepFace
import pygame

# --------------------------------
# CLI args
# --------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0, help="Camera index")
parser.add_argument("--nth", type=int, default=5, help="Analyze every nth frame")
parser.add_argument("--scale", type=float, default=1.0, help="Display scale (0.5-1.0)")
parser.add_argument("--enforce_detection", action="store_true",
                    help="Pass enforce_detection=True to DeepFace (may skip frames without faces)")
parser.add_argument("--save-played", action="store_true",
                    help="Copy each played song to --save-dir and log it")
parser.add_argument("--save-dir", type=str, default="saved_songs", help="Directory to save played songs")
parser.add_argument("--log-file", type=str, default="played_songs_log.csv", help="CSV log file for played songs")
parser.add_argument("--map-csv", type=str, default="music_map.csv", help="CSV file mapping emotion->file (optional)")
args = parser.parse_args()

# --------------------------------
# Initialize pygame mixer
# --------------------------------
pygame.mixer.init()
current_playing_emotion: Optional[str] = None

# --------------------------------
# Load or auto-detect music_map
# --------------------------------
def load_music_map():
    # first, try music_map.csv
    csv_path = Path(args.map_csv)
    mapping = {}
    if csv_path.exists():
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    emo = (row.get("emotion") or "").strip().lower()
                    file = (row.get("file") or "").strip()
                    if emo and file:
                        mapping[emo] = str(Path(file).resolve())
            if mapping:
                print(f"[INFO] Loaded mapping from {csv_path} ({len(mapping)} entries).")
                return mapping
        except Exception as e:
            print("[WARN] Failed to load music_map.csv:", e)

    # fallback: auto-detect files in ./songs
    songs_dir = Path("songs")
    if songs_dir.exists() and songs_dir.is_dir():
        for p in songs_dir.iterdir():
            if p.suffix.lower() in (".mp3", ".wav", ".ogg", ".m4a"):
                name = p.stem.lower()  # e.g., 'happy_song' or 'surprised_song'
                # heuristics to get emotion name
                emo = name.replace("_song", "").replace("-song", "").replace("_", " ").replace("-", " ").strip()
                # normalize 'surprised' -> 'surprise'
                if emo == "surprised":
                    emo = "surprise"
                # prefer first token if still compound (e.g., 'happy song' -> 'happy')
                emo = emo.split()[0] if " " in emo else emo
                mapping[emo] = str(p.resolve())
        if mapping:
            print(f"[INFO] Auto-detected {len(mapping)} songs in {songs_dir}/")
            for k, v in mapping.items():
                print("  ", k, "->", v)
            return mapping

    # final fallback: empty mapping
    print("[WARN] No music map found and songs/ empty. Please provide songs or music_map.csv")
    return mapping


music_map = load_music_map()

# --------------------------------
# Save & log setup
# --------------------------------
save_dir = Path(args.save_dir)
log_file = Path(args.log_file)
if args.save_played:
    save_dir.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        with open(log_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_iso", "emotion", "song_original", "song_saved"])

def save_and_log_song(song_path: Path, emotion: str) -> Optional[Path]:
    try:
        now = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        dest = save_dir / f"{now}_{emotion}_{song_path.name}"
        shutil.copy2(song_path, dest)
        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.utcnow().isoformat(), emotion, str(song_path.resolve()), str(dest.resolve())])
        return dest
    except Exception as e:
        print("[WARN] Failed to save song:", e)
        return None

# --------------------------------
# Utilities: map emotion -> song path
# --------------------------------
def map_emotion_to_song(emotion: Optional[str]) -> Optional[Path]:
    if not emotion:
        return None
    emo = emotion.lower().strip()
    return Path(music_map.get(emo)) if emo in music_map else None

# --------------------------------
# DeepFace wrapper that accepts OpenCV BGR frames
# --------------------------------
def safe_analyze(img_bgr):
    try:
        import numpy as np
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resp = DeepFace.analyze(img_path=img_rgb, actions=["emotion"], enforce_detection=args.enforce_detection)
        if isinstance(resp, list):
            return resp
        return [resp]
    except Exception as e:
        return [{"error": str(e)}]

# --------------------------------
# Playback helper
# --------------------------------
def play_song_for_emotion(emotion: str) -> bool:
    global current_playing_emotion
    song_path = map_emotion_to_song(emotion)
    if song_path is None or not song_path.exists():
        print(f"[WARN] Song file not found for emotion '{emotion}' -> {song_path}")
        return False

    # if already playing same emotion, keep playing
    if current_playing_emotion == emotion and pygame.mixer.music.get_busy():
        return True

    # stop previous music
    try:
        pygame.mixer.music.stop()
        pygame.mixer.music.unload()
    except Exception:
        pass

    try:
        pygame.mixer.music.load(str(song_path))
        pygame.mixer.music.play()  # non-blocking
        current_playing_emotion = emotion
        print(f"[PLAY] {song_path.name} for emotion '{emotion}'")
        if args.save_played:
            saved = save_and_log_song(song_path, emotion)
            if saved:
                print(f"[SAVED] copied to {saved}")
        return True
    except Exception as e:
        print("[ERROR] Failed to play:", e)
        return False

# --------------------------------
# Main loop
# --------------------------------
def main():
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    executor = ThreadPoolExecutor(max_workers=1)
    future: Optional[Future] = None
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

            h, w = frame.shape[:2]
            if args.scale != 1.0 and 0 < args.scale <= 1.0:
                display = cv2.resize(frame, (int(w * args.scale), int(h * args.scale)))
            else:
                display = frame.copy()

            # submit work
            if frame_count % args.nth == 0 and (future is None or future.done()):
                future = executor.submit(safe_analyze, frame.copy())

            if future is not None and future.done():
                last_result = future.result()
                future = None

                # choose primary face (largest bbox)
                chosen_emotion = None
                best_area = -1
                if last_result:
                    for r in last_result:
                        if not r or "error" in r:
                            continue
                        region = r.get("region", {})
                        w_box = region.get("w", 0) or 0
                        h_box = region.get("h", 0) or 0
                        area = (w_box or 0) * (h_box or 0)
                        if area > best_area:
                            best_area = area
                            chosen_emotion = r.get("dominant_emotion")

                if chosen_emotion:
                    if chosen_emotion != current_playing_emotion:
                        play_song_for_emotion(chosen_emotion)

            # draw last_result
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

            # fps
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
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

if __name__ == "__main__":
    print("Starting webcam emotion->music recommender (saved version)")
    main()
