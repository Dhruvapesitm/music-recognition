#!/usr/bin/env python3
"""
webcam_music_recommender_categorized.py

- Categorized songs per emotion (CSV: emotion,file).
- Camera is sampled every `--check-interval` seconds (default 60).
- When an emotion is detected, plays next song in that emotion's list (cycles).
- Hot-reload mapping by pressing 'r'. Keyboard controls: q=quit, r=reload, s=stop, n=next, p=prev, v/b volume.
- Uses DeepFace for emotion detection; uses pygame for playback.
"""

import argparse
import csv
import shutil
import time
import random
from concurrent.futures import ThreadPoolExecutor, Future
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from deepface import DeepFace
import pygame

# ---------- Arguments ----------
parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0, help="Camera index")
parser.add_argument("--check-interval", type=int, default=60, help="Seconds between emotion checks (default 60)")
parser.add_argument("--scale", type=float, default=1.0, help="Display scale")
parser.add_argument("--enforce_detection", action="store_true", help="enforce_detection in DeepFace")
parser.add_argument("--map-csv", type=str, default="music_map.csv", help="CSV mapping: emotion,file (one row per song).")
parser.add_argument("--save-played", action="store_true", help="Copy played song to --save-dir and log")
parser.add_argument("--save-dir", type=str, default="saved_songs", help="Dir to save played songs")
parser.add_argument("--log-file", type=str, default="played_songs_log.csv", help="CSV log for saved songs")
parser.add_argument("--songs-dir", type=str, nargs="*", default=["songs_wav", "songs"], help="folders to auto-detect songs")
args = parser.parse_args()

# ---------- Audio init ----------
pygame.mixer.init()
pygame.mixer.music.set_volume(0.8)
VOLUME_STEP = 0.05

# ---------- Globals ----------
music_map: Dict[str, List[str]] = {}   # emotion -> list of file paths
index_map: Dict[str, int] = {}         # emotion -> current index (for cycling)
current_playing_emotion: Optional[str] = None
save_dir = Path(args.save_dir)
log_file = Path(args.log_file)
if args.save_played:
    save_dir.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        with open(log_file, "w", newline="", encoding="utf-8") as f:
            csv.writer = csv.writer(f)
            csv.writer(f).writerow(["timestamp_iso", "emotion", "song_original", "song_saved"])

# ---------- Helpers ----------
def load_music_map() -> Dict[str, List[str]]:
    """
    Load CSV mapping (emotion,file). If CSV absent, auto-detect songs in songs dirs.
    CSV can contain multiple rows for the same emotion (i.e., 5 songs for 'happy').
    """
    mapping: Dict[str, List[str]] = {}
    csv_path = Path(args.map_csv)
    if csv_path.exists():
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    emo = (row.get("emotion") or "").strip().lower()
                    file = (row.get("file") or "").strip()
                    if emo and file:
                        mapping.setdefault(emo, []).append(str(Path(file).resolve()))
            if mapping:
                print(f"[INFO] Loaded mapping from {csv_path} ({sum(len(v) for v in mapping.values())} files).")
                return mapping
        except Exception as e:
            print("[WARN] Failed loading CSV:", e)

    # fallback auto-detect in songs dirs
    for dname in args.songs_dir:
        d = Path(dname)
        if not d.exists(): 
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".wav", ".mp3", ".ogg", ".m4a"):
                name = p.stem.lower()
                emo = name.replace("_song", "").replace("-song", "").replace("_", " ").split()[0]
                if emo == "surprised":
                    emo = "surprise"
                mapping.setdefault(emo, []).append(str(p.resolve()))
    if mapping:
        print(f"[INFO] Auto-detected mapping from {args.songs_dir}:")
        for k,v in mapping.items():
            print("  ", k, "->", len(v), "file(s)")
    else:
        print("[WARN] No mapping found (place files in songs/ or songs_wav/ or create music_map.csv).")
    return mapping

def save_and_log_song(song_path: Path, emotion: str) -> Optional[Path]:
    try:
        now = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        dest = save_dir / f"{now}_{emotion}_{song_path.name}"
        shutil.copy2(song_path, dest)
        # append row
        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.utcnow().isoformat(), emotion, str(song_path.resolve()), str(dest.resolve())])
        return dest
    except Exception as e:
        print("[WARN] Failed to save:", e)
        return None

def map_emotion_to_song_path(emotion: str) -> Optional[Path]:
    emo = (emotion or "").lower().strip()
    files = music_map.get(emo, [])
    if not files:
        return None
    idx = index_map.get(emo, 0) % len(files)
    path = Path(files[idx])
    return path

def advance_index_for_emotion(emotion: str):
    emo = emotion.lower().strip()
    if emo in music_map:
        index_map[emo] = (index_map.get(emo, 0) + 1) % len(music_map[emo])

# ---------- DeepFace wrapper (BGR->RGB) ----------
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

# ---------- Playback ----------
def play_song_for_emotion(emotion: str) -> bool:
    global current_playing_emotion
    path = map_emotion_to_song_path(emotion)
    if path is None or not path.exists():
        print(f"[WARN] No playable song for '{emotion}'")
        return False
    # if already playing same emotion and music busy, do nothing
    if current_playing_emotion == emotion and pygame.mixer.music.get_busy():
        return True
    try:
        pygame.mixer.music.stop()
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()
        print(f"[PLAY] {path.name} for emotion '{emotion}' (index {index_map.get(emotion,0)})")
        current_playing_emotion = emotion
        # copy if requested, then advance index so next time we pick next song
        if args.save_played:
            save_dir.mkdir(parents=True, exist_ok=True)
            saved = save_and_log_song(path, emotion)
            if saved:
                print("[SAVED]", saved)
        advance_index_for_emotion(emotion)
        return True
    except Exception as e:
        print("[ERROR] Play failed:", e)
        return False

def stop_playback():
    global current_playing_emotion
    try:
        pygame.mixer.music.stop()
    except Exception:
        pass
    current_playing_emotion = None

def change_volume(delta: float):
    v = pygame.mixer.music.get_volume()
    v = max(0.0, min(1.0, v + delta))
    pygame.mixer.music.set_volume(v)
    print(f"[VOLUME] {v:.2f}")

# ---------- Main loop (sample camera every check_interval seconds) ----------
def main():
    global music_map, index_map, current_playing_emotion
    music_map = load_music_map()
    # ensure index map initial zeros
    for emo in music_map:
        index_map.setdefault(emo, 0)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Can't open camera.")
        return

    executor = ThreadPoolExecutor(max_workers=1)
    future: Optional[Future] = None
    last_result = None
    last_check = 0.0
    check_interval = float(args.check_interval)

    print("[INFO] Starting. Controls: q=quit, r=reload mapping, s=stop, n=next, p=prev, v=vol+, b=vol-")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # display scaled
            h, w = frame.shape[:2]
            display = cv2.resize(frame, (int(w*args.scale), int(h*args.scale))) if args.scale != 1.0 else frame.copy()

            now = time.time()
            # if it's time to sample, submit analysis (non-blocking)
            if now - last_check >= check_interval and (future is None or future.done()):
                last_check = now
                future = executor.submit(safe_analyze, frame.copy())
                print(f"[CHECK] submitted analysis at {datetime.utcnow().isoformat()}")

            # if result ready, consume it
            if future is not None and future.done():
                last_result = future.result()
                future = None
                # choose largest face and its dominant emotion
                chosen_emotion = None
                best_area = -1
                if last_result:
                    for r in last_result:
                        if not r or "error" in r:
                            continue
                        region = r.get("region", {})
                        w_box = region.get("w", 0) or 0
                        h_box = region.get("h", 0) or 0
                        area = w_box * h_box
                        if area > best_area:
                            best_area = area
                            chosen_emotion = r.get("dominant_emotion")
                if chosen_emotion:
                    print(f"[DETECTED] {chosen_emotion} (will try to play mapped song)")
                    # attempt to play one song from that category
                    played = play_song_for_emotion(chosen_emotion)
                    if not played:
                        print("[INFO] No song available for detected emotion or playback failed.")
                else:
                    print("[INFO] No face/emotion detected during this check.")

            # Draw detection boxes/labels for last_result if present
            if last_result:
                for i, r in enumerate(last_result):
                    if not r:
                        continue
                    if "error" in r:
                        cv2.putText(display, "DeepFace error", (10, 30+20*i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                        continue
                    region = r.get("region", {})
                    x = int(region.get("x", 0) * args.scale)
                    y = int(region.get("y", 0) * args.scale)
                    w_box = int(region.get("w", 0) * args.scale)
                    h_box = int(region.get("h", 0) * args.scale)
                    x, y = max(0, x), max(0, y)
                    cv2.rectangle(display, (x, y), (x + w_box, y + h_box), (0,255,0), 2)
                    emo = r.get("dominant_emotion", "unknown")
                    cv2.putText(display, emo, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.putText(display, f"Next check in: {max(0,int(check_interval - (time.time()-last_check)))}s", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,0), 2)
            cv2.imshow("Emotion->Music (categorized)", display)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                c = chr(key)
                if c == 'q':
                    break
                elif c == 'r':
                    print("[HOT-RELOAD] Reloading mapping...")
                    music_map = load_music_map()
                    index_map.clear()
                    for emo in music_map:
                        index_map.setdefault(emo, 0)
                    print("[HOT-RELOAD] Done.")
                elif c == 's':
                    stop_playback()
                elif c == 'n':
                    if current_playing_emotion:
                        advance_index_for_emotion(current_playing_emotion)
                        play_song_for_emotion(current_playing_emotion)
                elif c == 'p':
                    if current_playing_emotion:
                        # go back one
                        emo = current_playing_emotion.lower().strip()
                        if emo in index_map:
                            index_map[emo] = (index_map[emo] - 2) % len(music_map.get(emo, [1]))
                        play_song_for_emotion(current_playing_emotion)
                elif c == 'v':
                    change_volume(VOLUME_STEP)
                elif c == 'b':
                    change_volume(-VOLUME_STEP)

        # end while
    finally:
        cap.release()
        cv2.destroyAllWindows()
        executor.shutdown(wait=False)
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

# ---------- Entry ----------
if __name__ == "__main__":
    print("Starting categorized recommender. Default check interval:", args.check_interval, "seconds")
    music_map = load_music_map()
    # init indices
    for emo in music_map:
        index_map.setdefault(emo, 0)
    main()
