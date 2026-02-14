import cv2
import pygame
import pandas as pd
import time
import os
from pathlib import Path
from deepface import DeepFace
import datetime



CSV_PATH = "music_map.csv"           
CHECK_INTERVAL = 30                  
SCALE = 0.9                          
SAVE_PLAYED = False                  
SAVE_DIR = "saved_songs"
os.makedirs(SAVE_DIR, exist_ok=True)


def load_music_map(csv_path):
    df = pd.read_csv(csv_path)
    emotion_map = {}

    for _, row in df.iterrows():
        emo = row["emotion"].strip().lower()
        fp = row["file"].strip()

        if emo not in emotion_map:
            emotion_map[emo] = []

        if Path(fp).exists():
            emotion_map[emo].append(fp)
        else:
            print(f"[WARN] File not found in CSV: {fp}")

    print("\n[INFO] Loaded songs:")
    for emo, lst in emotion_map.items():
        print(" ", emo, "->", len(lst), "songs")

    return emotion_map


emotion_map = load_music_map(CSV_PATH)
last_played_index = {}  # remembers where we left off for each emotion



def safe_analyze(frame):
    try:
        result = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=False
        )

        if isinstance(result, list) and len(result) > 0:
            result = result[0]

        return result.get("dominant_emotion", None)

    except Exception as e:
        print("[ERROR] Emotion detection failed:", e)
        return None


# ------------------------------------------------------------
# MUSIC PLAYER
# ------------------------------------------------------------

def play_song_for_emotion(emotion):
    emotion = emotion.lower()

    if emotion not in emotion_map or len(emotion_map[emotion]) == 0:
        print(f"[WARN] No songs available for emotion '{emotion}'")
        return None

    playlist = emotion_map[emotion]

    if emotion not in last_played_index:
        last_played_index[emotion] = 0
    else:
        last_played_index[emotion] += 1

    idx = last_played_index[emotion] % len(playlist)
    song_path = playlist[idx]

    print(f"[PLAY] {os.path.basename(song_path)} (emotion: {emotion})")

    try:
        pygame.mixer.music.load(song_path)
        pygame.mixer.music.play()

    except Exception as e:
        print(f"[ERROR] Could not play file: {song_path}", e)
        return None

    return song_path


# ------------------------------------------------------------
# SAVE PLAYED SONGS
# ------------------------------------------------------------

def save_played_song(song_path, emotion):
    if not SAVE_PLAYED:
        return

    ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    new_file = f"{SAVE_DIR}/{ts}_{emotion}_{os.path.basename(song_path)}"

    try:
        import shutil
        shutil.copy(song_path, new_file)
        print(f"[SAVED] {new_file}")
    except:
        print("[WARN] Could not save played song.")


# ------------------------------------------------------------
# MAIN CAMERA LOOP
# ------------------------------------------------------------

def start():
    global emotion_map   # FIXED: declare before using it

    pygame.mixer.init()
    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    last_check = 0
    current_song = None
    volume = 0.8
    pygame.mixer.music.set_volume(volume)

    print("\n[INFO] Controls:")
    print("  q = quit\n  n = next\n  p = previous\n  s = stop\n  v = volume up\n  b = volume down\n  r = reload CSV\n")

    last_emotion = None

    while True:
        ret, frame = cam.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        frame_small = cv2.resize(frame, None, fx=SCALE, fy=SCALE)

        now = time.time()
        remaining = int(CHECK_INTERVAL - (now - last_check))

        cv2.putText(frame_small, f"Next check: {max(0, remaining)}s",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2)

        emo_text = f"Emotion: {last_emotion if last_emotion else '---'}"
        cv2.putText(frame_small, emo_text,
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 200, 0), 2)

        playing_name = os.path.basename(current_song) if current_song else "None"
        cv2.putText(frame_small, f"Playing: {playing_name}",
                    (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (200, 200, 255), 2)

        cv2.imshow("Emotion-Based Music Player", frame_small)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if key == ord('n'):
            if last_emotion:
                print("[CMD] Next song")
                if last_emotion in last_played_index:
                    last_played_index[last_emotion] += 1
                else:
                    last_played_index[last_emotion] = 0
                current_song = play_song_for_emotion(last_emotion)

        if key == ord('p'):
            if last_emotion in last_played_index:
                last_played_index[last_emotion] -= 2
                print("[CMD] Previous song")
                current_song = play_song_for_emotion(last_emotion)

        if key == ord('s'):
            print("[CMD] Stop song")
            pygame.mixer.music.stop()
            current_song = None

        if key == ord('v'):
            volume = min(1.0, volume + 0.1)
            pygame.mixer.music.set_volume(volume)
            print(f"[VOL] {volume:.1f}")

        if key == ord('b'):
            volume = max(0.0, volume - 0.1)
            pygame.mixer.music.set_volume(volume)
            print(f"[VOL] {volume:.1f}")

        if key == ord('r'):
            print("[CMD] Reloading CSV...")
            emotion_map = load_music_map(CSV_PATH)

        if now - last_check >= CHECK_INTERVAL:
            last_check = now
            print("\n[CHECK] Analyzing face...")

            emotion = safe_analyze(frame)

            if emotion:
                print("[DETECTED]", emotion)
                last_emotion = emotion
                current_song = play_song_for_emotion(emotion)
                if current_song:
                    save_played_song(current_song, emotion)
            else:
                print("[INFO] Emotion not detected.")

    cam.release()
    cv2.destroyAllWindows()


# ------------------------------------------------------------
# RUN PROGRAM
# ------------------------------------------------------------
if __name__ == "__main__":
    start()
