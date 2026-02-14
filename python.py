import cv2
from deepface import DeepFace
import pygame
import pandas as pd

# Load your music database (this is an example dataframe for illustration)
music_data = pd.DataFrame({
    "emotion": ["happy", "sad", "angry", "surprised", "neutral"],
    "song": [
        "happy_song.mp3",  # Happy song
        "sad_song.mp3",    # Sad song
        "angry_song.mp3",  # Angry song
        "surprised_song.mp3",  # Surprised song
        "neutral_song.mp3"  # Neutral song
    ]
})

# Function to get emotion from an image using DeepFace
def get_emotion_from_image(image_path):
    result = DeepFace.analyze(image_path, actions=['emotion'])
    dominant_emotion = result[0]['dominant_emotion']
    return dominant_emotion

# Function to recommend song based on emotion
def recommend_song(emotion):
    try:
        song = music_data[music_data['emotion'] == emotion]['song'].values[0]
        print(f"Playing {song} based on your {emotion} emotion.")
        pygame.mixer.init()
        pygame.mixer.music.load(song)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():  # Wait until the song finishes
            continue
    except IndexError:
        print("No music found for this emotion.")
    
# Function to capture image from webcam and get emotion
def get_emotion_from_webcam():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect face and analyze emotion
        emotion = get_emotion_from_image(frame)
        
        # Display emotion on the webcam frame
        cv2.putText(frame, f'Emotion: {emotion}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow('Webcam Emotion Recognition', frame)
        
        # Wait for the user to press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Recommend music based on the detected emotion
        recommend_song(emotion)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Starting webcam...")
    get_emotion_from_webcam()