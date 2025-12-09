"""
Emotion-based Song Recommender (Webcam + Facial Emotion Detection)


How it works:
1) Uses your webcam + FER (facial emotion recognition) to detect your dominant emotion.
2) Looks up matching songs in songs.csv by mood.
3) Prints 5 suggestions and (optionally) opens the first link in your browser.

Moods expected in songs.csv: angry, disgust, fear, happy, sad, surprise, neutral
You can edit songs.csv to add your own music.
"""

import cv2
import time
import random
import webbrowser
import pandas as pd
from fer import FER

# -------- Settings you can tweak --------
FRAME_SKIP = 2          # Process every Nth frame to save CPU
STABILIZE_WINDOW = 15   # How many recent predictions to consider
STABILIZE_MIN_COUNT = 8 # How many times the same emotion must appear in the window
CAMERA_INDEX = 0        # 0 is default webcam. Change if you have multiple cameras.
CSV_PATH = "songs.csv"  # Path to your song catalog
OPEN_LINK_AUTOMATICALLY = False  # If True, automatically open the first song link
# ----------------------------------------


def load_catalog(csv_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise SystemExit(f"Could not find {csv_path}. Make sure it is next to main.py.")
    required_cols = {"title", "artist", "mood", "url"}
    if not required_cols.issubset(df.columns.str.lower()):
        # Make a case-insensitive check and normalize column names
        lower_map = {c: c.lower() for c in df.columns}
        df.rename(columns=lower_map, inplace=True)
        if not required_cols.issubset(set(df.columns)):
            raise SystemExit(f"{csv_path} must have columns: title, artist, mood, url")
    # Normalize moods to lowercase and strip spaces
    df["mood"] = df["mood"].astype(str).str.strip().str.lower()
    return df


def pick_songs(df: pd.DataFrame, mood: str, k: int = 10):
    mood = mood.lower()
    subset = df[df["mood"] == mood]
    if subset.empty:
        return []
    if len(subset) <= k:
        return subset.sample(len(subset), random_state=random.randint(0, 10_000)).to_dict("records")
    return subset.sample(k, random_state=random.randint(0, 10_000)).to_dict("records")


def draw_label(frame, text, x, y):
    """Draws a filled label for readability."""
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - h - 10), (x + w + 10, y + baseline), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def detect_emotion_live(duration: int = 7, min_confidence: float = 0.5) -> str:
    """
    Opens webcam and collects predictions for `duration` seconds.
    Uses weighted voting (by confidence) to pick the dominant emotion.
    Ignores predictions below `min_confidence`.
    """
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Could not access the webcam. Try a different CAMERA_INDEX or grant camera permission.")

    detector = FER(mtcnn=True)
    frame_idx = 0
    start_time = time.time()

    print(f"Starting camera for {duration} seconds. Press 'q' to quit early.")

    # store (emotion, confidence)
    predictions = []

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_idx += 1
        if frame_idx % FRAME_SKIP != 0:
            cv2.imshow("Emotion Detector (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            results = detector.detect_emotions(rgb)
        except Exception:
            results = []

        if results:
            for r in results:
                (x, y, w, h) = r["box"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                emotions = r["emotions"]
                emotion = max(emotions, key=emotions.get)
                score = emotions[emotion]

                # Only save reliable predictions
                if score >= min_confidence:
                    predictions.append((emotion, score))

                draw_label(frame, f"{emotion} ({score:.2f})", x, y - 10)

        else:
            h, w, _ = frame.shape
            cv2.rectangle(frame, (w//4, h//4), (3*w//4, 3*h//4), (0, 0, 255), 2)
            draw_label(frame, "No face detected", 10, 40)

        # Countdown overlay
        elapsed = int(time.time() - start_time)
        remaining = max(0, duration - elapsed)
        draw_label(frame, f"⏳ {remaining}s left", 10, 30)

        cv2.imshow("Emotion Detector (press q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if elapsed >= duration:
            break

    cap.release()
    cv2.destroyAllWindows()

    if not predictions:
        raise SystemExit("No reliable emotions detected. Try better lighting and face the camera.")

    # Weighted voting by confidence
    scores = {}
    for emo, conf in predictions:
        scores[emo] = scores.get(emo, 0) + conf

    stabilized_emotion = max(scores, key=scores.get)
    return stabilized_emotion

      

    cap.release()
    cv2.destroyAllWindows()

    if not stabilized_emotion:
        raise SystemExit("No stable emotion detected. Try better lighting and face the camera.")
    return stabilized_emotion



def main():
    df = load_catalog(CSV_PATH)
    print("🚀 Emotion-based Song Recommender")
    print("Tips: Face the camera, use good lighting. Press 'q' to quit.\n")

    mood = detect_emotion_live()
    print(f"\n✅ Detected mood: {mood}\n")

    suggestions = pick_songs(df, mood, k=5)
    if not suggestions:
        print(f"⚠️ No songs found for mood '{mood}'. Add some rows to songs.csv.")
        return

    print("🎵 Your recommendations:")
    for i, row in enumerate(suggestions, start=1):
        title = str(row.get('title', 'Unknown'))
        artist = str(row.get('artist', '')).strip()
        url = str(row.get('url', '')).strip()
        by = f" — {artist}" if artist else ""
        print(f"{i}. {title}{by}")
        if i == 1 and url:
            print(f"   Link: {url}")

    # Optionally open the first link
    first_url = str(suggestions[0].get('url', '')).strip()
    if first_url:
        if OPEN_LINK_AUTOMATICALLY:
            webbrowser.open(first_url)
        else:
            choice = input("\nOpen the first link in your browser? [Y/n]: ").strip().lower()
            if choice in ("", "y", "yes"):
                webbrowser.open(first_url)

    print("\nDone. Edit songs.csv to customize your library!")

if __name__ == "__main__":
    main()
