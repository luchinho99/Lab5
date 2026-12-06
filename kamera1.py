import argparse
from pathlib import Path

import mediapipe as mp


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rozpoznaje gesty dłoni na zapisanym zdjęciu JPG lub PNG."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default="photo.jpg",
        help="ścieżka do zdjęcia (domyślnie: photo.jpg)",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        parser.error("obsługiwane formaty zdjęć to JPG i PNG")
    if not image_path.is_file():
        parser.error(f"nie znaleziono pliku: {image_path}")

    model_path = Path(__file__).resolve().with_name("hand_landmarker.task")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        image = mp.Image.create_from_file(str(image_path))
        result = landmarker.detect(image)

    print(f"Analizowane zdjęcie: {image_path}")
    if not result.hand_landmarks:
        print("Nie wykryto dłoni.")
        return

    hand = result.hand_landmarks[0]
    index_up = hand[8].y < hand[6].y
    middle_up = hand[12].y < hand[10].y
    ring_up = hand[16].y < hand[14].y
    pinky_up = hand[20].y < hand[18].y

    print(f"1. Palec wskazujący wyprostowany: {'TAK' if index_up else 'NIE'}")
    print(f"2. Palec środkowy wyprostowany: {'TAK' if middle_up else 'NIE'}")
    print("3. Gest kciuka:")

    other_fingers_folded = not (index_up or middle_up or ring_up or pinky_up)
    if other_fingers_folded and hand[4].y < hand[3].y:
        print("   OK - kciuk skierowany w górę.")
    elif other_fingers_folded and hand[4].y > hand[3].y:
        print("   NIE OK - kciuk skierowany w dół.")
    else:
        print("   Nie rozpoznano gestu kciuka w górę ani w dół.")


if __name__ == "__main__":
    main()
