import os
import cv2
import mediapipe as mp

RAW_DATASET_PATH = 'data/asl_alphabet_train'
PROCESSED_PATH = "processed_dataset"
IMG_SIZE = 64
PADDING = 30

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

os.makedirs(PROCESSED_PATH, exist_ok=True)

for class_name in sorted(os.listdir(RAW_DATASET_PATH)):
    class_path = os.path.join(RAW_DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    save_class_path = os.path.join(PROCESSED_PATH, class_name)
    os.makedirs(save_class_path, exist_ok=True)

    count = 0

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        h, w, _ = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if not result.multi_hand_landmarks:
            continue

        hand = result.multi_hand_landmarks[0]

        x_coords = [lm.x for lm in hand.landmark]
        y_coords = [lm.y for lm in hand.landmark]

        x_min = int(min(x_coords) * w) - PADDING
        y_min = int(min(y_coords) * h) - PADDING
        x_max = int(max(x_coords) * w) + PADDING
        y_max = int(max(y_coords) * h) + PADDING

        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)

        cropped = img[y_min:y_max, x_min:x_max]

        if cropped.size == 0:
            continue

        cropped = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE))

        save_path = os.path.join(save_class_path, f"{count}.jpg")
        cv2.imwrite(save_path, cropped)

        count += 1

    print(f"{class_name}: {count} images saved")

hands.close()
print("Done preprocessing.")