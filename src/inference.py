"""
inference.py
------------
Real-time medicinal plant recognition via webcam or image file.
Detected plant name + Ayurvedic benefits are displayed on screen.

Usage:
  python src/inference.py                  # webcam mode
  python src/inference.py --image path.jpg # single image mode
"""

import os
import sys
import cv2
import numpy as np
import argparse
from tensorflow.keras.models import load_model

# Add src to path for benefits_db import
sys.path.insert(0, os.path.dirname(__file__))
from benefits_db import get_benefits

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'plant_model.h5')
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
IMG_SIZE   = 128
CONFIDENCE_THRESHOLD = 0.60
ROI_TOP, ROI_LEFT, ROI_BOTTOM, ROI_RIGHT = 50, 50, 370, 370
# ─────────────────────────────────────────────────────────────────────────────


def preprocess_frame(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return (img / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 3).astype('float32')


def draw_benefits(frame, plant_name, confidence, benefits_data):
    """Draw plant name + benefits panel on the right side of the frame."""
    h, w = frame.shape[:2]
    panel_x = ROI_RIGHT + 20

    # Plant name
    cv2.putText(frame, f"{plant_name}", (panel_x, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (panel_x, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 1)

    if benefits_data:
        cv2.putText(frame, benefits_data.get('botanical_name', ''),
                    (panel_x, 135), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (180, 180, 180), 1)

        cv2.putText(frame, "Ayurvedic Benefits:", (panel_x, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 1)

        benefits = benefits_data.get('benefits', [])
        for i, benefit in enumerate(benefits[:5]):  # show top 5
            # Wrap long text
            words = benefit.split()
            line, lines = '', []
            for word in words:
                if len(line + word) < 35:
                    line += word + ' '
                else:
                    lines.append(line.strip())
                    line = word + ' '
            lines.append(line.strip())

            y_pos = 200 + i * 50
            for j, l in enumerate(lines[:2]):
                cv2.putText(frame, f"{'• ' if j==0 else '  '}{l}",
                            (panel_x, y_pos + j * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        parts = benefits_data.get('parts_used', '')
        cv2.putText(frame, f"Parts used: {parts}",
                    (panel_x, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 255, 150), 1)


def run_webcam(model, class_names):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    print("Webcam started. Place plant in the green box. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (900, 500))

        roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
        tensor = preprocess_frame(roi)

        preds      = model.predict(tensor, verbose=0)[0]
        confidence = float(np.max(preds))
        pred_idx   = int(np.argmax(preds))
        pred_name  = class_names[pred_idx]

        color = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 140, 255)
        cv2.rectangle(frame, (ROI_LEFT, ROI_TOP),
                      (ROI_RIGHT, ROI_BOTTOM), color, 2)
        cv2.putText(frame, "Place plant leaf here",
                    (ROI_LEFT, ROI_TOP - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if confidence >= CONFIDENCE_THRESHOLD:
            benefits = get_benefits(pred_name)
            draw_benefits(frame, pred_name, confidence, benefits)
        else:
            cv2.putText(frame, "Scanning...",
                        (ROI_RIGHT + 20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

        cv2.putText(frame, "Q = quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.imshow("Ayurvedic Plant Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image(model, class_names, image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Cannot read image at {image_path}")
        return

    frame   = cv2.resize(frame, (900, 500))
    roi     = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    tensor  = preprocess_frame(roi)

    preds      = model.predict(tensor, verbose=0)[0]
    confidence = float(np.max(preds))
    pred_name  = class_names[int(np.argmax(preds))]

    print(f"\nPrediction : {pred_name}")
    print(f"Confidence : {confidence*100:.2f}%")

    if confidence >= CONFIDENCE_THRESHOLD:
        benefits = get_benefits(pred_name)
        print(f"Botanical  : {benefits.get('botanical_name', 'N/A')}")
        print("Benefits   :")
        for b in benefits.get('benefits', []):
            print(f"  • {b}")
        draw_benefits(frame, pred_name, confidence, benefits)
    else:
        print("Low confidence — plant not clearly identified.")

    cv2.imshow("Prediction", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default=None,
                        help='Path to image file (omit for webcam mode)')
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}. Run train.py first.")
        return

    model       = load_model(MODEL_PATH)
    class_names = np.load(os.path.join(DATA_DIR, 'class_names.npy'))

    if args.image:
        run_image(model, class_names, args.image)
    else:
        run_webcam(model, class_names)


if __name__ == '__main__':
    main()
