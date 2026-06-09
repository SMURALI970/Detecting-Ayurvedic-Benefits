# Detecting Ayurvedic Benefits of Medicinal Plants

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

An AI-powered system that identifies Indian medicinal plants from images and displays their Ayurvedic benefits in real-time using CNN (MobileNetV2 transfer learning) and OpenCV.

---

## Demo

```
[ Webcam / Image ]  →  [ Plant Detection ]  →  [ Benefits Display ]

Place plant leaf in the box → CNN identifies it → Ayurvedic benefits appear on screen
```

---

## Supported Plants

| Plant | Botanical Name | Key Benefit |
|---|---|---|
| Tulsi | Ocimum tenuiflorum | Immunity booster, stress relief |
| Neem | Azadirachta indica | Antibacterial, skin diseases |
| Aloe Vera | Aloe barbadensis | Skin healing, digestion |
| Turmeric | Curcuma longa | Anti-inflammatory (curcumin) |
| Ashwagandha | Withania somnifera | Stress, testosterone, muscle |
| Amla | Phyllanthus emblica | Vitamin C, hair growth |
| Brahmi | Bacopa monnieri | Memory, cognitive function |
| Giloy | Tinospora cordifolia | Immunity, blood sugar |

---

## Project Structure

```
detecting-ayurvedic-benefits/
├── data/
│   └── dataset/             # Plant image folders (one folder per plant)
├── src/
│   ├── benefits_db.py       # Ayurvedic benefits database
│   ├── preprocess.py        # Image loading, normalization, train/test split
│   ├── train.py             # MobileNetV2 transfer learning model training
│   ├── evaluate.py          # Accuracy, confusion matrix, classification report
│   └── inference.py         # Real-time webcam + single image prediction
├── model/
│   └── plant_model.h5       # Saved trained model (generated after training)
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SMURALI970/Detecting-Ayurvedic-Benefits.git
cd Detecting-Ayurvedic-Benefits
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download a medicinal plant dataset (e.g., from Kaggle) and organize it as:

```
data/dataset/
  Tulsi/
    img001.jpg
    img002.jpg
  Neem/
    img001.jpg
  ...
```

### 4. Preprocess

```bash
python src/preprocess.py
```

### 5. Train

```bash
python src/train.py
```

### 6. Evaluate

```bash
python src/evaluate.py
```

### 7. Run real-time inference

```bash
# Webcam mode
python src/inference.py

# Single image mode
python src/inference.py --image path/to/plant.jpg
```

---

## Model Architecture

MobileNetV2 (pretrained on ImageNet) + custom classifier head:

```
MobileNetV2 base (frozen)
  └── GlobalAveragePooling2D
      └── Dropout (0.3)
          └── Dense (256, ReLU)
              └── Dropout (0.3)
                  └── Dense (N classes, Softmax)
```

- Optimizer: Adam
- Loss: Categorical Crossentropy
- Epochs: 25 (early stopping)

---

## Requirements

```
opencv-python
numpy
tensorflow
matplotlib
scikit-learn
seaborn
```

---

## License

MIT License
