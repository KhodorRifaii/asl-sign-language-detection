<div align="center">

# Sign Language Detection System

**Real-time American Sign Language (ASL) alphabet recognition from a webcam.**

A convolutional neural network trained on the ASL alphabet image dataset, with a MediaPipe hand tracker for the live webcam demo.

[Full write-up (academia.edu)](https://www.academia.edu/167593082/Sign_Language_Detection_System) · [MIT License](LICENSE)

</div>

---

## What it does

- Recognises the 26 letters of the ASL alphabet, plus `space` and `del`, from a live webcam.
- Tracks the hand with MediaPipe, crops it, and classifies the crop with a small CNN.
- Shows a prediction only when the model is at least 70% confident, and smooths predictions over the last 15 frames.

## Results

Test accuracy on the held-out split of the dataset: **99.1%** (2,547 images), after 3 training epochs with early stopping.

| Item | Value |
|---|---|
| Classes | 28 (A–Z, `space`, `del`) |
| Images | 63,672 (64 × 64 RGB) |
| Split | 50,937 train · 10,188 validation · 2,547 test |
| Model | 3 convolution blocks with batch normalisation and max pooling, dense 256 with dropout 0.4 |
| Training | Adam, categorical cross-entropy, data augmentation, early stopping on validation loss |

**Limitation:** this accuracy comes from images in the same dataset. Live webcam accuracy depends on lighting, background and hand position, and this repository does not measure it.

## Repository contents

| File | What it is |
|---|---|
| `preprocess_dataset.py` | Resizes and organises the raw ASL images into `processed_dataset/`, one folder per class. |
| `SIGN.ipynb` | Trains and evaluates the model, saves `sign_model.keras` and `labels.json`, and runs the webcam demo. |
| `labels.json` | Class labels written by the training cell. |
| `sign_model.keras` | The trained model (5 MB), so the webcam demo runs without training. |

## Getting started

1. **Install the requirements.** Python 3 and:

   ```bash
   pip install tensorflow numpy opencv-python mediapipe pillow matplotlib scikit-learn
   ```

2. **Get the dataset.** Download the ASL alphabet training images (for example from Kaggle) and extract them to `data/asl_alphabet_train/`.

3. **Preprocess.**

   ```bash
   python preprocess_dataset.py
   ```

4. **Train and try the webcam.** Open the notebook and run it top to bottom:

   ```bash
   jupyter notebook SIGN.ipynb
   ```

   Training saves `sign_model.keras` and `labels.json`. The webcam cell loads them and opens your camera. Press `q` to quit. To try the demo without training, skip the training cells and run only the webcam cell.

The dataset and the processed images are not included. The trained model `sign_model.keras` is included, so you can run the webcam demo straight away; the notebook will overwrite it if you retrain.

## How it works

1. **Hand detection.** MediaPipe Hands finds the hand and its bounding box.
2. **Crop and resize.** The hand region is padded by 10 pixels and resized to 64 × 64.
3. **Classify.** The CNN returns a probability for each of the 28 classes.
4. **Decide.** A prediction is shown when its confidence is at least 70%, and the most common label over recent frames is displayed.

## Limitations and next steps

- Trained for only 3 epochs; longer training and more augmentation may improve results.
- The model uses static letters. Signs that involve movement (such as J and Z) are hard to capture from single frames.
- No measured live accuracy yet. A test with several people, backgrounds and lighting would show how well it generalises.

## License

MIT. See [LICENSE](LICENSE).
