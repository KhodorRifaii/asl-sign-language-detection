# Sign Language Detection System

A real-time American Sign Language (ASL) alphabet recognizer: a convolutional model trained on the ASL alphabet image dataset, with preprocessing and a notebook that runs the full pipeline.

Full write-up: https://www.academia.edu/167593082/Sign_Language_Detection_System

## Contents

- `preprocess_dataset.py`: resizes and organises the raw ASL alphabet images into `processed_dataset/`, one folder per label.
- `SIGN.ipynb`: trains and evaluates the model and shows the results.
- `labels.json`: the class labels.

## Setup

```bash
pip install tensorflow numpy pillow matplotlib scikit-learn
```

Download the ASL alphabet training images (for example from Kaggle) and extract them to `data/asl_alphabet_train/`. Then:

```bash
python preprocess_dataset.py
jupyter notebook SIGN.ipynb
```

The dataset and the trained model are not included in this repository.

## License

MIT. See [LICENSE](LICENSE).
