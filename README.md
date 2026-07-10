<p align="center">
    <img width="600" height="300" src="frequencyprint_logo_github.png" alt="FrequencyPrint logo" />
</p>

<div align="center">
    <a href="https://www.python.org/" target="_blank" rel="noreferrer">
        <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=fff" />
    </a>
    <a href="https://fastapi.tiangolo.com/" target="_blank" rel="noreferrer">
        <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=fff" />
    </a>
    <a href="https://pytorch.org/" target="_blank" rel="noreferrer">
        <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=fff" />
    </a>
    <a href="https://numpy.org/" target="_blank" rel="noreferrer">
        <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=fff" />
    </a>
    <a href="https://pandas.pydata.org/" target="_blank" rel="noreferrer">
        <img alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=fff" />
    </a>
    <a href="https://html.spec.whatwg.org/" target="_blank" rel="noreferrer">
        <img alt="HTML5" src="https://img.shields.io/badge/HTML5-E34C26?style=for-the-badge&logo=html5&logoColor=fff" />
    </a>
    <a href="https://www.w3.org/Style/CSS/" target="_blank" rel="noreferrer">
        <img alt="CSS3" src="https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=fff" />
    </a>
    <a href="https://developer.mozilla.org/en-US/docs/Web/JavaScript/" target="_blank" rel="noreferrer">
        <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=000" />
    </a>
</div>

# FrequencyPrint

FrequencyPrint is a browser-based audio classifier that predicts whether an uploaded clip is real or AI-generated. The project uses spectrogram-based deep learning models trained in PyTorch, as well as a FastAPI backend for inference through a simple web UI.

## In Action
<p align="center">
    <img width="1400" height="460" src="screenshot.png" alt="FrequencyPrint" />
</p>

## Tech Stack

- Backend: Python, FastAPI, Uvicorn
- Machine Learning: PyTorch, Torchaudio, Torchvision, NumPy, Pandas, scikit-learn, Librosa, SoundFile
- Frontend: HTML, CSS, JavaScript
- Visualization and reporting: Matplotlib, TensorBoard, TQDM

## Project Functionality

- Upload an audio file in the browser.
- Play the clip locally before submitting it.
- Send the file to the FastAPI backend for prediction.
- Return a real/fake label with confidence for the real class.

## Project Layout

```text
voice-mood-music-recommender/
│
├── backend/                 # FastAPI backend
│   └── main.py
│
├── frontend/                # React frontend
│
├── data/
│   ├── archive/             # RAVDESS dataset goes here
│   ├── dataset.csv          # Spotify tracks dataset
│   └── README.md
│
├── models/                  # Saved model artifacts
│
├── notebooks/               # Jupyter notebooks
│   ├── 01_feature_extraction.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_svm.ipynb
│   ├── 04_random_forest.ipynb
│   ├── 05_svm2.0.ipynb
│   ├── 06_music_recommendation.ipynb
│   ├── 07_cnn.ipynb
│   ├── RF_recommendationSystem_01.ipynb
│   ├── RF_recommendationSystem_02.ipynb
│   └── music_recommend.py
│
├── src/                     # Reusable scripts
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

This project expects a working PyTorch environment with audio support. If you are setting up a fresh machine, it is often easiest to create a virtual environment or Conda environment first.

## Run The Web App

1. Make sure a checkpoint exists under one of the default paths in `app.py`, or set `MODEL_CHECKPOINT` to the path of a `.pth` file.
2. Start the server:

```powershell
.\start_server.ps1
```

or run Uvicorn directly:

```bash
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

3. Open `http://127.0.0.1:8000` in your browser.

### Model Selection

`app.py` loads the first checkpoint it finds from these default locations unless `MODEL_CHECKPOINT` is set:

- `checkpoints/current_ckpt/simplecnn_20260426_002627/best_ckpt.pth`
- `checkpoints/current_ckpt/resnet18_20260425_133316/best_ckpt.pth`
- `checkpoints/current_ckpt/resnet34_20260426_002730/best_ckpt.pth`

The backend returns the predicted label, the confidence score for the real class, the threshold used for classification, and the checkpoint metadata.

## Training

To train a model, this command was used:

```bash
python train.py --model simplecnn
```

Some of the train parameters that can be used are:

- `--model simplecnn|resnet18|resnet34`
- `--batch_size`
- `--num_workers`
- `--pin_memory` or `--no_pin_memory`
- `--no_audio_scan`
- `--audio_scan_limit N`
- `--split_mode group|generator_holdout`
- `--holdout_generator NAME`

By default, the training pipeline expects audio organized in local `data/fake` and `data/real` directories. If your data lives elsewhere, update the paths used by the preprocessing step in `train.py`.

## Evaluation

To evaluate a checkpoint:

```bash
python evaluate.py --model_path checkpoints/current_ckpt/simplecnn_20260426_002627/best_ckpt.pth
```

Some parameters:

- `--inspect` to print checkpoint metadata and parameter keys.
- `--param model.conv1.weight` to inspect one tensor.
- `--save_specs` to export spectrogram images grouped by TP, TN, FP, and FN.
- `--specs_dir eval_artifacts` to choose the export folder.

## Using the API

- `GET /` returns the web app.
- `GET /health` reports whether the model is loaded and which checkpoint is active.
- `POST /predict` accepts a form upload field named `audio` and returns a JSON prediction.

## GitHub Pages Deployment Notes

GitHub Pages hosts static files only, so your FastAPI server must run separately (for example on Render, Railway, Azure, or a VM).

- The frontend now uses relative asset paths so CSS and JS load correctly on project pages.
- If your backend is on another origin, open the page with an `api` query parameter:
    - `https://<your-user>.github.io/<your-repo>/?api=https://<your-backend-domain>`
- The frontend stores this API URL in local storage (`FP_API_BASE`) so you do not need to add it every time.
- Backend CORS is controlled by `CORS_ALLOW_ORIGINS` (comma-separated list), defaulting to `*`.

## Other Notes

- Real class predictions are treated as the positive class in the current server logic.
- The confidence value in the UI is the model's probability for the real class.
- If you replace checkpoints, make sure the model architecture matches the checkpoint metadata.
