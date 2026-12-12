<p align="center">
    <img width="600" src="frequencyprint_logo_github.png" alt="FrequencyPrint logo: a microphone drawn as a fingerprint, next to the FrequencyPrint wordmark" />
</p>

<p align="center">
    <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=fff" /></a>
    <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=fff" /></a>
    <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=fff" /></a>
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-4CBB17?style=for-the-badge" /></a>
</p>

<p align="center">
    <a href="https://youtu.be/N6JO_qRjtS8">Demo Video</a> ·
    <a href="https://aparcode.github.io/frequency-print/">Web UI (static frontend)</a> ·
    <a href="https://www.rit.edu/imagine/exhibits/interactive-computer-zoo">Imagine RIT 2026 Exhibit</a> ·
    <a href="https://aparcode.github.io/aparfolio/">Portfolio</a>
</p>

# FrequencyPrint

FrequencyPrint is an audio classifier that predicts whether an uploaded music clip is real or AI-generated. I built it as my individual Computer Science capstone at RIT from January to May 2026, and I presented it at Imagine RIT 2026 as part of the Interactive Computer Zoo exhibit.

The project compares three spectrogram-based deep learning models trained in PyTorch (SimpleCNN, ResNet18 and ResNet34), and it uses a FastAPI backend so you can run predictions through a simple web UI.

The biggest thing I learned from this project is that a great benchmark score doesn't always mean a model works in the real world. My models scored almost perfectly on my first dataset, but they fell apart on realistic AI vocal covers. So I redesigned the evaluation around real songs and their AI covers, where the best reported accuracy was 61.5% (ResNet34), with weak F1 and ROC-AUC below 0.5. You can read the full story in [Research Findings](#research-findings).

> [!IMPORTANT]
> FrequencyPrint is a research prototype, not a reliable deepfake detector. The score it shows is not a calibrated probability. See [Limitations](#limitations) for more details.

## Contents

- [In Action](#in-action)
- [Tech Stack](#tech-stack)
- [How It Works](#how-it-works)
- [Research Findings](#research-findings)
- [Limitations](#limitations)
- [Installation](#installation)
- [How to Use](#how-to-use)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Author](#author)
- [Acknowledgments and Data Licenses](#acknowledgments-and-data-licenses)
- [License](#license)

## In Action

<p align="center">
    <img width="1000" src="screenshot.png" alt="FrequencyPrint web interface: an uploaded MP3 with an audio preview on the left, and a prediction panel on the right showing REAL, a 48.09% score, threshold 0.48 and checkpoint best_ckpt.pth" />
</p>

Here's an earlier run of the web app. The "Confidence" value is the model's score for the REAL class (48.09%). Since it meets the checkpoint's decision threshold of 0.48, the clip gets labeled REAL. For a full walkthrough, check out the [demo video](https://youtu.be/N6JO_qRjtS8).

## Tech Stack

- **Machine Learning:** PyTorch, Torchvision, Torchaudio, scikit-learn, NumPy, Pandas
- **Audio Processing:** Librosa, SoundFile, ffmpeg (optional fallback)
- **Backend:** Python, FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript
- **Visualization and Reporting:** Matplotlib, TensorBoard, TQDM

## How It Works

### Training and Evaluation (offline)

```mermaid
flowchart LR
    D["Audio folders<br/>data/fake, data/real"] --> M["Manifest and split<br/>group-aware or<br/>generator holdout"]
    M --> T["train.py<br/>SimpleCNN, ResNet18,<br/>ResNet34"]
    T --> C[("best_ckpt.pth<br/>weights + validation<br/>threshold")]
    C --> E["evaluate.py<br/>accuracy, F1, ROC-AUC"]
```

### Inference (web app)

```mermaid
flowchart LR
    U["Browser upload<br/>index.html, main.js"] -->|"POST /predict"| A["app.py<br/>FastAPI"]
    K[("best_ckpt.pth<br/>MODEL_CHECKPOINT")] -.->|"loaded at startup"| A
    A --> P["Mono, 32 kHz,<br/>10 s window"]
    P --> F["Mel spectrogram<br/>128 bands, dB,<br/>224 x 224 x 3"]
    F --> N["CNN"]
    N --> R{"P(real) at or<br/>above threshold?"}
    R -->|"yes: REAL<br/>no: FAKE"| J["JSON response<br/>label, prob_real,<br/>threshold"]
```

### Turning Audio into Images (`datasets.py`)

* **Loading** - Each file is loaded with Librosa as mono audio at 32 kHz. If Librosa can't read a file, ffmpeg is used as a backup.
* **Clipping** - Every clip becomes one 10-second window. The window is taken from the middle for evaluation and inference, and from a random spot during training. Shorter clips are padded with silence.
* **Spectrograms** - The window is turned into a 128-band mel spectrogram in decibels, standardized, resized to 224 × 224 and copied into three channels so it works with standard image CNNs.
* **Augmentation** - During training, random frequency and time bands are masked out (SpecAugment-style).

### The Models (`models.py`)

* **SimpleCNN** - A small baseline with two convolution and pooling layers followed by three fully connected layers.
* **ResNet18 and ResNet34** - Torchvision ResNets with a two-class output layer, trained from scratch (`pretrained=False`).

### Training (`train.py`)

* **Manifest** - Clips in `data/fake` are labeled 0 and clips in `data/real` are labeled 1. The script checks that every file exists and that both classes are present, and it can scan for audio files that won't decode.
* **Splits** - The data is split 60/20/20 into train, validation and test. The default `group` mode keeps clips with the same `track_id` together, and `generator_holdout` saves one AI generator family for testing.
* **Training Loop** - Each model trains for 20 epochs with Adam (learning rate 0.001), class-weighted cross-entropy and a step learning-rate schedule. Everything is logged to TensorBoard.
* **Checkpoints** - The epoch with the best validation F1 is saved, along with the decision threshold that gave the best F1 on the validation set.

### The Web App (`app.py`, `index.html`, `main.js`)

`app.py` loads one checkpoint when the server starts. When you upload a file, it goes through the same preprocessing used in evaluation, and the server sends back the label, `prob_real`, the threshold and the checkpoint info. The browser lets you preview your file before sending it to `/predict`.

## Research Findings

All of the numbers below come from my final capstone report (p. 5, Tables 1–2). They haven't been independently reproduced for this README, and the datasets and checkpoints aren't included in this repository.

### Experiment 1: Initial Benchmark (FakeMusicCaps + FMA)

For my first experiment, I trained and tested the models on fully AI-generated music from [FakeMusicCaps](https://arxiv.org/abs/2409.10684) and real music from the [Free Music Archive (FMA)](https://github.com/mdeff/fma).

| Model | Accuracy | F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| SimpleCNN | 1.000 | 1.000 | 1.000 |
| ResNet18 | 1.000 | 1.000 | 1.000 |
| ResNet34 | 0.999 | 0.999 | 1.000 |

These results looked great, but they didn't hold up. When I tried the models on AI vocal covers, which mix real-sounding instruments with AI-generated vocals, the AI covers were classified as real.

My best explanation is **dataset mismatch**. Fully generated songs and FMA recordings differ in a lot of ways, like production, instruments and generator artifacts, so the models could tell the two datasets apart without learning anything that carries over to AI covers. Scores this perfect also made me worried about **overfitting**. My report points to mismatch and overfitting, but it doesn't prove a specific leakage cause.

### Experiment 2: Redesigned Real/AI-Cover Evaluation

To test the case that actually matters, I put together smaller, hand-built datasets of real songs and their AI covers, compared their spectrograms, and then retrained and evaluated all three models.

| Model | Accuracy | F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| SimpleCNN | 0.538 | 0.400 | 0.472 |
| ResNet18 | 0.462 | 0.364 | 0.444 |
| ResNet34 | 0.615 | 0.286 | 0.444 |

Here are the final training and validation losses on the redesigned data:

| Model | Training Loss | Validation Loss |
| --- | ---: | ---: |
| SimpleCNN | 0.685 | 0.691 |
| ResNet18 | 0.584 | 0.710 |
| ResNet34 | 0.685 | 0.727 |

What these results tell me:

* **The models don't generalize well** - ROC-AUC is below 0.5 for all three models, so their scores rank real songs and AI covers no better than chance.
* **Accuracy alone can be misleading** - ResNet34 has the highest accuracy (0.615) but also the lowest F1 (0.286).
* **The models didn't learn much that transfers** - Validation losses of 0.691–0.727 are close to 0.693 (ln 2), which is what you'd get from a model that always guesses 50/50. ResNet18's gap between training loss (0.584) and validation loss (0.710) also points to overfitting.
* **The two experiments can't be compared directly** - They use different datasets, so 61.5% isn't an improvement on the same test set, and it isn't a production accuracy number.

Even though the numbers are lower, I think the redesigned evaluation is the more honest one. It tests the situation a real detector would actually face, and it shows that spectrogram CNNs trained this way aren't there yet. The group-aware and generator-holdout split options in this repository are there to support more experiments like this, although my report doesn't confirm that every current option was used in the final runs.

## Limitations

* **Not a reliable detector** - Results on realistic AI covers are close to or below chance, so please don't use FrequencyPrint to decide whether real-world audio is authentic.
* **The score isn't calibrated** - The "Confidence" shown in the web app is the model's softmax score for REAL (`prob_real`), and it's shown for both REAL and FAKE predictions. It isn't a calibrated certainty.
* **Not independently reproduced** - The metrics come from my capstone report. The datasets, trained checkpoints and training logs aren't in this repository.
* **Small redesigned dataset** - The real/AI-cover evaluation used a smaller, hand-built dataset, so I can't say how the models would do on other generators or genres.
* **No loudness normalization yet** - The loudness normalization helpers in `preprocess.py` are empty placeholders. Right now, the pipeline standardizes each spectrogram instead.
* **The static web UI needs a backend** - GitHub Pages only hosts the frontend. Predictions need a FastAPI server running somewhere else, and I'm not currently hosting one for this project.
* **One window per prediction** - Each prediction only looks at a single 10-second window from the middle of the file.

## Installation

You'll need Python 3.10 or newer. I validated the setup with Python 3.13 on Linux (CPU only). [ffmpeg](https://ffmpeg.org/) is optional, and it's only used as a backup decoder for formats Librosa can't read.

First, clone this repository using this command:

```bash
git clone https://github.com/AparCode/frequency-print.git
cd frequency-print
```

Then, create a virtual environment and activate it:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
```

Finally, install the dependencies:

```bash
pip install -r requirements.txt
```

The versions in `requirements.txt` were validated on December 12, 2026. If you want to train on a GPU, install the matching `torch`, `torchvision` and `torchaudio` build from [pytorch.org](https://pytorch.org/get-started/locally/) first, then install the rest.

### Data and Checkpoints (not included)

The audio datasets and trained checkpoints aren't included in this repository. They're large, and the audio is covered by third-party licenses.

| Item | Expected Location | Notes |
| --- | --- | --- |
| AI-generated audio | `data/fake/` | `.wav` or `.mp3`, searched recursively. For FakeMusicCaps, keep the `FakeMusicCaps/<generator>/` folder names, since they fill in the `generator_family` column used by `--split_mode generator_holdout` |
| Real audio | `data/real/` | `.wav` or `.mp3`, searched recursively |
| Checkpoints from training | `checkpoints/<model>/<model>_<timestamp>/best_ckpt.pth` | Created by `train.py` |
| Checkpoint for the web app | `MODEL_CHECKPOINT`, or a default path in `app.py` | The defaults are `checkpoints/current_ckpt/<model>_<timestamp>/best_ckpt.pth` for specific April 2026 runs; set `MODEL_CHECKPOINT` for any other file |

An inference checkpoint is a PyTorch dictionary with `model_state_dict`, `model_name` (`simplecnn`, `resnet18` or `resnet34`), `num_classes` and `decision_threshold`. `train.py` saves checkpoints in this format automatically.

## How to Use

### Run The Web App

Start the server with your checkpoint:

```bash
MODEL_CHECKPOINT=path/to/best_ckpt.pth uvicorn app:app --host 127.0.0.1 --port 8000
```

On Windows, set `$env:MODEL_CHECKPOINT` and run `.\start_server.ps1`. The script uses your active conda environment, a local `venv/` or `.venv/` folder, or `python` on your `PATH`. Then, open <http://127.0.0.1:8000> in your browser.

The server won't start without a checkpoint. If it can't find one, startup stops with a `FileNotFoundError` asking you to set `MODEL_CHECKPOINT`.

| Endpoint | What It Does |
| --- | --- |
| `GET /` | Returns the web app |
| `GET /health` | Shows the model, device, checkpoint and threshold once the model is loaded |
| `GET /api/meta` | Shows the upload field name, accepted file types and label map |
| `POST /predict` | Takes a file upload in the `audio` field and returns `label`, `prob_real`, `confidence` (same value as `prob_real`), `threshold`, `model` and `checkpoint` |

If you want to use the static GitHub Pages frontend with a backend hosted somewhere else, open the page with `?api=https://your-backend.example.com`. The frontend saves this address in local storage as `FP_API_BASE`, so you only need to add it once. You can set the backend's allowed origins with `CORS_ALLOW_ORIGINS` (comma-separated, default `*`).

### Train a Model

To train a model, use this command:

```bash
python train.py --model resnet34
```

Some of the training parameters that can be used are:

| Option | What It Does |
| --- | --- |
| `--model simplecnn\|resnet18\|resnet34` | Picks the model (default `simplecnn`) |
| `--split_mode group\|generator_holdout` | Uses a group-aware split (default) or holds out one AI generator family |
| `--holdout_generator NAME` | Chooses which generator family to hold out (defaults to the largest) |
| `--batch_size`, `--num_workers` | Controls data loading (defaults are 16 and half of your CPU cores) |
| `--pin_memory`, `--no_pin_memory` | Turns pinned-memory transfers on or off (on by default with CUDA) |
| `--no_audio_scan`, `--audio_scan_limit N` | Skips or limits the audio decode check before training |

Training logs are saved to `logs/fit/`, and you can view them with `tensorboard --logdir logs/fit`.

### Evaluate a Checkpoint

To evaluate a checkpoint, use this command:

```bash
python evaluate.py --model_path checkpoints/resnet34/<run>/best_ckpt.pth
```

Some useful options are `--inspect` to print the checkpoint's metadata and parameter names, `--param model.conv1.weight` to look at one tensor, and `--save_specs --specs_dir eval_artifacts` to save spectrogram images grouped into true and false positives and negatives.

### Other Scripts

* **`scan_bad_audio.py`** - Scans your audio folders for files that fail to decode, and can save them to a CSV.
* **`checkpoint_diagnostics.py`** - Recreates the training split, checks the per-class test counts, and prints accuracy, balanced accuracy, macro F1, ROC-AUC, a confusion matrix and a majority-class baseline for one or more checkpoints.
* **`youtube_infer.py`** - Runs checkpoints on a local folder of audio snippets (`youtube_snippets/` by default) and saves the predictions to a CSV. It doesn't download any audio. Pass `--checkpoints` yourself, since its default paths don't match the current checkpoint layout.

## Testing

To run the tests, install the test dependencies and run pytest:

```bash
pip install -r requirements-dev.txt
pytest
```

The smoke tests in `tests/test_smoke.py` run in a few seconds on a CPU. They use synthetic sine tones and randomly initialized models, so they don't download any pretrained weights, datasets or copyrighted audio. They check that:

- all three models produce the right output shape
- the dataset turns an audio file into a 3 × 224 × 224 model input
- the manifest gets the right labels and FakeMusicCaps generator info
- the validation threshold search works
- the API starts with a checkpoint and answers `/health`, `/api/meta`, `/` and `/predict` consistently with its threshold
- the server refuses to start without a checkpoint

The tests don't measure model accuracy.

## Project Structure

```text
frequency-print/
├── app.py                     # FastAPI inference server and static file routes
├── datasets.py                # Audio decoding, 10 s windowing, mel spectrogram features
├── models.py                  # SimpleCNN, ResNet18 and ResNet34 definitions
├── preprocess.py              # Manifest building and audio loading helpers
├── train.py                   # Training loop, splits, threshold selection, checkpoints
├── evaluate.py                # Checkpoint evaluation and inspection
├── checkpoint_diagnostics.py  # Split and per-class diagnostics for checkpoints
├── scan_bad_audio.py          # Preflight scan for undecodable audio
├── youtube_infer.py           # Batch inference over a folder of local snippets
├── index.html, main.js, style.css  # Browser interface
├── start_server.ps1           # Windows convenience launcher
├── tests/test_smoke.py        # CPU smoke tests with synthetic audio
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # Test dependencies
├── pytest.ini
├── frequencyprint_logo.png, frequencyprint_logo_github.png, favicon-*.png, favicon.ico
├── screenshot.png
└── LICENSE
```

## Author

**Aparnaa Senthilnathan** - I designed, built and evaluated FrequencyPrint on my own as my RIT Computer Science capstone (January–May 2026).

[Portfolio](https://aparcode.github.io/aparfolio/) · [GitHub](https://github.com/AparCode)

## Acknowledgments and Data Licenses

None of the datasets or music below are included in this repository. If you want to reproduce the experiments, you'll need to get them from their sources and follow their terms.

* **FakeMusicCaps** (Comanducci, Bestagini and Tubaro, Politecnico di Milano) - [paper](https://arxiv.org/abs/2409.10684), [dataset](https://zenodo.org/records/13732524), licensed under CC BY-NC 4.0.
* **FMA: A Dataset for Music Analysis** (Defferrard et al.) - [repository](https://github.com/mdeff/fma). The metadata is licensed under CC BY 4.0, and each audio track is under the license its artist chose.
* **Songs and AI covers** used in the redesigned evaluation and in demos belong to their rights holders and are not redistributed here.
* FrequencyPrint is built with [PyTorch](https://pytorch.org/), [Torchvision](https://pytorch.org/vision/), [Librosa](https://librosa.org/), [FastAPI](https://fastapi.tiangolo.com/) and [scikit-learn](https://scikit-learn.org/), each under its own license.

## License

The source code and documentation in this repository are released under the [MIT License](LICENSE).

The MIT License doesn't cover third-party datasets, music, audio recordings, AI-generated covers or model checkpoints. None of these are included here, and they stay under their owners' terms.
