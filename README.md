# Bangla sentiment classifier

Labels a Bangla comment as positive, negative or neutral. It compares a simple Scikit-learn model with two fine-tuned BanglaBERT models, all scored once on the test set, and has a web app in English and Bangla. 

## Live demo

https://bangla-sentiment-analysis-i5ks.onrender.com/

## Data

[SentNoB](https://aclanthology.org/2021.findings-emnlp.278) (Islam et al., 2021), downloaded from its [data card](https://huggingface.co/datasets/sustcsenlp/bn_sentiment_noisy_dataset). The card states no licence, so the files are not stored in this repository. The comments are real social media text and some are offensive.

## Cleaning

`src/clean_text.py` holds one function, `clean_text`, meant for training, testing and the web app alike. It removes links, invisible characters and extra spaces, shortens long runs of a letter or emoji to two, and unifies different ways of typing the same Bangla letter. Emojis and punctuation stay, because they carry feeling.

The official splits share comments: 438 of the 1,586 test comments (28%) also appear in the training file once spacing, punctuation, emojis and digit style are ignored. `src/prepare_data.py` removes those copies from training, so the test stays fair.

| | Train | Validation | Test |
|---|---|---|---|
| Official files | 12,575 | 1,567 | 1,586 |
| After cleaning | 9,898 | 1,497 | 1,586 |

## Simple model

`src/train_simple.py` turns each comment into TF-IDF numbers and trains logistic regression on them. It tries 24 settings and keeps the one with the best macro-F1 on the validation set.

Validation scores (the test set is saved for the final comparison):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always guess "positive", the most common label | 0.402 | 0.191 |
| Best with words only | 0.648 | 0.611 |
| Best with pieces of words (2 to 5 characters) only | 0.653 | 0.631 |
| **Both together (chosen)** | **0.656** | **0.631** |

The settings were chosen on these same validation comments, so the scores may be slightly optimistic. Pieces of words help because Bangla words change their endings and social media spelling varies. Adding whole words on top makes almost no difference.

Neutral is the hardest label (F1 0.46, against 0.72 for positive and 0.71 for negative):

![Confusion matrix of the simple model on the validation set](results/simple_model_confusion.png)

All scores are in `results/simple_model.json`.

## BanglaBERT

`notebooks/02_banglabert.ipynb` fine-tunes [`banglabert`](https://huggingface.co/csebuetnlp/banglabert) and the smaller [`banglabert_small`](https://huggingface.co/csebuetnlp/banglabert_small) with a plain PyTorch training loop. It tries two learning rates for each, scores the model after every epoch and keeps the version with the best macro-F1 on the validation set.

Validation scores (the test set is saved for the final comparison):

| Model | Parameters | Accuracy | Macro-F1 | Neutral F1 | Positive F1 | Negative F1 |
|---|---|---|---|---|---|---|
| Simple model | – | 0.656 | 0.631 | 0.463 | 0.721 | 0.709 |
| `banglabert_small` | 13.7M | 0.672 | 0.651 | 0.483 | 0.741 | 0.729 |
| **`banglabert`** | 110.6M | **0.734** | **0.700** | 0.508 | 0.788 | 0.804 |

BanglaBERT is clearly ahead. The small version's lead over the simple model is small enough to be chance. Each setting was trained once, with one random seed, and the best epoch was chosen on these same comments, so the scores may be slightly optimistic.

Neutral stays the hardest label: BanglaBERT finds 48% of the neutral comments, against 80% of the positive and 82% of the negative ones.

![Confusion matrix of BanglaBERT on the validation set](results/banglabert_confusion.png)

The score of every epoch is in `results/banglabert.json`.

It needs a GPU, for example a free Kaggle notebook:
1. Run `src\make_kaggle_zip.py` and upload `data\bangla-sentiment-kaggle.zip` to Kaggle as a **private** dataset. The test set is not in it.
2. Import the notebook, add the dataset as an input, choose the GPU and turn the internet on.
3. Choose **Save Version**, then **Save & Run All**.

BanglaBERT and its text normalizer are licensed for non-commercial research only (CC BY-NC-SA 4.0).

## Final test

Each finished model is scored on the test set once, in two steps:
1. `notebooks/03_predict.ipynb` runs on Kaggle without a GPU. It saves the confidence of both BanglaBERT models for every validation and test comment, and measures their speed and size. The uploaded file (made by `src/make_test_zip.py`) has the test comments without their labels, so nothing can be scored there.
2. `src/final_test.py` runs on your own PC, compares all models with the true labels and picks 50 random mistakes to read. It refuses to run a second time.

`src/try_hybrid.py` is optional and runs between the two. It averages the confidence of several models, and the best average joins the final test only if it beats BanglaBERT alone on the validation set.

Test scores (1,586 comments):

| Model | Accuracy | Macro-F1 | 95% range | Time per comment | Size |
|---|---|---|---|---|---|
| Always guess "positive" | 0.412 | 0.195 | – | – | – |
| Simple model | 0.641 | 0.618 | 0.592 to 0.643 | 7.6 ms | 5 MB |
| `banglabert_small` | 0.677 | 0.652 | 0.626 to 0.676 | 11.9 ms | 56 MB |
| **`banglabert`** | **0.714** | **0.675** | 0.650 to 0.698 | 52.6 ms | 444 MB |

The range comes from re-drawing the test comments 1,000 times, and does not cover training luck. The simple model was timed on a home PC and the BanglaBERT models on a Kaggle CPU, so compare the times only roughly.

BanglaBERT beats the simple model in all 1,000 re-draws and `banglabert_small` in 97% of them. The small version keeps most of the score at an eighth of the size.

Neutral is the hardest label for every model. BanglaBERT finds 43% of the neutral comments, against 78% of the positive and 82% of the negative ones:

![Confusion matrix of BanglaBERT on the test set](results/final_test_confusion.png)

BanglaBERT is also too sure of itself. When its confidence was 90% or more, it was right 83% of the time. In the same range `banglabert_small` was right 94% of the time and the simple model 98%, but they are that sure far less often (209 and 60 comments, against 985).

No hybrid was used: the best one scored 0.694 on validation, against 0.699 for `banglabert` alone.

### What it gets wrong

BanglaBERT made 453 mistakes. These are 50 of them, picked at random and put in one group each. The grouping is a judgement call, and with only 50 comments the counts are rough.

| Mistake type | Of 50 | Example | True label | Model said |
|---|---|---|---|---|
| The label itself is debatable | 12 | সাবাদীকে ধন্যবাদ জানাই , আপনারায় পারেন দেশটা কে রক্ষকা করতে | neutral | positive |
| The feeling is implied, with no feeling word | 11 | চিংড়ির মালাইকারি কই দেখলাম না তো | negative | neutral |
| A wish, demand or request | 10 | সবকিছুর পরিমানসহ দিলে অনেক ভাল হইতো | neutral | positive |
| A plain question or fact, read as a feeling | 8 | ভাই এইটা বম ভাজা না মরিচ চাটনি ? | neutral | negative |
| Teasing or a joke | 5 | আহারে নওশিন আপু না খেয়ে একদম শুকিয়ে গেছে | neutral | negative |
| Mixed feelings | 3 | ভাই শেষ কবে যে খাই ছিলাম আর মনে পড়ে না , বিদেশে কই পাব । মিছ ইউ বাংলাদেশ | positive | neutral |
| Unusual spelling | 1 | (offensive, left out) | negative | neutral |

In 78% of all its mistakes, neutral is either the true label or the predicted one. All scores are in `results/final_test.json`.

## Web app

`app.py` starts a Gradio page: type a Bangla comment and see the label, the confidence in each label, what the other model says and how both models did on the test set. It has an English and Bangla switch and a light and dark theme.

- It runs `banglabert_small` and the simple model. The full `banglabert` scores higher but is eight times bigger, so it is left out.
- `banglabert_small` runs in the ONNX format, without PyTorch. `notebooks/04_export.ipynb` converts it on Kaggle and stops if the answers change or the validation score moves.
- All models here are too sure or too careful in their own way. So the page also says how often the model was right on the test set at that level of confidence, and warns when the confidence is below 60%.
- Every comment goes through the same `clean_text` as in training. Comments without Bangla letters are not predicted.

| File | What it does |
|---|---|
| `src/webapp/classifiers.py` | loads the models behind one shared interface |
| `src/webapp/scores.py` | reads the test scores from `results/final_test.json` |
| `src/webapp/texts.py` | every sentence on the page, in both languages |
| `src/webapp/render.py` | builds the HTML of the result and the comparison |
| `src/webapp/page.py` | the layout, and what each button does |
| `src/webapp/static/` | styles, the switches, icons, the book drawing and the font |

The trained models are not in this repository. At the start, the app downloads the files that are not in `models/` from the Hugging Face repo named in `MODEL_REPO` (`src/webapp/classifiers.py`):

| File on Hugging Face | Place on disk | Made by |
|---|---|---|
| `model.onnx`, `tokenizer.json` | `models/banglabert_small/` | `notebooks/04_export.ipynb` |
| `simple_model.joblib` | `models/` | `src/train_simple.py` |

A model that cannot be loaded is left out, and the page and the log say so. The app keeps running even without any model.

To host it on Render, use the build command `pip install -r requirements-app.txt` and the start command `python app.py`. Render sets `PORT`, and the app then listens on `0.0.0.0`.

To start only the app, `requirements-app.txt` is enough. The page font is [Hind Siliguri](https://fonts.google.com/specimen/Hind+Siliguri) (SIL Open Font License, see `src/webapp/static/fonts/OFL.txt`).

## Run it (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\load_data.py
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe src\prepare_data.py
.venv\Scripts\python.exe src\train_simple.py
.venv\Scripts\python.exe src\make_kaggle_zip.py
.venv\Scripts\python.exe src\make_test_zip.py
.venv\Scripts\python.exe src\try_hybrid.py
.venv\Scripts\python.exe src\final_test.py
.venv\Scripts\python.exe app.py
```

Then open http://127.0.0.1:7860 for the app. `try_hybrid.py` and `final_test.py` need `data\phase5_predictions.zip`, which is the output of `notebooks/03_predict.ipynb`.

Code style is checked with `.venv\Scripts\python.exe -m ruff check .`, and GitHub runs the style check and the tests on every push.

To see the exploration, open `notebooks/01_explore.ipynb` in VS Code, choose the `.venv` kernel and click **Run All**.
