# Handoff: Bangla sentiment classifier

Last updated: 25 December 2026. Deadline: 10 January 2027 (apply to Aultrus by 12 January, closes 15 January).

## Where things stand
- Phase 1 (set up and explore): built. The notebook run has not been confirmed.
- Phase 2 (clean the text): confirmed on Faysal's PC on 24 December (21 tests pass, same numbers as below). They have not said yet whether the 20 before-and-after examples look right.
- Phase 3 (simple model): confirmed on Faysal's PC on 24 December, with the same scores as below.
- Phase 4 (BanglaBERT): done. Faysal trained both models on Kaggle on 24 December. The scores are below.
- Phase 5: Faysal ran the final test once on 24 December. The scores and the 50 grouped mistakes are below. Faysal has not checked the groups yet.
- Phase 6 (web app): the app works on Faysal's PC with both models (25 December 2026), and the new 3-column design is built. Faysal has not run the new design yet. It is not online yet: the first Render deploy crashed at startup, and the fix is under "Hosting". Known weak point: "এই ড্রেস একদম ভালো লাগছে না।" should be negative, but BanglaBERT small says neutral (66%) and the simple model says positive (46%).
- Phases 7 and 8: not started.

## Faysal's PC
- Project folder: `D:\Projects\bangla-sentiment\bangla-sentiment`, with `.venv` on Python 3.14.2. New to PowerShell: start with the `cd` line and give one command at a time.
- To update: extract the new zip into `D:\Projects\bangla-sentiment` and replace files. `.venv`, `data` and `models` are not in the zip, so they stay.

## Working rules
- One phase at a time. Explain ideas simply. Give Windows and PowerShell steps click by click.
- Code is provided complete, with an explanation. Three interview questions end each phase, and the answers are checked.
- Report only scores from code that was actually run.
- The test set was used once, on 24 December. Do not change or choose a model because of its test score. `final_test.py` is the only script that scores it, and it refuses to run twice.
- Never put API keys or passwords in chat or in the repository.

## Decisions
- Dataset: SentNoB, using its official train, validation and test files.
- Labels: 0 = neutral, 1 = positive, 2 = negative. The data card says so, and the 50 sampled comments fit it.
- `data/` is not uploaded, because the data card states no licence.
- Main metric: macro-F1, because the labels are uneven.
- Kaggle is the main GPU, with Colab as backup. Assumed, not confirmed: notebooks on the PC run in VS Code.
- One cleaning function, `clean_text` in `src/clean_text.py`, used everywhere, including the web app later. Emojis and punctuation are kept.
- Punctuation gets spaces around it, because the dataset is already written that way and app users will not type that way.
- Two comments count as copies if their letters and digits match (`compare_key`): spacing, punctuation, emojis and ১০/10 are ignored.
- Test keeps all 1,586 rows. Copies are removed from validation if in test, and from train if in validation or test. Copies inside validation and test stay.
- Repeated training comments become one row with the majority label. If labels tie, the comment is dropped.
- Simple model: TF-IDF with logistic regression, chosen by validation macro-F1. It learns from train only, not train plus validation, so the comparison with BanglaBERT is fair.
- `score` in `src/score.py` measures every model, including BanglaBERT later.
- scikit-learn 1.10 replaced the logistic regression setting `C` with `alpha` (= 1/C), so the code needs 1.10 or newer.
- BanglaBERT: a plain PyTorch loop in `notebooks/02_banglabert.ipynb`, 5 epochs, batch size 16, maximum length 128. Learning rates tried: 2e-5 and 5e-5 for `banglabert`, 5e-5 and 1e-4 for `banglabert_small`. The epoch with the best validation macro-F1 is kept.
- The plan suggested 3 epochs. 5 are used because the best epoch is kept anyway, so extra ones only cost time.
- The file for Kaggle holds train and validation only, never test. The Kaggle dataset must stay private, because the data card states no licence.
- The model versions and the normalizer version are pinned in the notebook, so a later run uses the same ones.

## Data facts (from notebooks/01_explore.ipynb)
| | Train | Validation | Test |
|---|---|---|---|
| Comments | 12,575 | 1,567 | 1,586 |
| Negative | 4,548 (36.2%) | 590 (37.7%) | not looked at |
| Neutral | 2,894 (23.0%) | 354 (22.6%) | not looked at |
| Positive | 5,133 (40.8%) | 623 (39.8%) | not looked at |

- Training comment length in words: median 12, 99% at 47 or fewer, longest 93.
- Repeated rows inside train: 1,340. Repeated comments with more than one label: 118.
- Overlap between splits (exact copies, ignoring extra spaces): 351 validation comments are also in train, 362 test comments are also in train, and 54 test comments are also in validation.

## After cleaning (from results/cleaning_report.json)
| | Train | Validation | Test |
|---|---|---|---|
| Before | 12,575 | 1,567 | 1,586 |
| After | 9,898 | 1,497 | 1,586 |

- Copies found with the looser comparison: 438 test comments (28%) and 443 validation comments are also in train, and 70 test comments are also in validation. This is more than Phase 1 counted, because Phase 1 only matched exact text.
- Train: 902 rows dropped for being in validation or test. 144 comments had more than one label, and 126 of them were dropped because the labels tied.
- Train labels after cleaning: negative 3,355 (33.9%), neutral 2,363 (23.9%), positive 4,180 (42.2%).
- The official files contain no web links. The link rule is there for the web app.
- Known limit: a one-time check for almost identical comments (80% or more of 5-letter pieces shared) still found 4 test and 5 validation comments close to a training comment. They were left in.

## Model scores
Validation set, 1,497 comments. The test scores are in the next section. Full lists: `results/simple_model.json` and `results/banglabert.json`.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always "positive" | 0.4015 | 0.1910 |
| Best words only | 0.6480 | 0.6107 |
| Best characters only | 0.6533 | 0.6307 |
| Words + characters (chosen: alpha 3, balanced weights) | 0.6560 | 0.6309 |
| `banglabert_small` (learning rate 1e-4, epoch 2) | 0.6720 | 0.6506 |
| `banglabert` (learning rate 2e-5, epoch 3) | 0.7341 | 0.6997 |

Simple model:
- F1 per label for the chosen model: neutral 0.463, positive 0.721, negative 0.709.
- Macro-F1 on its own training data is 0.8603, so it memorises a lot.
- A one-time check that resampled the validation comments 1,000 times gave a 95% range of 0.607 to 0.654 for the chosen model. Its lead over characters only is noise. Its lead over words only is probably real, but small.
- Confidence is on the careful side: when it said 80% or more, it was right 99% of the time (184 comments); between 40% and 50%, it was right 51% of the time (447 comments).
- Mistakes seen in the surest wrong answers: neutral comments with an emotional word, complaints that mention food politely, comments that turn around halfway ("... কিন্তু ..."), and some labels that are debatable.

BanglaBERT:
- F1 per label (neutral, positive, negative): `banglabert` 0.508, 0.788, 0.804; `banglabert_small` 0.483, 0.741, 0.729.
- Resampling the validation comments 1,000 times gave these 95% ranges: `banglabert` 0.675 to 0.725, `banglabert_small` 0.625 to 0.675. `banglabert` beat both others in every resample. The lead of `banglabert_small` over the simple model (range -0.005 to 0.046) could be chance.
- That check does not cover training luck: every setting was run once, with seed 42.
- Overfitting is visible: for `banglabert` at 2e-5, the training loss kept falling (0.43, 0.29, 0.20) after epoch 3, while macro-F1 went from 0.699 to 0.678 and 0.668.
- Neutral is still the weak spot. It is the true or the predicted label in 79% of `banglabert`'s 398 mistakes.
- `banglabert` can be sure and wrong: 128 of its mistakes have 90% confidence or more, against 11 for `banglabert_small`. How often it is right at that confidence is not known yet, because the results file only lists mistakes.
- All three models get the same 212 validation comments wrong.
- After loading the saved `banglabert`, the score was 0.6997 instead of 0.6992 during training. That is one comment out of 1,497. Small rounding differences on the GPU are the likely cause, not checked. The table uses the score of the saved file.

## Test scores (final, run once on 24 December, 1,586 comments)
| Model | Accuracy | Macro-F1 | 95% range | ms per comment | MB |
|---|---|---|---|---|---|
| Always "positive" | 0.4124 | 0.1946 | | | |
| Simple model | 0.6406 | 0.6180 | 0.592 to 0.643 | 7.59 (PC) | 5.0 |
| `banglabert_small` | 0.6765 | 0.6521 | 0.626 to 0.676 | 11.9 (Kaggle CPU) | 56.0 |
| `banglabert` (main model) | 0.7144 | 0.6752 | 0.650 to 0.698 | 52.62 (Kaggle CPU) | 443.5 |

- `banglabert` scored lower than on validation (0.675 against 0.699), the simple model too (0.618 against 0.631). `banglabert_small` stayed the same (0.652 against 0.650).
- Test F1 per label (neutral, positive, negative): simple 0.457, 0.688, 0.710; `banglabert_small` 0.472, 0.764, 0.720; `banglabert` 0.466, 0.780, 0.779.
- Over 1,000 re-draws, `banglabert` beat the simple model every time and `banglabert_small` 97% of the time. `banglabert_small` beat the simple model 99.6% of the time (its lead: 0.010 to 0.059). On validation that lead could still have been chance.
- `banglabert` is overconfident: at 90% confidence or more it is right 83% of the time (985 comments, 168 mistakes). `banglabert_small`: 94% (209 comments). Simple model: 98% (60 comments).
- `banglabert` made 453 mistakes. Neutral is the true or predicted label in 78% of them. All three models get the same 265 comments wrong.
- Hybrids on validation: `banglabert` + simple 0.6943, `banglabert` + small 0.6854, all three 0.6926. None beat `banglabert` alone (0.6992), so none was tested.
- On the CPU the validation scores were 0.6992 and 0.6501, against 0.6997 and 0.6506 on the GPU in Phase 4.

## 50 mistakes of `banglabert` (random sample)
| Mistake type | Of 50 | Example | True label | Model said |
|---|---|---|---|---|
| The label itself is debatable | 12 | সাবাদীকে ধন্যবাদ জানাই , আপনারায় পারেন দেশটা কে রক্ষকা করতে | neutral | positive |
| The feeling is implied, with no feeling word | 11 | চিংড়ির মালাইকারি কই দেখলাম না তো | negative | neutral |
| A wish, demand or request | 10 | সবকিছুর পরিমানসহ দিলে অনেক ভাল হইতো | neutral | positive |
| A plain question or fact, read as a feeling | 8 | ভাই এইটা বম ভাজা না মরিচ চাটনি ? | neutral | negative |
| Teasing or a joke | 5 | আহারে নওশিন আপু না খেয়ে একদম শুকিয়ে গেছে | neutral | negative |
| Mixed feelings | 3 | ভাই শেষ কবে যে খাই ছিলাম আর মনে পড়ে না , বিদেশে কই পাব । মিছ ইউ বাংলাদেশ | positive | neutral |
| Unusual spelling | 1 | (offensive, left out) | negative | neutral |

- The grouping is a judgement call with one group per comment. The full list is `test_mistakes_50_grouped.csv`, kept outside the repository. Faysal should check it.
- On the debatable labels the model was very sure (median confidence 95%). On wishes and demands it was unsure (median 51%).

## Phase 4 facts
- The two models use the same word list. After the normalizer, the longest training comment is 104 tokens, so the limit of 128 cuts nothing.
- The word list covers this data well, including most emojis: only 36 of 9,898 training comments contain an unknown piece. The most common one is ✌.
- The run used one Tesla T4, torch 2.11.0 and transformers 5.20.2. An epoch took about 56 seconds for `banglabert` and 28 for `banglabert_small`.
- The trained models are in the Output of Faysal's Kaggle notebook version, in the folders `banglabert` and `banglabert_small`. Do not delete that version.

## Phase 5 design
- The test labels never go to Kaggle. Kaggle only predicts, and the scoring happens on the PC.
- The notebook stops if a model's validation macro-F1 is more than 0.01 away from its Phase 4 score, because then the wrong model was loaded.
- The main model is `banglabert`, chosen on validation. If a hybrid beats it on validation, the hybrid becomes the main model. This is fixed before the test scores are seen.
- The hybrid is a plain average. Three combinations are tried: `banglabert` with the simple model, with `banglabert_small`, and with both.
- The 50 mistakes are a random sample (seed 42), not the surest ones, so the group sizes say something about all mistakes.
- Speed is the median time for one comment on a CPU. The simple model is timed on the PC and BanglaBERT on Kaggle, so compare the speeds only roughly.
- The full lists are in `results/final_test.json` and `results/hybrid.json`, written by the scripts on the PC.

## Next steps
1. Faysal chooses: put the app online first, or improve the model on negation first.
2. If the model is improved, check it on validation and on a new set of negated comments. The test set is not used again.
3. Upload `simple_model.joblib` to the Hugging Face repo, put the startup fix on GitHub and deploy on Render again (Phase 6 is done when a friend can open the link).
4. Still open: checking the 50 mistake groups, and the interview questions.

## Phase 6 design
- Approved pictures: `phase6/design/web_app_v7_*.png` in the project files. After that, Faysal asked for one change without a new picture: both switches in the top bar share one shape (a pill with two halves).
- Faysal's own wording: the footer text, the input heading, and "Developed by Mahbub Hasan" linking to https://github.com/mahbub-hasan-connect. Bangla text is everyday Bangla with common English words. English text uses simple sentences.
- Models in the app: `banglabert_small` first, the simple model second. The full `banglabert` is only mentioned with its score.
- `banglabert_small` is converted to ONNX, so the app needs no PyTorch. It is not shrunk further, so its answers and test scores stay the same. The notebook checks this on the validation set.
- The conversion was tried on a model of the same shape with random weights, because the trained one is only on Kaggle. The outputs were the same before and after.
- The app used about 430 MB of memory with both models on Linux. Render's free plan has 512 MB, so it should fit, but there is little room.
- Hugging Face now asks for a paid plan for normal Gradio Spaces. Free accounts can only get Gradio Spaces on ZeroGPU, and some users report not being offered that. Render's free plan needs no card but sleeps after 15 idle minutes. Checked on 24 December 2026, so check again.
- `tokenizers` stays below version 1, because version 1 changed how it is used.
- The code follows `ruff` rules (`pyproject.toml`). GitHub runs the style check and the tests on every push (`.github/workflows/tests.yml`).
- `models/` is not uploaded to GitHub. The app downloads the model files from Hugging Face, see "Hosting".

- After the first run on Faysal's laptop, the page was too big at 100% zoom, so sizes were made smaller. Faysal's browser area is about 1277 x 557, a full HD laptop with Windows scaling at 150%. Check new layouts at that size. The approved pictures show the older, bigger sizes.

- REDESIGN, 25 December 2026: Faysal did not like the first look, sent their own 3-column picture and approved a cleaned version of it. Pictures: `phase6/redesign/your_design_final_book_1_*.png`. This replaces the v7 pictures. Agreed details: no line under the title, no outline, ring or shadow around the smiley (a plain circle with eyes and a mouth), no "Key takeaways", no donut chart, and an open book with Bangla letters under the examples.
- Faysal then ran it and found it too big and heavy at 100% zoom. On laptops (window under 760 high) `static/style.css` now uses smaller sizes, so the whole page fits without scrolling, checked from 1264 x 540 up. Colours are softer, and Negative is a muted rose. Phones and tablets still scroll.
- The comparison chart shows only test accuracy and macro-F1. Its bars start at 0. The confidence for one comment is never shown as an average.
- On phones the columns stack, and the book is hidden so the result comes sooner.

## Hosting
- Code: https://github.com/mahbub-hasan-connect/bangla-sentiment-analysis. Host: Render, start command `python app.py`.
- Models: https://huggingface.co/mahbub-hasan-connect/bangla_sentiment_classifier (public). On 25 December it held `model.onnx` and `tokenizer.json`, not in a folder. `simple_model.joblib` was not there yet.
- The first deploy (25 December) crashed because `models/` is not on GitHub and the app stopped when it found no model.
- The fix: the app downloads missing model files at startup (`MODEL_REPO` in `src/webapp/classifiers.py`), leaves out a model that fails, names it on the page, and keeps running even without any model. When `PORT` is set it listens on `0.0.0.0`.
- Hugging Face's faster transfer (Xet) is switched off in `app.py`, because it hung without an error in a test.
- Checked: 61 tests pass, the app starts with only the simple model and with no model, and `tokenizer.json` downloads. Not checked: the download of `model.onnx` (the test machine blocks Hugging Face's file storage), memory with both models after this change, and Render itself.
- The GitHub upload left out `.gitignore` and `.github/`, and included `__pycache__` folders. The fix brings `.gitignore` back.
- The Hugging Face repo is marked MIT, but BanglaBERT is CC BY-NC-SA 4.0 (non-commercial). The label should be corrected.

## Notes for later phases
- Always run the BanglaBERT normalizer after `clean_text` and before tokenizing, also in Phase 5 and in the web app.
- Scores here may be lower than published SentNoB scores, which may have been measured with the overlapping files. Say so in the README next to any comparison.

## Interview questions (not answered yet)
Phase 1:
1. Why use macro-F1 and not only accuracy on this dataset?
2. What is data leakage, and where did you find it here?
3. What are the train, validation and test sets each for?

Phase 2:
1. Why must the web app use the same cleaning function as training?
2. Why keep emojis and shorten "আহহহহহ" to "আহহ" instead of deleting them?
3. When a comment was in both train and test, why remove it from train and not from test?

Phase 3:
1. "Always guess positive" gets 40% accuracy. Why is its macro-F1 only 0.19?
2. How does TF-IDF turn a comment into numbers, and why did pieces of words beat whole words here?
3. Why were the settings chosen on the validation set and not on the test set?

Phase 4:
1. What does fine-tuning change inside BanglaBERT, and what was already there before we started?
2. What are the five things that happen for each batch in the training loop?
3. If the training loss keeps falling but validation macro-F1 drops, what is happening, and what does the notebook do about it?

Phase 5:
1. Why was each model scored on the test set only once, and why were the hybrids compared on validation?
2. BanglaBERT is right 83% of the time when it says 90% or more. What does that mean for the confidence shown in the web app?
3. Which model would you put online, and why?

Phase 6:
1. Why does the app call the same `clean_text` as training, and what would go wrong without it?
2. What is ONNX, and why was BanglaBERT small converted instead of installing PyTorch on the server?
3. Why does the page say how often the model was right at that confidence, instead of only showing "90%"?

## Open questions for Faysal
- PyTorch level, and hours available per day.
