# Arabic Customer Reviews Sentiment Analysis

Three-class sentiment classification (positive / neutral / negative) of Arabic customer reviews. I compared a classical TF-IDF baseline against a fine-tuned Arabic BERT (MARBERT), analysed where the models fail, and shipped a demo app.

- Model on Hugging Face: [abobaker-zahran/arabic-reviews-sentiment-marbert](https://huggingface.co/abobaker-zahran/arabic-reviews-sentiment-marbert)

- Live demo: [arabic-reviews-sentiment.streamlit.app](https://arabic-reviews-sentiment.streamlit.app)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abobaker-zahran/arabic-reviews-sentiment/blob/main/02_train_marbert.ipynb)

## Results
All models were evaluated on the same stratified held-out test set (7,801 reviews).

| Model | Accuracy | Macro-F1 | Neutral F1 |
|---|---|---|---|
| TF-IDF (words) + Logistic Regression | 0.801 | 0.641 | 0.242 |
| TF-IDF (words + chars) + Logistic Regression | n/a | 0.649 | 0.246 |
| TF-IDF (words + chars) + Linear SVM | n/a | 0.625 | n/a |
| **MARBERT (fine-tuned)** | **0.827** | **0.663** | 0.258 |

MARBERT per-class F1: negative 0.846, neutral 0.258, positive 0.886. Accuracy alone is misleading here because the neutral class is only about 5% of the data, so I report macro-F1. These are single runs, so differences of about 0.01 may be within noise.

## Data
- Source: [Arabic Company Reviews](https://www.kaggle.com/datasets/fahdseddik/arabic-company-reviews) by Fahd Seddik on Kaggle (CC BY-SA 4.0). The data is not included in this repo.
- 40,046 reviews, 39,003 after removing 1 empty and 1,042 duplicate texts.
- Class balance: positive 59.4%, negative 35.7%, neutral 4.9%.
- Mostly short texts (median 5 words). About 82% of the reviews are about one company (talabat), followed by swvl and telecom_egypt.
- Dialects are mixed (Egyptian, Levantine, Gulf), so this is general Arabic customer-review sentiment, not Egyptian-specific.

## Method
1. **EDA and cleaning:** dropped empty and duplicate texts, checked length and class balance, split 80/20 stratified (`random_state=42`).
2. **Baseline:** Arabic normalisation (diacritics, elongation, alef/ya/ta marbuta variants, repeated letters, punctuation), TF-IDF word and character n-grams, class-weighted Logistic Regression and Linear SVM.
3. **MARBERT:** fine-tuned on raw text (max length 64, 3 epochs, learning rate 2e-5, batch size 32, class-weighted loss, best epoch selected by validation macro-F1) on a Colab T4 GPU.
4. **Error analysis** on the test set.

To reproduce, run `01_eda.ipynb` locally to produce `clean_reviews.csv`, upload it to Colab, and run `02_train_marbert.ipynb` on a T4 GPU.

## Why Colab and Hugging Face
- **Training on Colab:** my laptop has limited memory (about 8 GB RAM), which is not enough to fine-tune a 163M-parameter model like MARBERT. I trained it on a free Colab T4 GPU instead, which took about 10 minutes.
- **Model on Hugging Face, not GitHub:** the fine-tuned model is about 650 MB, while GitHub rejects files larger than 100 MB. The weights are hosted on [Hugging Face](https://huggingface.co/abobaker-zahran/arabic-reviews-sentiment-marbert), and the demo app downloads them from there at startup. GitHub holds only the code.
- The TF-IDF baselines are small and were trained locally.

## Error analysis
- **The neutral class is the bottleneck.** Of 380 neutral reviews MARBERT found 141, but 574 non-neutral reviews were also predicted neutral. Class weighting raised neutral recall at the cost of precision.
- **Neutral labels are inconsistent.** Neutral reviews are mostly questions and feature requests rather than opinions, and many "errors" are mixed praise-plus-request, emoji-only or comparison reviews where the model's prediction is arguably reasonable. About 0.26 F1 is probably close to what these labels allow.
- **Per company (macro-F1):** talabat 0.672 (6,408 reviews), swvl 0.624 (868), telecom_egypt 0.587 (362). Smaller companies have few samples, so these are indicative only.

## Limitations
- Single train/test split and single run per model.
- The corpus is dominated by one delivery app, so results may not transfer to other domains.
- MARBERT does not declare a license on Hugging Face; the fine-tuned model is shared for demonstration purposes.

## Project structure
| File | Purpose |
|---|---|
| 01_eda.ipynb | EDA, cleaning, TF-IDF baselines |
| 02_train_marbert.ipynb | MARBERT fine-tuning (Colab GPU) |
| app/app.py | Streamlit demo (loads the model from Hugging Face) |

## Run locally
    pip install -r app/requirements.txt
    streamlit run app/app.py

## Author
**Abobaker Emad Abd Elaziz**
- GitHub: [abobaker-zahran](https://github.com/abobaker-zahran)
- LinkedIn: [Abobaker Zahran](https://www.linkedin.com/in/abobaker-zahran-0a7844371/)
- Email: abobakerzahran@gmail.com