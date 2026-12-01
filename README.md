# IMDb Sentiment Classification

A comparative NLP project investigating whether pretrained word embeddings and a recurrent neural network improve binary movie-review sentiment classification over a traditional statistical baseline.

Developed for CM3060 Natural Language Processing coursework. The experiment uses the Stanford IMDb Large Movie Review Dataset and compares predictive performance, computational cost and classification errors.

## Results at a glance

![Comparison of reported classification metrics](reported_results/model_comparison.png)

| Metric | TF-IDF + Logistic Regression | GloVe + BiLSTM |
|---|---:|---:|
| Accuracy | **88.59%** | 85.88% |
| Precision | **88.44%** | 87.34% |
| Recall | **88.78%** | 83.91% |
| F1-score | **88.61%** | 85.59% |
| ROC-AUC | **95.50%** | 93.75% |
| Model training time | **0.36 s** | 280.33 s |
| Test prediction time | **0.02 s** | 13.70 s |

These values are transcribed from the original report's detailed notebook output (section 5.6), not a fresh execution. The BiLSTM F1 is rounded from 0.855930. The timings are hardware-dependent; model fitting times exclude feature preparation and embedding loading. The statistical baseline performed better in this experiment, not necessarily on every sentiment dataset.

## Methodology

- 25,000 labelled training and 25,000 labelled test reviews, balanced between positive and negative classes. Unlabelled reviews are not used.
- Statistical pipeline: lowercase, HTML removal, alphabetic filtering, stopword removal and lemmatisation; TF-IDF unigrams and bigrams (up to 30,000 features); Logistic Regression.
- Neural pipeline: lighter text cleaning preserving sequence information; training-only tokeniser, up to 30,000 words, sequences padded/truncated to 300 tokens; frozen 100-dimensional GloVe embeddings, bidirectional LSTM (64 units per direction), dropout and dense layers with sigmoid output.
- Neural training: Adam, binary cross-entropy, batch size 32, up to 10 epochs, 20% validation split and early stopping on validation loss.
- Evaluation: held-out test metrics, confusion matrices, learning curves, timing comparison and false-positive/false-negative inspection.

## Repository structure

```text
sentiment_classification.ipynb   # Complete experiment
requirements.txt                 # Suggested Python dependencies
reported_results/                # Historical metrics and derived chart
README.md
.gitignore
```

## Dataset download (required)

The raw IMDb dataset is **not included** in this repository due to its size. Download the original archive directly from Stanford:

- [Dataset information and citation](https://ai.stanford.edu/~amaas/data/sentiment/)
- [Download aclImdb_v1.tar.gz](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz)

Create a folder named `data` in the repository root and save the archive there without renaming it:

```text
IMDb-Sentiment-Classification/
├── data/
│   └── aclImdb_v1.tar.gz
├── sentiment_classification.ipynb
├── requirements.txt
├── reported_results/
└── README.md
```

The notebook extracts the archive into `data/aclImdb/` when needed. Both the archive and extracted files are excluded from Git by `.gitignore`. Do not upload the `data/` folder through GitHub's web interface either.

## Run locally

Use Python 3.10 (64-bit). The suggested dependency versions are for a compatible environment, not a recovered lockfile from the original experiment. Full training has not been rerun for this portfolio package.

```bash
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`. macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

1. Create a `data` folder in the repository root and place `aclImdb_v1.tar.gz` inside it. Download it from the [official IMDb dataset page](https://ai.stanford.edu/~amaas/data/sentiment/). The notebook extracts the trusted archive locally. Use a current patched Python 3.10 release supporting tar extraction filters.
2. The notebook downloads the [GloVe 6B archive](https://nlp.stanford.edu/projects/glove/) if needed, or place `glove.6B.100d.txt` in `data/` manually. Internet access, substantial disk space and memory are needed for GloVe and NLTK resources.
3. Run `python -m notebook` from the repository root. Open `sentiment_classification.ipynb`, select the environment and run all cells in order. Neural training can take considerably longer on CPU.
4. Generated figures and metrics appear in `figures/` and `results/`. The historical results remain separate in `reported_results/`.

## Limitations and future work

The experiment covers one English-language binary sentiment benchmark. Stopword removal may discard negation, and truncation may remove useful context. The neural validation split is not explicitly stratified; an explicit shuffled, stratified validation split and repeated seeded trials would strengthen the comparison. The different preprocessing pipelines and model settings also mean the results compare complete pipelines, not architecture alone. Future work could investigate negation-aware preprocessing, hyperparameter tuning, trainable embeddings and transformer-based classifiers on additional datasets.

## Sources

- Maas et al. (2011), [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/).
- Pennington, Socher and Manning (2014), [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/).
- Original dataset and embeddings remain with their respective providers; neither is bundled. No trained model is included.
