# Named Entity Recognition on the GUM corpus

A BiLSTM sequence tagger that labels every token of English text with its entity type (person, place, organisation, time and so on), trained on the Georgetown University Multilayer corpus. The project also explores what the corpus talks about with topic modelling.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-09A3D5?style=flat-square&logo=spacy&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154F5B?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

---

## Results

Token-level evaluation on the test set (49,950 tokens).

| Metric | Score |
|---|---:|
| Accuracy | 0.89 |
| Weighted F1 | 0.90 |
| Macro F1 | 0.54 |

The gap between weighted and macro F1 is the story of this dataset: the `O` (no entity) class covers most tokens and is tagged almost perfectly (F1 0.97), while rare classes such as `quantity` and `event` stay below 0.30. Frequent entity types do best: `place`, `person`, `substance` and `plant` reach F1 around 0.60.

<p float="left">
  <img src="https://user-images.githubusercontent.com/103529789/209486618-6ae1d7a5-fd6f-44a9-99c1-e163efd7f4f8.png" width="420"/>
</p>

---

## Data

[GUM](https://github.com/nluninja/nlp_datasets/tree/main/GUM) is a corpus of English texts from twelve written and spoken genres, built for the LING-367 Computational Corpus Linguistics course at Georgetown University.

| | |
|---|---|
| Training tokens | 44,111 |
| Test tokens | 18,236 |
| Input | token (string) |
| Target | `ner_tag`, 23 classes in IOB format (e.g. `B-person`, `I-place`, `O`) |

---

## Approach

1. **Exploratory analysis** of tag frequencies and sentence lengths.

   <p float="left">
     <img src="https://user-images.githubusercontent.com/103529789/209395989-6935edaa-2b24-4890-9b4e-d6d18122496e.png" width="350"/>
     <img src="https://user-images.githubusercontent.com/103529789/209487644-a24931a1-34de-428b-b83b-2834137adab3.png" height="315" width="450"/>
   </p>

2. **Topic modelling** with Latent Dirichlet Allocation (LDA) and Non-negative Matrix Factorization (NMF), to see which themes the sentences cover.

   <img src="https://user-images.githubusercontent.com/103529789/209487263-7ebc8005-9600-436c-bea3-7f81f446df13.png" width="350"/>

3. **Sequence labelling** with a bidirectional LSTM in Keras: an embedding layer (optionally initialised with GloVe vectors), dropout, a BiLSTM that returns the full sequence and a softmax over the tags for every token. Sentences are padded to a common length.

4. **Evaluation** with accuracy, precision, recall and F1 per class.

---

## Project structure

```
Named-Entity-Recognition/
├── NLP_Project.ipynb        # Full analysis: EDA, topic modelling, BiLSTM, evaluation
├── Functions/
│   ├── importing.py         # Reads the CoNLL files into sentences and tags
│   ├── preprocessing.py     # Tokenisation, padding, label encoding
│   ├── model.py             # BiLSTM definition
│   ├── plot.py              # Training curves
│   └── bilstm_model.keras   # Trained model
└── data/
    ├── gum-train.conll
    └── gum-test.conll
```

---

## Getting started

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook NLP_Project.ipynb
```

The trained model is saved in `Functions/bilstm_model.keras`, so you can load it and skip training.
