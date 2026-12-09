# NLP & Text Cheat Sheet

> From cleaning raw text to TF-IDF models, embeddings and pretrained transformers.

---

## Setup

```python
import re
import numpy as np
import pandas as pd

reviews = pd.DataFrame({
    "text": [
        "Absolutely loved it! Battery lasts all day.",
        "Terrible. Stopped working after a week.",
        "Great value for the price, would buy again",
        "Worst purchase ever, support never replied",
        "Good screen but the battery is weak",
        "Amazing camera and super fast delivery!!",
        "Not worth the money. Very disappointed.",
        "Decent phone, nothing special, works fine",
        "Excellent build quality, I love the design",
        "Broke in two days, total waste of money",
        "Fast, smooth and the battery is great",
        "Awful experience, the screen cracked instantly",
    ] * 10,
    "label": [1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0] * 10,     # 1 = positive
})
```

---

## Which Approach?

| Situation | Start with |
|-----------|-----------|
| Classification, a few thousand labelled examples or fewer | TF-IDF + logistic regression (fast, strong baseline) |
| Semantic search, clustering, deduplication | Sentence embeddings + cosine similarity |
| Classification where wording varies a lot, enough labels | Fine-tune a small transformer (DistilBERT, MiniLM) |
| No labels at all | Zero-shot classification or an LLM prompt |
| Names, places, organisations | Named entity recognition (spaCy, transformers) |
| Themes in a large collection | Topic models (NMF, LDA) or embedding clustering |

---

## Cleaning Text

```python
def clean(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)    # URLs
    text = re.sub(r"<[^>]+>", " ", text)                  # HTML tags
    text = re.sub(r"[^a-z0-9\s']", " ", text)             # punctuation and symbols
    return re.sub(r"\s+", " ", text).strip()

reviews["clean"] = reviews["text"].map(clean)
reviews["clean"].head(3).tolist()
```

How much to clean depends on the model. TF-IDF benefits from it. Transformers want the raw text, because casing, punctuation and emojis carry meaning they know how to use.

---

## Tokens, Stop Words & Stemming

```python
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

tokens = re.findall(r"[a-z']+", "the battery isn't great but the screen is")
[t for t in tokens if t not in ENGLISH_STOP_WORDS]       # ['battery', "isn't", 'great', 'screen']
```

Careful: stop-word lists usually contain "not" and "no", which flip sentiment.

<!-- norun -->
```python
# pip install nltk spacy && python -m spacy download en_core_web_sm
from nltk.stem import PorterStemmer
PorterStemmer().stem("running")            # 'run'  (crude suffix chopping)

import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is opening a new office in Bengaluru next March.")
[(t.text, t.lemma_, t.pos_) for t in doc]  # tokens, lemmas (proper base words), parts of speech
[(e.text, e.label_) for e in doc.ents]      # [('Apple', 'ORG'), ('Bengaluru', 'GPE'), ('next March', 'DATE')]
```

---

## Bag of Words & TF-IDF

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

cv = CountVectorizer(ngram_range=(1, 2), min_df=2)
counts = cv.fit_transform(reviews["clean"])       # sparse (n_docs, n_terms)
cv.get_feature_names_out()[:8]

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),       # words and word pairs ("not worth")
    min_df=2,                 # ignore terms in fewer than 2 documents
    max_df=0.9,               # ignore terms in more than 90% of documents
    sublinear_tf=True,        # 1 + log(tf): dampens repeated words
    strip_accents="unicode",
)
X_tfidf = tfidf.fit_transform(reviews["text"])    # it lowercases and tokenizes for you
X_tfidf.shape

TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))   # character n-grams: typos, short text, other languages
```

TF-IDF weight = how often a term appears in this document × how rare it is across all documents.

---

## Text Classification Pipeline

```python
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report

X_tr, X_te, y_tr, y_te = train_test_split(reviews["text"], reviews["label"],
                                          test_size=0.25, stratify=reviews["label"], random_state=0)

clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                    LogisticRegression(C=4, max_iter=1000))
clf.fit(X_tr, y_tr)
print(classification_report(y_te, clf.predict(X_te), digits=3))
clf.predict(["the battery died, so disappointed", "love the camera"])
clf.predict_proba(["it is okay"])

cross_val_score(make_pipeline(TfidfVectorizer(), ComplementNB()), reviews["text"], reviews["label"], cv=5).mean()
cross_val_score(make_pipeline(TfidfVectorizer(), LinearSVC()), reviews["text"], reviews["label"], cv=5).mean()
```

The vectorizer is inside the pipeline, so its vocabulary is learned from training folds only.

---

## Which Words Drive the Model?

```python
vec, lr = clf.named_steps["tfidfvectorizer"], clf.named_steps["logisticregression"]
coefs = pd.Series(lr.coef_[0], index=vec.get_feature_names_out()).sort_values()
print("most negative:", coefs.head(5).index.tolist())
print("most positive:", coefs.tail(5).index.tolist())
```

---

## Similarity Search

```python
from sklearn.metrics.pairwise import cosine_similarity

docs = reviews["text"].drop_duplicates().reset_index(drop=True)
doc_vecs = tfidf.transform(docs)
query_vec = tfidf.transform(["battery life"])
scores = cosine_similarity(query_vec, doc_vecs).ravel()
docs.iloc[scores.argsort()[::-1][:3]]                 # top 3 matches

# Near-duplicate detection
sim = cosine_similarity(doc_vecs)
np.fill_diagonal(sim, 0)
np.argwhere(sim > 0.8)
```

TF-IDF only matches shared words. "battery life" won't find "lasts all day". Embeddings fix that (below).

---

## Topic Modelling

```python
from sklearn.decomposition import NMF, LatentDirichletAllocation

tfidf_topics = TfidfVectorizer(stop_words="english", min_df=2)
X_topics = tfidf_topics.fit_transform(reviews["text"])
nmf = NMF(n_components=3, random_state=0, init="nndsvda", max_iter=500).fit(X_topics)
terms = tfidf_topics.get_feature_names_out()
for k, comp in enumerate(nmf.components_):
    print(k, [terms[i] for i in comp.argsort()[::-1][:5]])

counts_topics = CountVectorizer(stop_words="english", min_df=2).fit_transform(reviews["text"])
LatentDirichletAllocation(n_components=3, random_state=0).fit(counts_topics)    # LDA wants raw counts
```

---

## Sentence Embeddings

Dense vectors where similar meanings are close, even with different words. Needs `pip install sentence-transformers` and a one-time model download.

<!-- norun -->
```python
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("all-MiniLM-L6-v2")              # small and fast, 384 dimensions
emb = encoder.encode(docs.tolist(), normalize_embeddings=True)  # (n_docs, 384)
q = encoder.encode(["battery life"], normalize_embeddings=True)
docs.iloc[(emb @ q.T).ravel().argsort()[::-1][:3]]              # dot product = cosine when normalized

# Embeddings as features for any sklearn model
LogisticRegression(max_iter=1000).fit(encoder.encode(X_tr.tolist()), y_tr)
```

For large collections, store vectors in a vector index (FAISS, Chroma, pgvector) instead of comparing against every document.

---

## Pretrained Transformers (Hugging Face)

`pip install transformers torch`. Models download on first use.

<!-- norun -->
```python
from transformers import pipeline

sentiment = pipeline("sentiment-analysis")             # downloads a default English model
sentiment(["I love this phone", "The battery is awful"])
# [{'label': 'POSITIVE', 'score': 0.99...}, {'label': 'NEGATIVE', 'score': 0.99...}]

zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
zero_shot("My order arrived late and the box was damaged",
          candidate_labels=["delivery", "product quality", "billing"])

ner = pipeline("ner", aggregation_strategy="simple")
ner("Sundar Pichai visited Google's office in Hyderabad.")

summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
```

### Tokenizers

<!-- norun -->
```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
enc = tok(["Hello world!", "A longer second sentence."], padding=True, truncation=True,
          max_length=32, return_tensors="pt")
enc["input_ids"], enc["attention_mask"]
tok.convert_ids_to_tokens(enc["input_ids"][0])     # ['[CLS]', 'hello', 'world', '!', '[SEP]', '[PAD]', ...]
```

### Fine-tuning a Classifier

<!-- norun -->
```python
from datasets import Dataset                                  # pip install datasets accelerate
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)

name = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

train_ds = Dataset.from_dict({"text": X_tr.tolist(), "label": y_tr.tolist()})
test_ds = Dataset.from_dict({"text": X_te.tolist(), "label": y_te.tolist()})
train_ds = train_ds.map(lambda b: tok(b["text"], truncation=True), batched=True)
test_ds = test_ds.map(lambda b: tok(b["text"], truncation=True), batched=True)

args = TrainingArguments(output_dir="out", num_train_epochs=3, learning_rate=2e-5,
                         per_device_train_batch_size=16, eval_strategy="epoch",
                         save_strategy="epoch", load_best_model_at_end=True)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds,
                  processing_class=tok)
trainer.train()
trainer.evaluate()
```

---

## Text Feature Ideas

```python
t = reviews["text"]
features = pd.DataFrame({
    "n_chars": t.str.len(),
    "n_words": t.str.split().str.len(),
    "n_exclaim": t.str.count("!"),
    "caps_ratio": t.str.count(r"[A-Z]") / t.str.len(),
    "has_negation": t.str.contains(r"\b(?:not|no|never|n't)\b", case=False, regex=True).astype(int),
    "mentions_battery": t.str.contains("battery", case=False).astype(int),
})
features.head()
```

Combine them with TF-IDF using a `ColumnTransformer` (text column → `TfidfVectorizer`, numeric columns → `StandardScaler`).

---

## Evaluation Notes

- Look at misclassified examples. They show labelling errors, sarcasm and missing vocabulary faster than any metric.
- Check that near-duplicate texts don't appear in both train and test, or scores will be inflated.
- For imbalanced labels use F1 / PR-AUC (see the Model Evaluation sheet).

---

## Common Mistakes

- Fitting the vectorizer on all text before the split (vocabulary leakage). Put it in a pipeline.
- Removing "not", "no" and "never" as stop words in sentiment tasks.
- Heavy cleaning (lowercasing, stripping punctuation) before a transformer model.
- Truncating long documents silently. Transformers usually cap at 512 tokens; check what you cut.
- Training a transformer from scratch. Start from a pretrained checkpoint.
- Comparing TF-IDF vectors fitted on different corpora. Use one fitted vectorizer for everything you compare.
