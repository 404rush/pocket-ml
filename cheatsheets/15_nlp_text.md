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

**How it works**

- Twelve short product reviews, repeated 10 times to give 120 rows, with a label (1 positive, 0 negative). It's tiny, but enough to show every step of a text pipeline.
- Real datasets have thousands of varied texts, and because these rows repeat, scores here look better than they would in practice.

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

**How it works**

- `clean` lowercases, removes URLs and HTML tags, replaces anything that isn't a letter, digit, space or apostrophe with a space, and collapses repeated spaces.
- Each `re.sub` is one cleaning step, so you can add or remove steps easily.
- `map(clean)` applies the function to every review. The note below explains when cleaning helps and when it hurts.

How much to clean depends on the model. TF-IDF benefits from it. Transformers want the raw text, because casing, punctuation and emojis carry meaning they know how to use.

---

## Tokens, Stop Words & Stemming

```python
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

tokens = re.findall(r"[a-z']+", "the battery isn't great but the screen is")
[t for t in tokens if t not in ENGLISH_STOP_WORDS]       # ['battery', "isn't", 'great', 'screen']
```

**How it works**

- **Tokenising** splits text into words; the regex keeps letters and apostrophes, so "isn't" stays one token.
- **Stop words** are very common words ("the", "is", "but") that carry little meaning on their own, and removing them shrinks the vocabulary.
- scikit-learn's list includes negations like "not", which flip sentiment, so think before removing stop words in sentiment tasks.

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

**How it works**

- **Stemming** chops word endings with fixed rules ("running" becomes "run"), fast but crude.
- spaCy's `nlp(...)` runs a full pipeline: `lemma_` gives the dictionary form of each word, `pos_` its part of speech, and `doc.ents` the **named entities** (organisations, places, dates).
- The model must be downloaded once with `python -m spacy download en_core_web_sm`.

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

**How it works**

- `CountVectorizer` turns each text into word counts, one column per word or word pair (`ngram_range=(1, 2)`). The result is a sparse matrix: mostly zeros, stored efficiently.
- `TfidfVectorizer` weights counts by how rare each word is across all texts, so distinctive words count more than common ones.
- `min_df` and `max_df` drop words that are too rare or too common, `sublinear_tf` dampens words repeated many times in one text and `strip_accents` normalises accented characters.
- `analyzer="char_wb"` uses character n-grams instead of words, which copes with typos, short texts and languages without spaces.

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
                    LogisticRegression(alpha=0.25, max_iter=1000))
clf.fit(X_tr, y_tr)
print(classification_report(y_te, clf.predict(X_te), digits=3))
clf.predict(["the battery died, so disappointed", "love the camera"])
clf.predict_proba(["it is okay"])

cross_val_score(make_pipeline(TfidfVectorizer(), ComplementNB()), reviews["text"], reviews["label"], cv=5).mean()
cross_val_score(make_pipeline(TfidfVectorizer(), LinearSVC()), reviews["text"], reviews["label"], cv=5).mean()
```

**How it works**

- The split is stratified so both classes appear in the same proportions in train and test.
- The pipeline joins TF-IDF and logistic regression, so the vocabulary is learned only from the training texts. `alpha=0.25` means weaker regularisation than the default of 1, a common choice for text.
- `predict` and `predict_proba` work on raw strings because the vectorizer is inside the pipeline.
- `ComplementNB` (naive Bayes tuned for text) and `LinearSVC` are fast alternatives, compared here with 5-fold cross-validation.

The vectorizer is inside the pipeline, so its vocabulary is learned from training folds only.

---

## Which Words Drive the Model?

```python
vec, lr = clf.named_steps["tfidfvectorizer"], clf.named_steps["logisticregression"]
coefs = pd.Series(lr.coef_[0], index=vec.get_feature_names_out()).sort_values()
print("most negative:", coefs.head(5).index.tolist())
print("most positive:", coefs.tail(5).index.tolist())
```

**How it works**

- `named_steps` reaches into the pipeline for the fitted vectorizer and model.
- Each coefficient pairs with a word or phrase: the most negative ones push predictions towards negative reviews and the most positive ones towards positive.
- Reading these lists is a quick sanity check that the model learned sensible words rather than quirks of the data.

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

**How it works**

- Duplicate reviews are dropped, then each one is turned into a TF-IDF vector using the vectorizer fitted earlier.
- `cosine_similarity` compares the query vector with every document vector; sorting the scores in descending order returns the top 3 matches.
- Comparing every document with every other gives a similarity matrix. Setting the diagonal to 0 (a document always matches itself) and keeping pairs above 0.8 finds near-duplicates.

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

**How it works**

- **NMF** splits the TF-IDF matrix into a small number of topics, each a weighted list of words. Printing the top 5 words of each topic shows what it's about.
- `init="nndsvda"` gives a stable starting point and `max_iter=500` allows time to converge.
- **LDA** is the classic probabilistic topic model and expects raw word counts, not TF-IDF.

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

**How it works**

- A sentence-transformer encodes each text into a dense vector that captures meaning, so texts about the same idea land close together even when they share no words.
- With `normalize_embeddings=True`, a dot product equals cosine similarity, so `emb @ q.T` scores every document against the query.
- The vectors can also be features for any scikit-learn model, a strong and cheap alternative to fine-tuning.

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

**How it works**

- A Hugging Face `pipeline` bundles a pretrained model with its preprocessing and post-processing; with no model named, it picks a default for the task.
- Sentiment returns a label and confidence per text. Zero-shot classification scores labels it was never trained on, by framing each one as a hypothesis.
- `ner` with `aggregation_strategy="simple"` merges word pieces into whole entities, and `summarization` condenses long text.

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

**How it works**

- A **tokenizer** turns text into the integer IDs a transformer expects, splitting rare words into sub-word pieces.
- `padding=True` pads to the longest text in the batch, `truncation=True` with `max_length` cuts long texts, and `return_tensors="pt"` returns PyTorch tensors.
- `attention_mask` marks real tokens with 1 and padding with 0, so the model ignores padding. `[CLS]` and `[SEP]` are special tokens marking the start and end.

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

**How it works**

- Fine-tuning starts from a pretrained checkpoint and trains it a little more on your labelled data. `num_labels=2` adds a fresh 2-class head.
- The datasets are tokenised in batches with `map`. `Trainer` handles batching, the training loop, evaluation each epoch and keeping the best checkpoint.
- A small learning rate (`2e-5`) and few epochs are standard, because the pretrained weights already know the language and only need nudging.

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

**How it works**

- Simple features (length, word count, exclamation marks, share of capitals, negation words, mentions of a key product part) capture tone and topic cheaply.
- `has_negation` uses a regex with word boundaries, so "not" matches but "nothing" doesn't.
- Combined with TF-IDF through a `ColumnTransformer`, these often add a few points of accuracy to a text model.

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

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It builds a small review dataset from phrase templates.

```python
import re
import numpy as np
import pandas as pd

ex_rng = np.random.default_rng(15)
pos_bits = ["great battery", "excellent screen", "fast delivery", "love the design", "works perfectly",
            "amazing camera", "very comfortable", "good value"]
neg_bits = ["terrible battery", "broken screen", "late delivery", "hate the design", "stopped working",
            "awful camera", "very uncomfortable", "waste of money"]
neutral = ["the phone", "this product", "my order", "overall", "honestly", "for the price"]

def make_review(label):
    bits = pos_bits if label else neg_bits
    words = list(ex_rng.choice(bits, 2, replace=False)) + [ex_rng.choice(neutral)]
    ex_rng.shuffle(words)
    return ", ".join(words).capitalize() + ex_rng.choice([".", "!", "!!", ""])

ex_labels = ex_rng.integers(0, 2, 400)
ex_reviews = pd.DataFrame({"text": [make_review(l) for l in ex_labels], "label": ex_labels})
ex_reviews.head(3)
```

**How it works**

- Each review joins two positive or two negative phrases with a neutral one, in random order, with random punctuation. Label 1 is positive.
- Templated data keeps the exercises fast and the answers checkable. The methods are the same ones you'd use on real reviews.

### 1. A text cleaning function

Write `clean_text(s)` that lowercases the text, removes URLs (anything starting with `http`), replaces every character that isn't a letter, digit or space with a space, and collapses repeated spaces.

<details>
<summary>Solution</summary>

```python
def clean_text(s):
    s = s.lower()
    s = re.sub(r"http\S+", " ", s)          # URLs first, before their punctuation is removed
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

clean_text("LOVED it!!! See https://shop.example/item?id=3 ... 10/10")
```

**How it works**

- Order matters: removing punctuation first would break the URL into words like `https shop example`, which then pollute the vocabulary.
- `[^a-z0-9\s]` keeps letters, digits and whitespace. Applied after lowercasing, it doesn't need capital letters in the pattern.
- `\s+` → one space and `.strip()` tidy the result. For languages with accents, keep letters with `[^\w\s]` instead.

</details>

```python
# Check your answer
assert clean_text("LOVED it!!! See https://shop.example/item?id=3 ... 10/10") == "loved it see 10 10"
assert clean_text("  Two   spaces\tand\nlines ") == "two spaces and lines"
print("✓ Correct")
```

### 2. A sentiment classifier

Build `sent_pipe`, a pipeline of `TfidfVectorizer` (unigrams and bigrams) and `LogisticRegression`. Store its 5-fold cross-validated accuracy on `ex_reviews` in `sent_cv`.

<details>
<summary>Solution</summary>

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

sent_pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=1000))
sent_cv = cross_val_score(sent_pipe, ex_reviews["text"], ex_reviews["label"], cv=5).mean()
round(sent_cv, 3)
```

**How it works**

- `TfidfVectorizer` turns each review into word weights: common words in a review count more, words that appear in every review count less.
- `ngram_range=(1, 2)` adds word pairs such as "late delivery", which carry meaning that single words can miss. `min_df=2` drops phrases seen only once.
- Keeping the vectorizer inside the pipeline means each fold learns its vocabulary from its own training rows.

</details>

```python
# Check your answer
assert sent_cv > 0.95, f"This templated data is easy; expected above 95%, got {sent_cv:.3f}"
print("✓ Correct")
```

### 3. Which words drive the predictions?

Fit `sent_pipe` on all of `ex_reviews`. Store the 5 terms with the most positive coefficients in `top_pos` and the 5 with the most negative in `top_neg`, as lists.

<details>
<summary>Solution</summary>

```python
sent_pipe.fit(ex_reviews["text"], ex_reviews["label"])
vec, clf = sent_pipe[0], sent_pipe[-1]
coefs = pd.Series(clf.coef_[0], index=vec.get_feature_names_out()).sort_values()
top_pos = coefs.tail(5).index[::-1].tolist()
top_neg = coefs.head(5).index.tolist()
top_pos, top_neg
```

**How it works**

- A logistic regression has one weight per term. Positive weights push towards label 1 (positive), negative weights towards 0.
- `get_feature_names_out()` maps each weight back to its word or word pair.
- Looking at the top terms is a quick sanity check. If names, dates or boilerplate show up there, the model is learning something you don't want.

</details>

```python
# Check your answer
pos_words = " ".join(pos_bits).split()
neg_words = " ".join(neg_bits).split()
assert sum(any(w in t.split() for w in pos_words) for t in top_pos) >= 4, f"Positive terms should come from positive phrases: {top_pos}"
assert sum(any(w in t.split() for w in neg_words) for t in top_neg) >= 4, f"Negative terms should come from negative phrases: {top_neg}"
print("✓ Correct")
```

### 4. Find the most similar review

Using a `TfidfVectorizer` fitted on `ex_reviews["text"]`, find the review most similar to the query `"the screen broke and the battery is terrible"`. Store its row index in `best_idx`.

<details>
<summary>Solution</summary>

```python
from sklearn.metrics.pairwise import cosine_similarity

search_vec = TfidfVectorizer().fit(ex_reviews["text"])
doc_matrix = search_vec.transform(ex_reviews["text"])
query_vec = search_vec.transform(["the screen broke and the battery is terrible"])
sims = cosine_similarity(query_vec, doc_matrix).ravel()
best_idx = int(sims.argmax())
ex_reviews.loc[best_idx, "text"], round(sims[best_idx], 3)
```

**How it works**

- The query goes through the same fitted vectorizer as the documents, so both live in the same vocabulary space.
- Cosine similarity compares directions, so long and short reviews compete fairly.
- TF-IDF only matches exact words: "broke" won't match "broken". Sentence embeddings (see the LLMs & RAG sheet) match meaning instead.

</details>

```python
# Check your answer
best_text = ex_reviews.loc[best_idx, "text"].lower()
assert "terrible battery" in best_text, f"The best match should mention a terrible battery: {best_text}"
print("✓ Correct")
```

### 5. Survive typos with character n-grams

Train two pipelines on `ex_reviews`: words (`TfidfVectorizer()`) and character n-grams (`TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))`), each with logistic regression. Score both on the misspelled reviews below and store the accuracies as `acc_words` and `acc_chars`.

```text
typo_text = ["grate batery, fast delivry", "terible camra, stoped working", "excelent screen, luv the design",
             "awfull camera, wast of money", "amazng camera, works perfecly", "brokn screen, late delivary"]
typo_label = [1, 0, 1, 0, 1, 0]
```

<details>
<summary>Solution</summary>

```python
typo_text = ["grate batery, fast delivry", "terible camra, stoped working", "excelent screen, luv the design",
             "awfull camera, wast of money", "amazng camera, works perfecly", "brokn screen, late delivary"]
typo_label = [1, 0, 1, 0, 1, 0]

word_model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000)).fit(ex_reviews["text"], ex_reviews["label"])
char_model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                           LogisticRegression(max_iter=1000)).fit(ex_reviews["text"], ex_reviews["label"])
acc_words = (word_model.predict(typo_text) == np.array(typo_label)).mean()
acc_chars = (char_model.predict(typo_text) == np.array(typo_label)).mean()
acc_words, acc_chars
```

**How it works**

- A misspelled word is unknown to a word vocabulary, so it adds nothing. "terible" gives the word model no signal at all.
- Character n-grams split words into short pieces ("ter", "rib", "ibl"), and most of those pieces survive a typo. `char_wb` only builds n-grams inside word boundaries.
- Character features help with typos, product codes and user-written text. The cost is a much bigger vocabulary.

</details>

```python
# Check your answer
assert acc_chars >= acc_words and acc_chars >= 5 / 6, f"Character n-grams should handle the typos better: words {acc_words:.2f}, chars {acc_chars:.2f}"
print("✓ Correct")
```
