# Challenge: Ask the Cheat Sheets

> Build a question-answering system over Pocket ML itself: chunk the 25 sheets by section, retrieve the right ones for a question, measure retrieval with a labelled test set, improve it, and generate answers that cite the sections they came from. Uses stage 6: text processing, vector search and RAG.

---

## The Brief

Readers ask questions like "how do I stop XGBoost early?" and want an answer with a link to the right section, not a list of 25 sheets. Deliver:

1. A chunked index of every section of every sheet, with a link to each.
2. A retriever, and a labelled evaluation set that measures it.
3. At least one improvement that raises the retrieval score, proven by the evaluation.
4. An `ask` function that returns an answer with sources, refuses when nothing relevant is found, and builds the prompt you'd send to an LLM.

Try each milestone first, then compare with the hidden solution and run the check. Run this from the repository root so `cheatsheets/` is found. Plan on 6 to 8 hours.

---

## Setup

```python
import re
from pathlib import Path

import numpy as np
import pandas as pd

SHEETS_DIR = Path("cheatsheets")
SHEET_IDS = {   # file number -> the id the website uses in links
    "01": "numpy", "02": "pandas", "03": "sklearn", "04": "plots", "05": "preprocessing", "06": "features",
    "07": "evaluation", "08": "keras", "09": "statistics", "10": "regex", "11": "sql", "12": "boosting",
    "13": "pytorch", "14": "timeseries", "15": "nlp", "16": "workflow", "17": "python", "18": "tools",
    "19": "math", "20": "unsupervised", "21": "vision", "22": "llms", "23": "bigdata", "24": "mlops",
    "25": "interviews",
}
SITE = "https://pocket-ml.vercel.app/#/"
files = sorted(SHEETS_DIR.glob("[0-9][0-9]_*.md"))
len(files)
```

**How it works**

- The documents are the Markdown files of this project, so the system answers questions about something you know well. That makes it easy to judge whether an answer is right.
- `SHEET_IDS` maps each file to the id the website uses, so every chunk can link to its exact section.

---

## Milestone 1: Chunk by Section

Write `slugify(title)` matching the website (lower case; remove backticks, `*` and `_`; replace runs of other non-alphanumeric characters with `-`; trim dashes). Then build `chunks`: one row per `## ` section of every sheet, with `sheet_id`, `sheet_title` (the `# ` heading), `section`, `text` (the section's Markdown) and `url`. Skip sections named Setup, Exercises and Common Mistakes, and anything inside fenced code blocks when looking for headings.

<details>
<summary>Solution</summary>

```python
def slugify(title):
    s = re.sub(r"[`*_]", "", title.lower())
    s = re.sub(r"&[a-z]+;", "", s)
    return re.sub(r"[^\w]+", "-", s).strip("-")

SKIP = {"Setup", "Exercises", "Common Mistakes"}
FENCE = "`" * 3                     # three backticks, built so this page's own code block isn't cut short

def split_sections(path):
    sheet_id = SHEET_IDS[path.name[:2]]
    lines = path.read_text(encoding="utf-8").splitlines()
    title = next(l[2:] for l in lines if l.startswith("# "))
    sections, current, in_code = [], None, False
    for line in lines:
        if line.startswith(FENCE):
            in_code = not in_code
        if not in_code and line.startswith("## "):
            current = {"sheet_id": sheet_id, "sheet_title": title, "section": line[3:].strip(), "lines": []}
            sections.append(current)
        elif current is not None:
            current["lines"].append(line)
    for s in sections:
        s["text"] = "\n".join(s.pop("lines")).strip()
        s["url"] = f"{SITE}{sheet_id}/{slugify(s['section'])}"
    return [s for s in sections if s["section"] not in SKIP]

chunks = pd.DataFrame([s for f in files for s in split_sections(f)])
print(len(chunks), "sections;", chunks["text"].str.split().str.len().describe()[["mean", "max"]].round(0).to_dict())
chunks[["sheet_id", "section", "url"]].head()
```

**How it works**

- Sections are natural chunks here: each has a heading that says what it's about and usually one topic. Splitting on headings beats splitting every N words, which cuts explanations in half.
- Tracking whether you're inside a code fence matters, because Python comments such as `## not a heading` inside code would otherwise start a new section.
- The URL uses the same slug rules as the website, so every answer can link straight to its section.

</details>

```python
# Check your answer
assert slugify("Joins & `merge`") == "joins-merge" and slugify("XGBoost / LightGBM") == "xgboost-lightgbm"
assert len(chunks) > 250 and chunks["sheet_id"].nunique() == 25
assert not chunks["section"].isin(["Setup", "Exercises", "Common Mistakes"]).any()
assert chunks["url"].str.startswith(SITE).all()
print("✓ Correct")
```

---

## Milestone 2: A Baseline Retriever

Write `make_retriever(texts)` that fits a TF-IDF vectorizer (English stop words removed, `sublinear_tf=True`) on the given texts and returns a function `search(question, k=5)` giving the indices of the `k` most similar chunks, best first. Create `search_v1` from `chunks["text"]`.

<details>
<summary>Solution</summary>

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def make_retriever(texts, **tfidf_args):
    args = {"stop_words": "english", "sublinear_tf": True, **tfidf_args}
    vec = TfidfVectorizer(**args)
    matrix = vec.fit_transform(texts)

    def search(question, k=5, return_scores=False):
        scores = linear_kernel(vec.transform([question]), matrix).ravel()   # rows are L2-normalised, so this is cosine
        top = np.argsort(-scores)[:k]
        return (top, scores[top]) if return_scores else top
    return search

search_v1 = make_retriever(chunks["text"])
chunks.loc[search_v1("how do I stop xgboost early", k=3), ["sheet_id", "section"]]
```

**How it works**

- The retriever is a function that closes over the fitted vectorizer and the matrix, so every later step only needs `search(question)`.
- TF-IDF rows are normalised to length 1, so a plain dot product (`linear_kernel`) is the cosine similarity, and it's fast on sparse matrices.
- Returning indices keeps the retriever separate from the chunk table, so you can swap in an embedding model later without changing anything else.

</details>

```python
# Check your answer
top3 = chunks.loc[search_v1("how do I stop xgboost early", k=3), "sheet_id"].tolist()
assert "boosting" in top3, f"Early stopping in XGBoost should come from the boosting sheet, got {top3}"
print("✓ Correct")
```

---

## Milestone 3: Measure It

Create `eval_set` with the 12 questions below and the sheet ids that count as a correct hit. Write `evaluate(search_fn, k=5)` that returns hit rate at 1, hit rate at `k` and MRR (by sheet), and store the baseline result in `scores_v1`.

```text
how do I merge two tables and keep every row from the left             -> pandas, sql
stop xgboost training early when validation stops improving           -> boosting
what is broadcasting                                                   -> numpy
running total with a window function                                   -> sql
how many clusters should I choose                                      -> unsupervised
pick a classification threshold for a recall target                   -> evaluation
create a virtual environment                                           -> tools
serve a model as an api in docker                                      -> mlops
freeze a pretrained network and train a new head                       -> vision, keras, pytorch
split long documents into chunks for retrieval                         -> llms
match text only if followed by something (lookahead)                   -> regex
decompose a series into trend and seasonality                          -> timeseries
```

<details>
<summary>Solution</summary>

```python
eval_set = pd.DataFrame([
    ("how do I merge two tables and keep every row from the left", {"pandas", "sql"}),
    ("stop xgboost training early when validation stops improving", {"boosting"}),
    ("what is broadcasting", {"numpy"}),
    ("running total with a window function", {"sql"}),
    ("how many clusters should I choose", {"unsupervised"}),
    ("pick a classification threshold for a recall target", {"evaluation"}),
    ("create a virtual environment", {"tools"}),
    ("serve a model as an api in docker", {"mlops"}),
    ("freeze a pretrained network and train a new head", {"vision", "keras", "pytorch"}),
    ("split long documents into chunks for retrieval", {"llms"}),
    ("match text only if followed by something (lookahead)", {"regex"}),
    ("decompose a series into trend and seasonality", {"timeseries"}),
], columns=["question", "gold"])

def evaluate(search_fn, k=5, table=chunks):
    ranks = []
    for q, gold in zip(eval_set["question"], eval_set["gold"]):
        found = table.loc[search_fn(q, k=k), "sheet_id"].tolist()
        ranks.append(next((i + 1 for i, s in enumerate(found) if s in gold), None))
    return {"hit@1": np.mean([r == 1 for r in ranks]), f"hit@{k}": np.mean([r is not None for r in ranks]),
            "mrr": np.mean([1 / r if r else 0 for r in ranks]), "misses": [q for q, r in zip(eval_set["question"], ranks) if r is None]}

scores_v1 = evaluate(search_v1)
scores_v1
```

**How it works**

- A labelled set of real questions is the most valuable thing in a RAG project. Without it, every "improvement" is a guess.
- Hit rate at k asks whether a correct sheet reached the top k, which is what the LLM will see. MRR also rewards putting it first.
- The `misses` list shows which questions fail, which tells you what to fix next. Twelve questions is a start; real projects use a hundred or more.

</details>

```python
# Check your answer
assert len(eval_set) == 12 and set(scores_v1) >= {"hit@1", "hit@5", "mrr"}
assert 0 < scores_v1["mrr"] <= 1 and scores_v1["hit@1"] <= scores_v1["hit@5"]
print("✓ Correct")
```

---

## Milestone 4: Improve Retrieval

Build `search_v2` and show it scores at least as well as `search_v1` on MRR. Ideas: put the sheet title and section heading in front of each chunk's text (repeated, so they weigh more), add word bigrams, or remove code so prose dominates.

<details>
<summary>Hint</summary>

Section headings are short, precise summaries ("Early Stopping", "Broadcasting"). Text that matches them is a strong signal, but in a long section the heading's words are drowned out by the body.

</details>

<details>
<summary>Solution</summary>

```python
def enrich(row):
    title = f"{row['sheet_title'].replace(' Cheat Sheet', '')} {row['section']}"
    return f"{title}\n{title}\n{title}\n{row['text']}"

chunks["enriched"] = chunks.apply(enrich, axis=1)
search_v2 = make_retriever(chunks["enriched"], ngram_range=(1, 2), min_df=1)
scores_v2 = evaluate(search_v2)
pd.DataFrame([scores_v1, scores_v2], index=["v1: text only", "v2: titles + bigrams"]).drop(columns="misses").round(3)
```

**How it works**

- Repeating the title three times raises the weight of its words in TF-IDF, so a question that matches a heading finds that section even when the body is long.
- Bigrams catch phrases such as "early stopping" or "virtual environment", which mean more together than apart.
- Always compare on the same evaluation set and keep the change only if the numbers improve. Many ideas that sound good make retrieval worse.

</details>

```python
# Check your answer
assert scores_v2["mrr"] >= scores_v1["mrr"], f"v2 should be at least as good: {scores_v2['mrr']:.3f} vs {scores_v1['mrr']:.3f}"
assert scores_v2["hit@5"] >= 10 / 12
print("✓ Correct")
```

---

## Milestone 5: Answer With Sources, or Refuse

Write `ask(question, k=3, min_coverage=0.75)` that returns a dictionary with `answer`, `sources` (list of section titles with URLs) and `prompt`. If fewer than `min_coverage` of the question's content words (not stop words) appear anywhere in the sheets, return the answer `"I couldn't find that in Pocket ML."` with no sources. Otherwise build an extractive answer from the first sentence of prose in each of the top sections, and a prompt for an LLM that includes the numbered sources and tells it to answer only from them.

<details>
<summary>Solution</summary>

```python
def first_sentences(markdown, n=1):
    prose = re.sub(f"{FENCE}.*?{FENCE}", " ", markdown, flags=re.S)             # drop code
    prose = " ".join(l for l in prose.splitlines() if l and not l.startswith(("|", "#", "<", "**How")))
    prose = re.sub(r"[`*]", "", prose).replace("- ", " ")
    sentences = re.split(r"(?<=[.!?])\s+", prose.strip())
    return " ".join(sentences[:n])

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

VOCAB = set(re.findall(r"[a-z0-9]+", " ".join(chunks["enriched"]).lower()))

def coverage(question):
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in ENGLISH_STOP_WORDS]
    return sum(w in VOCAB for w in words) / max(len(words), 1)

def ask(question, k=3, min_coverage=0.75):
    if coverage(question) < min_coverage:
        return {"answer": "I couldn't find that in Pocket ML.", "sources": [], "prompt": None}
    idx = search_v2(question, k=k)
    hits = chunks.loc[idx]
    sources = [f"{r.sheet_title.replace(' Cheat Sheet', '')}: {r.section} ({r.url})" for r in hits.itertuples()]
    answer = " ".join(f"{first_sentences(r.text)} [{i}]" for i, r in enumerate(hits.itertuples(), 1))
    context = "\n\n".join(f"[{i}] {r.section}\n{r.text[:1500]}" for i, r in enumerate(hits.itertuples(), 1))
    prompt = ("Answer the question using only the numbered sources below. Cite them like [1]. "
              "If they don't contain the answer, say so.\n\n"
              f"{context}\n\nQuestion: {question}")
    return {"answer": answer, "sources": sources, "prompt": prompt}

result = ask("how do I stop xgboost early?")
print(result["answer"][:400], *result["sources"], sep="\n")
```

**How it works**

- The refusal check stops the system from answering questions it has no material for. Weak retrieval plus a confident model is how RAG systems make things up.
- A similarity cut-off sounds like the obvious check, but it fails here: "what is the capital of peru" scores higher than a real XGBoost question, because the regex sheet mentions capital letters. Checking that the question's words exist in the documents at all is simple and works better. Typos will get refused, which is the safe direction to fail.
- The extractive answer needs no model and can't invent anything. It's a useful fallback and a baseline for judging an LLM's answers.
- The prompt gives the model numbered sources, asks for citations and allows "I don't know". Cutting each source to 1,500 characters keeps the prompt within a budget.

</details>

```python
# Check your answer
r1 = ask("how do I stop xgboost early?")
assert any("xgboost" in s.lower() for s in r1["sources"]), f"Expected a boosting section among {r1['sources']}"
assert "[1]" in r1["prompt"] and "Question:" in r1["prompt"]
r2 = ask("what is the capital of peru")
assert r2["sources"] == [] and "couldn't find" in r2["answer"], "Off-topic questions should be refused"
print("✓ Correct")
```

---

## Milestone 6: Generate With an LLM

Send the prompt from `ask` to a model and print the answer with its sources. This needs an API key, so it isn't run in the tests.

<!-- norun -->
```python
import anthropic

client = anthropic.Anthropic()                      # reads ANTHROPIC_API_KEY from the environment
r = ask("when should I use PR AUC instead of ROC AUC?")
if r["prompt"]:
    msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=400, temperature=0,
                                 messages=[{"role": "user", "content": r["prompt"]}])
    print(msg.content[0].text, "", *r["sources"], sep="\n")
else:
    print(r["answer"])
```

**How it works**

- Retrieval does the finding and the model does the writing. Most quality problems in RAG are retrieval problems, which is why Milestones 3 and 4 come first.
- `temperature=0` keeps answers repeatable while you compare versions.
- To evaluate the answers, check that each cited source really says what the answer claims. A second model call can grade this, but spot-check it by hand too.

---

## Stretch Goals

- Replace TF-IDF with sentence embeddings and FAISS (see the LLMs & RAG sheet), then combine both scores (hybrid search). Measure each with `evaluate`.
- Add the exercises and projects to the index, with their own links.
- Wrap `ask` in a FastAPI endpoint or a Gradio app with clickable source links.

## Put It in Your Portfolio

RAG projects are everywhere; measured ones are rare. Show the evaluation table (v1 against v2, with the misses), a few example answers with their links, and one refusal. Then point it at documents that matter to you, such as a course's notes or a company handbook you're allowed to use.
