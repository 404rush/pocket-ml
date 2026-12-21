# Challenge: Support Ticket Router

> Send each incoming support ticket to the right team, flag the urgent ones without missing any, and hand the unclear cases to a person. Uses stage 6: text cleaning, TF-IDF, linear models, thresholds and error analysis.

---

## The Brief

A help desk gets 2,000 tickets a week and a person reads each one to decide which team it goes to: billing, delivery, technical or account. Urgent tickets (fraud, locked out, money taken twice) must reach someone within the hour. Deliver:

1. A team classifier that beats keyword rules, measured with macro F1.
2. An urgency detector that catches at least 90% of urgent tickets.
3. A `route` function that sends low-confidence tickets to a human queue, with the trade-off between automation and accuracy shown.

Try each milestone first, then compare with the hidden solution and run the check. Plan on 5 to 7 hours.

---

## Setup

```python
import re
import numpy as np
import pandas as pd

rng = np.random.default_rng(9)
phrases = {
    "billing": ["charged twice for my order", "refund has not arrived", "wrong amount on my invoice",
                "cancel my subscription and stop billing", "card was declined but money deducted", "need a GST invoice"],
    "delivery": ["parcel has not arrived", "tracking shows delivered but nothing came", "delivery is late by a week",
                 "wrong item in the box", "courier was rude and left the package outside", "change my delivery address"],
    "technical": ["app crashes when I open cart", "cannot upload photos to my review", "page keeps loading forever",
                  "error 500 at checkout", "notifications not working on android", "website very slow today"],
    "account": ["cannot log in to my account", "forgot password and reset email never comes", "someone changed my email",
                "delete my account and data", "locked out after too many attempts", "update my phone number"],
}
urgent_markers = ["money deducted", "charged twice", "someone changed my email", "locked out", "error 500 at checkout"]
openers = ["Hi,", "Hello team,", "URGENT:", "", "Please help.", "Dear support,"]
closers = ["Thanks.", "Order #{n}.", "Please fix asap!!", "", "This is the second time.", "Regards"]

def typo(text):
    if rng.random() < 0.3 and len(text) > 10:
        i = rng.integers(1, len(text) - 1)
        return text[:i] + text[i + 1:]                       # drop one character
    return text

rows = []
for _ in range(2400):
    team = rng.choice(list(phrases), p=[0.3, 0.3, 0.22, 0.18])
    main = rng.choice(phrases[team])
    extra = rng.choice(phrases[rng.choice(list(phrases))]) if rng.random() < 0.15 else ""   # some tickets mention two issues
    text = " ".join(x for x in [rng.choice(openers), typo(main), "and also " + extra if extra else "",
                                rng.choice(closers).format(n=rng.integers(10000, 99999))] if x)
    urgent = any(m in main for m in urgent_markers) or ("URGENT" in text and rng.random() < 0.3)
    rows.append((text, team, int(urgent)))
tickets = pd.DataFrame(rows, columns=["text", "team", "urgent"])
tickets.sample(5, random_state=1)
```

**How it works**

- Each ticket is built from a main issue for its team, with greetings, sign-offs, typos, and sometimes a second issue from another team. That's what makes routing harder than keyword matching.
- About a quarter of tickets are urgent: fraud, double charges, lockouts and checkout errors, plus some marked "URGENT" by the customer.
- The templates keep the challenge runnable offline. The Portfolio section suggests real ticket datasets for your own version.

---

## Milestone 1: Split and Set a Rule Baseline

Split `tickets` into 75% train and 25% test, stratified by team, `random_state=0`. Then write `rule_route(text)` that picks a team by counting keywords from lists you write (for example "refund", "charged", "invoice" for billing), defaulting to the most common team. Store its macro F1 on the test set in `rule_f1`.

<details>
<summary>Solution</summary>

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report

train, test = train_test_split(tickets, test_size=0.25, stratify=tickets["team"], random_state=0)

KEYWORDS = {
    "billing": ["refund", "charged", "invoice", "billing", "card", "amount", "money"],
    "delivery": ["parcel", "delivery", "delivered", "courier", "package", "tracking", "item"],
    "technical": ["app", "error", "crash", "loading", "upload", "slow", "notifications", "website"],
    "account": ["log in", "password", "account", "locked", "email", "phone"],
}

def rule_route(text):
    t = text.lower()
    hits = {team: sum(k in t for k in words) for team, words in KEYWORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] > 0 else "billing"

rule_pred = test["text"].map(rule_route)
rule_f1 = f1_score(test["team"], rule_pred, average="macro")
round(rule_f1, 3)
```

**How it works**

- A keyword rule is what many teams use before machine learning, so it's the baseline to beat.
- Macro F1 averages the F1 of each team equally, so the smaller teams (technical, account) count as much as the big ones.
- Rules break on typos ("refnd"), on tickets that mention two issues, and on words that belong to several teams ("email", "card").

</details>

```python
# Check your answer
assert len(test) == 600 and abs(test["team"].value_counts(normalize=True) - tickets["team"].value_counts(normalize=True)).max() < 0.02
assert 0.5 < rule_f1 < 0.95
print("✓ Correct")
```

---

## Milestone 2: A Text Classifier

Build `team_model`: a pipeline combining word TF-IDF (1 to 2 word n-grams) and character TF-IDF (`char_wb`, 3 to 5) with a `FeatureUnion`, followed by `LogisticRegression(alpha=0.2)`. Fit it on the training set and store its test macro F1 in `model_f1`.

<details>
<summary>Solution</summary>

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

team_model = make_pipeline(
    FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ]),
    LogisticRegression(alpha=0.2, max_iter=3000),
).fit(train["text"], train["team"])
team_pred = team_model.predict(test["text"])
model_f1 = f1_score(test["team"], team_pred, average="macro")
print(classification_report(test["team"], team_pred, digits=3))
round(rule_f1, 3), round(model_f1, 3)
```

**How it works**

- Word n-grams capture phrases ("not arrived", "log in"), and character n-grams survive typos. `FeatureUnion` puts both feature sets side by side.
- `sublinear_tf` uses `1 + log(count)`, so a word repeated five times doesn't count five times as much.
- `alpha=0.2` means weaker regularisation than the default of 1, which suits text: many features, each weak on its own.
- The per-team report shows where the remaining errors are, usually tickets that mention a second issue.

</details>

```python
# Check your answer
assert model_f1 > rule_f1 + 0.05, f"The model should clearly beat the rules: {model_f1:.3f} vs {rule_f1:.3f}"
assert model_f1 > 0.85
print("✓ Correct")
```

---

## Milestone 3: Catch the Urgent Tickets

Train `urgent_model` (word and character TF-IDF plus logistic regression with `class_weight="balanced"`) to predict `urgent`. Using 5-fold cross-validated probabilities on the training set, choose `urgent_threshold`: the highest threshold that keeps recall at or above 0.9. Report test recall and precision at that threshold.

<details>
<summary>Solution</summary>

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve, precision_score, recall_score

def text_features():
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])

urgent_model = make_pipeline(text_features(), LogisticRegression(alpha=0.2, class_weight="balanced", max_iter=3000))
cv_prob = cross_val_predict(urgent_model, train["text"], train["urgent"], cv=5, method="predict_proba")[:, 1]
prec, rec, thr = precision_recall_curve(train["urgent"], cv_prob)
urgent_threshold = float(thr[rec[:-1] >= 0.9].max())

urgent_model.fit(train["text"], train["urgent"])
test_urgent = urgent_model.predict_proba(test["text"])[:, 1] >= urgent_threshold
urgent_recall = recall_score(test["urgent"], test_urgent)
urgent_precision = precision_score(test["urgent"], test_urgent)
round(urgent_threshold, 3), round(urgent_recall, 3), round(urgent_precision, 3)
```

**How it works**

- Missing an urgent ticket is costly; a false alarm costs a quick look. So the threshold is set by a recall target, not at 0.5.
- Choosing the threshold on cross-validated predictions keeps the test set clean. Choosing it on test data would make the reported recall too optimistic.
- Some urgent tickets are only urgent because the customer wrote "URGENT", which the model can't separate from the ones who write it about everything. That's the ceiling on precision here.

</details>

```python
# Check your answer
assert urgent_recall >= 0.85, f"Urgent recall should stay near the 0.9 target, got {urgent_recall:.3f}"
assert urgent_precision > test["urgent"].mean(), "Flags should be more precise than flagging at random"
print("✓ Correct")
```

---

## Milestone 4: Read the Mistakes

Build `errors`: the misrouted test tickets with their text, true team, predicted team and the model's confidence (highest class probability), sorted from most to least confident. Then list the five terms with the largest coefficients for each team in `top_terms`.

<details>
<summary>Solution</summary>

```python
test_prob = team_model.predict_proba(test["text"])
errors = (test.assign(predicted=team_pred, confidence=test_prob.max(1))
              .loc[lambda d: d["team"] != d["predicted"], ["text", "team", "predicted", "confidence"]]
              .sort_values("confidence", ascending=False))

union, clf = team_model[0], team_model[-1]
names = union.get_feature_names_out()
unigram = np.array([n.startswith("words__") and " " not in n for n in names])     # single words read best
top_terms = {team: [names[unigram][i].split("__", 1)[1] for i in np.argsort(-coef[unigram])[:5]]
             for team, coef in zip(clf.classes_, clf.coef_)}
print(len(errors), "misrouted")
errors.head(8)
```

**How it works**

- Confident mistakes are the most informative: often the ticket really is about two things, or the label itself is debatable.
- The top terms are a sanity check. You want "refund" and "charged" for billing; seeing "order" or "thanks" there would mean the model learned noise.
- `get_feature_names_out()` prefixes each term with its source (`words__` or `chars__`). Keeping single words only makes the list easy to read; character pieces like `"efun"` are useful to the model but not to a person.

</details>

```python
# Check your answer
assert len(errors) == (test["team"] != team_pred).sum() and errors["confidence"].is_monotonic_decreasing
assert set(top_terms) == {"billing", "delivery", "technical", "account"} and all(len(v) == 5 for v in top_terms.values())
print("✓ Correct")
```

---

## Milestone 5: Route With a Human Fallback

Write `route(texts, min_confidence)` that returns a DataFrame with `team` (or `"human review"` when the top probability is below `min_confidence`), `confidence` and `urgent`. Then build `tradeoff`: for thresholds 0.5 to 0.95 in steps of 0.05, the share of test tickets handled automatically and the accuracy on those tickets.

<details>
<summary>Solution</summary>

```python
def route(texts, min_confidence=0.8):
    texts = pd.Series(texts)
    prob = team_model.predict_proba(texts)
    conf = prob.max(1)
    team = np.where(conf >= min_confidence, team_model.classes_[prob.argmax(1)], "human review")
    urgent = urgent_model.predict_proba(texts)[:, 1] >= urgent_threshold
    return pd.DataFrame({"text": texts.to_numpy(), "team": team, "confidence": conf.round(3), "urgent": urgent})

rows = []
for t in np.round(np.arange(0.5, 0.96, 0.05), 2):
    r = route(test["text"], t)
    auto = r["team"] != "human review"
    rows.append({"threshold": t, "automated": auto.mean(),
                 "accuracy_when_automated": (r.loc[auto, "team"].to_numpy() == test["team"].to_numpy()[auto]).mean()})
tradeoff = pd.DataFrame(rows).set_index("threshold").round(3)

print(route(["my refnd never came, charged twice!!", "app shows error 500 when i pay", "hello"]).to_string(index=False))
tradeoff
```

**How it works**

- Raising the confidence bar sends more tickets to people and makes the automated ones more accurate. The table puts numbers on that trade-off so the help desk can choose.
- A ticket that says only "hello" gets low confidence and goes to review, which is the right outcome.
- Urgency is predicted separately, so an urgent ticket is flagged even when its team is unclear.

</details>

```python
# Check your answer
assert tradeoff["automated"].is_monotonic_decreasing, "A higher bar should automate fewer tickets"
assert tradeoff["accuracy_when_automated"].iloc[-1] >= tradeoff["accuracy_when_automated"].iloc[0]
assert route(["hello"], 0.8)["team"].iloc[0] == "human review"
print("✓ Correct")
```

---

## Stretch Goals

- Replace TF-IDF with sentence embeddings (see the LLMs & RAG sheet) and compare macro F1 and speed.
- Use an LLM with a prompt that lists the four teams, and compare its accuracy and cost per ticket with your model.
- Handle tickets about two issues properly: predict a set of teams with a multi-label model.

## Put It in Your Portfolio

Use real support text, such as the Customer Support on Twitter dataset or the Bitext customer support dataset (both on Kaggle or Hugging Face). Lead with the trade-off table: "at 0.8 confidence, 85% of tickets route automatically with 97% accuracy." That sentence is what a support manager cares about.
