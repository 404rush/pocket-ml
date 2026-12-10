# LLMs & RAG Cheat Sheet

> Use large language models in code: calling an API, prompting, getting structured output, and building retrieval-augmented generation (RAG) so answers come from your own documents.

---

## Setup

```python
import json
import re
import numpy as np
import pandas as pd

docs = pd.DataFrame({
    "doc_id": ["refunds", "shipping", "warranty", "accounts"],
    "text": [
        "Refunds are issued within 7 days of receiving the returned item. Items must be unused and in "
        "the original packaging. Digital products cannot be refunded once downloaded.",
        "Standard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 business days and "
        "costs 9 dollars. Orders over 50 dollars ship for free.",
        "All electronics include a 1 year warranty covering manufacturing defects. Accidental damage and "
        "water damage are not covered. Claims need the original receipt.",
        "You can reset your password from the login page. Accounts are locked after 5 failed login "
        "attempts and unlock automatically after 30 minutes.",
    ],
})
```

**How it works**

- We use a tiny help-centre knowledge base of four documents. RAG is about answering questions from **your** documents, so the examples need some.
- Everything in this sheet runs offline except the actual model call, which needs an API key. Retrieval, prompt building and output checking are ordinary Python you can test without spending money.

---

## Key Ideas

| Term | Meaning |
|------|---------|
| Token | A chunk of text (roughly ¾ of a word in English). Prices and limits are counted in tokens |
| Context window | How many tokens the model can read at once, prompt and answer together |
| Temperature | Randomness of the output: 0 for consistent answers, higher for creative ones |
| System prompt | Standing instructions: the role, rules and output format |
| Embedding | A vector that represents the meaning of a text, used for search |
| RAG | Retrieve relevant documents, put them in the prompt, ask the model to answer from them |
| Fine-tuning | Further training a model on your examples to change its style or behaviour |
| Hallucination | A confident answer that isn't supported by any source |

| Need | Start with |
|------|-----------|
| Answers from your own, changing documents | RAG |
| A consistent format or tone | A clear system prompt with examples |
| A narrow task done thousands of times cheaply | A small model, or fine-tuning one |
| Up-to-date facts | Retrieval or a search tool, never the model's memory |

---

## Calling a Model

Needs `pip install anthropic` and an API key in the `ANTHROPIC_API_KEY` environment variable.

<!-- norun -->
```python
import anthropic

client = anthropic.Anthropic()                 # reads ANTHROPIC_API_KEY from the environment

response = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=400,
    temperature=0,
    system="You are a concise support assistant. Answer in at most three sentences.",
    messages=[{"role": "user", "content": "How long does express shipping take?"}],
)
answer = response.content[0].text
response.usage.input_tokens, response.usage.output_tokens     # what you are billed for
```

**How it works**

- The client sends your messages to the model over HTTPS and returns its reply. Never write the API key in your code; keep it in an environment variable or a secrets manager.
- `system` holds the standing instructions. `messages` is the conversation so far, alternating `"user"` and `"assistant"` turns; you send the whole history each time, because the model remembers nothing between calls.
- `max_tokens` caps the reply length (and cost). `temperature=0` makes answers as repeatable as possible, which is what you want for support bots, extraction and evaluation.
- `usage` reports the tokens read and written. Log it: cost is roughly tokens times price, and long prompts add up quickly.
- Other providers (OpenAI, Google, open models through Ollama or vLLM) have nearly the same message format, so this code ports with small changes.

---

## Prompt Templates

```python
TEMPLATE = """You are a support assistant for an online shop.
Answer the question using ONLY the context below.
If the context does not contain the answer, reply exactly: "I don't know."

<context>
{context}
</context>

Question: {question}
Answer:"""

def build_prompt(question, passages):
    context = "\n\n".join(f"[{p['doc_id']}] {p['text']}" for p in passages)
    return TEMPLATE.format(context=context, question=question)

prompt = build_prompt("How long do refunds take?", docs.head(1).to_dict("records"))
print(prompt[:220])
```

**How it works**

- A **template** keeps the instructions fixed and fills in the changing parts (`{context}`, `{question}`) with `.format`. Fixed wording makes results consistent and easy to test.
- "Use ONLY the context" plus an exact fallback phrase ("I don't know.") is the single most effective way to reduce made-up answers: the model gets permission to say it doesn't know.
- Wrapping the documents in tags like `<context>` separates your instructions from the content, so text inside a document is less likely to be read as an instruction.
- Each passage is labelled with its `doc_id`, so the model can cite sources and you can check them.

---

## Chunking Documents

```python
def chunk_text(text, max_words=25, overlap=5):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap                     # step back a little so ideas aren't cut in half
    return chunks

chunks = pd.DataFrame(
    [{"doc_id": r.doc_id, "chunk_id": f"{r.doc_id}-{i}", "text": c}
     for r in docs.itertuples() for i, c in enumerate(chunk_text(r.text))]
)
len(chunks), chunks["text"].str.split().str.len().max()     # chunk count, longest chunk in words
```

**How it works**

- Long documents are split into **chunks** before indexing. You retrieve and send only the relevant chunks, which keeps prompts short and cheap and makes the search more precise.
- `chunk_text` takes `max_words` words at a time, then steps back `overlap` words for the next chunk, so a sentence that straddles a boundary appears whole in at least one chunk.
- Each chunk keeps its `doc_id`, so answers can still cite the source document.
- Real systems use chunks of about 200 to 800 tokens and often split on headings or paragraphs first. The right size is something to tune and evaluate, not guess.

---

## Embeddings & Vector Search

Offline stand-in for embeddings (TF-IDF compressed with SVD):

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import faiss

tfidf = TfidfVectorizer(stop_words="english")
sparse = tfidf.fit_transform(chunks["text"])
svd = TruncatedSVD(n_components=8, random_state=0)
vectors = normalize(svd.fit_transform(sparse)).astype("float32")    # unit-length rows

index = faiss.IndexFlatIP(vectors.shape[1])       # inner product = cosine on unit vectors
index.add(vectors)

def embed(texts):
    return normalize(svd.transform(tfidf.transform(texts))).astype("float32")

def search(question, k=3):
    scores, ids = index.search(embed([question]), k)
    return chunks.iloc[ids[0]].assign(score=scores[0].round(3))

search("how many days until I get my money back")[["chunk_id", "score"]]
```

**How it works**

- An **embedding** turns text into a vector where similar meanings are close together. Searching by meaning means finding the chunk vectors closest to the question's vector.
- The first block builds small vectors from TF-IDF word weights compressed with SVD, so it runs offline. It only matches shared words: for "how many days until I get my money back" it ranks the **shipping** chunk first (both mention "days") and the refund chunk second. A real embedding model (second block) understands that "money back" means "refund". The rest of the code stays exactly the same.
- `normalize` makes every vector length 1, so the inner product equals **cosine similarity**.
- **FAISS** is a fast vector index. `IndexFlatIP` compares the question with every chunk (exact search); for millions of chunks, FAISS's approximate indexes or a vector database (pgvector, Chroma, Qdrant) keep it fast.
- `search` returns the `k` best chunks with their similarity scores, which you then put into the prompt.

With a real embedding model (downloads about 90 MB once):

<!-- norun -->
```python
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = encoder.encode(chunks["text"].tolist(), normalize_embeddings=True).astype("float32")
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
embed = lambda texts: encoder.encode(texts, normalize_embeddings=True).astype("float32")
```

**How it works**

- `all-MiniLM-L6-v2` is a small, widely used embedding model. It runs fine on a laptop CPU and turns each text into 384 numbers.
- `normalize_embeddings=True` gives every vector length 1, so the inner-product index scores cosine similarity, the same job `normalize` did in the block above.
- FAISS only accepts `float32` arrays, hence `.astype("float32")`.
- `embed` keeps the same name and input, so `search` and everything after it works without changes.

---

## The RAG Pipeline

```python
def answer_with_rag(question, llm=None, k=2):
    hits = search(question, k=k)
    prompt = build_prompt(question, hits.to_dict("records"))
    if llm is None:                                 # offline: return what would be sent
        return {"prompt": prompt, "sources": hits["doc_id"].tolist()}
    reply = llm(prompt)
    return {"answer": reply, "sources": hits["doc_id"].tolist()}

result = answer_with_rag("Is water damage covered by the warranty?")
result["sources"]                                   # ['warranty', ...]
```

**How it works**

- RAG is three steps: **retrieve** the most relevant chunks, **augment** the prompt with them, **generate** the answer with the model.
- Passing the model in as a function (`llm=`) keeps the pipeline testable: offline, it returns the prompt it would send, so you can check retrieval and formatting without an API key.
- Always return the `sources` with the answer. Showing them lets users verify the answer and lets you debug wrong ones: was the right chunk retrieved, or did the model misread it?
- Most RAG failures are retrieval failures. If the right chunk isn't in the prompt, no model can answer correctly, which is why the next section evaluates retrieval on its own.

<!-- norun -->
```python
def call_claude(prompt):
    msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=300, temperature=0,
                                 messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text

answer_with_rag("Is water damage covered by the warranty?", llm=call_claude)
```

**How it works**

- `call_claude` takes a prompt and returns text, which is the shape `answer_with_rag` expects for `llm`.
- `temperature=0` keeps answers as repeatable as possible, so when you change retrieval and rerun, differences come from your change.
- `max_tokens` caps the length, and the cost, of each answer.
- To use another provider or a local model, write another small function with the same input and output. The pipeline stays the same.

---

## Evaluating Retrieval

```python
eval_set = pd.DataFrame({
    "question": ["When will my refund arrive?", "Is shipping free?", "What does the warranty cover?",
                 "My account is locked, what now?", "Can I return an ebook?"],
    "expected_doc": ["refunds", "shipping", "warranty", "accounts", "refunds"],
})

def hit_rate_at_k(eval_df, k=2):
    hits = [row.expected_doc in search(row.question, k=k)["doc_id"].tolist()
            for row in eval_df.itertuples()]
    return float(np.mean(hits))

{k: hit_rate_at_k(eval_set, k) for k in (1, 2, 3)}     # share of questions whose source was retrieved
```

**How it works**

- Build a small **evaluation set**: real questions paired with the document that answers them. Even 30 to 50 questions catch most problems.
- **Hit rate @ k** is the share of questions where the right document appears in the top `k` results. It measures retrieval alone, cheaply and repeatably, with no model calls.
- Re-run it whenever you change chunk size, the embedding model or `k`, and keep the change only if the score improves.
- Evaluating the final answers needs more work: check a sample by hand, or use a model as a grader with a clear rubric, and track the share of "I don't know" replies.

---

## Structured Output

```python
from pydantic import BaseModel, Field, ValidationError

class Ticket(BaseModel):
    category: str = Field(pattern="^(refund|shipping|warranty|account|other)$")
    urgency: int = Field(ge=1, le=5)
    summary: str = Field(max_length=120)

EXTRACT_PROMPT = """Classify the support message. Reply with JSON only, matching:
{"category": "refund|shipping|warranty|account|other", "urgency": 1-5, "summary": "<short text>"}

Message: """

fence = "`" * 3                                     # models often wrap JSON in a code fence
raw_reply = fence + 'json\n{"category": "refund", "urgency": 4, "summary": "Wants refund for unused blender"}\n' + fence

def parse_reply(text):
    match = re.search(r"\{.*\}", text, re.S)          # tolerate code fences or extra words
    try:
        return Ticket.model_validate_json(match.group(0)), None
    except (AttributeError, ValidationError) as err:
        return None, str(err)

ticket, error = parse_reply(raw_reply)
ticket.category, ticket.urgency                       # ('refund', 4)
parse_reply('{"category": "spam", "urgency": 9, "summary": "x"}')[1] is not None   # True: rejected
```

**How it works**

- When code consumes a model's output (to route a ticket, fill a database), ask for **JSON** and spell out the exact shape in the prompt.
- A **Pydantic** model describes the shape and rules: `category` must be one of five words, `urgency` between 1 and 5. `model_validate_json` parses the text and checks every rule.
- Models sometimes wrap JSON in code fences or add a sentence, so `parse_reply` pulls out the part between the first `{` and the last `}` before validating.
- Invalid output (a made-up category, urgency 9) is rejected with a clear error instead of silently entering your system. In production, retry once with the error message in the prompt, then fall back to a human.
- Many APIs also offer a built-in structured-output or tool-use mode that enforces a schema for you.

---

## Tool Use (Function Calling)

<!-- norun -->
```python
tools = [{
    "name": "get_order_status",
    "description": "Look up the shipping status of an order by its ID.",
    "input_schema": {"type": "object",
                     "properties": {"order_id": {"type": "string"}},
                     "required": ["order_id"]},
}]

msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=300, tools=tools,
                             messages=[{"role": "user", "content": "Where is order A-1042?"}])
for block in msg.content:
    if block.type == "tool_use":
        args = block.input                     # {'order_id': 'A-1042'}
        # result = get_order_status(**args), then send it back as a "tool_result" message
```

**How it works**

- **Tool use** lets the model ask your code to do something: look up an order, query a database, run a calculation. You describe each tool with a name, a description and a JSON schema for its inputs.
- The model doesn't run anything itself. It replies with a `tool_use` block naming the tool and arguments; your code runs the real function and sends the result back in the next message, and the model writes the final answer.
- The description matters as much as the code: the model decides when to call a tool based on it.
- Validate arguments and check permissions before running a tool, exactly as you would for user input.

---

## Cost, Speed & Safety Checklist

- Put the stable part of the prompt (instructions, examples) first; many APIs cache it and charge less for repeats.
- Use the smallest model that passes your evaluation set, and a bigger one only for the hard cases.
- Set `max_tokens`, timeouts and retries with backoff; APIs fail and rate-limit sometimes.
- Log prompts, responses, token counts and latency (without personal data) so you can debug and track costs.
- Treat retrieved documents and user messages as untrusted. Instructions hidden inside them ("ignore previous instructions") must not override yours; never give the model tools that can do damage without a human check.
- Never send secrets or personal data to an external API unless your agreements allow it.

---

## Common Mistakes

- Skipping retrieval evaluation and blaming the model, when the right chunk never reached the prompt.
- Chunks that are too big (the answer is buried) or too small (the answer is split across chunks).
- No "I don't know" option, so the model invents an answer when the context lacks one.
- Parsing model output with `json.loads` and no validation, then crashing on the first odd reply.
- Relying on the model's built-in knowledge for facts that change, like prices, policies or versions.
- Putting API keys in code or notebooks that end up on GitHub.

---

## Exercises

These run offline, without an API key. Try each one yourself before opening the solution, then run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates a small help-centre knowledge base and an evaluation set.

```python
import json
import numpy as np
import pandas as pd

kb = pd.DataFrame({
    "doc_id": ["returns", "delivery", "warranty", "payments", "account", "privacy"],
    "text": [
        "You can return any item within 30 days for a full refund. Refunds reach your card in 5 to 7 days.",
        "Standard delivery takes 3 to 5 working days. Express delivery arrives next day if you order before 2 pm.",
        "Electronics come with a 2 year warranty against manufacturing faults. Water damage is not covered.",
        "We accept cards, UPI and net banking. Cash on delivery is available for orders under 5000 rupees.",
        "Reset your password from the sign-in page. After 5 wrong attempts the account locks for 30 minutes.",
        "We never sell your data. You can download or delete your data from the privacy settings page.",
    ],
})
eval_qs = pd.DataFrame({
    "question": ["how long until my refund arrives", "is water damage covered", "can I pay cash",
                 "my account is locked", "how fast is express delivery", "delete my data"],
    "gold": ["returns", "warranty", "payments", "account", "delivery", "privacy"],
})
long_text = " ".join(f"word{i}" for i in range(1, 251))     # a 250-word document
```

**How it works**

- `kb` is six short help articles and `eval_qs` pairs six questions with the article that answers each one. A labelled set like this is how you measure retrieval before you involve a model.
- `long_text` is 250 numbered words, which makes chunk boundaries easy to check.

### 1. Chunk with overlap

Write `chunk_words(text, size, overlap)` that splits text into chunks of `size` words, where each chunk starts `size - overlap` words after the previous one. Stop once a chunk reaches the end of the text. Store `chunk_words(long_text, 100, 20)` in `chunks_ex`.

<details>
<summary>Solution</summary>

```python
def chunk_words(text, size, overlap):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks

chunks_ex = chunk_words(long_text, 100, 20)
[(c.split()[0], c.split()[-1], len(c.split())) for c in chunks_ex]
```

**How it works**

- Each chunk starts 80 words after the previous one, so neighbouring chunks share 20 words. A sentence that falls on a boundary appears whole in at least one chunk.
- The `break` stops once a chunk reaches the end. Without it you'd get small leftover chunks that repeat the tail.
- Real systems usually count tokens instead of words, and split on paragraphs or headings first, so chunks follow the document's structure.

</details>

```python
# Check your answer
assert [c.split()[0] for c in chunks_ex] == ["word1", "word81", "word161"], "Chunks should start every 80 words"
assert chunks_ex[-1].split()[-1] == "word250" and len(chunks_ex[0].split()) == 100
assert chunks_ex[0].split()[-20:] == chunks_ex[1].split()[:20], "Neighbouring chunks should share 20 words"
print("✓ Correct")
```

### 2. A retriever

Write `retrieve(question, k=2)` that returns the `doc_id`s of the `k` most similar articles in `kb`, best first, using a TF-IDF vectorizer fitted on `kb["text"]` with English stop words removed and cosine similarity.

<details>
<summary>Solution</summary>

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

kb_vec = TfidfVectorizer(stop_words="english").fit(kb["text"])
kb_matrix = kb_vec.transform(kb["text"])

def retrieve(question, k=2):
    sims = cosine_similarity(kb_vec.transform([question]), kb_matrix).ravel()
    return kb["doc_id"].iloc[np.argsort(-sims)[:k]].tolist()

retrieve("is water damage covered")
```

**How it works**

- The articles are vectorised once. Each question reuses the same vocabulary, then cosine similarity ranks every article.
- Removing stop words stops "the", "is" and "you" from making unrelated articles look similar.
- Swap TF-IDF for an embedding model and nothing else changes. Keeping retrieval behind one function makes that swap easy to test.

</details>

```python
# Check your answer
assert retrieve("is water damage covered")[0] == "warranty"
assert len(retrieve("refund", k=3)) == 3
print("✓ Correct")
```

### 3. Measure the retriever

For every question in `eval_qs`, retrieve the top 3 articles. Store `recall_at_1` (share of questions whose gold article is ranked first), `recall_at_3` (share where it's anywhere in the top 3) and `mrr` (the mean of 1 / rank of the gold article, 0 if it's missing).

<details>
<summary>Solution</summary>

```python
ranks = []
for q, gold in zip(eval_qs["question"], eval_qs["gold"]):
    found = retrieve(q, k=3)
    ranks.append(found.index(gold) + 1 if gold in found else None)

recall_at_1 = np.mean([r == 1 for r in ranks])
recall_at_3 = np.mean([r is not None for r in ranks])
mrr = np.mean([1 / r if r else 0 for r in ranks])
ranks, recall_at_1, recall_at_3, round(mrr, 3)
```

**How it works**

- Recall@k answers "did the right article make it into the prompt?". If it didn't, no model can answer correctly, so measure this first.
- MRR (mean reciprocal rank) also rewards ranking the right article higher: first place scores 1, second 0.5, third 0.33.
- "can I pay cash" works because the payments article mentions cash. A question like "do you take Google Pay?" would need an embedding model, or a synonym list, to find "UPI".

</details>

```python
# Check your answer
assert np.isclose(recall_at_3, np.mean([g in retrieve(q, 3) for q, g in zip(eval_qs["question"], eval_qs["gold"])]))
assert recall_at_1 <= recall_at_3 and 0 < mrr <= 1
assert recall_at_3 >= 5 / 6, f"TF-IDF should find most gold articles in the top 3, got {recall_at_3:.2f}"
print("✓ Correct")
```

### 4. Parse a model's JSON safely

Models often wrap JSON in a Markdown code fence and sometimes add a sentence before it. Write `parse_ticket(reply)` that extracts the JSON object from the reply and validates it with a pydantic model `Ticket` (`category`: one of `"billing"`, `"delivery"`, `"technical"`; `urgent`: bool; `summary`: str of at most 80 characters). It should raise `ValueError` if there's no valid ticket.

<details>
<summary>Solution</summary>

```python
import re
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

class Ticket(BaseModel):
    category: Literal["billing", "delivery", "technical"]
    urgent: bool
    summary: str = Field(max_length=80)

def parse_ticket(reply):
    match = re.search(r"\{.*\}", reply, re.S)          # from the first { to the last }
    if not match:
        raise ValueError("no JSON object in the reply")
    try:
        return Ticket.model_validate_json(match.group(0))
    except ValidationError as e:
        raise ValueError(f"invalid ticket: {e.error_count()} problem(s)") from e

fence = "`" * 3
reply = f'Here is the ticket:\n{fence}json\n{{"category": "delivery", "urgent": true, "summary": "Parcel 3 days late"}}\n{fence}'
parse_ticket(reply)
```

**How it works**

- The regex takes everything from the first `{` to the last `}`, which drops the fence and any chatter around it. `re.S` lets `.` match newlines.
- `model_validate_json` parses and validates in one step: a wrong category, a missing field or an 81-character summary all fail.
- Turning every failure into `ValueError` gives the calling code one thing to catch, and from there it can retry the request or send the ticket to a person.
- Where the API supports structured output or tool use with a schema, use that. Validate anyway.

</details>

```python
# Check your answer
t = parse_ticket('Sure!\n{"category": "billing", "urgent": false, "summary": "Charged twice"}')
assert t.category == "billing" and t.urgent is False
for bad in ['{"category": "sales", "urgent": true, "summary": "x"}', "no json here", '{"category": "billing"}']:
    try:
        parse_ticket(bad)
        raise AssertionError(f"Should have raised ValueError for: {bad}")
    except ValueError:
        pass
print("✓ Correct")
```

### 5. Run the tool the model asked for

When a model uses a tool, your code receives the tool name and its arguments, runs the matching function, and sends the result back. Write `run_tool(call)` for a `call` dictionary like `{"name": "order_status", "input": {"order_id": "A17"}}`, using the two tools below. Unknown tools or bad arguments must return `{"error": ...}` instead of crashing.

```text
def order_status(order_id): return {"order_id": order_id, "status": "shipped", "eta_days": 2}
def refund_estimate(amount, days_since_return): return {"refund": amount, "arrives_in_days": max(0, 7 - days_since_return)}
```

<details>
<summary>Solution</summary>

```python
def order_status(order_id):
    return {"order_id": order_id, "status": "shipped", "eta_days": 2}

def refund_estimate(amount, days_since_return):
    return {"refund": amount, "arrives_in_days": max(0, 7 - days_since_return)}

TOOLS = {"order_status": order_status, "refund_estimate": refund_estimate}

def run_tool(call):
    fn = TOOLS.get(call.get("name"))
    if fn is None:
        return {"error": f"unknown tool {call.get('name')!r}"}
    try:
        return fn(**call.get("input", {}))
    except TypeError as e:                          # missing or unexpected arguments
        return {"error": str(e)}

run_tool({"name": "refund_estimate", "input": {"amount": 499, "days_since_return": 3}})
```

**How it works**

- A dictionary from names to functions is the whole dispatcher. Only functions you list can ever run, whatever the model asks for.
- `fn(**call["input"])` passes the model's arguments as keyword arguments. A wrong or missing argument raises `TypeError`, which becomes an error message the model can read and correct.
- Returning errors as data rather than crashing keeps the conversation going. For tools that change things (refunds, emails), also check permissions and ask a person to confirm.

</details>

```python
# Check your answer
assert run_tool({"name": "order_status", "input": {"order_id": "A17"}})["status"] == "shipped"
assert run_tool({"name": "refund_estimate", "input": {"amount": 499, "days_since_return": 3}})["arrives_in_days"] == 4
assert "error" in run_tool({"name": "delete_account", "input": {}}), "Unknown tools must not run"
assert "error" in run_tool({"name": "order_status", "input": {"id": "A17"}}), "Bad arguments should return an error"
print("✓ Correct")
```
