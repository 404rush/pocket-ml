# Regex for Data Cleaning Cheat Sheet

> The patterns you reuse constantly to fix and extract from messy text columns.

---

## Setup

```python
import re
import pandas as pd
```

---

## Core Syntax

| Pattern | Matches |
|---------|---------|
| `\d` / `\D` | Digit / non-digit |
| `\w` / `\W` | Letter, digit or `_` / anything else |
| `\s` / `\S` | Whitespace / non-whitespace |
| `.` | Any character except newline |
| `^` / `$` | Start / end of string (or line with `re.M`) |
| `\b` | Word boundary |
| `[abc]` / `[^abc]` | One of a, b, c / anything except those |
| `[a-z0-9]` | A range |
| `*` / `+` / `?` | 0 or more / 1 or more / 0 or 1 |
| `{3}` / `{2,4}` / `{2,}` | Exactly 3 / 2 to 4 / 2 or more |
| `*?` / `+?` | Lazy versions: match as little as possible |
| `(...)` | Capture group |
| `(?:...)` | Group without capturing |
| `(?P<name>...)` | Named group |
| `a\|b` | a or b |
| `\.` `\$` `\(` | Escaped special characters |

Always write patterns as raw strings: `r"\d+"`.

---

## The `re` Module

```python
text = "Order #123 shipped 2024-03-15, order #456 pending"

re.search(r"\d+", text)                 # first match object (or None)
re.search(r"\d+", text).group()         # '123'
re.match(r"Order", text)                # only at the start
re.fullmatch(r"\d{6}", "110001")        # whole string must match: use for validation
re.findall(r"#(\d+)", text)             # ['123', '456']  (returns the group)
[m.span() for m in re.finditer(r"#\d+", text)]   # positions
re.sub(r"\d", "X", text)                # replace
re.sub(r"\s+", " ", "a   b \n c")        # collapse whitespace
re.split(r"[,;]\s*", "a, b;c")           # ['a', 'b', 'c']
re.subn(r"\d", "", text)                # (new_text, number_of_replacements)
```

---

## Flags & Compiled Patterns

```python
re.findall(r"order", text, flags=re.IGNORECASE)     # also re.I
re.findall(r"^\w+", "one\ntwo", flags=re.M)        # ^ and $ per line
re.findall(r"a.c", "a\nc", flags=re.S)             # . matches newline too

ORDER_ID = re.compile(r"#(?P<id>\d+)")              # compile once, reuse many times
ORDER_ID.findall(text)

PHONE = re.compile(r"""
    (?:\+91[\s-]?)?     # optional country code
    [6-9]\d{4}          # first five digits
    [\s-]?\d{5}         # last five
""", re.VERBOSE)                                    # whitespace and comments allowed
PHONE.search("Call +91 98765 43210 now").group()
```

---

## Groups

```python
m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
m.group(0)            # whole match: '2024-03-15'
m.group(1)            # '2024'
m.groups()            # ('2024', '03', '15')

m = re.search(r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})", text)
m["year"], m.groupdict()

re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\3/\2/\1", text)          # backreferences: 15/03/2024
re.sub(r"(?P<y>\d{4})-(?P<m>\d{2})", r"\g<m>.\g<y>", text)     # named backreferences
re.sub(r"\d+", lambda m: str(int(m.group()) * 2), "3 apples, 5 pears")   # function replacement
re.search(r"\b(\w+) \1\b", "this is is a typo").group(1)       # repeated word: 'is'
```

---

## Lookarounds

Match based on what is next to the text, without including it.

```python
re.findall(r"\d+(?= kg)", "5 kg, 7 lb, 9 kg")        # followed by " kg": ['5', '9']
re.findall(r"(?<=\$)\d+", "$40 or €30 or $25")       # preceded by "$": ['40', '25']
re.findall(r"\b\d+\b(?! kg)", "5 kg 7 lb")           # NOT followed by " kg": ['7']
re.fullmatch(r"(?=.*\d)(?=.*[A-Z]).{8,}", "Secret123")   # password rule: digit + capital + 8 chars
```

---

## Regex in Pandas

```python
s = pd.Series(["Item A: $1,200", "Item B: $350.50", None, "Item C: free"])

s.str.contains(r"\$\d", na=False)                 # boolean mask (na=False treats None as no match)
s.str.match(r"Item [AB]")                         # anchored at the start
s.str.fullmatch(r"Item \w: \$[\d,.]+")
s.str.extract(r"\$([\d,.]+)", expand=False)        # first group -> Series
s.str.extract(r"Item (?P<item>\w): (?P<price>.+)") # named groups -> columns
s.str.extractall(r"(\d+)")                         # every match, one row each
s.str.findall(r"\d+")                              # list per row
s.str.count(r"\d")
s.str.replace(r"\s+", " ", regex=True)            # regex=True is required for patterns
s.str.split(r":\s*", regex=True, expand=True)
```

---

## Cleaning Recipes

```python
s = pd.Series(["  Hello,   World!! ", "$1,234.50", "<b>Bold</b> text", "Visit https://x.com/a?b=1",
               "Café ☕ naïve", "(+91) 98765-43210"])

s.str.strip().str.replace(r"\s+", " ", regex=True)       # trim and collapse whitespace
s.str.replace(r"[^\w\s]", "", regex=True)                # remove punctuation
s.str.replace(r"<[^>]+>", "", regex=True)                # strip HTML tags
s.str.replace(r"https?://\S+|www\.\S+", "", regex=True)  # remove URLs
s.str.replace(r"\D", "", regex=True)                     # keep digits only
s.str.replace(r"[^\x00-\x7F]", "", regex=True)           # drop non-ASCII characters
s.str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")   # Café -> Cafe

# "$1,234.50" -> 1234.5
pd.to_numeric(s.str.replace(r"[^\d.]", "", regex=True), errors="coerce")

# Standardize inconsistent labels
city = pd.Series(["New Delhi", "new-delhi", "NEW  DELHI", "Delhi NCR"])
city.str.lower().str.replace(r"[\s-]+", " ", regex=True).str.replace(r"^(new )?delhi.*", "delhi", regex=True)
```

---

## Extraction Recipes

```python
t = pd.Series(["Mail bob.smith+ml@mail.co.in today", "Weight: 5.5kg", "Ref 2024-03-15 / 15/03/2024",
               "Price ₹1,499", "@rush loved #DataScience", "IP 192.168.0.1"])

t.str.extract(r"([\w.+-]+@[\w-]+(?:\.[\w-]+)+)", expand=False)   # email
t.str.extract(r"(\d+(?:\.\d+)?)\s*kg", expand=False)             # number before a unit
t.str.extract(r"(\d{4}-\d{2}-\d{2})", expand=False)              # ISO date
t.str.extract(r"(\d{2}/\d{2}/\d{4})", expand=False)              # DD/MM/YYYY
t.str.extract(r"₹\s?([\d,]+)", expand=False)                     # rupee amount
t.str.findall(r"#(\w+)")                                         # hashtags
t.str.findall(r"@(\w+)")                                         # mentions
t.str.extract(r"\b((?:\d{1,3}\.){3}\d{1,3})\b", expand=False)    # IPv4 (format only)
```

| Need | Pattern |
|------|---------|
| Integer | `-?\d+` |
| Decimal | `-?\d+(?:\.\d+)?` |
| Number with commas | `\d{1,3}(?:,\d{3})*(?:\.\d+)?` |
| Indian mobile | `(?:\+91[\s-]?)?[6-9]\d{9}` |
| Indian PIN code | `\b[1-9]\d{5}\b` |
| ISO date | `\d{4}-\d{2}-\d{2}` |
| Time (24h) | `([01]\d\|2[0-3]):[0-5]\d` |
| Hex color | `#(?:[0-9a-fA-F]{3}){1,2}\b` |
| Whitespace runs | `\s+` |

These patterns check the format, not validity (`2024-02-31` matches the date pattern). Parse with `pd.to_datetime(..., errors="coerce")` afterwards.

---

## Clean Column Names

```python
df = pd.DataFrame(columns=["Customer Name", " Order-Date ", "Total ($)", "customerID"])
df.columns = (df.columns.str.strip()
              .str.replace(r"([a-z])([A-Z])", r"\1_\2", regex=True)   # camelCase -> camel_Case
              .str.lower()
              .str.replace(r"\W+", "_", regex=True)
              .str.strip("_"))
list(df.columns)   # ['customer_name', 'order_date', 'total', 'customer_id']
```

---

## Gotchas

```python
# Greedy vs lazy
html = "<b>one</b><b>two</b>"
re.findall(r"<b>.*</b>", html)     # ['<b>one</b><b>two</b>']  one big match
re.findall(r"<b>.*?</b>", html)    # ['<b>one</b>', '<b>two</b>']

# findall returns groups, not whole matches, when the pattern has groups
re.findall(r"(\d)+", "123")        # ['3']
re.findall(r"(?:\d)+", "123")      # ['123']

# Escape user input before putting it in a pattern
re.escape("price (USD) $5.00")

# Literal replace in pandas: regex=False is the default for .str.replace
pd.Series(["a.b"]).str.replace(".", "-")               # 'a-b' (literal dot)
pd.Series(["a.b"]).str.replace(".", "-", regex=True)   # '---' (dot means any character)
```

- Regex is the wrong tool for parsing full HTML, JSON or CSV. Use a parser (`BeautifulSoup`, `json`, `pd.read_csv`).
- Test patterns on [regex101.com](https://regex101.com) with the Python flavor selected.
