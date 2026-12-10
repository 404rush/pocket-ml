# Regex for Data Cleaning Cheat Sheet

> The patterns you reuse constantly to fix and extract from messy text columns.

---

## Setup

```python
import re
import pandas as pd
```

**How it works**

- `re` is Python's built-in regular expression module, and pandas uses the same syntax in its `.str` methods.
- Regular expressions describe text **patterns** (like "four digits, a dash, two digits") instead of exact text, which is what messy real-world data needs.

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

**How it works**

- `re.search` finds the **first** match anywhere and returns a match object (or `None`); `.group()` gives the matched text.
- `re.match` only matches at the start of the string, and `re.fullmatch` requires the **whole** string to match, which makes it the right tool for validating input like a PIN code.
- `re.findall` returns every match. If the pattern has a group in parentheses, it returns just the group, so `#(\d+)` gives the numbers without `#`.
- `re.finditer` returns match objects so you can get positions with `.span()`.
- `re.sub` replaces matches, `re.split` splits on a pattern (here a comma or semicolon plus optional spaces) and `re.subn` also reports how many replacements were made.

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

**How it works**

- Flags change how matching works: `re.IGNORECASE` ignores case, `re.M` makes `^` and `$` match at every line, and `re.S` lets `.` match newlines too.
- `re.compile` builds a pattern object once. It's faster when used many times and lets you give the pattern a meaningful name like `ORDER_ID`.
- `(?P<id>...)` names a group so you can access it as `m["id"]`.
- `re.VERBOSE` ignores whitespace and allows `#` comments inside the pattern, so you can split a complex pattern into readable, commented lines. The phone pattern accepts an optional `+91`, then a mobile number starting with 6 to 9.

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

**How it works**

- Parentheses create **groups**. `group(0)` is the whole match, `group(1)` the first group, and `groups()` returns them all as a tuple.
- Named groups (`?P<year>`) are clearer, and `groupdict()` returns them as a dictionary.
- In `re.sub`, `\1`, `\2`, `\3` refer back to groups, so `\3/\2/\1` reorders an ISO date into day/month/year. `\g<name>` does the same with named groups.
- Passing a **function** as the replacement computes each replacement from the match, here doubling every number.
- `\b(\w+) \1\b` finds a word repeated twice in a row, a handy typo detector: `\1` must equal whatever the first group matched.

---

## Lookarounds

Match based on what is next to the text, without including it.

```python
re.findall(r"\d+(?= kg)", "5 kg, 7 lb, 9 kg")        # followed by " kg": ['5', '9']
re.findall(r"(?<=\$)\d+", "$40 or €30 or $25")       # preceded by "$": ['40', '25']
re.findall(r"\b\d+\b(?! kg)", "5 kg 7 lb")           # NOT followed by " kg": ['7']
re.fullmatch(r"(?=.*\d)(?=.*[A-Z]).{8,}", "Secret123")   # password rule: digit + capital + 8 chars
```

**How it works**

- **Lookarounds** check what's next to a match without including it in the result.
- `(?= kg)` is a lookahead: match digits only when " kg" follows. `(?<=\$)` is a lookbehind: digits only when "$" comes before.
- `(?! kg)` is a negative lookahead: digits **not** followed by " kg".
- Stacking several lookaheads at the start, as in the password rule, checks several conditions on the same text: at least one digit, at least one capital letter, and at least 8 characters.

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

**How it works**

- pandas `.str` methods take regex patterns and apply them to a whole column, skipping missing values.
- `contains` returns a True/False mask for filtering; `na=False` treats missing values as no match. `match` anchors at the start and `fullmatch` checks the whole value.
- `extract` returns the first match of a group; with `expand=False` and one group you get a Series. Named groups become column names.
- `extractall` returns every match, one row each, and `findall` returns a list per row.
- `replace(..., regex=True)` must be told the pattern is a regex; by default `.str.replace` treats it as plain text.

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

**How it works**

- Each line is a reusable cleaning step: trim and collapse spaces, strip punctuation (`[^\w\s]` means "not a word character or space"), remove HTML tags and URLs, keep only digits, or drop non-ASCII characters.
- `normalize("NFKD")` splits accented letters into base letter plus accent, and encoding to ASCII with `"ignore"` then drops the accents, so "Café" becomes "Cafe".
- The currency line removes everything except digits and the decimal point, then converts to numbers.
- The city example lowercases, unifies spaces and dashes, then maps every Delhi variant to one label, a common step before grouping.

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

**How it works**

- These patterns pull structured values out of free text.
- The email pattern matches a name, `@`, then a domain with at least one dot. The weight pattern captures a number (with optional decimals) followed by "kg". Dates are matched in two common formats.
- `₹\s?([\d,]+)` captures a rupee amount including thousands separators, and `#(\w+)` and `@(\w+)` capture hashtags and mentions.
- The table lists more ready-made patterns. They check format, not validity, so parse dates and numbers afterwards to catch impossible values.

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

**How it works**

- Messy column names cause typos and break attribute access, so clean them once at load time.
- The chain trims spaces, inserts an underscore between a lowercase and an uppercase letter (camelCase to camel_Case), lowercases, replaces any run of non-word characters with `_`, and strips leading or trailing underscores.
- The result is consistent snake_case names like `customer_id`.

---

## Common Mistakes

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

**How it works**

- `.*` is **greedy**: it grabs as much as possible, so `<b>.*</b>` spans from the first `<b>` to the last `</b>`. Adding `?` (`.*?`) makes it lazy, stopping at the first possible end.
- When a pattern has a group, `findall` returns only the group. A repeated group like `(\d)+` captures just its last repetition, so it returns `'3'`; `(?:...)` groups without capturing, so the whole match comes back.
- `re.escape` adds backslashes before special characters, so user input such as "(USD) $5.00" is matched literally.
- In pandas, `.str.replace` treats the pattern as plain text unless you pass `regex=True`. With it, `.` means "any character", so every character gets replaced.

- Writing a pattern without the `r` prefix. In a normal string `"\b"` is a backspace character, not a word boundary.
- Using regex to parse full HTML, JSON or CSV. Use a parser instead (`BeautifulSoup`, `json`, `pd.read_csv`).
- Shipping a complex pattern untested. Try it on [regex101.com](https://regex101.com) with the Python flavor selected.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import re
import pandas as pd

ex_text = "Contact asha.k@example.com or sales-team@shop.co.in. Not an email: user@ or @domain.com"
ex_phones = pd.Series(["+91 98765 43210", "(022) 2345-6789", "98765-43210", "call me", "091-98765-43210"])
ex_prices = pd.Series(["$1,234.50", "Rs 500", "€20", "price on request", "USD 99.99"])
ex_dates = pd.Series(["2024-03-15", "2024-3-15", "15/03/2024", "2024-13-01", "2023-12-31"])
ex_columns = ["Customer ID", "First Name ", "total_Spend($)", "Signup-Date", "  # of Orders"]
```

**How it works**

- Each variable is a typical messy input: free text with emails, phone numbers in mixed formats, prices with symbols and commas, dates in several styles, and column names from a spreadsheet.

### 1. Pull out the email addresses

Create `emails`: a list of the two real email addresses in `ex_text`, in order. The two broken ones at the end must not match.

<details>
<summary>Solution</summary>

```python
emails = re.findall(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", ex_text)
emails
```

**How it works**

- `[\w.+-]+` matches the part before `@`: letters, digits, underscores, dots, plus signs and hyphens.
- `[\w-]+(?:\.[\w-]+)+` needs a domain with at least one dot, so `user@` (nothing after) and `@domain.com` (nothing before) fail.
- `(?:...)` groups without capturing. With a capturing group, `findall` would return the group instead of the whole match.
- No regex validates every legal email. This one is good enough for extraction, which is what data cleaning needs.

</details>

```python
# Check your answer
assert emails == ["asha.k@example.com", "sales-team@shop.co.in"], f"Got {emails}"
print("✓ Correct")
```

### 2. Normalise phone numbers

Create `phones_clean`: for each value in `ex_phones`, keep only the digits, then keep the last 10. Values with fewer than 10 digits should become missing (`NaN`).

<details>
<summary>Solution</summary>

```python
digits = ex_phones.str.replace(r"\D", "", regex=True)
phones_clean = digits.str[-10:].where(digits.str.len() >= 10)
phones_clean
```

**How it works**

- `\D` means "any character that isn't a digit", so replacing it with nothing removes spaces, brackets, dashes and `+`.
- `.str[-10:]` slices the last ten characters, which drops country codes like `91` and leading zeros.
- `.where(condition)` keeps values where the condition is true and puts `NaN` elsewhere, so "call me" becomes missing instead of an empty string.

</details>

```python
# Check your answer
assert phones_clean.iloc[0] == "9876543210" and phones_clean.iloc[4] == "9876543210", "Drop the country code"
assert phones_clean.iloc[1] == "2223456789", "(022) 2345-6789 has 11 digits, keep the last 10"
assert pd.isna(phones_clean.iloc[3]), "Text without enough digits should be NaN"
print("✓ Correct")
```

### 3. Turn price strings into numbers

Create `amounts`: a float Series with the number from each value in `ex_prices` (commas removed), and `NaN` where there's no number.

<details>
<summary>Solution</summary>

```python
amounts = (ex_prices
           .str.extract(r"(\d[\d,]*(?:\.\d+)?)", expand=False)
           .str.replace(",", "", regex=False)
           .astype(float))
amounts
```

**How it works**

- `\d[\d,]*` matches a digit followed by more digits or commas, and `(?:\.\d+)?` adds an optional decimal part.
- `.str.extract` returns the first captured group, or `NaN` if nothing matches. `expand=False` returns a Series instead of a one-column DataFrame.
- Removing the commas after extracting means `"1,234.50"` becomes `1234.5`. Extracting the currency into its own column would be the next step.

</details>

```python
# Check your answer
assert amounts.tolist()[:3] == [1234.5, 500.0, 20.0] and amounts.iloc[4] == 99.99, f"Got {amounts.tolist()}"
assert pd.isna(amounts.iloc[3]), "No number means NaN"
print("✓ Correct")
```

### 4. Check the date format

Create `valid_dates`: a boolean Series that is `True` only for values in `ex_dates` written exactly as `YYYY-MM-DD` with a month from 01 to 12 and a day from 01 to 31.

<details>
<summary>Solution</summary>

```python
pattern = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"
valid_dates = ex_dates.str.fullmatch(pattern)
valid_dates
```

**How it works**

- `fullmatch` requires the whole string to match. `match` only checks the start, and `contains` would accept dates inside longer text.
- `0[1-9]|1[0-2]` allows months 01 to 12, so `2024-13-01` fails. `2024-3-15` fails because the month must have two digits.
- A regex checks the format, not the calendar: it would accept `2024-02-31`. Use `pd.to_datetime(..., format="%Y-%m-%d", errors="coerce")` to check real dates.

</details>

```python
# Check your answer
assert valid_dates.tolist() == [True, False, False, False, True], f"Got {valid_dates.tolist()}"
print("✓ Correct")
```

### 5. Clean column names

Write `snake_case(name)` that lowercases a column name, turns `#` into `num`, replaces every run of other non-alphanumeric characters with a single underscore, and strips underscores from the ends. Store the cleaned `ex_columns` in `clean_columns`.

<details>
<summary>Solution</summary>

```python
def snake_case(name):
    name = name.strip().lower().replace("#", "num")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")

clean_columns = [snake_case(c) for c in ex_columns]
clean_columns
```

**How it works**

- `[^a-z0-9]+` matches one or more characters that aren't lowercase letters or digits, so `" ($)"` or `"-"` each become one underscore.
- Lowercasing first means the pattern doesn't need to handle capitals.
- `.strip("_")` removes underscores left at the start or end, such as from `"total_Spend($)"`.
- Clean names let you write `df.first_name` and avoid quoting problems when you load the table into SQL.

</details>

```python
# Check your answer
assert clean_columns == ["customer_id", "first_name", "total_spend", "signup_date", "num_of_orders"], f"Got {clean_columns}"
print("✓ Correct")
```
