# Python Fundamentals Cheat Sheet

> The Python you need before NumPy and pandas: types, collections, loops, functions, errors, files and classes.

---

## Setup

```python
import sys
print(sys.version)          # check which Python you are running
```

**How it works**

- `import sys` loads the built-in `sys` module, which describes the running interpreter. Nothing needs installing.
- `sys.version` is a string such as `3.13.1 (main, ...)`. The ML libraries in these sheets need Python 3.11 or newer, so this is the first thing to check when something won't install.

---

## Variables & Types

```python
age = 21                  # int: whole numbers, any size
price = 19.99             # float: decimal numbers (approximate)
name = "Asha"             # str: text
is_student = True         # bool: True or False
nothing = None            # None: "no value yet"

type(age), type(price), type(name)
isinstance(age, int)      # True

int("42"), float("3.5"), str(10), bool(0)   # convert between types
7 / 2, 7 // 2, 7 % 2, 2 ** 10                # 3.5, 3, 1, 1024
round(2.675, 2)           # 2.67, because floats are stored in binary
x, y = 3, 4               # assign two variables at once
x, y = y, x               # swap them
```

**How it works**

- A variable is a name pointing at a value. You don't declare types: Python works out that `21` is an `int` and `"Asha"` is a `str`.
- `type(...)` tells you what a value is, and `isinstance(value, int)` checks it. Checking types is how you debug "why did this add up wrong".
- `int("42")` and friends convert between types. `bool(0)` is `False` because zero, empty strings and empty lists all count as false.
- `/` always gives a float (`3.5`), `//` rounds down to a whole number (`3`), `%` gives the remainder (`1`) and `**` is a power.
- `round(2.675, 2)` gives `2.67`, not `2.68`. Decimal numbers can't be stored exactly in binary, so tiny errors appear. Never compare floats with `==`.
- `x, y = y, x` swaps two values in one line, with no temporary variable.

---

## Strings

```python
s = "  Machine Learning  "
s.strip()                 # 'Machine Learning'  (remove outer spaces)
s.lower(), s.upper()
s.strip().split(" ")      # ['Machine', 'Learning']
"-".join(["a", "b", "c"]) # 'a-b-c'
s.replace("Machine", "Deep")
"learn" in s.lower()      # True
len(s)

word = "python"
word[0], word[-1]         # 'p', 'n'   (first and last character)
word[0:3]                 # 'pyt'      (start included, end excluded)
word[::-1]                # 'nohtyp'   (reversed)

accuracy = 0.9234
f"Accuracy: {accuracy:.2%}"          # 'Accuracy: 92.34%'
f"{1234567.891:,.2f}"                # '1,234,567.89'
f"{'left':<10}|{'right':>10}"        # padded columns
```

**How it works**

- String methods return a **new** string. `s.strip()` doesn't change `s`; assign the result if you want to keep it (`s = s.strip()`).
- `split` breaks text into a list of pieces, and `"-".join(list)` glues a list back together with a separator. These two are the most used string tools in data cleaning.
- Indexing starts at 0, and negative indexes count from the end, so `word[-1]` is the last character.
- A slice `word[start:end]` includes `start` but stops **before** `end`. `[::-1]` steps backwards through the whole string.
- An f-string (`f"..."`) puts values inside text. The part after `:` formats it: `.2%` shows a percentage with 2 decimals, `,.2f` adds thousands separators, `<10` and `>10` pad to 10 characters.

---

## Lists

```python
scores = [88, 92, 79]
scores.append(95)          # add one item at the end
scores.extend([70, 85])    # add several
scores.insert(0, 100)      # add at position 0
scores.remove(79)          # remove the first 79
last = scores.pop()        # remove and return the last item
scores[0] = 99             # change an item
len(scores), sum(scores), max(scores), min(scores)

sorted(scores)                     # new sorted list
sorted(scores, reverse=True)
scores.sort()                      # sorts in place, returns None
scores.index(92)                   # position of 92
92 in scores                       # True

matrix = [[1, 2, 3], [4, 5, 6]]
matrix[1][2]                       # 6: row 1, column 2

copy = scores.copy()               # a real copy
alias = scores                     # NOT a copy: same list, two names
```

**How it works**

- A list is an ordered, changeable collection in square brackets. It can hold anything, even other lists.
- `append` adds one item, `extend` adds every item from another list, and `pop()` removes the last item and gives it back to you.
- `sorted(scores)` returns a new list and leaves the original alone. `scores.sort()` changes the list itself and returns `None`, so `scores = scores.sort()` would wipe out your data.
- `matrix[1][2]` reads "row 1, then column 2" of a list of lists. NumPy arrays (next sheet) make this kind of data much faster.
- `alias = scores` doesn't copy anything. Both names point at the same list, so changing one changes the other. Use `.copy()` when you need an independent list.

---

## Tuples & Sets

```python
point = (3, 4)                 # tuple: like a list, but can't be changed
x, y = point                   # unpack into variables
shape = (100, 5)               # NumPy and pandas return shapes as tuples

tags = {"ml", "python", "ml"}  # set: unique items, no order
tags                           # {'ml', 'python'}
tags.add("data")
"ml" in tags                   # very fast membership test

a, b = {1, 2, 3}, {2, 3, 4}
a | b, a & b, a - b            # union {1,2,3,4}, intersection {2,3}, difference {1}
list(set([3, 1, 3, 2]))        # remove duplicates (order not kept)
```

**How it works**

- A tuple uses round brackets and can't be changed after it's created. Use it for fixed groups of values, like a shape `(rows, columns)` or a coordinate.
- `x, y = point` unpacks the tuple into separate variables. Functions often return tuples that you unpack this way.
- A set keeps only unique items, so the duplicate `"ml"` disappears. Checking `"ml" in tags` is much faster on a set than on a long list.
- `|`, `&` and `-` combine sets: everything in either, only what's in both, and what's in the first but not the second. Handy for comparing column names or IDs between two datasets.

---

## Dictionaries

```python
student = {"name": "Asha", "age": 21, "courses": ["ML", "Stats"]}
student["name"]                     # 'Asha'
student.get("grade", "N/A")         # default instead of an error
student["grade"] = "A"              # add or update a key
del student["age"]
"name" in student                   # True (checks keys)

for key, value in student.items():
    print(key, "->", value)

list(student.keys()), list(student.values())

counts = {}
for word in "the cat and the hat".split():
    counts[word] = counts.get(word, 0) + 1
counts                              # {'the': 2, 'cat': 1, 'and': 1, 'hat': 1}

from collections import Counter, defaultdict
Counter("the cat and the hat".split()).most_common(1)   # [('the', 2)]
groups = defaultdict(list)
groups["even"].append(2)            # no KeyError for a new key
```

**How it works**

- A dictionary maps **keys** to **values**. Look up a value with `student["name"]`. Keys must be unique.
- `student["grade"]` raises a `KeyError` if the key is missing. `student.get("grade", "N/A")` returns a default instead, which is safer when data is messy.
- Assigning `student["grade"] = "A"` adds the key, or replaces the value if it already exists.
- `.items()` gives `(key, value)` pairs, the usual way to loop over a dictionary.
- The word-count loop is a classic pattern: `counts.get(word, 0) + 1` starts each new word at 0.
- `Counter` does that counting in one line, and `defaultdict(list)` creates an empty list automatically the first time you use a new key.

---

## Conditions

```python
score = 82
if score >= 90:
    grade = "A"
elif score >= 75:
    grade = "B"
else:
    grade = "C"

label = "pass" if score >= 40 else "fail"     # one-line if/else

age, has_id = 20, True
if age >= 18 and has_id:
    allowed = True
if not has_id or age < 18:
    allowed = False

value = None
if value is None:                 # use "is" for None
    value = 0
if []:                            # empty containers are falsy
    print("never printed")
```

**How it works**

- `if` / `elif` / `else` checks conditions from top to bottom and runs the first block that's true. Python uses **indentation** (4 spaces) instead of braces to mark the block.
- `"pass" if score >= 40 else "fail"` is the one-line version, useful inside other expressions.
- `and`, `or` and `not` combine conditions. (In NumPy and pandas you'll use `&`, `|` and `~` instead, with parentheses.)
- Compare with `None` using `is None`, not `== None`.
- Empty lists, strings, dictionaries and `0` all count as false, so `if my_list:` means "if the list has anything in it".

---

## Loops

```python
for fruit in ["apple", "banana"]:
    print(fruit)

for i in range(3):                 # 0, 1, 2
    print(i)
for i in range(2, 10, 3):          # 2, 5, 8 (start, stop, step)
    print(i)

names = ["Asha", "Ben"]
marks = [91, 78]
for i, name in enumerate(names):   # index and item together
    print(i, name)
for name, mark in zip(names, marks):   # walk two lists side by side
    print(name, mark)

n = 0
while n < 3:                       # repeat while a condition holds
    n += 1

for x in range(10):
    if x == 2:
        continue                   # skip the rest of this round
    if x == 5:
        break                      # leave the loop completely
```

**How it works**

- `for item in collection` takes each item in turn. It works on lists, strings, dictionaries, files and more.
- `range(3)` produces 0, 1, 2. Like slices, the stop value is never included.
- `enumerate` gives you the position and the item together, so you never need `range(len(...))`.
- `zip` pairs up items from two lists by position, and stops when the shorter one runs out.
- `while` repeats as long as its condition is true. Make sure something inside changes the condition, or it never ends.
- `continue` jumps to the next round, and `break` exits the loop early.
- In data work you'll replace most loops over numbers with vectorized NumPy or pandas operations, which are much faster.

---

## Comprehensions

```python
nums = [1, 2, 3, 4, 5, 6]
squares = [n ** 2 for n in nums]                  # [1, 4, 9, 16, 25, 36]
evens = [n for n in nums if n % 2 == 0]           # [2, 4, 6]
labels = ["even" if n % 2 == 0 else "odd" for n in nums]

lengths = {w: len(w) for w in ["ml", "data"]}     # {'ml': 2, 'data': 4}
unique_lengths = {len(w) for w in ["ml", "ai", "data"]}   # {2, 4}
pairs = [(r, c) for r in range(2) for c in range(2)]      # nested loops

total = sum(n ** 2 for n in nums)                 # generator: no list built
```

**How it works**

- A list comprehension `[expression for item in collection]` builds a new list in one line. It replaces a loop plus `append`.
- Add `if condition` at the end to keep only some items.
- An `if ... else` **before** `for` chooses between two values for every item, rather than filtering.
- Curly brackets with `key: value` make a dictionary, and curly brackets with one value make a set.
- Two `for` parts act like nested loops, read from left to right.
- Without brackets, `sum(n ** 2 for n in nums)` is a generator: it produces values one at a time without storing the whole list, which saves memory on large data.

---

## Functions

```python
def bmi(weight_kg, height_m):
    """Body mass index from weight in kg and height in metres."""
    return weight_kg / height_m ** 2

bmi(70, 1.75)                       # 22.857...

def greet(name, greeting="Hello"):  # default value
    return f"{greeting}, {name}!"

greet("Asha"), greet("Ben", greeting="Hi")

def describe(*values, **options):
    return len(values), options
describe(1, 2, 3, unit="cm")        # (3, {'unit': 'cm'})

def min_max(values: list[float]) -> tuple[float, float]:   # type hints
    return min(values), max(values)
low, high = min_max([3.0, 9.5, 1.2])

square = lambda x: x ** 2           # small unnamed function
sorted(["kiwi", "fig", "banana"], key=len)   # ['fig', 'kiwi', 'banana']
```

**How it works**

- `def` defines a function. The values in brackets are **parameters**, and `return` sends a result back. A function without `return` returns `None`.
- The text in triple quotes is a **docstring**. It shows up when you call `help(bmi)` and in your editor.
- `greeting="Hello"` gives a default, so callers can leave it out. Passing `greeting="Hi"` by name makes calls easier to read.
- `*values` collects any number of positional arguments into a tuple, and `**options` collects named arguments into a dictionary. Libraries use this pattern everywhere (`**kwargs`).
- Type hints like `list[float]` and `-> tuple[float, float]` document what goes in and out. Python doesn't enforce them, but editors use them to catch mistakes.
- `lambda x: x ** 2` is a one-line function, mostly used as an argument, as in `sorted(..., key=len)`, which sorts by length instead of alphabetically.

---

## Errors & Exceptions

```python
def safe_divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return float("nan")

safe_divide(10, 2), safe_divide(1, 0)      # (5.0, nan)

try:
    int("abc")
except ValueError as err:
    message = f"Could not convert: {err}"
finally:
    cleaned_up = True                      # always runs

def check_probability(p):
    if not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1, got {p}")
    return p

assert check_probability(0.3) == 0.3       # stop if something is wrong
```

**How it works**

- Code inside `try` runs normally. If it raises the error named in `except`, Python runs the `except` block instead of crashing.
- Catch **specific** errors (`ZeroDivisionError`, `ValueError`). A bare `except:` hides real bugs.
- `as err` gives you the error object, so you can log its message.
- `finally` runs whether or not an error happened. It's used for cleanup like closing connections.
- `raise ValueError(...)` stops the function with a clear message when the input makes no sense. Failing early with a good message saves hours of debugging.
- `assert` checks something you expect to be true and stops with an `AssertionError` if it isn't. It's handy in notebooks and tests.
- Read error messages from the **bottom** up: the last line says what went wrong, and the lines above show where.

---

## Files, Paths & JSON

```python
from pathlib import Path
import json, csv

folder = Path("demo_data")
folder.mkdir(exist_ok=True)
notes = folder / "notes.txt"              # join paths with /

notes.write_text("line one\nline two\n")
with open(notes) as f:                    # "with" closes the file for you
    for line in f:
        print(line.strip())

config = {"model": "forest", "n_trees": 200}
(folder / "config.json").write_text(json.dumps(config, indent=2))
loaded = json.loads((folder / "config.json").read_text())

with open(folder / "rows.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["name", "score"])
    writer.writerow(["Asha", 91])

sorted(p.name for p in folder.glob("*"))   # ['config.json', 'notes.txt', 'rows.csv']
notes.suffix, notes.stem, notes.exists()   # ('.txt', 'notes', True)
```

**How it works**

- `Path` from `pathlib` represents a file path, and `/` joins parts. It works the same on Windows, macOS and Linux, unlike gluing strings together.
- `mkdir(exist_ok=True)` creates the folder, and doesn't complain if it already exists.
- `with open(...) as f:` opens the file and closes it automatically when the block ends, even if an error happens. Looping over `f` reads one line at a time, so huge files don't fill memory.
- `json.dumps` turns a dictionary into JSON text and `json.loads` turns it back. JSON is the usual format for configs and API responses.
- `csv.writer` writes rows; `newline=""` prevents blank lines on Windows. For real tables you'll use `pd.read_csv` and `df.to_csv` instead.
- `glob("*")` lists files matching a pattern, and `.suffix`, `.stem` and `.exists()` answer common questions about a path.

---

## Classes & Dataclasses

```python
class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.balance += amount
        return self.balance

    def __repr__(self):
        return f"BankAccount({self.owner!r}, balance={self.balance})"

acct = BankAccount("Asha")
acct.deposit(500)
acct                                     # BankAccount('Asha', balance=500)

from dataclasses import dataclass

@dataclass
class Experiment:
    name: str
    learning_rate: float = 0.01
    epochs: int = 10

exp = Experiment("baseline", epochs=20)
exp                                      # Experiment(name='baseline', learning_rate=0.01, epochs=20)
```

**How it works**

- A class is a blueprint that bundles data (attributes) with functions that act on it (methods). `acct = BankAccount("Asha")` creates one **object** from the blueprint.
- `__init__` runs when the object is created and stores starting values on `self`, which means "this particular object".
- Methods like `deposit` always take `self` first, so they can read and change that object's data.
- `__repr__` controls how the object prints, which makes debugging much easier.
- scikit-learn models are classes too: `model = RandomForestClassifier()` creates an object, and `model.fit(...)` calls one of its methods.
- `@dataclass` writes `__init__` and `__repr__` for you from the field list. It's the quickest way to store settings, like the options of an experiment.

---

## Modules & Imports

```python
import math
from statistics import mean, median
import datetime as dt

math.sqrt(16), math.pi
mean([1, 2, 3, 4]), median([1, 2, 3, 4])
dt.date(2026, 1, 15).isoformat()      # '2026-01-15'

def main():
    return "running as a script"

if __name__ == "__main__":
    main()                            # runs only when this file is executed directly
```

**How it works**

- `import math` loads a module, and you then write `math.sqrt`. `from statistics import mean` brings in just one name, and `import datetime as dt` gives the module a short alias (like `import numpy as np`).
- Python ships with a large standard library (`math`, `statistics`, `datetime`, `json`, `pathlib`, `collections`). Third-party libraries such as NumPy are installed with `pip`.
- Any `.py` file you write is a module that other files can import.
- `if __name__ == "__main__":` runs `main()` only when you execute the file directly (`python myfile.py`), not when another file imports it. It keeps your functions reusable.

---

## Useful Built-ins

```python
data = [4, 8, 15, 16, 23, 42]
any(x > 40 for x in data), all(x > 0 for x in data)    # (True, True)
min(data, key=lambda x: abs(x - 20))                     # 23: the value closest to 20
list(map(str, data))[:3]                                 # ['4', '8', '15']
list(filter(lambda x: x % 2, data))                      # odd numbers: [15, 23]
dict(zip(["a", "b"], [1, 2]))                            # {'a': 1, 'b': 2}
list(reversed(data))[:2]                                 # [42, 23]
divmod(17, 5)                                            # (3, 2)
abs(-3), round(3.14159, 2), pow(2, 5)
help(len)                                                # documentation for anything
```

**How it works**

- `any` is true if at least one item passes the test, and `all` is true only if every item does. Both stop as soon as they know the answer.
- `min(data, key=...)` picks the item with the smallest value of a rule you supply. Here the rule is "distance from 20", so it returns `23`. `max` with the same rule would return the farthest value, `42`.
- `map` applies a function to every item and `filter` keeps items where the function returns true. Comprehensions usually read more clearly, but you'll see both in other people's code.
- `dict(zip(keys, values))` builds a dictionary from two lists.
- `help(anything)` prints its documentation right in your notebook. `dir(obj)` lists everything an object can do.

---

## Common Mistakes

- **Indentation errors.** Mixing tabs and spaces, or forgetting to indent after a `:`. Use 4 spaces everywhere.
- **`=` vs `==`.** One assigns, two compares.
- **Mutable default arguments.** `def f(items=[])` shares one list between all calls. Use `items=None` and create the list inside.
- **Copying by accident.** `b = a` doesn't copy a list or dictionary. Use `a.copy()`, or `copy.deepcopy(a)` for nested data.
- **Changing a list while looping over it.** Items get skipped. Build a new list with a comprehension instead.
- **`list.sort()` returns `None`.** Don't assign its result. Use `sorted(...)` if you need a new list.
- **Comparing floats with `==`.** `0.1 + 0.2 == 0.3` is `False`. Use `math.isclose`.
- **Naming files after libraries.** A script called `pandas.py` or `random.py` hides the real library and breaks imports.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right and tells you what's wrong if it isn't.

### 1. Count the words

Count how often each word appears in `text`. Ignore case and the full stops, so "The" and "the." are the same word. Store the result in a dictionary called `counts`.

```text
text = "The cat sat on the mat. The dog sat too."
```

<details>
<summary>Solution</summary>

```python
text = "The cat sat on the mat. The dog sat too."

counts = {}
for word in text.lower().replace(".", "").split():
    counts[word] = counts.get(word, 0) + 1
counts
```

**How it works**

- `.lower()` makes "The" and "the" identical, and `.replace(".", "")` removes the full stops before splitting on spaces.
- `counts.get(word, 0)` returns the current count, or 0 the first time a word appears, so you never get a `KeyError`.
- `collections.Counter(words)` does the same in one line. Writing the loop once by hand shows you what it does for you.

</details>

```python
# Check your answer
assert counts["the"] == 3 and counts["sat"] == 2, "Did you lower-case the words and remove the full stops?"
assert "mat." not in counts, "Remove punctuation before splitting"
print("✓ Correct")
```

### 2. Even squares

Use a list comprehension to build `even_squares`: the squares of the even numbers from 1 to 20, in order.

<details>
<summary>Solution</summary>

```python
even_squares = [n ** 2 for n in range(1, 21) if n % 2 == 0]
even_squares
```

**How it works**

- `range(1, 21)` gives 1 to 20, because the stop value is never included.
- The `if n % 2 == 0` part keeps only even numbers, and `n ** 2` is applied to each one that passes.
- A comprehension reads left to right as "the square of n, for each n in the range, if n is even".

</details>

```python
# Check your answer
assert even_squares == [4, 16, 36, 64, 100, 144, 196, 256, 324, 400], "Expected the squares of 2, 4, ..., 20"
print("✓ Correct")
```

### 3. A safe divide

Write a function `safe_divide(a, b, default=None)` that returns `a / b`, but returns `default` instead of crashing when `b` is zero or when either value isn't a number.

<details>
<summary>Solution</summary>

```python
def safe_divide(a, b, default=None):
    """Divide a by b. Return `default` if that's impossible."""
    try:
        return a / b
    except (ZeroDivisionError, TypeError):
        return default

safe_divide(10, 4), safe_divide(1, 0), safe_divide("7", 2, default=0)
```

**How it works**

- `try` runs the division, and `except` catches only the two errors we expect: dividing by zero, and dividing things that aren't numbers.
- Naming the exact exceptions matters. A bare `except:` would also hide typos and bugs you'd want to see.
- `default=None` is a keyword argument with a default value, so callers can choose what "no answer" looks like.

</details>

```python
# Check your answer
assert safe_divide(10, 4) == 2.5
assert safe_divide(1, 0) is None, "Division by zero should return the default"
assert safe_divide("7", 2, default=0) == 0, "A string should return the default too"
print("✓ Correct")
```

### 4. Average score per student

Each line in `lines` is `name,score`, but some lines are broken. Build `averages`, a dictionary of each student's average score, skipping any line that can't be parsed. Round to one decimal place.

```text
lines = ["asha,80", "ben,72", "asha,90", "ben,not-a-number", "cara,65", "broken line", "cara,75"]
```

<details>
<summary>Solution</summary>

```python
lines = ["asha,80", "ben,72", "asha,90", "ben,not-a-number", "cara,65", "broken line", "cara,75"]

scores = {}
for line in lines:
    try:
        name, score = line.split(",")
        scores.setdefault(name, []).append(float(score))
    except ValueError:
        continue          # wrong number of fields, or a score that isn't a number

averages = {name: round(sum(vals) / len(vals), 1) for name, vals in scores.items()}
averages
```

**How it works**

- `name, score = line.split(",")` raises `ValueError` if a line doesn't split into exactly two parts, and `float(score)` raises the same error for text like "not-a-number". One `except` covers both.
- `setdefault(name, [])` creates an empty list the first time a name appears, then `.append` adds each score.
- The dictionary comprehension turns each list of scores into its average. Skipping bad rows, and counting how many you skipped, is everyday work in data cleaning.

</details>

```python
# Check your answer
assert averages == {"asha": 85.0, "ben": 72.0, "cara": 70.0}, f"Got {averages}"
print("✓ Correct")
```

### 5. A shopping cart class

Create a dataclass `Item` with `name`, `price` and `qty` (default 1), and a property `total` that returns `price * qty`. Then build `cart_total`, the sum of `total` for the three items below.

```text
Item("pen", 1.5, 4), Item("notebook", 3.0), Item("bag", 24.99)
```

<details>
<summary>Solution</summary>

```python
from dataclasses import dataclass

@dataclass
class Item:
    name: str
    price: float
    qty: int = 1

    @property
    def total(self):
        return self.price * self.qty

cart = [Item("pen", 1.5, 4), Item("notebook", 3.0), Item("bag", 24.99)]
cart_total = round(sum(item.total for item in cart), 2)
cart_total
```

**How it works**

- `@dataclass` writes `__init__` and a readable `__repr__` for you from the type-annotated fields.
- `qty: int = 1` gives the field a default, so `Item("notebook", 3.0)` means one notebook. Fields with defaults must come after fields without.
- `@property` lets you write `item.total` without brackets, and it's always up to date because it's calculated when you ask for it.
- `round(..., 2)` avoids tiny floating-point leftovers such as `33.989999999`.

</details>

```python
# Check your answer
assert Item("x", 2.0, 3).total == 6.0, "total should be price * qty"
assert cart_total == 33.99, f"Got {cart_total}"
print("✓ Correct")
```
