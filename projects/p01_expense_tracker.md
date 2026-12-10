# Project: Expense Tracker

> Build a command-line app that records your spending in a JSON file and prints monthly and category reports. It uses everything from stage 1: functions, dictionaries, classes, files, errors, argparse and Git.

---

## What You'll Build

A tool you run from the terminal:

```text
$ python expenses.py add 249.50 food "Groceries" --date 2025-03-02
Added: 2025-03-02  food        249.50  Groceries
$ python expenses.py report --month 2025-03
food           612.00
transport      180.00
total          792.00
```

You'll practise splitting a program into small functions, saving data between runs, rejecting bad input with clear messages, and testing your code. Plan on 4 to 6 hours. Type the code yourself instead of copying it; you'll remember far more.

---

## Step 1: Set Up the Project

```bash
mkdir expense-tracker && cd expense-tracker
python -m venv .venv && source .venv/bin/activate
git init
printf ".venv/\n__pycache__/\nexpenses.json\n" > .gitignore
touch expenses.py test_expenses.py README.md
```

**How it works**

- A folder per project, a virtual environment and `git init` is the routine from the Command Line sheet. Do it for every project, even small ones.
- `expenses.json` goes in `.gitignore` because it holds your personal data, not code.
- Everything below goes into `expenses.py`. The tests at the end go into `test_expenses.py`.

---

## Step 2: Model One Expense

```python
import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

CATEGORIES = {"food", "transport", "rent", "bills", "fun", "health", "other"}

@dataclass
class Expense:
    amount: float
    category: str
    note: str = ""
    day: str = ""                 # ISO date, "YYYY-MM-DD"

    def __post_init__(self):
        self.amount = round(float(self.amount), 2)
        if self.amount <= 0:
            raise ValueError("amount must be positive")
        self.category = self.category.strip().lower()
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown category {self.category!r}; use one of {sorted(CATEGORIES)}")
        self.day = self.day or date.today().isoformat()
        date.fromisoformat(self.day)          # raises ValueError for a bad date

    @property
    def month(self):
        return self.day[:7]

Expense(249.5, "Food", "Groceries", "2025-03-02")
```

**How it works**

- A dataclass gives one clear shape to an expense, instead of loose dictionaries with keys that might be misspelled.
- `__post_init__` runs right after the fields are set, so it's the natural place to clean and validate: round the amount, lowercase the category, default the date to today.
- Raising `ValueError` with a specific message is better than printing a warning and carrying on. The caller decides what to do, and bad data never reaches your file.
- `date.fromisoformat` does the date check for you. `"2025-02-30"` fails because February has no 30th.

---

## Step 3: Save and Load

```python
def load_expenses(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path} is not valid JSON ({e}). Fix or move it, then try again.")
    return [Expense(**row) for row in rows]

def save_expenses(path, expenses):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(e) for e in expenses], indent=2), encoding="utf-8")
    tmp.replace(path)                     # swap in the new file in one step
```

**How it works**

- A missing file means "no expenses yet", not an error, so the first run works.
- A corrupt file stops the program with a message that says what to do. `SystemExit` with a string prints it and exits with code 1.
- Writing to a temporary file and then replacing the real one means a crash halfway through can't leave you with half a file. It's a small habit that protects data.
- `Expense(**row)` runs the same validation on load, so a hand-edited file with a bad row fails loudly.

---

## Step 4: Build the Reports

```python
def totals_by(expenses, key):
    totals = {}
    for e in expenses:
        k = getattr(e, key)
        totals[k] = round(totals.get(k, 0) + e.amount, 2)
    return dict(sorted(totals.items(), key=lambda kv: kv[1], reverse=True))

def format_report(totals):
    if not totals:
        return "No expenses found."
    lines = [f"{name:<14}{amount:>9.2f}" for name, amount in totals.items()]
    lines.append(f"{'total':<14}{sum(totals.values()):>9.2f}")
    return "\n".join(lines)

sample = [Expense(120, "food", day="2025-03-01"), Expense(60, "transport", day="2025-03-03"),
          Expense(300, "food", day="2025-03-09"), Expense(45, "fun", day="2025-04-01")]
print(format_report(totals_by(sample, "category")))
```

**How it works**

- `totals_by` works for any attribute (`"category"` or `"month"`), so one function serves both reports. `getattr(e, key)` reads an attribute by name.
- Sorting by amount, largest first, puts the biggest spending at the top where people look.
- `f"{name:<14}"` left-aligns in 14 characters and `f"{amount:>9.2f}"` right-aligns with two decimals, so the columns line up.
- Keeping calculation (`totals_by`) separate from display (`format_report`) makes each easy to test.

---

## Step 5: The Command-Line Interface

```python
def build_parser():
    parser = argparse.ArgumentParser(prog="expenses", description="Track your spending.")
    parser.add_argument("--file", default="expenses.json", help="where expenses are stored")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="record an expense")
    add.add_argument("amount", type=float)
    add.add_argument("category")
    add.add_argument("note", nargs="?", default="")
    add.add_argument("--date", default="", help="YYYY-MM-DD, defaults to today")

    report = sub.add_parser("report", help="show totals")
    report.add_argument("--month", help="only this month, YYYY-MM")
    report.add_argument("--by", choices=["category", "month"], default="category")

    sub.add_parser("list", help="show every expense")
    return parser

def main(argv=None):
    args = build_parser().parse_args(argv)
    expenses = load_expenses(args.file)

    if args.command == "add":
        try:
            e = Expense(args.amount, args.category, args.note, args.date)
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        save_expenses(args.file, expenses + [e])
        print(f"Added: {e.day}  {e.category:<10}{e.amount:>8.2f}  {e.note}")
    elif args.command == "report":
        rows = [e for e in expenses if not args.month or e.month == args.month]
        print(format_report(totals_by(rows, args.by)))
    elif args.command == "list":
        for e in sorted(expenses, key=lambda e: e.day):
            print(f"{e.day}  {e.category:<10}{e.amount:>8.2f}  {e.note}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
```

**How it works**

- Subcommands (`add`, `report`, `list`) are how tools like `git` work: one program, several actions, each with its own arguments.
- `main(argv=None)` takes a list of arguments, so you can call it from tests and notebooks. When `argv` is `None`, argparse reads the real command line.
- `main` returns an exit code: 0 for success, 1 for an error. `sys.exit(main())` passes it to the shell, so scripts can tell whether the command worked.
- `if __name__ == "__main__":` runs `main` only when the file is executed, not when it's imported by the tests.

---

## Step 6: Try It

```python
import tempfile

demo_file = Path(tempfile.mkdtemp()) / "expenses.json"
for args in (["add", "249.50", "food", "Groceries", "--date", "2025-03-02"],
             ["add", "180", "transport", "Metro card", "--date", "2025-03-05"],
             ["add", "362.5", "food", "Dinner out", "--date", "2025-03-14"],
             ["add", "999", "rent", "--date", "2025-04-01"],
             ["add", "-5", "food"],
             ["add", "20", "gadgets"]):
    main(["--file", str(demo_file), *args])

main(["--file", str(demo_file), "report", "--month", "2025-03"])
```

**How it works**

- This calls `main` exactly as the terminal would, with a temporary file so your real data is untouched.
- The last two `add` calls are mistakes on purpose: a negative amount and an unknown category. Each prints a clear error and saves nothing.
- In the terminal you'd type `python expenses.py add 249.50 food Groceries --date 2025-03-02`.

```python
# Check your answer
saved = load_expenses(demo_file)
assert len(saved) == 4, "The two invalid expenses must not be saved"
assert totals_by([e for e in saved if e.month == "2025-03"], "category") == {"food": 612.0, "transport": 180.0}
print("✓ Correct")
```

---

## Step 7: Write Tests

Put these in `test_expenses.py` and run `pytest`. Here they're called directly so the page can check them.

```python
def test_expense_rejects_bad_input():
    for bad in [dict(amount=0, category="food"), dict(amount=10, category="cars"),
                dict(amount=10, category="food", day="2025-02-30")]:
        try:
            Expense(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input: {bad}")

def test_round_trip(tmp_path):
    items = [Expense(10, "food", "a", "2025-01-01"), Expense(5.555, "fun", "b", "2025-01-02")]
    save_expenses(tmp_path / "e.json", items)
    assert load_expenses(tmp_path / "e.json") == items

def test_totals_by_month():
    assert totals_by(sample, "month") == {"2025-03": 480.0, "2025-04": 45.0}

test_expense_rejects_bad_input()
test_round_trip(Path(tempfile.mkdtemp()))
test_totals_by_month()
print("all tests pass")
```

**How it works**

- Each test checks one behaviour and has a name that says which. When one fails, the name tells you what broke.
- pytest finds functions whose names start with `test_` and passes a fresh temporary folder to any test that asks for `tmp_path`.
- The round-trip test catches a whole family of bugs at once: if saving and loading don't give back equal objects, something is lost.

---

## Step 8: Commit and Describe It

```bash
pytest -q
git add .
git commit -m "Expense tracker: add, list and report commands with tests"
```

**How it works**

- Run the tests before every commit, so the history only contains working versions.
- A commit message says what the change does. "Update" or "fix stuff" won't help you in three months.
- Push it to GitHub and write a README with what it does, how to install it, and three example commands.

---

## Make It Yours

- Add a `delete` command that removes an expense by its position in `list`.
- Add a monthly budget per category and warn when a new expense goes over it.
- Add `export --csv` so you can open your data in pandas for stage 2.
- Replace the JSON file with SQLite using the `sqlite3` module, and write the report as a SQL query.

## Put It in Your Portfolio

A small, finished, tested tool shows more than a big unfinished one. In the README, include a short terminal recording or screenshot, the commands, and one sentence on a design choice you made, such as why invalid input is rejected instead of guessed.
