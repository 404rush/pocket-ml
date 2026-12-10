# Challenge: Clean a Messy Customer File

> A CRM export full of duplicates, mixed date formats, typos and impossible values. Turn it into a clean table you can prove is clean. Uses stage 4: pandas cleaning, regex, validation and leakage-free thinking.

---

## The Brief

Marketing wants to model customer value, but the CRM export is a mess. Your job is to deliver:

1. A cleaned table with one row per real customer and correct types.
2. A log of every rule you applied and how many rows it changed.
3. A validation schema that the cleaned table passes, so the next export can be checked automatically.

Work through the milestones in order. For each one, try it yourself first, then compare with the hidden solution and run the check. Plan on 4 to 6 hours.

---

## Setup

```python
import re
import numpy as np
import pandas as pd

rng = np.random.default_rng(4)
n = 1200
first = rng.choice(["asha", "ben", "cara", "dev", "esha", "farid", "gita", "hari", "isha", "jay"], n)
last = rng.choice(["kumar", "shah", "iyer", "das", "khan", "rao", "singh", "patel"], n)
dob = pd.Timestamp("1955-01-01") + pd.to_timedelta(rng.integers(0, 365 * 50, n), unit="D")
signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 365 * 3, n), unit="D")
income = rng.lognormal(13.2, 0.5, n).round(-3)

def messy_name(f, l):
    style = rng.integers(0, 4)
    return [f"{f.title()} {l.title()}", f"  {f.upper()} {l.upper()}", f"{f} {l}", f"{f.title()}  {l.title()} "][style]

def messy_date(d):
    return d.strftime("%Y-%m-%d") if rng.random() < 0.6 else d.strftime("%d/%m/%Y")

def messy_income(x):
    style = rng.integers(0, 4)
    return [f"{x:.0f}", f"₹{x:,.0f}", f"{x / 1000:.0f}k", f"{x / 1000:.0f} K"][style]

crm = pd.DataFrame({
    "customer_ref": [f"C{i:05d}" for i in range(n)],
    "name": [messy_name(f, l) for f, l in zip(first, last)],
    "email": [f"{f}.{l}{i}@{rng.choice(['gmail.com', 'yahoo.com', 'outlook.com'])}" for i, (f, l) in enumerate(zip(first, last))],
    "dob": [messy_date(d) for d in dob],
    "signup_date": signup.strftime("%Y-%m-%d"),
    "country": rng.choice(["India", "india", "IN", "Ind.", "INDIA", "Nepal", "NP"], n, p=[.45, .15, .12, .05, .08, .1, .05]),
    "annual_income": [messy_income(x) for x in income],
})
crm.loc[rng.choice(n, 40, replace=False), "annual_income"] = rng.choice(["n/a", "", "unknown", "-"], 40)
crm.loc[rng.choice(n, 15, replace=False), "dob"] = rng.choice(["1890-05-01", "2019-08-12", "31/02/1990", "not given"], 15)

dupes = crm.sample(80, random_state=4).copy()                     # the same people, entered again
dupes["customer_ref"] = [f"C9{i:04d}" for i in range(80)]
dupes["email"] = dupes["email"].str.upper().where(rng.random(80) < 0.5, " " + dupes["email"])
dupes["signup_date"] = (pd.to_datetime(dupes["signup_date"]) + pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d")
crm = pd.concat([crm, dupes], ignore_index=True).sample(frac=1, random_state=4).reset_index(drop=True)
crm.head()
```

**How it works**

- 1,200 real customers plus 80 duplicates entered again with a new id, an upper-case or space-padded email and a later sign-up date.
- Names come in four styles, birth dates in two formats (plus some impossible ones), countries in seven spellings, and incomes as plain numbers, ₹ amounts, "45k" or placeholders like "n/a".
- You know the truth here (1,200 people), which is what lets the checks tell you whether your cleaning is right.

---

## Milestone 1: Audit Before You Touch Anything

Build `audit`, a DataFrame with one row per column: `dtype`, `n_missing` (counting empty strings and the placeholders `"n/a"`, `"unknown"`, `"-"`, `"not given"` as missing), `n_unique`, and `example` (one sample value).

<details>
<summary>Hint</summary>

Replace the placeholders with `NaN` in a copy first, then count. `df.apply(lambda col: ...)` can build one value per column.

</details>

<details>
<summary>Solution</summary>

```python
PLACEHOLDERS = ["", "n/a", "unknown", "-", "not given"]
as_missing = crm.replace(PLACEHOLDERS, np.nan)
audit = pd.DataFrame({
    "dtype": crm.dtypes.astype(str),
    "n_missing": as_missing.isna().sum(),
    "n_unique": crm.nunique(),
    "example": crm.apply(lambda col: col.dropna().iloc[0]),
})
audit
```

**How it works**

- Exports rarely use real missing values. Treating placeholders as missing up front gives an honest count.
- The audit is your before picture. At the end you'll compare it with the cleaned table, and the difference is your cleaning log.
- `n_unique` for `country` (7) when there are two countries is the kind of red flag an audit exists to catch.
- Some placeholders were copied into the duplicates, so expect a few more than 40 missing incomes at this stage.

</details>

```python
# Check your answer
assert audit.loc["annual_income", "n_missing"] == crm["annual_income"].isin(["n/a", "", "unknown", "-"]).sum()
assert audit.loc["country", "n_unique"] == 7
assert audit.loc["dob", "n_missing"] >= 1, "'not given' should count as missing"
print("✓ Correct")
```

---

## Milestone 2: Standardise the Text

Create `clean` as a copy of `crm` with: names in title case with single spaces and no leading or trailing spaces; emails lower case and stripped; and `country` mapped to `"India"` or `"Nepal"`. Keep a list `log` of `(rule, rows_changed)` tuples as you go.

<details>
<summary>Solution</summary>

```python
clean = crm.copy()
log = []

def apply_rule(df, col, func, rule):
    before = df[col].copy()
    df[col] = func(df[col])
    changed = int((before.astype(str) != df[col].astype(str)).sum())
    log.append((rule, changed))

apply_rule(clean, "name", lambda s: s.str.strip().str.replace(r"\s+", " ", regex=True).str.title(), "name: trim, single spaces, title case")
apply_rule(clean, "email", lambda s: s.str.strip().str.lower(), "email: trim, lower case")
country_map = {"india": "India", "in": "India", "ind.": "India", "nepal": "Nepal", "np": "Nepal"}
apply_rule(clean, "country", lambda s: s.str.strip().str.lower().map(country_map), "country: map spellings")
log
```

**How it works**

- A small helper applies each rule and records how many values it changed, so the cleaning log builds itself.
- Normalise before mapping (strip, lower case), so the map only needs one entry per spelling.
- Anything the map doesn't know becomes `NaN` instead of slipping through as a new "country". Check for those before moving on.

</details>

```python
# Check your answer
assert set(clean["country"]) == {"India", "Nepal"}, "Every row should map to India or Nepal"
assert clean["name"].str.match(r"^[A-Z][a-z]+ [A-Z][a-z]+$").all(), "Names should look like 'Asha Kumar'"
assert (clean["email"] == clean["email"].str.strip().str.lower()).all() and len(log) == 3
print("✓ Correct")
```

---

## Milestone 3: Parse the Mixed Dates

Convert `dob` and `signup_date` to datetimes. `dob` mixes `YYYY-MM-DD` and `DD/MM/YYYY`; anything unparseable, any date that doesn't exist, and any birth date giving an age under 16 or over 100 at sign-up must become `NaT`. Log how many birth dates you set to `NaT`.

<details>
<summary>Hint</summary>

Parse each format separately with `errors="coerce"` and an explicit `format`, then combine them with `fillna`. Never let pandas guess between day-first and month-first.

</details>

<details>
<summary>Solution</summary>

```python
iso = pd.to_datetime(clean["dob"], format="%Y-%m-%d", errors="coerce")
dmy = pd.to_datetime(clean["dob"], format="%d/%m/%Y", errors="coerce")
dob_parsed = iso.fillna(dmy)
clean["signup_date"] = pd.to_datetime(clean["signup_date"], format="%Y-%m-%d")

age_at_signup = (clean["signup_date"] - dob_parsed).dt.days / 365.25
dob_parsed = dob_parsed.where(age_at_signup.between(16, 100))
log.append(("dob: parse two formats; NaT if invalid or age outside 16 to 100", int(dob_parsed.isna().sum())))
clean["dob"] = dob_parsed
clean["dob"].isna().sum()
```

**How it works**

- An explicit `format` makes the parse exact. `"03/04/1990"` is 3 April in this export; letting pandas guess could silently read it as 4 March.
- `errors="coerce"` turns anything that doesn't match, including `"31/02/1990"` (no 31 February) and `"not given"`, into `NaT`.
- A valid date can still be impossible: someone born in 1890 or 2019 isn't a customer. Range checks against another column catch those.

</details>

```python
# Check your answer
assert clean["dob"].dtype.kind == "M" and clean["signup_date"].dtype.kind == "M"
assert clean["dob"].isna().sum() == (crm["dob"].isin(["1890-05-01", "2019-08-12", "31/02/1990", "not given"])).sum()
print("✓ Correct")
```

---

## Milestone 4: Turn Income Text Into Numbers

Convert `annual_income` to a float in rupees. Handle `"452000"`, `"₹4,52,000"`, `"452k"`, `"452 K"` and the placeholders (which become `NaN`). Log how many values ended up missing.

<details>
<summary>Solution</summary>

```python
def parse_income(value):
    if not isinstance(value, str):
        return np.nan
    v = value.strip().lower().replace("₹", "").replace(",", "").replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(k?)", v)
    if not m:
        return np.nan
    number = float(m.group(1))
    return number * 1000 if m.group(2) == "k" else number

clean["annual_income"] = crm["annual_income"].map(parse_income)
log.append(("annual_income: parse ₹, commas and k; NaN for placeholders", int(clean["annual_income"].isna().sum())))
clean["annual_income"].describe().round(0)
```

**How it works**

- Normalising first (lower case, no ₹, commas or spaces) leaves only two shapes, digits or digits followed by `k`, which one `fullmatch` handles.
- `fullmatch` rejects anything else, so a value like `"12abc"` becomes `NaN` instead of a wrong number.
- Indian-style commas (`4,52,000`) are why you remove commas rather than assume they sit every three digits.

</details>

```python
# Check your answer
assert clean["annual_income"].isna().sum() == crm["annual_income"].isin(["n/a", "", "unknown", "-"]).sum(), "Only the placeholders should be missing"
assert parse_income("₹4,52,000") == 452000 and parse_income("452 K") == 452000 and np.isnan(parse_income("n/a"))
assert clean["annual_income"].min() > 50_000
print("✓ Correct")
```

---

## Milestone 5: Remove the Duplicate People

The same person can appear with different `customer_ref` values. Using the cleaned email as the identity key, keep one row per person: the one with the earliest `signup_date`. Store the result in `customers` and log how many rows you removed.

<details>
<summary>Solution</summary>

```python
customers = (clean.sort_values("signup_date")
                  .drop_duplicates(subset="email", keep="first")
                  .sort_values("customer_ref")
                  .reset_index(drop=True))
log.append(("dedupe on cleaned email, keep earliest sign-up", len(clean) - len(customers)))
len(clean), len(customers)
```

**How it works**

- Duplicates only became visible after Milestone 2: `"ASHA.KUMAR3@GMAIL.COM"` and `" asha.kumar3@gmail.com"` are the same key once cleaned. Clean first, dedupe second.
- Sorting by date and keeping the first row makes the choice of survivor explicit. "Earliest sign-up" preserves the customer's real tenure.
- In real data, a shared family email can merge two people. Check a sample of merged pairs by eye before trusting the rule.

</details>

```python
# Check your answer
assert len(customers) == 1200 and customers["email"].is_unique, "There are 1,200 real customers"
assert customers["customer_ref"].str.startswith("C9").sum() == 0, "Keep the original, earlier record for each person"
print("✓ Correct")
```

---

## Milestone 6: Prove It's Clean

Write a pandera schema `customer_schema` that the cleaned table must pass: unique `customer_ref` and `email`, a valid email pattern, `country` in India or Nepal, `dob` nullable, `signup_date` not null, `annual_income` nullable and between 50,000 and 50,000,000. Validate `customers`, and print the cleaning log as a table.

<details>
<summary>Solution</summary>

```python
import pandera.pandas as pa

customer_schema = pa.DataFrameSchema({
    "customer_ref": pa.Column(str, unique=True),
    "name": pa.Column(str, pa.Check.str_matches(r"^[A-Z][a-z]+ [A-Z][a-z]+$")),
    "email": pa.Column(str, [pa.Check.str_matches(r"^[\w.+-]+@[\w-]+\.[\w.]+$")], unique=True),
    "dob": pa.Column("datetime64[ns]", nullable=True),
    "signup_date": pa.Column("datetime64[ns]"),
    "country": pa.Column(str, pa.Check.isin(["India", "Nepal"])),
    "annual_income": pa.Column(float, pa.Check.in_range(50_000, 50_000_000), nullable=True),
}, strict=True, coerce=True)

validated = customer_schema.validate(customers, lazy=True)
cleaning_log = pd.DataFrame(log, columns=["rule", "rows_affected"])
cleaning_log
```

**How it works**

- `strict=True` fails if an unexpected column appears, and `coerce=True` converts types (such as the datetime precision) before checking.
- `lazy=True` reports every failure at once. Run the schema against the raw export too and it lists exactly what was wrong with it.
- The schema and the log are the real deliverables. Next month's export gets cleaned by the same code and checked by the same schema, so problems show up as failures, not as wrong numbers in a report.

</details>

```python
# Check your answer
assert len(validated) == 1200 and len(cleaning_log) == 6
try:
    customer_schema.validate(crm, lazy=True)
    raise AssertionError("The raw export should fail the schema")
except pa.errors.SchemaErrors:
    pass
print("✓ Correct")
```

---

## Stretch Goals

- Wrap the six milestones into one function, `clean_crm(raw) -> (customers, log)`, and test it on a fresh export generated with a different seed.
- Find near-duplicate names with the same date of birth but different emails, and list them for manual review instead of merging them.
- Add an `age` and an `income_band` column, computed only from the cleaned values.

## Put It in Your Portfolio

Data cleaning is most of the job, and few portfolios show it well. Publish the before and after audit tables, the cleaning log, and the schema. A hiring manager learns more from "80 duplicates removed after normalising emails; 16 unreadable or impossible birth dates set to missing" than from another model score.
