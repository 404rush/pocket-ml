# Command Line, Git & Jupyter Cheat Sheet

> The everyday tools around the code: the terminal, virtual environments, Git and GitHub, Jupyter notebooks, and turning a notebook into a script.

---

## Setup

```python
import platform, shutil
platform.system()                 # 'Linux', 'Darwin' (macOS) or 'Windows'
shutil.which("git") is not None   # True if Git is installed and on your PATH
```

**How it works**

- `platform.system()` tells you which operating system Python is running on. Commands below are for macOS and Linux terminals; on Windows use **Git Bash** or **WSL** to run them exactly as written.
- `shutil.which("git")` searches your `PATH` (the folders the terminal looks in for programs). `None` means Git isn't installed yet: get it from git-scm.com.

---

## Terminal Basics

```bash
pwd                         # where am I? (print working directory)
ls -la                      # list files, including hidden ones, with details
cd projects/pocket-ml       # move into a folder
cd ..                       # go up one level
cd ~                        # go to your home folder

mkdir -p data/raw           # make a folder (and parents if missing)
touch notes.md              # create an empty file
cp data.csv backup.csv      # copy
mv old.csv data/raw/        # move or rename
rm backup.csv               # delete a file (no recycle bin!)
rm -r old_folder            # delete a folder and everything in it

cat notes.md                # print a whole file
head -n 5 data.csv          # first 5 lines
tail -f train.log           # follow a log file as it grows
wc -l data.csv              # count lines
grep -n "error" train.log   # lines containing "error", with line numbers
```

**How it works**

- The terminal always has a **current folder**. `pwd` prints it, `ls` lists what's inside, and `cd` moves you around. `..` means the parent folder and `~` means your home folder.
- `mkdir -p` creates nested folders in one go without complaining if they exist.
- `cp`, `mv` and `rm` copy, move/rename and delete. `rm` deletes permanently, so double-check the path, especially with `-r`.
- `head`, `tail` and `wc -l` let you peek at a 5 GB CSV instantly, without loading it into pandas. `tail -f` keeps printing new lines while a training job writes its log.
- `grep` searches text. It's the quickest way to find an error message in a long log.

---

## Pipes, Redirects & Running Things

```bash
python train.py > train.log 2>&1       # save all output (and errors) to a file
python train.py | tee train.log        # show output AND save it
cat data.csv | cut -d, -f2 | sort | uniq -c | sort -rn | head   # top values of column 2
history | grep pip                     # find a command you ran before

export DATA_DIR=/mnt/data              # set an environment variable for this session
echo $DATA_DIR
nohup python train.py > train.log 2>&1 &   # keep running after you close the terminal
ps aux | grep train.py                 # is it still running?
kill 12345                             # stop process 12345
```

**How it works**

- `>` sends a command's output into a file instead of the screen. `2>&1` adds error messages too, so the log has everything.
- `|` (a **pipe**) feeds one command's output into the next. The `cut | sort | uniq -c | sort -rn` chain is a quick frequency count of a CSV column without opening Python.
- `tee` writes to a file and still shows the output on screen.
- `export NAME=value` sets an **environment variable**. Programs read these for settings and secrets (`os.environ["DATA_DIR"]` in Python), which keeps passwords out of your code.
- `nohup ... &` runs a long training job in the background and keeps it alive after you log out of a server. `ps aux | grep` finds it, and `kill` with its process ID stops it.

---

## Virtual Environments & Packages

```bash
python -m venv .venv                   # create an isolated environment in .venv
source .venv/bin/activate              # activate it (Windows: .venv\Scripts\activate)
python -m pip install --upgrade pip
pip install numpy pandas scikit-learn  # install into THIS environment only
pip install -r requirements.txt        # install a project's pinned list
pip freeze > requirements.txt          # record exact versions you have
pip list --outdated
deactivate                             # leave the environment

# conda / mamba alternative (handy for GPU libraries)
conda create -n ml python=3.12
conda activate ml
```

**How it works**

- A **virtual environment** is a private folder of packages for one project. Project A can use pandas 2 while project B uses pandas 3, without conflicts.
- `python -m venv .venv` creates it, and `source .venv/bin/activate` switches your terminal to it. Your prompt usually shows `(.venv)` while it's active.
- `pip install` then installs packages into that environment only. Always activate first, or you'll install into the system Python by mistake.
- `pip freeze > requirements.txt` saves the exact versions, so someone else (or a server) can recreate your setup with `pip install -r requirements.txt`.
- Conda does the same job and also manages non-Python pieces such as CUDA, which is why it's common for deep learning. `uv` is a much faster drop-in replacement for pip and venv that's worth trying.

---

## Git: Saving Your Work

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"

git init                     # start tracking this folder
git status                   # what changed?
git add train.py             # stage one file for the next commit
git add .                    # stage everything
git commit -m "Add baseline logistic regression"
git log --oneline --graph    # history, one line per commit
git diff                     # unstaged changes, line by line
git diff --staged            # what's about to be committed
```

**How it works**

- Git keeps snapshots of your project called **commits**, so you can see what changed, when, and go back if something breaks.
- The `config` lines run once per computer. Every commit records this name and email.
- Saving is two steps: `git add` chooses which changes go into the snapshot (the **staging area**), and `git commit -m "message"` saves it. Write messages that say what changed and why.
- `git status` is the command to run when you're unsure. It lists modified, staged and untracked files and usually suggests the next command.
- `git diff` shows exactly which lines you changed before you commit.

---

## Git: Branches, Remotes & Undo

```bash
git switch -c feature/new-features    # create a branch and move to it
git switch main                       # back to main
git merge feature/new-features        # bring the branch's commits into main
git branch -d feature/new-features    # delete the merged branch

git remote add origin https://github.com/you/project.git
git push -u origin main               # upload commits (first time)
git push                              # later pushes
git pull                              # download and merge others' commits
git clone https://github.com/you/project.git

git restore notebook.ipynb            # throw away uncommitted changes to a file
git restore --staged data.csv         # unstage a file (keep the changes)
git commit --amend -m "Better message"  # fix the last commit (before pushing)
git revert a1b2c3d                    # undo a pushed commit with a new commit
git stash                             # shelve changes temporarily
git stash pop                         # bring them back
```

**How it works**

- A **branch** is a separate line of work. Try an idea on a branch; if it works, `merge` it into `main`, and if not, delete it and `main` is untouched.
- A **remote** is a copy of the repository elsewhere, usually on GitHub. `push` uploads your commits and `pull` downloads other people's.
- `git restore` undoes local changes you haven't committed. `--staged` only takes a file out of the staging area.
- `--amend` rewrites the last commit. Only do it before pushing, because rewriting shared history confuses everyone else.
- `git revert` is the safe undo for commits that are already pushed: it adds a new commit that reverses the old one.
- `stash` puts unfinished changes aside so you can switch branches cleanly, and `stash pop` brings them back.

---

## .gitignore for ML Projects

```text
# Python
__pycache__/
.venv/
.ipynb_checkpoints/

# Data and models: too big for Git, often private
data/
*.csv
*.parquet
models/
*.pt
*.joblib
mlruns/

# Secrets
.env
```

**How it works**

- `.gitignore` lists files Git should never track. Put it in the project root before your first commit.
- Large datasets and trained models don't belong in Git: GitHub rejects files over 100 MB, and every version would stay in the history forever. Store them in cloud storage or use DVC or Git LFS.
- `.env` files hold passwords and API keys. If one is ever committed, assume the key has leaked and rotate it, because deleting the file later doesn't remove it from history.

---

## GitHub Workflow

```bash
# 1. Fork the repo on GitHub, then clone your fork
git clone https://github.com/you/pocket-ml.git
cd pocket-ml
git switch -c fix/pandas-typo

# 2. Make changes, commit, push the branch
git add cheatsheets/02_pandas.md
git commit -m "Fix merge example in pandas sheet"
git push -u origin fix/pandas-typo

# 3. Open a pull request on GitHub, then keep your fork up to date
git remote add upstream https://github.com/404rush/pocket-ml.git
git pull upstream main
```

**How it works**

- A **fork** is your own copy of someone else's repository on GitHub. You can't push to theirs, but you can push to yours.
- Work on a branch named after the change, commit, and push that branch to your fork.
- On GitHub, a **pull request** asks the original project to merge your branch. Reviewers comment, you push fixes to the same branch, and the pull request updates.
- `upstream` points at the original repository, so `git pull upstream main` brings in changes other people have merged since you forked.

---

## Jupyter Notebooks

```bash
pip install jupyterlab ipykernel
jupyter lab                                   # opens in your browser
python -m ipykernel install --user --name ml-project   # make this venv a kernel
```

**How it works**

- `jupyterlab` is the notebook app. `ipykernel` is the piece that lets a Python environment run notebook cells.
- `jupyter lab` starts a small local server and opens it in your browser. Press `Ctrl + C` in the terminal to stop it.
- `ipykernel install --name ml-project` registers the active virtual environment as a kernel. Pick it from the kernel menu and the notebook uses that environment's libraries. If a notebook can't import something your terminal can, it's almost always running a different kernel.

| Shortcut (command mode, press `Esc` first) | Action |
|--------------------------------------------|--------|
| `Shift + Enter` | Run cell, move to the next |
| `A` / `B` | Insert cell above / below |
| `D D` | Delete cell |
| `M` / `Y` | Change cell to Markdown / code |
| `0 0` | Restart the kernel |

Magic commands work inside a notebook cell, not in a plain Python file:

<!-- norun -->
```python
%timeit sum(range(1000))        # time a one-liner, many repeats
%%time                          # (first line of a cell) time the whole cell
%load_ext autoreload
%autoreload 2                   # re-import edited .py files automatically
!pip install seaborn            # run a shell command
%matplotlib inline              # draw plots in the notebook
%who                            # list variables you've defined
```

**How it works**

- A notebook mixes code cells, their output and Markdown notes in one document. It's ideal for exploring data and sharing results.
- The **kernel** is the Python process behind the notebook. Variables live there between cells. Registering your virtual environment with `ipykernel install` lets you pick it from the kernel menu.
- `Shift + Enter` runs a cell. Cells can run in any order, which is powerful and also the biggest source of notebook bugs: restart and "Run All" before you trust a result.
- Lines starting with `%` or `!` are notebook-only commands. `%timeit` measures speed, `%autoreload 2` picks up changes to your own `.py` files without restarting, and `!` runs a terminal command.

---

## From Notebook to Script

```python
import argparse
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--data", default="data/train.csv", help="path to training data")
    parser.add_argument("--n-trees", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    start = time.perf_counter()
    log.info("training with %d trees from %s", args.n_trees, args.data)
    # ... load data, train, save the model ...
    log.info("done in %.2fs", time.perf_counter() - start)
    return args

args = main(["--n-trees", "500"])      # in a real script: main() with no list
args.n_trees, args.seed                # (500, 42)
```

**How it works**

- Notebooks are great for exploring, but training that runs on a schedule or a server should be a `.py` script you run with `python train.py --n-trees 500`.
- `argparse` turns command-line options into Python values. `type=int` converts the text `"500"` to a number, `default` fills in missing options, and `--help` is generated for free. Dashes in option names become underscores (`args.n_trees`).
- `main(argv=None)` lets you pass a list of arguments when testing (as here) while a real run reads them from the command line.
- `logging` replaces `print`: every message gets a timestamp and level (`INFO`, `WARNING`, `ERROR`), and you can send it to a file later without changing the code.
- `time.perf_counter()` is the right clock for measuring how long something takes.

---

## Project Layout

```text
my-project/
├── data/            raw/ and processed/ (git-ignored)
├── notebooks/       01-explore.ipynb, 02-features.ipynb
├── src/             reusable code: features.py, train.py
├── models/          saved models (git-ignored)
├── tests/           test_features.py
├── requirements.txt
├── README.md
└── .gitignore
```

**How it works**

- Keep raw data untouched in `data/raw` and write cleaned versions to `data/processed`, so you can always rebuild from the original.
- Number notebooks in the order they're meant to run.
- When a notebook cell becomes something you reuse, move it into a function in `src/` and import it. Functions can be tested; notebook cells can't easily be.
- The README should say how to install, how to get the data and how to run training. Future you is the main reader.

---

## Common Mistakes

- Installing packages without activating the virtual environment, so they land in the wrong Python.
- Committing data, model files or `.env` secrets. Set up `.gitignore` first.
- Running notebook cells out of order and trusting the result. Restart and run all before sharing.
- Huge commits like "update stuff". Commit small, focused changes with messages that explain them.
- `rm -rf` with a typo in the path. Read the command twice before pressing Enter.
- Working directly on `main` for experiments. Use a branch, so a failed idea is easy to throw away.

---

## Exercises

Try each one yourself before opening the solution. The Python exercises have a check block that prints ✓ when your answer is right. For the terminal exercises, compare your commands with the solution and run them in a scratch folder.

### 1. Set up a project from the terminal

Using only the terminal, create a project folder `churn-project` containing `data/`, `notebooks/`, `src/` and an empty `README.md`, then create and activate a virtual environment inside it and install pandas.

<details>
<summary>Solution</summary>

```bash
mkdir -p churn-project/{data,notebooks,src}
cd churn-project
touch README.md
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas
pip freeze > requirements.txt
```

**How it works**

- `mkdir -p` creates parent folders as needed, and the `{data,notebooks,src}` braces expand into three folder names in one command (in bash and zsh).
- `python -m venv .venv` creates the environment in a hidden `.venv` folder, and `source` activates it so `pip` installs into it, not into your system Python.
- `pip freeze > requirements.txt` records the exact versions, so someone else can rebuild the same environment with `pip install -r requirements.txt`.

</details>

### 2. You committed a secret

You ran `git add .` and `git commit`, and the commit included `.env`, which holds an API key. You haven't pushed yet. Remove the file from the commit without deleting it from your disk, and make sure Git ignores it from now on.

<details>
<summary>Solution</summary>

```bash
git rm --cached .env
echo ".env" >> .gitignore
git add .gitignore
git commit --amend --no-edit
git show --stat HEAD             # .env should no longer be listed
```

**How it works**

- `git rm --cached` removes the file from Git's tracking but leaves your copy on disk.
- Adding `.env` to `.gitignore` stops `git add .` from picking it up again.
- `git commit --amend` rewrites the last commit with the fix. That's safe only because you haven't pushed. If you had, treat the key as leaked: revoke it, then clean the history.

</details>

### 3. Command-line arguments

Write `parse_args(argv)` with `argparse` that accepts a required `--input`, an `--epochs` integer that defaults to 10, and a `--verbose` on/off flag. It should return the parsed arguments.

<details>
<summary>Solution</summary>

```python
import argparse

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a model.")
    parser.add_argument("--input", required=True, help="path to the training CSV")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)

parse_args(["--input", "data.csv", "--epochs", "5"])
```

**How it works**

- `required=True` makes argparse print a usage message and exit if `--input` is missing.
- `type=int` converts the text "5" into the number 5, and rejects values that aren't numbers.
- `action="store_true"` makes `--verbose` a flag: present means `True`, absent means `False`.
- Taking `argv` as a parameter makes the function easy to test. When it's `None`, argparse reads the real command line.

</details>

```python
# Check your answer
a = parse_args(["--input", "train.csv"])
assert a.input == "train.csv" and a.epochs == 10 and a.verbose is False
b = parse_args(["--input", "x.csv", "--epochs", "3", "--verbose"])
assert b.epochs == 3 and b.verbose is True, "--epochs should be an int and --verbose a flag"
print("✓ Correct")
```

### 4. Find every CSV in a folder

Write `find_csvs(folder)` that returns the sorted file names (not full paths) of every `.csv` file in `folder` and all of its subfolders.

<details>
<summary>Solution</summary>

```python
from pathlib import Path

def find_csvs(folder):
    return sorted(p.name for p in Path(folder).rglob("*.csv"))
```

**How it works**

- `Path(folder).rglob("*.csv")` searches the folder and everything below it. `glob` would search only the top level.
- Each result is a `Path`, and `.name` is just the file name without its folders.
- `pathlib` works the same on Windows, macOS and Linux, so you never build paths by gluing strings together with slashes.

</details>

```python
# Check your answer
import tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "raw" / "2024").mkdir(parents=True)
    for rel in ["a.csv", "notes.txt", "raw/b.csv", "raw/2024/c.csv"]:
        (root / rel).write_text("x")
    assert find_csvs(root) == ["a.csv", "b.csv", "c.csv"], "Search subfolders too, and return names only"
print("✓ Correct")
```

### 5. Read the Git history

A teammate says "the model got worse after Tuesday". Write the commands to (a) list the last 10 commits on one line each, (b) see what changed in `src/train.py` between two commits, and (c) go back to a single file's version from an older commit without moving the whole branch.

<details>
<summary>Solution</summary>

```bash
git log --oneline -10
git diff a1b2c3d 9f8e7d6 -- src/train.py
git restore --source a1b2c3d -- src/train.py
```

**How it works**

- `git log --oneline -10` shows one short line per commit: the short hash and the message.
- `git diff <old> <new> -- <file>` limits the comparison to one file, which is usually all you need to find a suspicious change.
- `git restore --source <commit> -- <file>` brings back that file's old content into your working folder. Commit it if it fixes the problem. The rest of your work is untouched.

</details>
