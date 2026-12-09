"""Optional Gradio viewer for Pocket ML, the Python ML cheat sheets.

The main site is the static index.html, deployed on Vercel. Use this file only if you
want a local viewer or a Gradio Hugging Face Space:

    pip install -r requirements-app.txt
    python app.py

Made by Arush Giri (rush). ﹏𓊝﹏
"""
import os

import huggingface_hub

# Older Gradio releases import HfFolder, which newer huggingface_hub removed.
if not hasattr(huggingface_hub, "HfFolder"):
    class HfFolder:
        @staticmethod
        def get_token():
            return None

        @staticmethod
        def save_token(token):
            pass

    huggingface_hub.HfFolder = HfFolder

import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Same groups and order as index.html. File numbers are stable IDs, not reading order.
CHEATSHEETS = {
    "ML Project Workflow":           "cheatsheets/16_ml_workflow.md",
    "NumPy":                         "cheatsheets/01_numpy.md",
    "Pandas":                        "cheatsheets/02_pandas.md",
    "Matplotlib & Seaborn":          "cheatsheets/04_matplotlib_seaborn.md",
    "Statistics for ML":             "cheatsheets/09_statistics_for_ml.md",
    "SQL for Data Science":          "cheatsheets/11_sql_data_science.md",
    "Regex for Data Cleaning":       "cheatsheets/10_regex_data_cleaning.md",
    "Data Preprocessing":            "cheatsheets/05_data_preprocessing.md",
    "Feature Engineering":           "cheatsheets/06_feature_engineering.md",
    "Scikit-learn":                  "cheatsheets/03_scikit_learn.md",
    "Model Evaluation":              "cheatsheets/07_model_evaluation.md",
    "XGBoost / LightGBM / CatBoost": "cheatsheets/12_xgboost_lightgbm_catboost.md",
    "Time Series":                   "cheatsheets/14_time_series.md",
    "NLP & Text":                    "cheatsheets/15_nlp_text.md",
    "Keras":                         "cheatsheets/08_deep_learning_keras.md",
    "PyTorch":                       "cheatsheets/13_pytorch.md",
}

# Matches index.html: IBM Plex, Matplotlib tab10 accents, quiet surfaces.
CSS = """
@import url('https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-sans@5.1.1/400.css');
@import url('https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-sans@5.1.1/600.css');
@import url('https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.1.1/400.css');

.gradio-container { font-family: 'IBM Plex Sans', system-ui, sans-serif !important; max-width: 1200px !important; }
#banner h1 { font-weight: 600; letter-spacing: -0.02em; }
#banner code { color: #1f77b4; }
#sheet { line-height: 1.6; }
#sheet h2 { border-top: 1px solid #dde3e9; padding-top: 14px; margin-top: 36px; }
#sheet pre, #sheet code { font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }
#sheet pre { border-radius: 10px; }
#topics label.selected { border-left: 3px solid #1f77b4 !important; }
"""


def load_cheatsheet(topic):
    path = os.path.join(BASE_DIR, CHEATSHEETS[topic])
    if not os.path.exists(path):
        return f"Couldn't find `{CHEATSHEETS[topic]}`. Check that the cheatsheets folder sits next to app.py."
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return text.replace("<!-- norun -->", "*Needs a download, a GPU or your own files, so this block isn't run in the tests.*")


default = next(iter(CHEATSHEETS))

with gr.Blocks(title="Pocket ML: Python ML cheat sheets") as demo:
    gr.Markdown(
        "# `>>>` Pocket ML\n"
        "Python ML cheat sheets that actually run. Sixteen of them, from NumPy and pandas to PyTorch, re-tested every week.\n\n"
        "[Source on GitHub](https://github.com/404rush/pocket-ml) &nbsp;&nbsp; "
        "Made by Arush Giri",
        elem_id="banner",
    )
    with gr.Row():
        with gr.Column(scale=1):
            topic = gr.Radio(choices=list(CHEATSHEETS), value=default, label="Sheet", elem_id="topics")
        with gr.Column(scale=4):
            content = gr.Markdown(value=load_cheatsheet(default), elem_id="sheet")
    topic.change(fn=load_cheatsheet, inputs=topic, outputs=content)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False, css=CSS)   # css moved to launch() in Gradio 6
