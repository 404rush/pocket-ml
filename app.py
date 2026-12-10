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

# Same learning-path order as index.html. File numbers are stable IDs, not reading order.
CHEATSHEETS = {
    "1. Python Fundamentals":                "cheatsheets/17_python_fundamentals.md",
    "1. Command Line, Git & Jupyter":        "cheatsheets/18_command_line_git_jupyter.md",
    "1. Project: Expense Tracker":           "projects/p01_expense_tracker.md",
    "2. NumPy":                              "cheatsheets/01_numpy.md",
    "2. Pandas":                             "cheatsheets/02_pandas.md",
    "2. Matplotlib & Seaborn":               "cheatsheets/04_matplotlib_seaborn.md",
    "2. SQL for Data Science":               "cheatsheets/11_sql_data_science.md",
    "2. Regex for Data Cleaning":            "cheatsheets/10_regex_data_cleaning.md",
    "2. Project: Sales Data Analysis":       "projects/p02_sales_analysis.md",
    "3. Math for ML":                        "cheatsheets/19_math_for_ml.md",
    "3. Statistics for ML":                  "cheatsheets/09_statistics_for_ml.md",
    "3. Project: A/B Test Analysis":         "projects/p03_ab_test.md",
    "4. Data Preprocessing":                 "cheatsheets/05_data_preprocessing.md",
    "4. Feature Engineering":                "cheatsheets/06_feature_engineering.md",
    "4. Big Data: Polars, DuckDB & Spark":   "cheatsheets/23_big_data.md",
    "4. Challenge: Messy Customer File":     "projects/p04_messy_data.md",
    "5. ML Project Workflow":                "cheatsheets/16_ml_workflow.md",
    "5. Scikit-learn":                       "cheatsheets/03_scikit_learn.md",
    "5. Model Evaluation":                   "cheatsheets/07_model_evaluation.md",
    "5. XGBoost / LightGBM / CatBoost":      "cheatsheets/12_xgboost_lightgbm_catboost.md",
    "5. Unsupervised Learning":              "cheatsheets/20_unsupervised_learning.md",
    "5. Time Series":                        "cheatsheets/14_time_series.md",
    "5. Project: Customer Churn Model":      "projects/p05_churn_model.md",
    "5. Challenge: Customer Segmentation":   "projects/p06_segmentation.md",
    "5. Challenge: Demand Forecasting":      "projects/p07_forecasting.md",
    "6. PyTorch":                            "cheatsheets/13_pytorch.md",
    "6. Keras":                              "cheatsheets/08_deep_learning_keras.md",
    "6. Computer Vision":                    "cheatsheets/21_computer_vision.md",
    "6. NLP & Text":                         "cheatsheets/15_nlp_text.md",
    "6. LLMs & RAG":                         "cheatsheets/22_llms_and_rag.md",
    "6. Project: Digit Classifier":          "projects/p08_digit_classifier.md",
    "6. Challenge: Support Ticket Router":   "projects/p09_ticket_router.md",
    "6. Challenge: Ask the Cheat Sheets":    "projects/p10_ask_the_sheets.md",
    "7. Deploying Models & MLOps":           "cheatsheets/24_deploying_models_mlops.md",
    "7. Project: Ship the Churn Model":      "projects/p11_ship_the_model.md",
    "8. ML Interview Prep":                  "cheatsheets/25_ml_interview_prep.md",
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
        return f"Couldn't find `{CHEATSHEETS[topic]}`. Check that the cheatsheets and projects folders sit next to app.py."
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return text.replace("<!-- norun -->", "*Needs an API key, a download, a GPU, a server or your own files, so the tests skip this one.*")


default = next(iter(CHEATSHEETS))

with gr.Blocks(title="Pocket ML: Python ML cheat sheets") as demo:
    gr.Markdown(
        "# `>>>` Pocket ML\n"
        "Python ML cheat sheets that actually run: 25 sheets and 11 hands-on projects, from your first line of Python "
        "to a deployed model, with every code block explained, exercises with solutions, and the code re-tested every week. "
        "Numbers show the learning-path stage.\n\n"
        "[Source on GitHub](https://github.com/404rush/pocket-ml) &nbsp;&nbsp; "
        "Made by Arush Giri",
        elem_id="banner",
    )
    with gr.Row():
        with gr.Column(scale=1):
            topic = gr.Radio(choices=list(CHEATSHEETS), value=default, label="Sheet or project", elem_id="topics")
        with gr.Column(scale=4):
            content = gr.Markdown(value=load_cheatsheet(default), elem_id="sheet")
    topic.change(fn=load_cheatsheet, inputs=topic, outputs=content)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False, css=CSS)   # css moved to launch() in Gradio 6
