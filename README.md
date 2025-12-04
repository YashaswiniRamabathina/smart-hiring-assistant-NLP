Smart Resume Finder

Smart Resume Finder helps you take a job description and instantly find the best-matching resumes from a CSV file. It uses text-based similarity (TF-IDF or SBERT embeddings) to score each resume and shows results with a clean table and chart.

Features

Upload a CSV containing multiple resumes

Choose between SBERT (better accuracy) or TF-IDF (faster)

Top-K result display with similarity scores

Optional metrics if your data has a Category column

Download the filtered Top-K results as a CSV

Compact viewing mode to keep the UI unique in each deployment

How to Use

Upload your resume dataset (CSV)

Must contain at least one text column like Resume_str, resume, CV, summary, profile etc.

Optional columns: Name, ID, Category

Paste the job description

Select number of results (K)

Click Find Matches

Switch to View Results tab to see charts, metrics and download options

Run Locally
pip install -r requirements.txt
python main.py


Then open the link from the terminal (default: http://127.0.0.1:7860).

Deploy on Hugging Face Spaces

Create a new Gradio Space

Upload main.py and requirements.txt

(Optional) Set environment variables in Secrets

APP_TITLE to customize the title

SBERT_MODEL to use another embedding model

Commit and wait for build to finish — the app will start automatically

Notes

First run may take a bit of time to download the embedding model

Better results when resumes are cleanly formatted and text-heavy

No personal data is logged or stored by default

