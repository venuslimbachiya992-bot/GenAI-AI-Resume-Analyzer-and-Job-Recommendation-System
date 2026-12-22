# AI Resume Analyzer and Job Recommendation System

## Run locally
1. Install Python 3.10 or newer.
2. Create and activate a virtual environment:
   - Windows: `py -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. Install packages: `pip install -r requirements.txt`
4. Start app: `streamlit run app.py`
5. Open the local URL printed in the terminal.

## Files
- `app.py`: Streamlit application
- `dataset.csv`: sample job-role dataset
- `requirements.txt`: dependencies
- `Project_Report.pdf`: project report with illustrative UI/output previews

## Important
Use a text-based PDF resume. Scanned image PDFs are not OCR processed. The resume score is a heuristic estimate, not a certified ATS score. Job matches are based only on the included sample dataset.
