"""
AI Resume Analyzer and Job Recommendation System
Run: streamlit run app.py
"""
from pathlib import Path
import re
import io
import numpy as np
import pandas as pd
import streamlit as st
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Nexzon | AI Resume Intelligence", page_icon="🧠", layout="wide")

DATA_PATH = Path(__file__).with_name("dataset.csv")

SKILL_ALIASES = {
    "python": ["python", "python3"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "react.js"],
    "node.js": ["node.js", "nodejs"],
    "sql": ["sql", "mysql", "postgresql", "sqlite"],
    "mongodb": ["mongodb", "mongo db"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "tensorflow": ["tensorflow", "keras"],
    "nlp": ["natural language processing", "nlp"],
    "data analysis": ["data analysis", "data analytics"],
    "power bi": ["power bi"],
    "tableau": ["tableau"],
    "excel": ["excel", "ms excel"],
    "git": ["git", "github"],
    "docker": ["docker"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "linux": ["linux"],
    "cybersecurity": ["cybersecurity", "information security"],
    "communication": ["communication", "presentation skills"],
    "project management": ["project management"],
    "figma": ["figma"],
    "ui/ux": ["ui/ux", "user experience", "user interface"]
}

def extract_pdf_text(uploaded_file):
    """Extract selectable text from a PDF. Scanned PDFs need OCR before upload."""
    uploaded_file.seek(0)
    chunks = []
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            chunks.append(page.extract_text() or "")
    return "\n".join(chunks).strip()

def extract_skills(text):
    low = re.sub(r"\s+", " ", text.lower())
    found = []
    for skill, aliases in SKILL_ALIASES.items():
        if any(re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", low) for alias in aliases):
            found.append(skill)
    return sorted(set(found))

def resume_score(text, skills):
    """Transparent heuristic score; not an employer or ATS guarantee."""
    sections = ["education", "experience", "projects", "skills", "certifications"]
    low = text.lower()
    section_points = sum(any(term in low for term in [s, s + ":"]) for s in sections)
    length_points = min(len(text.split()) / 250, 1) * 20
    skill_points = min(len(skills) / 10, 1) * 30
    section_score = section_points / len(sections) * 50
    return int(round(min(100, section_score + length_points + skill_points)))

def load_jobs():
    return pd.read_csv(DATA_PATH).fillna("")

def recommend_jobs(resume_text, resume_skills, jobs, top_n=5):
    # TF-IDF similarity over resume text + job title/description/skills.
    job_docs = (jobs["job_title"] + " " + jobs["description"] + " " + jobs["required_skills"]).tolist()
    corpus = [resume_text] + job_docs
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    text_scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    rows = []
    resume_set = set(resume_skills)
    for idx, row in jobs.iterrows():
        required = {x.strip().lower() for x in str(row["required_skills"]).split("|") if x.strip()}
        matched = sorted(resume_set.intersection(required))
        missing = sorted(required - resume_set)
        skill_score = len(matched) / max(1, len(required))
        combined = 0.65 * float(text_scores[idx]) + 0.35 * skill_score
        rows.append({
            "job_title": row["job_title"],
            "company_type": row["company_type"],
            "match_score": round(combined * 100),
            "matched_skills": ", ".join(matched) if matched else "No direct skill match found",
            "missing_skills": ", ".join(missing) if missing else "No major gaps in listed skills",
            "required_skills": row["required_skills"],
            "description": row["description"]
        })
    return pd.DataFrame(rows).sort_values("match_score", ascending=False).head(top_n).reset_index(drop=True)

def main():
    st.markdown("""
    <style>
    .main {background:#f5f7fb;}
    .hero {padding:25px 28px;border-radius:18px;background:linear-gradient(120deg,#102a43,#176b87);color:white;margin-bottom:18px;}
    .hero h1 {font-size:30px;margin:0 0 5px 0;color:white;}
    .hero p {margin:0;color:#dceaf2;}
    .small-note {color:#64748b;font-size:13px;}
    div[data-testid="stMetric"] {background:white;border:1px solid #e5eaf1;padding:14px;border-radius:12px;}
    </style>
    <div class="hero">
      <h1>Resume Intelligence</h1>
      <p>AI-powered resume insights and skill-based career recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.title("🧠 Resume AI")
        st.caption("Career intelligence workspace")
        st.markdown("---")
        st.markdown("**How it works**")
        st.write("1. Upload a text-based PDF resume")
        st.write("2. Review detected skills and score")
        st.write("3. Explore matching roles and skill gaps")
        st.markdown("---")
        st.caption("Demo project • Local processing")

    jobs = load_jobs()
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.subheader("Upload your resume")
        uploaded = st.file_uploader("Choose a PDF resume", type=["pdf"])
        st.caption("For best results, upload a PDF containing selectable text. Scanned-image PDFs are not OCR processed.")
        analyze = st.button("Analyze resume", type="primary", disabled=uploaded is None, use_container_width=True)

    with right:
        st.subheader("What you will receive")
        st.markdown("- Resume completeness indicator\n- Detected technical and soft skills\n- Ranked job recommendations\n- Matched and missing skills\n- Practical improvement suggestions")

    if analyze and uploaded is not None:
        try:
            resume_text = extract_pdf_text(uploaded)
            if len(resume_text.strip()) < 40:
                st.error("We could not extract enough text. Please upload a text-based PDF (not a scanned image).")
                return
            skills = extract_skills(resume_text)
            score = resume_score(resume_text, skills)
            results = recommend_jobs(resume_text, skills, jobs)

            st.success("Resume analysis completed.")
            st.markdown("### Your resume snapshot")
            c1, c2, c3 = st.columns(3)
            c1.metric("Resume score", f"{score}/100")
            c2.metric("Skills detected", len(skills))
            c3.metric("Recommended roles", len(results))

            tab1, tab2, tab3 = st.tabs(["Overview", "Job matches", "Improve your resume"])
            with tab1:
                st.markdown("**Detected skills**")
                if skills:
                    st.write("  •  ".join(skills))
                else:
                    st.info("No skills from the built-in dictionary were detected. Add clear skill names to your resume.")
                st.markdown("**Resume text preview**")
                st.text_area("Extracted content (first 2,500 characters)", resume_text[:2500], height=180)
            with tab2:
                st.markdown("**Top job recommendations**")
                for _, item in results.iterrows():
                    with st.container(border=True):
                        a, b = st.columns([3, 1])
                        a.markdown(f"**{item['job_title']}**")
                        a.caption(item["company_type"])
                        b.metric("Match", f"{item['match_score']}%")
                        st.progress(min(1.0, item["match_score"] / 100))
                        st.write("**Matched skills:** " + item["matched_skills"])
                        st.write("**Skills to build:** " + item["missing_skills"])
                st.download_button("Download recommendation report (CSV)", results.to_csv(index=False).encode("utf-8"), "job_recommendations.csv", "text/csv")
            with tab3:
                st.markdown("**Suggested next steps**")
                suggestions = []
                if len(skills) < 5:
                    suggestions.append("Add a focused technical-skills section with tools you can confidently demonstrate.")
                if "projects" not in resume_text.lower():
                    suggestions.append("Include 2–3 projects with your role, technologies, and measurable outcomes.")
                if "experience" not in resume_text.lower() and "internship" not in resume_text.lower():
                    suggestions.append("Add internship, volunteering, freelance, or practical experience where relevant.")
                if "education" not in resume_text.lower():
                    suggestions.append("Add your education details, course, institution, and expected or completed year.")
                if not suggestions:
                    suggestions.append("Tailor your summary and project bullet points to the top recommended role.")
                    suggestions.append("Use measurable outcomes and keep formatting consistent.")
                for tip in suggestions:
                    st.markdown(f"- {tip}")
                st.caption("The score and recommendations are educational estimates, not a hiring decision or guaranteed ATS score.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.info("Check that the PDF is valid and that all requirements are installed.")

    st.markdown("---")
    st.caption("Privacy note: this demo processes the uploaded resume in the running app session. Do not upload sensitive documents to a public deployment.")

if __name__ == "__main__":
    main()
