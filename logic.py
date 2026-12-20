"""
logic.py - SkillMatch AI (Member 3: Groq API + Logic)

This file has the core logic only. There is no Streamlit / UI code here.

Main function to use from the UI:
    analyze_cv(cv_text, job_text)
"""

import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------------------------------------
# Skill list
# We search for these words inside the text. You can add more skills here.
# ----------------------------------------------------------------
SKILL_TERMS = [
    "python", "java", "c++", "c", "sql", "postgresql", "mysql", "excel",
    "power bi", "tableau", "pandas", "numpy", "matplotlib", "scikit-learn",
    "machine learning", "deep learning", "tensorflow", "pytorch", "nlp",
    "computer vision", "data analysis", "data visualization", "statistics",
    "html", "css", "javascript", "react", "flask", "django", "streamlit",
    "fastapi", "rest api", "api development", "git", "github", "linux",
    "docker", "aws", "azure", "communication", "teamwork", "problem solving",
    "critical thinking", "leadership", "project management", "research",
    "oop", "data structures", "algorithms", "networking", "cybersecurity",
    "prompt engineering", "generative ai", "llm", "agile",
]


# ----------------------------------------------------------------
# 1. Extract skills from text
# ----------------------------------------------------------------
def extract_skills(text):
    """Return a sorted list of skills found in the text."""
    if not text:
        return []

    lowered = text.lower()
    found = []

    for skill in SKILL_TERMS:
        # This pattern makes sure we match whole words only.
        # Example: "c" should not match inside "science".
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, lowered):
            found.append(skill)

    return sorted(set(found))


# ----------------------------------------------------------------
# 2. Match score using TF-IDF + Cosine Similarity
# ----------------------------------------------------------------
def get_match_score(cv_text, job_text):
    """Return a match score from 0 to 100 between the CV and the job text."""
    if not cv_text or not job_text:
        return 0.0
    if not cv_text.strip() or not job_text.strip():
        return 0.0

    try:
        # Turn both texts into number vectors using TF-IDF
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        vectors = vectorizer.fit_transform([job_text, cv_text])

        # Cosine similarity gives a number between 0 and 1
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

        # Change to 0-100 and keep it inside this range
        score = max(0.0, min(1.0, float(similarity))) * 100
        return round(score, 1)
    except Exception:
        # Happens if the text has no useful words
        return 0.0


# ----------------------------------------------------------------
# 3. Explanation from Groq API
# ----------------------------------------------------------------
def _simple_explanation(cv_skills, job_skills, score):
    """Backup explanation (no AI). Used if Groq is not available."""
    missing = [s for s in job_skills if s not in cv_skills]

    if missing:
        missing_text = ", ".join(missing[:5])
        return (
            f"The match score is {score}/100. "
            f"Skills not found in the CV: {missing_text}. "
            f"Next, learn {missing[0]} and add a small project using it."
        )
    return (
        f"The match score is {score}/100. "
        "All the job skills were found in the CV. "
        "Next, add clear projects that show these skills."
    )


def get_groq_explanation(cv_skills, job_skills, score):
    """Ask Groq (llama-3.3-70b-versatile) for a short, simple explanation."""
    # Read the API key from the environment variable
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return _simple_explanation(cv_skills, job_skills, score)

    missing = [s for s in job_skills if s not in cv_skills]

    prompt = f"""You are a helpful career assistant.
Write exactly 2 to 3 short lines in simple English.
Explain:
1. Why the CV got this score.
2. Which skill is missing.
3. What the person should learn next.
Do not make up any skills. Use only the information below.

Match score: {score}/100
Skills found in CV: {", ".join(cv_skills) or "none"}
Skills needed for job: {", ".join(job_skills) or "none"}
Missing skills: {", ".join(missing) or "none"}
"""

    try:
        from groq import Groq

        client = Groq(api_key=api_key, timeout=15.0, max_retries=1)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        # If anything goes wrong (no internet, rate limit...), use the backup
        return _simple_explanation(cv_skills, job_skills, score)


# ----------------------------------------------------------------
# 4. Main function
# ----------------------------------------------------------------
def analyze_cv(cv_text, job_text):
    """Run the full analysis and return the results in a dictionary."""
    cv_skills = extract_skills(cv_text)
    job_skills = extract_skills(job_text)

    # Skills the job needs but the CV does not have
    missing_skills = [s for s in job_skills if s not in cv_skills]

    score = get_match_score(cv_text, job_text)
    explanation = get_groq_explanation(cv_skills, job_skills, score)

    return {
        "score": score,
        "cv_skills": cv_skills,
        "job_skills": job_skills,
        "missing_skills": missing_skills,
        "explanation": explanation,
    }


# Quick test: run `python logic.py` to try it
if __name__ == "__main__":
    sample_cv = "Python, SQL, Pandas, Git. Built a churn prediction project."
    sample_job = "Looking for Python, SQL, machine learning and Power BI skills."
    print(analyze_cv(sample_cv, sample_job))
