# Resume-Job Matcher

A basic NLP project that compares a resume with a job description
using TF-IDF and cosine similarity. It does not train its own model.

## Run
pip install scikit-learn
python resume_job_matcher.py resume.txt job.txt

## Output
A similarity percentage and up to 10 job description words missing from the resume.
