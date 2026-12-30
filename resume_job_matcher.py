"""Mini NLP project: how closely does a resume match a job description?
Setup: pip install scikit-learn
Run:   python resume_job_matcher.py resume.txt job.txt
"""
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def match(resume, job):
    # Turn both texts into TF-IDF vectors, ignoring common English words
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([resume, job])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]

    words = vectorizer.get_feature_names_out()
    resume_weights, job_weights = vectors.toarray()
    missing = [(w, j) for w, r, j in zip(words, resume_weights, job_weights) if j > 0 and r == 0]
    missing.sort(key=lambda item: -item[1])
    return score * 100, [w for w, _ in missing[:10]]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python resume_job_matcher.py resume.txt job.txt")
    resume, job = (open(path, encoding="utf-8").read() for path in sys.argv[1:])
    score, missing = match(resume, job)
    print(f"Similarity: {score:.1f}%")
    print("Job words missing from resume:", ", ".join(missing) or "none")
