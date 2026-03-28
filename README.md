AI Resume Screening using NLP Embeddings

This project implements an AI-based resume screening system that matches resumes with a job description using NLP embeddings and cosine similarity. The system converts resumes and job descriptions into vector embeddings and ranks candidates based on semantic similarity.

Features
Resume parsing
Job description matching
Embeddings using Sentence Transformers
Cosine similarity ranking
Candidate ranking system
Technologies Used
Python
Sentence Transformers
NLP Embeddings
Scikit-learn
Cosine Similarity
How It Works
Load job description
Load resumes
Convert text into embeddings
Calculate cosine similarity
Rank resumes based on similarity score


Run Project
pip install -r requirements.txt
python app.py