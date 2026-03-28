from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load job description
with open("job_description.txt", "r") as f:
    job_description = f.read()

# Load resumes
resume_folder = "resumes"
resume_texts = []
resume_names = []

for file in os.listdir(resume_folder):
    if file.endswith(".txt"):
        with open(os.path.join(resume_folder, file), "r") as f:
            resume_texts.append(f.read())
            resume_names.append(file)

# Create embeddings
job_embedding = model.encode([job_description])
resume_embeddings = model.encode(resume_texts)

# Calculate similarity
scores = cosine_similarity(job_embedding, resume_embeddings)[0]

# Rank resumes
ranked_resumes = sorted(zip(resume_names, scores), key=lambda x: x[1], reverse=True)

print("\nResume Screening Results:\n")
for rank, (name, score) in enumerate(ranked_resumes, start=1):
    print(f"{rank}. {name} - Match Score: {score:.2f}")