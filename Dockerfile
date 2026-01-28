FROM python:3.9-slim
WORKDIR /app
RUN apt-get update && apt-get install -y curl build-essential
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download en_core_web_sm
RUN python -m nltk.downloader stopwords punkt wordnet
COPY . .
EXPOSE 8501