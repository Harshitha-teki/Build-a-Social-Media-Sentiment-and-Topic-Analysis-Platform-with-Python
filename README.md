# Build a Social Media Sentiment and Topic Analysis Platform with Python

An end-to-end Machine Learning and Natural Language Processing (NLP) pipeline built to analyze public opinion and discover hidden themes in airline-related social media data. This project is fully containerized using Docker and features an interactive Streamlit dashboard.

##  Project Overview
This platform performs two primary NLP tasks:
1.  **Sentiment Classification**: Categorizing tweets into Positive, Neutral, or Negative using a Logistic Regression model with TF-IDF vectorization.
2.  **Topic Modeling**: Using Latent Dirichlet Allocation (LDA) to discover abstract clusters of customer feedback (e.g., flight delays, customer service, luggage issues).

##  Tech Stack
* **Language**: Python 3.9
* **Libraries**: Scikit-Learn, Pandas, NLTK, pyLDAvis, Streamlit
* **DevOps**: Docker, Docker Compose
* **Visualization**: Plotly, pyLDAvis (Interactive HTML)

## 📁 Project Structure

.
├── data/
│   └── Tweets.csv             # Raw Twitter US Airline Sentiment dataset
├── src/
│   ├── preprocess.py          # Text cleaning, tokenization, & lemmatization
│   ├── sentiment_model.py     # Sentiment training & metrics generation
│   └── topic_model.py         # LDA training & interactive visualization
├── output/                    # Generated artifacts (Mandatory for submission)
│   ├── preprocessed_data.csv
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── sentiment_metrics.json
│   ├── sentiment_predictions.csv
│   ├── lda_model.pkl
│   ├── topics.json
│   └── lda_visualization.html
├── app.py                     # Streamlit Dashboard UI
├── Dockerfile                 # Container definition
├── docker-compose.yml         # Multi-container orchestration
└── requirements.txt           # Project dependencies

# Installation & Execution

1. Build and Start the Environment
Run the following command in the project root:

Bash
docker-compose up -d --build

2. Run the Processing Pipeline
Execute these commands in sequence to generate the necessary model artifacts:

Bash
# Step 1: Clean the data
docker-compose exec app python src/preprocess.py

# Step 2: Train Sentiment Model
docker-compose exec app python src/sentiment_model.py

# Step 3: Run Topic Modeling
docker-compose exec app python src/topic_model.py

3. View the Dashboard
Access the interactive dashboard at: 👉 http://localhost:8501

📈 Model Performance
Based on the "Twitter US Airline Sentiment" dataset, the current sentiment model achieves:

Accuracy: ~78.73%

F1 Score (Macro): ~70.46%

The Topic Modeling successfully identifies clusters related to "Flight Cancellations," "Customer Service Wait Times," and "Booking Inquiries."

