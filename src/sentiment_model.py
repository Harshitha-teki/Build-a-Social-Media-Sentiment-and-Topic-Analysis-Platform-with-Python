import pandas as pd
import json
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def train_sentiment():
    print("Loading data for sentiment training...")
    # Load raw data and preprocessed data
    df_raw = pd.read_csv('data/Tweets.csv', on_bad_lines='skip', engine='python', encoding='utf-8')
    df_clean = pd.read_csv('output/preprocessed_data.csv')

    # Standardize column names
    if 'tweet_id' not in df_raw.columns:
        df_raw['tweet_id'] = range(len(df_raw))
    
    # Search for the sentiment label column
    sentiment_col = next((c for c in ['airline_sentiment', 'sentiment'] if c in df_raw.columns), None)
    
    if not sentiment_col:
        print("Warning: No sentiment labels found. Setting to neutral.")
        df_raw['airline_sentiment'] = 'neutral'
    else:
        df_raw.rename(columns={sentiment_col: 'airline_sentiment'}, inplace=True)

    # Merge cleaned text with raw labels on tweet_id
    df = df_clean.merge(df_raw[['tweet_id', 'airline_sentiment']], on='tweet_id').dropna()
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'].values.astype('U'), 
        df['airline_sentiment'], 
        test_size=0.2, 
        random_state=42
    )

    # Vectorization (TF-IDF)
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Model Training
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # Save Output Artifacts
    if not os.path.exists('output'):
        os.makedirs('output')
        
    pickle.dump(tfidf, open('output/tfidf_vectorizer.pkl', 'wb'))
    pickle.dump(model, open('output/sentiment_model.pkl', 'wb'))

    # Evaluate and Save Metrics
    y_pred = model.predict(X_test_tfidf)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_score_macro": float(f1_score(y_test, y_pred, average='macro'))
    }
    with open('output/sentiment_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

    # FIXED: Use .loc with y_test.index to map back to original tweet IDs correctly
    predictions_df = pd.DataFrame({
        'tweet_id': df.loc[y_test.index, 'tweet_id'].values,
        'predicted_sentiment': y_pred
    })
    predictions_df.to_csv('output/sentiment_predictions.csv', index=False)
    
    print("Sentiment training successful! Artifacts saved in output/")

if __name__ == "__main__":
    train_sentiment()