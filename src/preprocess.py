import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# Ensure NLTK resources are available
nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove URLs, mentions (@), and hashtags (#)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#','', text)
    # Remove special characters and numbers
    text = re.sub(r'[^\w\s]', '', text)
    
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    # Remove stopwords and lemmatize
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

if __name__ == "__main__":
    try:
        # Load data using the Python engine to handle potential formatting issues
        df = pd.read_csv('data/Tweets.csv', on_bad_lines='skip', engine='python', encoding='utf-8')
        print("Data loaded successfully!")
        
        # Standardize the ID column name
        if 'tweet_id' not in df.columns:
            if 'id' in df.columns:
                df.rename(columns={'id': 'tweet_id'}, inplace=True)
            else:
                df['tweet_id'] = range(len(df))
        
        # Identify the text column
        text_col = 'text' if 'text' in df.columns else df.columns[1]
        
        print(f"Cleaning text from column: '{text_col}'...")
        df['cleaned_text'] = df[text_col].apply(clean_text)
        
        # Save preprocessed data for the next stages
        if not os.path.exists('output'):
            os.makedirs('output')
            
        df[['tweet_id', 'cleaned_text']].to_csv('output/preprocessed_data.csv', index=False)
        print("Preprocessing successful! Saved to output/preprocessed_data.csv")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")