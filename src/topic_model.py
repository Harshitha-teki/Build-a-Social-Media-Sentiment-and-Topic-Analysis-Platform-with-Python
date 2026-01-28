import pandas as pd
import pickle
import json
import os
import pyLDAvis
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

def train_topics():
    print("Loading data for topic modeling...")
    if not os.path.exists('output/preprocessed_data.csv'):
        print("Error: preprocessed_data.csv not found.")
        return

    df = pd.read_csv('output/preprocessed_data.csv').dropna()
    
    print(f"Vectorizing {len(df)} tweets...")
    tf_vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')
    tf = tf_vectorizer.fit_transform(df['cleaned_text'].values.astype('U'))
    
    print("Training LDA model...")
    lda = LatentDirichletAllocation(n_components=5, random_state=42)
    lda.fit(tf)
    
    # Save Model Artifacts
    with open('output/lda_model.pkl', 'wb') as f:
        pickle.dump(lda, f)
    
    words = tf_vectorizer.get_feature_names_out()
    topic_dict = {}
    for i, topic in enumerate(lda.components_):
        top_words = [words[idx] for idx in topic.argsort()[-10:]]
        topic_dict[f"topic_{i}"] = top_words
        
    with open('output/topics.json', 'w') as f:
        json.dump(topic_dict, f, indent=4)
        
    print("Generating visualization data manually...")
    try:
        # Manual preparation logic to avoid pyLDAvis.sklearn dependency
        def prepare_data(model, tf_matrix, vectorizer):
            # Calculate doc_topic_dists
            doc_topic_dists = model.transform(tf_matrix)
            # Calculate topic_term_dists
            topic_term_dists = model.components_ / model.components_.sum(axis=1)[:, np.newaxis]
            # Calculate doc_lengths
            doc_lengths = tf_matrix.sum(axis=1).getA1()
            # Calculate vocab and term_frequency
            vocab = vectorizer.get_feature_names_out()
            term_frequency = tf_matrix.sum(axis=0).getA1()
            
            return pyLDAvis.prepare(
                topic_term_dists, 
                doc_topic_dists, 
                doc_lengths, 
                vocab, 
                term_frequency,
                sort_topics=False
            )

        vis_data = prepare_data(lda, tf, tf_vectorizer)
        pyLDAvis.save_html(vis_data, 'output/lda_visualization.html')
        print("Topic modeling successful!")
    except Exception as e:
        print(f"Visualization error: {e}")

if __name__ == "__main__":
    train_topics()