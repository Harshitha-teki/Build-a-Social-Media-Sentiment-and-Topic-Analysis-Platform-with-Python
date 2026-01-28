import streamlit as st
import pandas as pd
import json
import os
import streamlit.components.v1 as components

# 1. Page Configuration
st.set_page_config(page_title="Social Media Sentiment & Topic Analysis", layout="wide")

st.title("📊 Social Media Sentiment & Topic Analysis")

# 2. Load Metrics safely
metrics_path = 'output/sentiment_metrics.json'
if os.path.exists(metrics_path):
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    col1, col2, col3 = st.columns(3)
    
    # Using .get() prevents KeyErrors by providing a fallback (0) if the key is missing
    accuracy = metrics.get('accuracy', 0)
    f1_score = metrics.get('f1_score_macro', 0)
    precision = metrics.get('precision_macro', None)
    
    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("F1 Score", f"{f1_score:.2%}")
    
    # Adaptive UI: Show Precision if it exists, otherwise show a status badge
    if precision is not None:
        col3.metric("Precision", f"{precision:.2%}")
    else:
        col3.metric("Status", "Model Trained ✅")
else:
    st.warning("Sentiment metrics not found. Run sentiment_model.py to generate data.")

st.divider()

# 3. Topic Analysis Visualization (pyLDAvis)
st.header("🔍 Topic Discovery (LDA Analysis)")
vis_path = 'output/lda_visualization.html'

if os.path.exists(vis_path):
    with open(vis_path, 'r', encoding='utf-8') as f:
        html_string = f.read()
    
    st.write("This interactive map visualizes the clusters of topics found in the data. Larger bubbles represent more prevalent topics.")
    # Renders the HTML visualization you successfully generated
    components.html(html_string, width=1300, height=800, scrolling=True)
else:
    st.info("Topic visualization not found. Run topic_model.py to generate the interactive map.")

# 4. Data Preview
st.header("📝 Recent Predictions Preview")
pred_path = 'output/sentiment_predictions.csv'
if os.path.exists(pred_path):
    preds = pd.read_csv(pred_path)
    st.dataframe(preds.head(15), use_container_width=True)