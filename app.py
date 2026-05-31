import os
import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from collections import Counter
from dotenv import load_dotenv
from google import genai

# Paste this updated block instead:
try:
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')

# Initialize the Google GenAI Client
# (It automatically looks for the GEMINI_API_KEY environment variable)
try:
    ai_client = genai.Client()
except Exception as e:
    st.error("API Client initialization failed. Please check your GEMINI_API_KEY.")

# ==========================================
# CORE DATA PROCESSING FUNCTIONS
# ==========================================

def clean_and_analyze_text(text):
    """
    Classic Text Processing Pipeline: Tokenization, Stopword removal,
    and term frequency calculations.
    """
    # Tokenize words and convert to lowercase
    tokens = word_tokenize(text.lower())
    
    # Filter out punctuation and common stop words (the, is, an, etc.)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [w for w in tokens if w.isalnum() and w not in stop_words]
    
    # Count word frequencies
    word_counts = Counter(filtered_tokens)
    
    return word_counts, len(tokens)

def extractive_summarizer(text, num_sentences=3):
    """
    Traditional Algorithmic Summarization: Scores sentences based on 
    the frequency of the important words they contain.
    """
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text
        
    word_counts, _ = clean_and_analyze_text(text)
    
    # Score each sentence by adding up the frequencies of its words
    sentence_scores = {}
    for sent in sentences:
        for word in word_tokenize(sent.lower()):
            if word in word_counts:
                sentence_scores[sent] = sentence_scores.get(sent, 0) + word_counts[word]
                
    # Sort and pick top sentences
    top_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:num_sentences]
    return " ".join(top_sentences)

def ai_advanced_analytics(text):
    """
    Modern AI Pipeline: Calls Gemini 2.5 Flash to generate 
    abstractive summaries and structured sentiment extraction.
    """
    prompt = f"""
    Analyze the following text. Provide your analysis strictly in this format:
    
    ABSTRACTIVE SUMMARY:
    [Write a fluent, coherent paragraph summarizing the text main points]
    
    SENTIMENT:
    [Choose exactly one: Positive, Negative, or Neutral]
    
    KEY_INSIGHTS:
    - [Insight 1]
    - [Insight 2]
    - [Insight 3]
    
    TEXT TO ANALYZE:
    {text}
    """
    try:
        response = ai_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Error connecting to AI Model: {str(e)}"

# ==========================================
# STREAMLIT UI DASHBOARD LAYER
# ==========================================

st.set_page_config(page_title="AI & Text Analytics Pipeline", layout="wide")

st.title("📊 Smart Text Analytics & AI Summarization Pipeline")
st.caption("An end-to-end NLP data pipeline demonstrating classic algorithmic text processing alongside modern Generative AI.")

st.markdown("---")

# Layout columns for data entry
col_input, col_stats = st.columns([2, 1])

with col_input:
    st.subheader("📥 Input Text Document")
    user_text = st.text_area(
        "Paste an article, customer review, or log data below:",
        height=250,
        placeholder="Type or paste long-form text here to kick off the pipeline..."
    )
    analyze_button = st.button("Run Analytics Pipeline", type="primary")

with col_stats:
    st.subheader("📈 Quick Pipeline Metrics")
    if user_text:
        sentences = sent_tokenize(user_text)
        word_counts, total_words = clean_and_analyze_text(user_text)
        
        st.metric("Total Word Count (Raw)", total_words)
        st.metric("Total Sentence Count", len(sentences))
        st.metric("Unique Keywords Found", len(word_counts))
    else:
        st.info("Awaiting text input to generate operational metrics.")

# Execute analytics when user clicks the button
if analyze_button and user_text.strip():
    with st.spinner("Processing text tokens and querying AI clusters..."):
        
        # 1. Run Classic Pipeline
        word_frequencies, _ = clean_and_analyze_text(user_text)
        extractive_summary = extractive_summarizer(user_text)
        
        # 2. Run AI Pipeline
        ai_results = ai_advanced_analytics(user_text)
        
        st.markdown("---")
        st.header("🎯 Analytics Pipeline Output")
        
        # Row 1: Word Frequency Data Viz
        st.subheader("🔍 Keyword Frequency Breakdown (Classic NLP Tokenization)")
        freq_df = pd.DataFrame(word_frequencies.most_common(10), columns=['Keyword', 'Count'])
        st.bar_chart(freq_df.set_index('Keyword'))
        
        # Row 2: Side-by-Side Summary Comparison
        st.markdown("### 📝 Summarization Engines Comparison")
        col_ext, col_abs = st.columns(2)
        
        with col_ext:
            st.warning("⚙️ **Extractive Summary (Algorithmic Sentence-Scoring)**")
            st.write(extractive_summary)
            st.caption("_Generated locally using term frequencies and sentence weight metrics._")
            
        with col_abs:
            st.info("🤖 **Advanced AI Analytics (Gemini 2.5 Flash Engine)**")
            st.write(ai_results)
            st.caption("_Generated via a secure API pipeline call using abstractive reasoning._")

elif analyze_button:
    st.error("Please enter some text before executing the pipeline.")