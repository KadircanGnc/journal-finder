import streamlit as st
import sqlite3
import pandas as pd
import re
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

# Sayfa Ayarları
st.set_page_config(page_title="Journal Finder", page_icon="📚", layout="centered")

# NLTK İndirmeleri (Eğer eksikse arka planda indirir)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Gürültü kelimelerimiz
academic_stop_words = {
    'elsevier', 'bv', 'reserved', 'right', 'rights', 'various', 'paper', 
    'used', 'using', 'also', 'proposed', 'show', 'result', 'results', 
    'two', 'three', 'first', 'one', 'new', 'time', 'based', 'approach', 
    'method', 'methods', 'model', 'models', 'study', 'studies', 'may', 
    'present', 'presented', 'article', 'provide', 'provides', 'however'
}
stop_words = set(stopwords.words('english')).union(academic_stop_words)
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if pd.isna(text):
        return ""
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    words = text.split()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(cleaned_words)

# Veriyi ve Modeli Ön Belleğe Alma (Sistemi Hızlandırır)
@st.cache_resource
def load_and_train_model():
    # Veritabanı yolunu kendi dizinine göre ayarla
    db_path = '../data/CompSciencePub.sqlite' 
    
    # Veritabanı yoksa hata ver
    if not os.path.exists(db_path):
        st.error(f"Veritabanı bulunamadı! Lütfen {db_path} yolunu kontrol edin.")
        return None, None, None

    conn = sqlite3.connect(db_path)
    df_abstracts = pd.read_sql_query("SELECT * FROM AcademicRecordAbstract", conn)
    df_records = pd.read_sql_query("SELECT * FROM AcademicRecord", conn)
    df_publications = pd.read_sql_query("SELECT * FROM Publication", conn)
    conn.close()

    # Birleştirme (Notebook'ta çözdüğümüz harf duyarlılığına dikkat ederek)
    df_master = df_records.merge(df_publications, left_on='PublicationId', right_on='PublicationID', how='inner')
    df_master = df_master.merge(df_abstracts, left_on='AcademicRecordID', right_on='AcademicRecordId', how='inner')
    df_master = df_master[['AbstractText', 'Name', 'AcademicRecordID']]
    df_master.rename(columns={'Name': 'JournalName', 'AcademicRecordID': 'RecordID'}, inplace=True)
    df_master = df_master.drop_duplicates(subset=['RecordID']).reset_index(drop=True)

    # Temizlik ve Vektörizasyon
    df_master['CleanedAbstract'] = df_master['AbstractText'].apply(clean_text)
    
    vectorizer = TfidfVectorizer(max_features=10000)
    X_tfidf = vectorizer.fit_transform(df_master['CleanedAbstract'])

    # Dergi Profilleri
    journals = df_master['JournalName'].unique()
    journal_profiles = {}
    for journal in journals:
        idx = df_master[df_master['JournalName'] == journal].index
        journal_mean_vector = X_tfidf[idx].mean(axis=0)
        journal_profiles[journal] = np.asarray(journal_mean_vector)

    journal_names_list = list(journal_profiles.keys())
    journal_matrix = np.vstack(list(journal_profiles.values()))
    
    return vectorizer, journal_names_list, journal_matrix

# Arayüz Tasarımı
st.title("📚 Computer Science Journal Finder")
st.markdown("Yapay zeka tabanlı bu sistem, girdiğiniz makale özetine en uygun akademik dergileri bulur.")

# Modeli Yükle
with st.spinner("Veritabanı okunuyor ve yapay zeka modeli eğitiliyor... (Bu işlem sadece ilk açılışta yaklaşık 30 saniye sürer)"):
    vectorizer, journal_names_list, journal_matrix = load_and_train_model()

# Kullanıcı Girdisi
st.subheader("Makale Özeti (Abstract)")
user_input = st.text_area("Makalenizin özetini buraya yapıştırın (İngilizce):", height=200)

if st.button("En İyi Dergileri Bul 🎯"):
    if user_input.strip() == "":
        st.warning("Lütfen arama yapmak için bir makale özeti girin.")
    elif vectorizer is not None:
        # Metni temizle ve vektöre çevir
        cleaned_input = clean_text(user_input)
        input_vector = vectorizer.transform([cleaned_input])
        
        # Benzerlik hesapla
        similarities = cosine_similarity(input_vector, journal_matrix)[0]
        top_indices = similarities.argsort()[-5:][::-1]
        
        st.success("Analiz tamamlandı! İşte en uygun 5 dergi:")
        
        # Sonuçları göster
        for i, idx in enumerate(top_indices):
            similarity_score = similarities[idx] * 100
            st.info(f"**{i+1}. {journal_names_list[idx]}** \nBenzerlik Skoru: *%{similarity_score:.2f}*")
            st.progress(int(similarity_score) if similarity_score <= 100 else 100)