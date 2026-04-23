# Computer Science Journal Finder & Topic Clustering

Bu proje, veri madenciliği ve doğal dil işleme (NLP) tekniklerini kullanarak bilgisayar bilimleri alanındaki akademik makaleler için bir **Dergi Öneri Sistemi** ve **Konu Kümeleme Analizi** sunar.

## 🚀 Proje Hakkında
Akademik araştırmacıların çalışmalarına en uygun dergiyi bulmalarını kolaylaştırmak amacıyla geliştirilmiştir. Sistem, makale özetlerini (abstract) analiz ederek en yüksek benzerliğe sahip ilk 5 dergiyi önermektedir. Ayrıca, makale anahtar kelimeleri arasındaki ilişkileri modellemek için geleneksel kümeleme yöntemlerinin ötesine geçilerek **Çizge (Graph) Teorisi** tabanlı bir yaklaşım kullanılmıştır.

## ✨ Temel Özellikler
* **Akıllı Metin Ön İşleme:** HTML temizleme, durak kelimelerin (stop-words) ayıklanması ve kök bulma (lemmatization) süreçlerini içerir.
* **Dergi Öneri Sistemi:** TF-IDF vektörizasyonu ve Kosinüs Benzerliği (Cosine Similarity) kullanılarak geliştirilmiş tavsiye motoru.
* **Yenilikçi Konu Kümelemesi:** Kelime eş-bulunma (co-occurrence) matrisleri üzerinden **Louvain Topluluk Tespiti** algoritması ile konu alanlarının (subject areas) tespiti.
* **Dinamik Görselleştirme:** Konu kümelerinin NetworkX kütüphanesi ile ilişkisel ağ haritaları şeklinde sunulması.

## 🛠️ Kullanılan Teknolojiler
* **Dil:** Python
* **Veri Analizi:** Pandas, NumPy
* **Veri Madenciliği & NLP:** Scikit-learn, NLTK, BeautifulSoup
* **Ağ Analizi & Görselleştirme:** NetworkX, Matplotlib
* **Veritabanı:** SQLite
