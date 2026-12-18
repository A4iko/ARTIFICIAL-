# UAS Kecerdasan Buatan
## Analisis Sentimen Twitter/X Berbahasa Indonesia

Proyek ini mengklasifikasikan sentimen tweet berbahasa Indonesia menjadi dua kelas, yaitu positif dan negatif, menggunakan algoritma Random Forest.

### Dataset
Dataset publik: [KidzRizal/twitter-sentiment-analysis](https://huggingface.co/datasets/KidzRizal/twitter-sentiment-analysis)

Dataset berisi tweet berbahasa Indonesia dengan label awal negatif, netral, dan positif. Notebook menghapus kelas netral agar sesuai dengan klasifikasi dua kelas. Dataset sumber berlisensi CC BY-NC-SA 4.0. Cantumkan atribusi kepada pembuat dataset dan ikuti ketentuan lisensinya.

### Isi repository
- `UAS_Kecerdasan_Buatan_Random_Forest.ipynb`: notebook utama.
- `download_dataset.py`: mengunduh dan mengekspor dataset ke CSV.
- `requirements.txt`: daftar library.
- `data/README.md`: petunjuk dataset dan file CSV.

### Menjalankan di Google Colab
1. Buka notebook IPYNB.
2. Upload ke Google Colab.
3. Pilih Runtime, lalu Run all.
4. Notebook mengunduh dataset, membersihkan data, melakukan TF-IDF, melatih Random Forest, dan mengevaluasi model.
5. Notebook menghasilkan dan mengunduh `dataset_sentimen_indonesia.csv` serta `hasil_analisis_sentimen.csv`.

### Menjalankan secara lokal
Install dependensi:
```bash
pip install -r requirements.txt
python download_dataset.py
```

### Tahapan
1. Memuat dataset publik.
2. Menghapus label netral.
3. Preprocessing teks.
4. Pembagian data latih dan data uji dengan rasio 80:20.
5. Ekstraksi fitur TF-IDF.
6. Pelatihan Random Forest.
7. Evaluasi accuracy, precision, recall, F1-score, dan confusion matrix.

Catatan: label pada dataset sumber dihasilkan menggunakan model IndoBERT. Hasil evaluasi Random Forest menunjukkan kesesuaian model terhadap label sumber, bukan terhadap anotasi manusia independen.
