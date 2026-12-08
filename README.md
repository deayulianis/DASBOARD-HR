# Proyek Akhir: Menyelesaikan Permasalahan Human Resources (Jaya Jaya Maju)

## Business Understanding
Jaya Jaya Maju merupakan perusahaan multinasional yang telah berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan yang tersebar di seluruh penjuru negeri. Meskipun perusahaan terus berkembang secara skala bisnis, departemen Human Resources (HR) menghadapi tantangan serius dalam mempertahankan talenta. Saat ini, tingkat *attrition rate* (rasio jumlah karyawan yang keluar dibandingkan total karyawan keseluruhan) tercatat melebihi 10%. Tingginya angka keluarnya karyawan ini berpotensi meningkatkan biaya rekrutmen, beban pelatihan karyawan baru, serta mengganggu stabilitas operasional tim.

## Permasalahan Bisnis
Berdasarkan latar belakang tersebut, permasalahan utama yang ingin diselesaikan dalam proyek ini adalah:
1. Bagaimana gambaran tingkat *attrition rate* di perusahaan Jaya Jaya Maju secara keseluruhan maupun berdasarkan segmen demografis, departemen, jabatan (*job role*), dan lama bekerja?
2. Faktor-faktor apa saja (seperti lembur/*OverTime*, tingkat kompensasi, jarak tempat tinggal, kepuasan kerja, hingga keseimbangan kehidupan kerja/*WorkLifeBalance*) yang paling berpengaruh terhadap tingginya *attrition rate*?
3. Bagaimana menyediakan sarana pemantauan (*business dashboard*) yang mudah dipahami oleh manajer HR untuk memonitor faktor-faktor pendorong atrisi secara berkala?

## Cakupan Proyek
Cakupan pekerjaan pada proyek ini meliputi:
1. **Data Understanding & Data Preparation:** Melakukan inspeksi struktur data, pembersihan data, validasi nilai duplikat/kosong, serta transformasi label kategori agar siap dianalisis.
2. **Exploratory Data Analysis (EDA):** Mengidentifikasi pola hubungan antara variabel karyawan dengan status *attrition* untuk menjawab pertanyaan bisnis HR.
3. **Modeling & Evaluation (Opsional / Pendukung):** Membangun model *machine learning* untuk memprediksi risiko *attrition* karyawan serta melihat tingkat kepentingan setiap fitur (*feature importance*).
4. **Business Dashboard & Rekomendasi:** Membuat *dashboard* interaktif untuk departemen HR dan menyusun rekomendasi *action items* berbasis data.

## Persiapan
- **Sumber data:** Dataset karyawan internal Jaya Jaya Maju (`employee_data.csv`) yang mencakup 35 atribut demografis, metrik pekerjaan, kompensasi, tingkat kepuasan, serta status *attrition*.
- **Setup environment:**
  Eksplorasi, pembersihan data, dan pemodelan dilakukan menggunakan **Google Colab** (Python 3) dengan library utama `pandas`, `numpy`, `matplotlib`, `seaborn`, dan `scikit-learn`.
