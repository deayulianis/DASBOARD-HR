# Proyek Akhir: Menyelesaikan Permasalahan Human Resources (Jaya Jaya Maju)

## Business Understanding
Jaya Jaya Maju merupakan perusahaan multinasional yang telah berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan yang tersebar di seluruh penjuru negeri. Meskipun perusahaan terus berkembang secara skala bisnis, departemen Human Resources (HR) menghadapi tantangan serius dalam mempertahankan talenta. Saat ini, tingkat *attrition rate* (rasio jumlah karyawan yang keluar dibandingkan total karyawan keseluruhan) tercatat melebihi 10% (pada 1.058 catatan karyawan berlabel valid terukur **16,92%**, yakni 179 dari 1.058 karyawan). Tingginya angka keluarnya karyawan ini berpotensi meningkatkan biaya rekrutmen, beban pelatihan karyawan baru, serta mengganggu stabilitas operasional tim.

### Permasalahan Bisnis
Berdasarkan latar belakang tersebut, permasalahan utama yang ingin diselesaikan dalam proyek ini adalah:
1. Bagaimana gambaran tingkat *attrition rate* di perusahaan Jaya Jaya Maju secara keseluruhan maupun berdasarkan segmen demografis, departemen, jabatan (*job role*), dan lama bekerja?
2. Faktor-faktor apa saja (seperti lembur/*OverTime*, tingkat kompensasi, jarak tempat tinggal, kepuasan kerja, hingga keseimbangan kehidupan kerja/*WorkLifeBalance*) yang paling berpengaruh terhadap tingginya *attrition rate*?
3. Bagaimana menyediakan sarana pemantauan (*business dashboard*) yang mudah dipahami oleh manajer HR untuk memonitor faktor-faktor pendorong atrisi secara berkala?

### Cakupan Proyek
Cakupan pekerjaan pada proyek ini meliputi:
1. **Data Understanding & Data Preparation**: Melakukan inspeksi struktur data, pembersihan data, validasi nilai duplikat/kosong, serta transformasi label kategori agar siap dianalisis.
2. **Exploratory Data Analysis (EDA)**: Mengidentifikasi pola hubungan antara variabel karyawan dengan status *attrition* untuk menjawab pertanyaan bisnis HR.
3. **Modeling & Evaluation**: Melatih model klasifikasi (*Logistic Regression* dan *Random Forest Classifier* dengan `class_weight='balanced'`) untuk memprediksi risiko *attrition* karyawan, menyimpan `Pipeline` ke `model/attrition_pipeline.joblib` beserta `model/feature_columns.json`, serta menyediakan skrip inferensi `prediction.py`.
4. **Business Dashboard & Rekomendasi**: Membuat dashboard interaktif untuk departemen HR dan menyusun rekomendasi *action items* berbasis data.

### Persiapan
- Sumber data: Dataset resmi Dicoding (`employee_data.csv`, dimuat langsung dari `[https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/refs/heads/main/employee/employee_data.csv](https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/refs/heads/main/employee/employee_data.csv)`, 1.470 baris awal dan 35 kolom, dengan 1.058 baris berlabel `Attrition` valid setelah pembersihan di `notebook.ipynb`).
- Setup environment: Eksplorasi, pembersihan data, dan pemodelan dilakukan menggunakan Google Colab (Python 3) dengan *library* utama `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, dan `joblib` (sesuai `requirements.txt`), serta visualisasi akhir menggunakan Tableau Public.
- Instalasi dependensi:

```bash
pip install -r requirements.txt
```

- Cara menjalankan skrip prediksi (`prediction.py`):

```bash
python prediction.py --input employee_data.csv --model-dir model --output predictions_output.csv
```

Skrip memuat `Pipeline` tersimpan (`model/attrition_pipeline.joblib`), menyelaraskan kolom fitur sesuai `model/feature_columns.json`, lalu menghasilkan `attrition_probability` (`predict_proba`), `attrition_prediction` (`0`/`1`), dan `attrition_label` (`No (Stay)` / `Yes (Leave)`).

## Business Dashboard
Dashboard interaktif **HR Attrition Analysis Dashboard — Jaya Jaya Maju** disusun untuk membantu tim HR memantau ringkasan metrik utama dan titik rawan *attrition* dalam satu tampilan:
- **KPI Summary**: Menampilkan *Attrition Rate* **16,92%**, *Total Karyawan* **1.058**, dan *Karyawan Keluar* **179**.
- **Attrition by OverTime**: Membandingkan tingkat keluar karyawan lembur (**31,92%**) vs non-lembur (**10,79%**).
- **Attrition by Dept & Marital**: Memetakan variasi atrisi lintas departemen (*Human Resources*, *Research & Development*, *Sales*) dan status pernikahan.
- **Attrition by JobRole**: Mengurutkan jabatan dengan risiko tertinggi seperti *Sales Representative* (**43,10%**) dan *Laboratory Technician* (**26,06%**).
- **Attrition by Satisfaction & WLB**: *Heatmap* kombinasi *Job Satisfaction* dan *Work Life Balance* untuk mendeteksi sel dengan atrisi tertinggi (misalnya *Low Job Satisfaction* + *Low WLB* sebesar **44,44%**).

Tautan dashboard: [Tableau Public — HR Attrition Analysis Dashboard - Jaya Jaya Maju](https://public.tableau.com/app/profile/dea.yuliani.sabrina/viz/HRAttributionAnalysisDashboard-JayaJayaMaju/Dashboard1)

![HR Attrition Analysis Dashboard](dea_yuliani_sabrina_dicoding-dashboard.png)

## Conclusion
Tingkat *attrition rate* Jaya Jaya Maju (**16,92%**, 179 dari 1.058 karyawan) berada di atas ambang 10% dan tidak merata di seluruh organisasi. Tekanan beban kerja—terutama lembur (**31,92%**), kombinasi rendahnya kepuasan kerja dan *work-life balance* (**44,44%**), serta peran dengan turnover tinggi seperti *Sales Representative* (**43,10%**) dan *Laboratory Technician* (**26,06%**) menjadi indikator utama yang perlu ditangani secara terarah.

### Rekomendasi Action Items (Optional)
- Evaluasi kuota dan kebijakan lembur (*OverTime*) pada tim dengan atrisi tinggi, disertai rotasi beban kerja dan batas jam lembur mingguan.
- Prioritaskan program retensi dan *stay interview* untuk peran berisiko tinggi (*Sales Representative* dan *Laboratory Technician*), termasuk peninjauan skema insentif/kompensasi serta jalur karier.
- Luncurkan intervensi *well-being* dan *check-in* manajer-karyawan pada segmen dengan *Job Satisfaction* dan *Work Life Balance* rendah sebelum terjadi pengunduran diri.
- Gunakan dashboard Tableau Public sebagai *review* bulanan HR & *People Analytics*, sambil memanfaatkan artefak di `model/` dan `prediction.py` (ROC-AUC *Pipeline Random Forest* **0,7877**, *Precision* **0,8571**, *Recall* **0,1667**, *F1* **0,2791**) sebagai sinyal awal pendukung keputusan HR.
