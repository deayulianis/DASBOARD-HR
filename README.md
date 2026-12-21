# Proyek Akhir: Menyelesaikan Permasalahan Human Resources (Jaya Jaya Maju)

## Business Understanding
Jaya Jaya Maju merupakan perusahaan multinasional yang telah berdiri cukup lama dan memiliki skala operasional besar dengan lebih dari seribu karyawan di berbagai wilayah. Di tengah pertumbuhan bisnis, pengelolaan retensi talenta menjadi perhatian utama manajemen HR karena tingkat perputaran karyawan yang tinggi berpotensi memicu biaya rekrutmen dan pelatihan ulang, hilangnya pengetahuan institusional, serta menurunnya produktivitas dan kesinambungan kerja tim.

### Permasalahan Bisnis
1. Bagaimana gambaran tingkat *attrition rate* di Jaya Jaya Maju secara keseluruhan serta perbedaannya berdasarkan segmen demografis, departemen, jabatan (*job role*), dan lama bekerja?
2. Faktor-faktor apa saja—seperti lembur (*OverTime*), kompensasi, jarak tempat tinggal, kepuasan kerja, dan keseimbangan kehidupan kerja (*WorkLifeBalance*)—yang berasosiasi dengan tingginya *attrition rate*?
3. Bagaimana menyediakan *business dashboard* yang dapat dipantau secara berkala oleh HR beserta sistem prediksi risiko atrisi yang dapat dijalankan secara lokal?

### Cakupan Proyek
1. **Data Understanding & Data Preparation**: Inspeksi struktur data, penanganan nilai kosong pada target `Attrition`, penghapusan kolom konstan/identitas saat pemodelan, dokumentasi skala ordinal, serta uji statistik asosiasi.
2. **Exploratory Data Analysis (EDA)**: Analisis *attrition rate* per kategori dan distribusi fitur numerik terhadap status atrisi.
3. **Modeling & Evaluation**: Perbandingan kandidat model dalam `Pipeline` scikit-learn menggunakan validasi silang berlapis (`StratifiedKFold`), evaluasi pada data uji asli, analisis *threshold*, *permutation importance*, serta penyimpanan artefak ke `model/attrition_pipeline.joblib`.
4. **Business Dashboard & Rekomendasi**: Penyusunan dashboard interaktif untuk pemantauan HR dan rekomendasi *action items* berbasis temuan data.

### Persiapan
- Sumber data: [Jaya Jaya Maju Employee Data](https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee) (berkas CSV dimuat langsung dari `https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/refs/heads/main/employee/employee_data.csv` di dalam *notebook*).
- Setup environment (jalankan dari folder *submission*):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- Menjalankan *notebook*: buka `notebook.ipynb` di Jupyter/Colab, lalu jalankan seluruh sel dari awal (**Restart & Run All**).
- Menjalankan prediksi (`prediction.py`):

```bash
python prediction.py --input employee_data.csv --model-dir model --output predictions_output.csv --threshold 0.50
```

## Business Dashboard
Dashboard **HR Attrition Analysis Dashboard — Jaya Jaya Maju** dirancang untuk menampilkan ringkasan metrik utama di bagian atas (kartu KPI dari data berlabel), perbandingan *attrition rate* antar-faktor, serta filter interaktif (seperti departemen dan jabatan) agar HR dapat membaca titik rawan secara cepat:
- **KPI Summary**: Menampilkan *attrition rate* **16,92%** (**179** karyawan keluar dari **1.058** catatan berlabel valid; 412 baris tanpa label dikecualikan dari perhitungan *rate*).
- **Attrition by OverTime**: Membandingkan tingkat keluar karyawan lembur (**31,92%**) vs tidak lembur (**10,79%**).
- **Attrition by Dept & Marital**: Memetakan variasi atrisi lintas departemen (*Sales* **20,69%**, *Human Resources* **15,79%**, *Research & Development* **15,26%**) dan status pernikahan (*Single* **26,70%**, *Married* **13,36%**, *Divorced* **9,50%**).
- **Attrition by JobRole**: Mengurutkan tingkat atrisi per peran, tertinggi pada *Sales Representative* (**43,10%**) dan *Laboratory Technician* (**26,06%**).
- **Kepuasan, WLB & Profil Numerik**: Memantau asosiasi kepuasan kerja (*Low* **22,44%**), *work-life balance* (*Low* **32,14%**), perjalanan dinas (*Travel_Frequently* **24,88%**), serta konteks kompensasi, usia, level jabatan, dan masa kerja.

![HR Attrition Analysis Dashboard](dea_yuliani_sabrina_dicoding-dashboard.png)

## Menjalankan Sistem Machine Learning
- **Model terpilih**: `LogisticRegression (Balanced)` dalam satu `Pipeline` (`SimpleImputer` + `StandardScaler` untuk numerik, `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` untuk kategorikal, dan `LogisticRegression(class_weight="balanced")`).
- **Lokasi berkas**: `model/attrition_pipeline.joblib` dan `model/feature_columns.json`.
- **Perbandingan kandidat model (5-fold `StratifiedKFold` pada data latih, n=846)**:

| Model | CV F1-Score | CV Recall | CV PR-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|
| `LogisticRegression (Balanced)` | 0,5194 | 0,7200 | 0,5940 | 0,8181 |
| `RandomForest (Balanced)` | 0,2926 | 0,1889 | 0,4969 | 0,7862 |

- **Pengecekan overfitting (Train vs Test, ambang `0,50`)**:
  - **Train (n=846)**: Accuracy `0,8073`, Precision `0,4612`, Recall `0,8322`, F1 `0,5935`, ROC-AUC `0,8884`, PR-AUC `0,6806`.
  - **Test (n=212)**: Accuracy `0,7311`, Precision `0,3600`, Recall `0,7500`, F1 `0,4865`, ROC-AUC `0,8078`, PR-AUC `0,5529`.
- **Hasil evaluasi pada data uji asli (212 karyawan, 36 keluar, ambang `0,50`)**:

| Metrik (kelas keluar / `1`) | Nilai |
|---|---|
| Recall | 0,7500 |
| Precision | 0,3600 |
| F1-Score | 0,4865 |
| ROC-AUC | 0,8078 |
| PR-AUC | 0,5529 |

- **Confusion Matrix & interpretasi bagi HR**: `TN=128`, `FP=48`, `FN=9`, `TP=27` (menandai **35,38%** karyawan pada ambang `0,50`). Model menangkap **27 dari 36** (**75,00%**) karyawan yang benar-benar keluar (`FN=9` terlewat), sementara **48** karyawan yang ditandai berisiko ternyata bertahan (`FP=48`). Skor probabilitas dipakai untuk memprioritaskan *stay interview*, bukan keputusan otomatis.
- **Kontribusi fitur teratas (Permutation Importance pada Test, `scoring=F1`)**: `OverTime` (`0,0759`), `EnvironmentSatisfaction` (`0,0612`), `TotalWorkingYears` (`0,0509`), `JobRole` (`0,0487`), dan `JobSatisfaction` (`0,0465`).
- **Format input & output**: membaca CSV input (mengabaikan kolom non-fitur/identitas seperti `EmployeeId` dan `Attrition` bila ada), menyelaraskan kolom sesuai `model/feature_columns.json`, lalu menghasilkan `attrition_probability`, `attrition_prediction` (`0`/`1`), dan `attrition_label` (`No (Stay)` / `Yes (Leave)`).
- **Batasan model**: data uji berukuran 212 baris, terdapat 412 baris tanpa label `Attrition` pada data mentah, hasil *permutation importance* menggambarkan kontribusi prediksi (bukan kausalitas), dan model perlu dievaluasi ulang secara berkala.

## Conclusion
1. **Gambaran atrisi & segmen**: Dari **1.058** karyawan berlabel, **179** karyawan (**16,92%**) tercatat keluar—di atas ambang 10%. Risiko tertinggi berasosiasi dengan status *Single* (**26,70%**), perjalanan dinas *Travel_Frequently* (**24,88%**), departemen *Sales* (**20,69%**), serta peran *Sales Representative* (**43,10%**) dan *Laboratory Technician* (**26,06%**); lengkapi rincian segmen masa kerja dan demografi sesuai output EDA *notebook* dan dashboard terbaru.
2. **Faktor pendorong & konteks kerja**: Lembur (*OverTime = Yes* **31,92%** vs *No* **10,79%**), kepuasan kerja rendah (**22,44%**), dan *work-life balance* rendah (**32,14%**) berasosiasi kuat dengan atrisi, sejalan dengan kontribusi fitur tertinggi pada model (`OverTime` `0,0759`, `EnvironmentSatisfaction` `0,0612`, `TotalWorkingYears` `0,0509`, `JobRole` `0,0487`).
3. **Pemantauan & dukungan keputusan**: Dashboard publik dan `model/attrition_pipeline.joblib` melengkapi pemantauan HR dengan performa kelas keluar pada data uji **Recall 0,7500**, **Precision 0,3600**, **F1 0,4865**, **ROC-AUC 0,8078**, dan **PR-AUC 0,5529** sebagai sinyal awal prioritas retensi.

### Rekomendasi Action Items (Optional)
- Evaluasi kuota lembur, rotasi beban kerja, dan batas jam mingguan pada tim dengan atrisi tinggi.
- Jadwalkan *stay interview* serta peninjauan kompensasi/insentif dan jalur karier untuk *Sales Representative* dan *Laboratory Technician*.
- Terapkan *check-in* manajer-karyawan dan program *well-being* pada segmen dengan kepuasan kerja serta *work-life balance* rendah.
- Gunakan dashboard sebagai *review* bulanan HR dan jalankan `prediction.py` (pertimbangkan ambang `0,60` dengan `F1 0,4894` / `27,36%` *flagged* bila kapasitas HR lebih ketat) untuk menyusun daftar prioritas intervensi.
