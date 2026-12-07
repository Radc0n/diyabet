# Diyabet Hastalarında Tekrar Yatış Tahmini

UCI Diabetes 130-US Hospitals (1999–2008) verisiyle, taburcu olan bir diyabet hastasının hastaneye
tekrar yatıp yatmayacağını tahmin eden bir sınıflandırma projesi. Hedef kolon `readmitted` üç sınıflı:

| Sınıf | Anlamı |
|---|---|
| `NO` | Tekrar yatış yok |
| `>30` | 30 günden sonra tekrar yatış |
| `<30` | 30 gün içinde tekrar yatış |

## Notebook'lar

Notebook'lar sırayla çalıştırılmalı; her biri bir öncekinin kaydettiği dosyaları okur.

| # | Notebook | Ne yapıyor? |
|---|---|---|
| 1 | `01_veri_temizleme.ipynb` | Ham veriyi okur, "?" değerlerini eksik sayar, hatalı/vefat kayıtlarını ve aynı hastanın tekrar yatışlarını çıkarır, tek değerli kolonları siler, tanı kodlarını 9 gruba toplar, aykırı değerleri IQR ile sayar, eksik veri grafiklerini çizer (Grafik 1). |
| 2 | `02_on_isleme_ve_eksik_deger.ipynb` | Train/test ayrımı (%75/%25, stratify), kategorik kolonları kodlar, 4 eksik değer doldurma yöntemini (Mode, KNN, MICE, model tabanlı HGB) "sakla ve tahmin ettir" testiyle karşılaştırır, seçilen yöntemlerle boşlukları doldurur. |
| 3 | `03_sentetik_veri.ipynb` | Az olan `<30` sınıfı için SMOTENC ve CTGAN ile sentetik hasta üretir; kaliteyi KS, Wasserstein, TVD ve TRTR/TSTR ile ölçer; Grafik 2 ve 3'ü çizer. |
| 4 | `04_modeller.ipynb` | Perceptron (öğrenme oranı ayarı) ve XGBoost'u (GridSearchCV, 5 katlı CV) eğitir; gerçek veri, gerçek + SMOTENC ve gerçek + CTGAN senaryolarını karşılaştırır. |
| 5 | `05_grafikler_ve_karsilastirma.ipynb` | Özellik önemi, ROC/PR eğrileri, karışıklık matrisleri (Grafik 4–6) ve son model karşılaştırması. |

Toplam çalışma süresi normal bir bilgisayarda 4–5 dakika (en uzun adım CTGAN eğitimi, GPU gerekmez).

## Kurulum

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Veri: [UCI – Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
adresinden `diabetic_data.csv` dosyasını indirip `data/raw/` klasörüne koyun. `data/processed/` içindeki
ara dosyaları notebook'lar kendisi oluşturur.

## Klasörler

| Klasör | İçerik |
|---|---|
| `figures/` | Bütün grafikler (PNG) |
| `results/` | Eksik değer, sentetik veri ve model sonuç tabloları (CSV) |
| `models/` | Eğitilmiş Perceptron ve XGBoost modelleri |
| `data/` | Ham ve işlenmiş veri (depoda yok, yukarıya bakın) |

## Ödev şartları

| Şart | Minimum | Bizde |
|---|---:|---:|
| Satır | 20.000 | 70.435 |
| Özellik | 20 | 30 |
| Kategorik özellik oranı | %30 | %73 (22/30) |
| Eksik değer | %5 | %8,82 (temizlik sonrası) |
| Sınıf | ≥ 3 sınıf | 3 sınıf (NO %59,5 / >30 %31,6 / <30 %8,9) |

## Zorunlu grafikler

| No | Grafik | Dosya |
|---|---|---|
| 1 | Eksik veri matrisi ve dendrogramı | `figures/plot1_eksik_matrisi.png`, `figures/plot1_eksik_dendrogram.png` |
| 2 | Gerçek vs sentetik dağılımlar | `figures/plot2_gercek_vs_sentetik.png` |
| 3 | Korelasyon fark matrisi | `figures/plot3_korelasyon_farki.png` |
| 4 | Özellik önemi (XGBoost; TabNet opsiyonel olduğu için yok) | `figures/plot4_ozellik_onemi.png` |
| 5 | ROC ve Precision-Recall eğrileri | `figures/plot5_roc_pr_egrileri.png` |
| 6 | Normalize karışıklık matrisleri | `figures/plot6_karisiklik_matrisleri.png` |

## Sonuçlar (test verisi)

**Eksik değer doldurma** (saklanan hücreleri doğru bulma oranı, ortalama):
Mode 0,424 · KNN 0,184 · MICE 0,190 · Model tabanlı (HGB) 0,444.
Tanı kolonları model tabanlı yöntemle, diğer kolonlar Mode ile dolduruldu.

**Sentetik veri kalitesi:**

| | SMOTENC | CTGAN |
|---|---:|---:|
| Sayısal KS (ort., küçük = iyi) | **0,018** | 0,171 |
| Kategorik TVD (ort., küçük = iyi) | 0,122 | **0,116** |
| Korelasyon farkı (ort.) | **0,011** | 0,122 |

**Modeller (sadece gerçek veriyle eğitim):**

| Model | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC | `<30` PR-AUC |
|---|---:|---:|---:|---:|---:|
| Perceptron | 0,370 | 0,498 | 0,548 | 0,360 | 0,110 |
| XGBoost | **0,419** | **0,514** | **0,645** | **0,440** | **0,166** |

XGBoost bütün metriklerde Perceptron'dan iyi. Sentetik veri eklemek iki modelde de belirgin bir fayda
sağlamadı. Bütün senaryolar `results/model_sonuclari.csv` dosyasında.
