# Q-ADVANTAGE-MAP: HateXplain bloğu

Genlik kodlamalı 5 kübitli hibrit kuantum sınıflandırıcının (VQC-AMP), eşit bütçeli klasik kafalar (K1, K2-LR) ve analitik kuadratik vekiller (V1c, V1b) karşısında, HateXplain üzerinde ve dört veri miktarında (N = 32, 128, 512, 2048) adil kıyaslaması.

Bu depo bir bitirme projesinin kodudur. TÜBİTAK 2209-A projesi Q-ADVANTAGE-MAP'in ilk iş paketini (KT1 ve E1'in HateXplain dilimi) oluşturur. Bütün kararlar karar kaydında tanımlıdır; karar kaydı deneylerden önce OSF'de ön kayıt olarak yayımlanır.

## Durum

| Gün | Adım | Durum |
| --- | --- | --- |
| 1 | Veri hazırlama, embedding, PCA | kod hazır |
| 2 | Simülatör ve KT1 doğrulaması | kod hazır (yerelde KT1 geçti, en büyük fark 5.6e-16) |
| 3 | Modeller ve eğitim döngüsü | kod hazır (K1, K2-LR, V1c, V1b; adım bazlı eğitim, erken durdurma; eğitim pilotu) |
| 4 | Hiperparametre araması, seçimin kilitlenmesi ve pilot | kod hazır (Optuna + tekrarlı CV, kaldığı yerden devam; 5 tohumlu pilot) |
| 6 | 400 nihai eğitim | — |
| 7–8 | Analiz, tablolar, şekiller | — |

## Yapı

```
src/qam/     kütüphane (data, seeds, paths, config, sim, models, train, search, stats)
scripts/     çalıştırılabilir adımlar; her biri sonunda "=== OZET ===" bloğu basar
configs/     hatexplain_e1.yaml: karar kaydının makine tarafından okunan hali
splits/      hatexplain_v1.csv: sabit bölme (post_id, label, majority, split)
tests/       pytest testleri
notebooks/   colab_runner.ipynb: günlük çalıştırma hücreleri
```

Veri ve sonuçlar depoda tutulmaz; `DATA_ROOT` altında (Colab'da Google Drive'daki `Bitirme/` klasöründe) durur:

```
Bitirme/
  data/raw/            ham HateXplain
  data/features/       embedding, PCA, x̂
  search/              hiperparametre araması: koşul başına bir .jsonl (deneme başına bir satır)
  results/             KT1 raporu, secim.json (kilitli seçim), pilot/, deney sonuçları
  logs/                her gün.py çalıştırmasının tam kaydı (gunN_tarih-saat.log)
```

## Çalıştırma (Colab)

`notebooks/colab_runner.ipynb` dosyasını aç: önce Hazırlık hücresi, sonra `GUN = n` ile Günün adımı hücresi. Günlük adımlar `scripts/gun.py` içinde tanımlıdır. Yerelde:

```bash
pip install -r requirements.txt
export DATA_ROOT=./_local_data
python -m pytest -q tests
python scripts/prepare_data.py
python scripts/embed.py      # GPU önerilir; internet gerekir
python scripts/pca.py
```

## Veri

HateXplain (Mathew ve ark., 2021), `hate-alert/HateXplain` deposundaki `Data/dataset.json`. İkili etiket: hatespeech + offensive → Toxic (1), normal → Normal (0); üç etiketleyicinin çoğunluk oyu, çoğunluk oluşmayan gönderiler atılır. Bölme: dengeli 2000 test, dengeli 2000 pilot-dev, kalanı eğitim havuzu (tohum 2026).

## Yapay zekâ kullanımı

Bu deponun kodu, yapay zekâ desteğiyle (Claude) yazılmış ve yürütücü tarafından çalıştırılıp doğrulanmıştır.

## Lisans

MIT
