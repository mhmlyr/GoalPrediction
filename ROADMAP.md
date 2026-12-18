# Roadmap: Expected Goals (xG) Prediction — COM4573 Project

Bu yol haritası, proje önerisinin (D–N sütunları) güncel hâlini adım adım uygulamak için hazırlandı.
Her adımın çıktısı ve bitti sayılma ölçütü yazılıdır. Durum: `[x]` bitti, `[ ]` yapılacak.

## Klasör yapısı

```
data/statsbomb/        Ham StatsBomb JSON dosyaları (indirildi)
data/shots.csv         Şut tablosu (çıkarıldı)
data/splits/           Tekrarlı gruplu bölme indeksleri
src/                   Kodlar
outputs/eda/           EDA tabloları ve grafikleri
outputs/models/        Model sonuçları, öğrenme eğrileri
outputs/eval/          Metrik tabloları, kalibrasyon grafikleri, bootstrap sonuçları
REPORT.md              Sonuç raporu
```

## Faz 0 — Veri (tamamlandı)
- [x] 0.1 StatsBomb Open Data: 2015/16 PL, La Liga, Serie A, Ligue 1 (1,517 maç) + 6 turnuva (314 maç) indirildi, boyutlar doğrulandı.
- [x] 0.2 `src/extract_shots.py` → `data/shots.csv` (44,995 penaltı dışı şut; lig 37,487, external 7,508).
- [x] 0.3 Freeze-frame kapsamı doğrulandı (%100; kaleci 32 lig şutunda eksik, gol oranı %34).

## Faz 1 — Ortam
- [x] 1.1 Proje klasöründe sanal ortam (`.venv`) ve `requirements.txt` (numpy, pandas, scikit-learn, matplotlib, torch).
- Bitti ölçütü: tüm paketler import ediliyor, sürümler `requirements.txt`'te sabit.

## Faz 2 — Keşifsel veri analizi (EDA)
- [x] 2.1 Lig/turnuva bazında şut, gol, gol oranı tablosu.
- [x] 2.2 Mesafe ve açı aralıklarına göre gol oranı; vücut bölgesi, şut tipi, teknik, play pattern dağılımları.
- [x] 2.3 Freeze-frame özelliklerinin dağılımı, eksik değer tablosu.
- Çıktı: `outputs/eda/*.csv`, `outputs/eda/*.png`.

## Faz 3 — Özellik pipeline'ı ve bölmeler
- [x] 3.1 Özellik listeleri: base (G sütunu) ve freeze-frame; sızıntı yaratan sütunlar (`is_goal`, `statsbomb_xg`, kimlikler) hariç.
- [x] 3.2 Pipeline: kaleci özellikleri için eğitim medyanıyla doldurma + `gk_found` göstergesi; kategoriklere one-hot; sayısallara StandardScaler. Yalnızca eğitim verisine fit edilir.
- [x] 3.3 Maç ID'sine göre gruplu 70/15/15 bölme, 5 farklı tohumla tekrar. İndeksler `data/splits/` altına kaydedilir.
- Bitti ölçütü: hiçbir maç iki alt kümede birden yok (otomatik kontrol).

## Faz 4 — Modeller
- [x] 4.1 Sabit oran tahmincisi (eğitim gol oranı).
- [x] 4.2 Logistic Regression (L2, ağırlıksız); C validasyon log loss'una göre seçilir.
- [x] 4.3 MLP-A: input → Dense(32, ReLU) → Dense(1, Sigmoid).
- [x] 4.4 MLP-B: input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid), L2 (weight decay).
- [x] 4.5 (Opsiyonel) MLP-C: MLP-B + Dropout(0.3).
- Eğitim: BCE kaybı, Adam, validasyon log loss'una göre early stopping, sabit tohum.
- Ayar: öğrenme oranı, batch size, L2 için her iki MLP'ye aynı ayar bütçesi (aynı ızgara).
- Sınıf ağırlığı / oversampling yok.
- Çıktı: her tekrar ve model için test tahminleri ve öğrenme eğrileri.

## Faz 5 — Değerlendirme
- [x] 5.1 Metrikler: log loss, Brier, Brier skill score, ROC-AUC, PR-AUC — 5 tekrarın ortalaması ± std.
- [x] 5.2 Kalibrasyon: reliability diyagramı, ECE, toplam xG / gol, kalibrasyon eğimi; mesafe (0-6, 6-12, 12-18, 18-25, >25 m) ve açı aralıklarına göre tahmin / gözlenen gol oranı.
- [x] 5.3 Maç düzeyinde eşleştirilmiş bootstrap ile model farklarının %95 güven aralıkları (MLP-B vs MLP-A, MLP-B vs LR, MLP-A vs LR).
- [x] 5.4 Duyarlılık analizi: freeze-frame özellikleri olmadan aynı modeller.
- [x] 5.5 External test: tüm lig verisinde eğitilen final modeller 314 turnuva maçında bir kez değerlendirilir.
- [x] 5.6 StatsBomb xG yalnızca referans olarak aynı test setlerinde raporlanır.
- [x] 5.7 Hata analizi: yüksek xG'li kaçan şutlar, düşük xG'li goller.

## Faz 6 — Rapor
- [x] 6.1 `REPORT.md`: veri, yöntem, sonuç tabloları, grafikler, tartışma, sınırlılıklar.
- Bitti ölçütü: önerideki her metrik ve analiz raporda yer alıyor.
