# Yapılacaklar Listesi

Durum: `[ ]` yapılacak, `[~]` devam ediyor, `[x]` bitti.
Ana yol haritası: [ROADMAP.md](ROADMAP.md) (Faz 0–6 tamamlandı). Bu liste, sonrasında karar verilen ek işleri içerir.

## 1. Genişletilmiş ayar ızgarasıyla yeniden eğitim  `[x]`
- [x] MLP ızgarası: weight decay ∈ {0, 1e-4, 1e-3, 3e-3, 1e-2} (12 → 20 ayar, üç MLP için aynı).
- [x] Logistic Regression ızgarası: C ∈ {0.001 … 1000} (üst sınıra takılma giderildi).
- [x] Eski sonuçlar `outputs/_grid_v1/` altına yedeklendi.
- [x] `train.py full` + `train.py noff` + `evaluate.py` + `external_test.py` yeniden çalıştırıldı.
- [x] Karşılaştırma: yeni değerler (3e-3, 1e-2) hiçbir MLP tarafından seçilmedi; MLP tahminleri birebir aynı. LR yalnızca bir bölmede değişti (C = 1000), metrik farkı < 0.0001. External test sonuçları değişmedi.
- [x] `REPORT.md` güncellendi (ızgara tanımı, LR satırı, bootstrap farkları, sınırlılıklar).

## 2. Öğrenme eğrisi deneyi (daha fazla veri işe yarar mı?)  `[x]`
Amaç: veri miktarını artırmanın performansı iyileştirip iyileştirmeyeceğini tahmin etmek yerine ölçmek.
- [x] Her bölmede eğitim maçlarının %25, %50, %75 ve %100'ünü (maç bazında, rastgele, sabit tohum) kullan. Validasyon ve test setleri değişmez.
- [x] Modeller: Logistic Regression, MLP-A, MLP-B (aynı ızgara ve early stopping).
- [x] Metrikler: test log loss, Brier, ROC-AUC; 5 bölmenin ortalaması ± std.
- [x] Grafik: eğitim şut sayısına karşı test log loss (`outputs/eval/learning_curve_data_size.png`).
- [x] Yorum:
  - Eğri %75 → %100 arasında hâlâ düşüyorsa → yanlılığı olmayan ek veri düşünülür (ör. Indian Super League 2021/22, 115 maç).
  - Eğri düzleşmişse → model doymuş; tek takım sezonları (Barcelona, Arsenal, PSG, Leverkusen) seçim yanlılığı nedeniyle eklenmez, odak yeni özelliklere kayar.
- [x] Sonucu `REPORT.md`'ye "Data size" alt bölümü olarak ekle.
- Sonuç: MLP'ler yaklaşık 20.000 şutta doyuyor (%75 → %100: MLP-B'de fark 0.0000, hiçbir bölmede anlamlı değil). Ek veri eklenmedi. `REPORT.md` 3.7.

## 3. Öğretmen–öğrenci (distillation) ek analizi  `[ ]`
Amaç: modellerimizin StatsBomb xG'sinin gerisinde kalmasının nedeni özellikler mi, yoksa etiket gürültüsü / veri azlığı mı, ayrıştırmak.
Kural: Ana karşılaştırmanın (MLP-A, MLP-B, Logistic Regression) parçası DEĞİL; hiperparametre seçiminde ve ana sonuçlarda kullanılmaz; raporda ayrı bir "ek analiz" bölümünde sunulur (hocanın "mevcut xG değerlerini kullanma" şartı).
- [ ] Hedef: eğitim bölmesindeki şutların StatsBomb xG değeri (yumuşak etiketli binary cross-entropy). Test şutlarının xG'si eğitimde kullanılmaz.
- [ ] Modeller: Logistic Regression ve MLP-B, aynı bölmeler, ön işleme ve ızgara. Early stopping için validasyon kaybı da xG hedefine göre hesaplanır.
- [ ] Değerlendirme: GERÇEK gol sonuçları üzerinde log loss, Brier, ROC-AUC, kalibrasyon; ayrıca öğrencinin StatsBomb xG'sini taklit başarısı (R², korelasyon).
- [ ] Yorum:
  - Öğrenci StatsBomb'a yaklaşırsa (log loss ≈ 0.247) → özellikler yeterli, fark etiket gürültüsü / veri azlığından.
  - Öğrenci bizim modeller gibi ≈ 0.249'da kalırsa → fark StatsBomb'un bizde olmayan özelliklerinden.
- [ ] Uyarıyı rapora yaz: StatsBomb'un xG modeli muhtemelen bu maçları da içeren verilerle eğitildi; öğretmenin test başarısı iyimser olabilir, öğrenci bu avantajı devralır. Sonuç "daha iyi model" olarak değil, "özelliklerin taşıdığı bilgi" olarak yorumlanır.
- [ ] İstenirse hocaya ek analiz olarak sunmadan önce kısa bir onay sorulabilir.

## 4. Ham freeze-frame verisiyle CNN (ANN tarafını güçlendirme)  `[x]`
Amaç: sinir ağlarının elle tasarlanmış özellikler yerine ham konumsal veriden fayda sağlayıp sağlamadığını deneyle göstermek ("MLP neden fark yaratmadı, hangi koşulda yaratır?" sorusunun cevabı).
- [x] Girdi: her şut için şut yönüne göre hizalanmış ceza sahası çevresinin ızgara görüntüsü (ör. 40 x 40 hücre). Kanallar: rakip oyuncular, takım arkadaşları, kaleci, top konumu, şut konisi maskesi.
- [x] Hibrit model: Conv2d blokları → global pooling → tablo özellikleri (vücut bölgesi, şut tipi, teknik, play pattern vb.) ile birleştirme → Dense → Sigmoid.
- [x] Ablation: (a) CNN + base özellikler (elle tasarlanmış freeze-frame özellikleri YOK) → ağ bu bilgiyi kendisi öğrenebiliyor mu? (b) CNN + tüm özellikler → ek bilgi çıkarabiliyor mu?
- [x] Adil karşılaştırma: aynı 5 bölme, aynı ön işleme, aynı early stopping kuralı, benzer ayar bütçesi; LR, MLP-A, MLP-B ile aynı metrikler ve maç bazlı bootstrap.
- [x] Görselleştirme: birkaç şutun girdi görüntüsü + modelin tahmini (raporda ve sunumda açıklama için).
- [x] Yorum: CNN MLP'leri geçerse → ham konumsal veride ANN avantajı; geçemezse → elle tasarlanmış özellikler bilgiyi zaten yakalıyor. İki sonuç da raporlanır.
- [x] Not: Bu, önerideki J/K sütunlarının ötesinde bir ek ANN konfigürasyonu; raporda "additional experiment" olarak sunulur, gerekirse hocaya bildirilir.
- Sonuç: CNN, elle tasarlanmış özellikler olmadan konum bilgisinin kazancının yaklaşık %58'ini öğreniyor (log loss 0.2570 → 0.2525; tüm özelliklerle MLP-B 0.2492). Tüm özelliklere eklenince anlamlı katkısı yok (0.2496). `REPORT.md` 3.8.
- Plandan farklar: top hizalamadan dolayı hep aynı hücrede olduğu için ayrı kanal değil; ayar bütçesi 20 yerine 4 (CPU'da eğitim süresi).
- Alternatif (CNN yerine/yanında): DeepSets — oyuncuları sırasız bir küme olarak alan ağ; daha az tasarım kararı gerektirir ama derste işlenmemiş olabilir.

## 5. İnteraktif GUI  `[x]`
- [x] `gui/index.html`: top ve oyuncular sürüklenir, şutun özellikleri seçilir, altı modelin xG tahmini yan yana görünür. Kurulum gerektirmez.
- [x] `gui/test.html`: JavaScript tahminleri 300 şutta Python tahminleriyle karşılaştırılır.

## 6. Final rapor ve poster  `[x]`
- [x] `REPORT.md` 3.7–3.9, tartışma, sınırlılıklar ve gelecek çalışma bölümleri güncellendi.
- [x] `poster/xG_poster.pptx` ve `poster/xG_poster.pdf` (A1, dikey).

## Fikirler (henüz karar verilmedi)
- Yeni şut anı özellikleri: asist tipi (`key_pass_id` ile önceki pas: ara pası, orta, geri pas), atak hızı (top kazanımından şuta süre / pas sayısı), kalecinin şut çizgisine göre konumu, şut yolu üzerindeki defans sayısı.
- Gradient boosting (LightGBM / XGBoost) ek bir klasik baseline olarak.
