# Ön kayıt — Katman 2 revizyon analizleri (gayriresmî hakem raporu, 18 Ara 2026)

> **Koşudan önce commit edin.** Commit zamanı bu kaydın zaman damgasıdır. Kural metni koşudan sonra değiştirilmez; değişirse
> değişiklik ve gerekçesi bu dosyanın sonuna tarihle eklenir ve ilgili sonuç "keşifsel" yazılır.
> Betikler: `src/awos_leave_own_out.py` (R21), `src/revision2_analyses.py` (R22–R27). Yeniden eğitim yok; modeller, eşikler (0,5;
> ürün r30 eşikleri train'de) ve etiket politikası (verify) dondurulmuştur. Bootstrap: B = 2000, tohum 0; test_time / test_both gün
> blokları, test_station istasyon blokları.

## R21 — Kendi AWOS'u dışarıda (hakem M6, karar b)
- **Ölçü:** test_station'da `B_full_loo − C_noawos` (istasyonun aynı wmoid'li AWOS'u ve 3 km içindeki AWOS'lar IDW'den çıkarılmış).
- **Kural:** GA sıfırı dışlıyor ve fark > 0 → metin: "AWOS alanları görülmemiş istasyonlarda, istasyonun kendi AWOS'u olmadan da
  küçük bir katkı veriyor (fark [GA])". GA sıfırı içeriyor → metin: "görülmemiş istasyonlardaki AWOS katkısı istasyonun kendi
  termometresine bağlı; harita piksellerine (medyan 9,7 km) aktarılabileceği gösterilemedi" ve Sonuç'taki AWOS cümlesi buna göre
  daraltılır. Her iki durumda `B_full_loo − B_full` betimsel verilir.
- **Kontroller:** yeniden kurulum (çıkarma yok) H5 ile t2m ≤ 0,15 K, rh2m ≤ %0,6; kayıtlı tahminle ≤ 1e-4. Kontrol başarısızsa sonuç
  raporlanmaz.

## R22 — İstasyon uzaklığı (M2)
- **Ölçü:** görülmemiş istasyonlarda B_full istasyon BalAcc'i ile en yakın eğitim istasyonu uzaklığı arasında Spearman ρ; uzaklık
  tertilleri, "uzak − yakın" farkı.
- **Kural:** "uzak − yakın" GA'sı sıfırı dışlıyor ve negatif → Sınırlılıklar'a "görülmemiş istasyon skoru kısmen komşu eğitim
  istasyonlarından aktarım içeriyor; en uzak tertilde BalAcc …" cümlesi ve tertil skoru; aksi hâlde "uzaklığa bağlı bir düşüş
  görülmedi (ρ = …)" tek cümle. Bölge-dışarıda çapraz doğrulama yalnız ilk durumda bir sonraki turda yapılır.

## R23 — Blok tamponu (M2)
- **Ölçü:** test_time'da eğitim gününe ≤ 1 (ve ≤ 2) gün komşu günler çıkarıldığında BalAcc; "komşu − iç" farkı.
- **Kural:** "komşu − iç" GA'sı sıfırı dışlıyor ve pozitif (komşu günler daha kolay) → tamponlu skor Bulgular'da verilir ve
  Öz'deki tek bölme sayısının yanına "tamponlu …" eklenir; aksi hâlde tek cümle "1–2 günlük tampon skoru değiştirmiyor".

## R24 — İstasyon-saat başına tek etiket (M3)
- **Ölçü:** her test kümesinde istasyon-saat başına bir rapor (SYNOP öncelikli; rapor saati tam saate yuvarlanır) ve istasyon
  ağırlıklı BalAcc; B_full, A_sat, D_unet_jit, hgb_aux.
- **Kural:** tüm etiketlere göre fark |Δ| ≤ 0,005 → tek cümle "tek etiket ve istasyon ağırlığı skorları en çok … değiştiriyor";
  daha büyükse Tablo 3'e ek sütun ve Öz'de CV skorunun yanına not.

## R25 — Ürün kıyası 183 günde (M4)
- **Ölçü:** CV dış-kat (CV_B) × FCI CLM / NWC SAF CT, SYNOP, 30 km ve merkez; tabakalar dönem, aydınlanma, yükseklik, kış gündüzü
  ≥ 1500 m.
- **Kural:** 30 km farkları (CNN − ürün) üç dönemin hepsinde GA sıfırı dışlıyor ve pozitif → Bulgular'a "fark tüm dönemlerde, ilkbahar
  2025 ve tam kar mevsimi dâhil" ve tablo (ana metin, aydınlanma × yükseklik); bir dönemde içeriyorsa o dönem adıyla yazılır.

## R26 — Zamansal uyum (M7)
- **Ölçü:** istasyon-ay bulutlu sıklığı anomali korelasyonu (istasyon ortalamasından sapma; ≥ 20 rapor ve ≥ 4 ay), model ve FCI CLM;
  günlük döngü; ağ ortalaması günlük sıklık korelasyonu.
- **Kural:** betimsel. Model anomali korelasyonu < 0,5 ise Tartışma §5.5'te "zamansal beceri sınırlı" yazılır ve haritalar yalnız
  "mekânsal dağılımın gösterimi" olarak sunulur.

## R27 — IMS ile istasyon kar sınıflaması (M5)
- **Ölçü:** açık gündüz raporlarında IMS karlı (4) / karsız kara (2) sınıfına göre yanlış alarm oranı (model, CLM r30, NWC r30);
  ≥ 1500 m ve kış ≥ 1500 m; test kümeleri ve CV dış-kat.
- **Kural:** karlı sınıfta model yanlış alarmı, karsız sınıftakinin GA'sı içinde → "IMS'e göre karlı yerde modelin yanlış alarmı
  karsız yerdekinden farklı değil (… / …), CLM … " cümlesi; değilse oranlar ve fark sayıyla, kategorik kar cümlesi kullanılmaz.

## Ek — sonradan yapılan değişiklikler
- **29 Ara 2026 (R22–R27 koşusu):** kurallar, ölçüler, eşikler, B ve tohum değişmedi. Betikte yalnız uygulama düzeltmeleri yapıldı: gün farkında
  tarih türü (`buffer`), IMS gününün türü (`ims`), tek sınıflı istasyonda Spearman'ın NaN vermesi (`distance`, test_both), ürün değerlerinin
  aynı kurala göre üretilmiş önbellekten okunması, istasyon bloklu bootstrap'ın vektörleştirilmesi (`temporal`), tohumun her görevde 0'dan başlaması.
- **Kapsam ekleri (karar kuralına girmez):** R24 sütunu Tablo 3'ün bütün modelleri için hesaplandı (kural listesindeki dört modelin üçünde
  |Δ| > 0,005); R25'e metinde istenen aydınlanma × yükseklik çapraz tabakaları eklendi.
- **Yorum notu, R23:** kural 1 ve 2 günlük tampona ayrı ayrı uygulandı; 1 gün sıfırı içeriyor, 2 gün kıl payı dışlıyor (alt sınır tohuma göre
  −0,00001 … +0,0003). Sonucu "sınırda" diye yazıp kuralın sıkı dalını (tamponlu skor Öz'de) uyguladık.
- **Yorum notu, R27:** tüm yüksekliklerde karlı oran karsızın GA'sı içinde; ≥ 1500 m'de GA'nın altında (karda daha az yanlış alarm) → bu
  tabakada yalnız oranlar yazıldı, kategorik cümle yok.
