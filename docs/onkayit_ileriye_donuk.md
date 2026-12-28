# Ön kayıt — İleriye dönük değerlendirme, Temmuz–Kasım 2026

> **Bu dosya Tem–Kas 2026 verisi işlenmeden ve makale gönderilmeden ÖNCE commit edilmelidir.** Commit zamanı zaman damgasıdır.
> Mümkünse aynı anda Zenodo'ya ya da OSF'ye de yükleyin ve bağlantıyı makaledeki Sınırlılıklar cümlesine ekleyin.

## 1. Dondurulan bileşenler
- Modeller: `artifacts_v3/checkpoints/` içindeki B_full, A_sat, A_norad, C_noawos, D_unet_jit (s1–s3) ve hgb_aux ağırlıkları.
  Gönderim öncesi her dosyanın SHA-256 değeri bu bölüme yazılır: `python -c "import hashlib,glob; ..."` (liste aşağıya eklenecek).
- Karar eşiği 0,5; ürün r30 eşikleri FCI CLM 0,45, NWC SAF CT 0,50 (ana bölmenin train'i).
- Etiket politikası: verify (0 okta açık, ≥ 5 okta bulutlu, 1–4 okta dışarıda, 9 okta RH ≥ %90 bulutlu; METAR açık yalnız aynı
  (yuvarlanmış) saatteki SYNOP 0 okta ise).
- Girdi hazırlığı: aynı betikler (`create_patch_dataset.py`, `update_h5_aux_channels.py`, `process_radar_pipeline_large.py`),
  aynı normalizasyon sabitleri.

## 2. Veri ve örnekleme
- Dönem: 1 Temmuz – 30 Kasım 2026, 132 istasyonun hepsi (eğitim ve görülmemiş istasyonlar ayrı raporlanır).
- İnceltme (veri yükünü azaltmak için, önceden sabit): **her üç günden biri**, 1 Temmuz'dan başlayarak (1, 4, 7, … Temmuz);
  günün tüm eşleşen sahneleri (:18, :48, :58). Bir gün eksikse yerine başka gün alınmaz.
- Önce Temmuz–Ağustos işlenir ve raporlanır (ara rapor), sonra Eylül–Kasım; ara rapor nihai kuralları değiştirmez.

## 3. Birincil ölçüler (doğrulayıcı)
1. B_full BalAcc (tüm etiketler ve SYNOP), gün blokları %95 GA.
2. B_full − FCI CLM r30 ve B_full − NWC SAF CT r30 (SYNOP, ortak kapsam).
3. **Çok kaynak hipotezi:** B_full − A_norad (tüm girdiler − yalnız uydu) ve B_full − B_norad (radarın katkısı), gün blokları.

## 4. Karar kuralları (metne nasıl girer)
- (1) B_full BalAcc'in GA'sı CV aralığıyla (0,931–0,959) örtüşüyor → "yaz ve sonbaharda da benzer beceri"; alt GA < 0,931 →
  "yaz/sonbaharda beceri düşüyor (…)", ve mevsim kırılımı Bulgular'a.
- (2) Farkların GA'sı sıfırı dışlıyor ve pozitif → "ürünlerden üstün uyum ileriye dönük testte de"; aksi hâlde düz rapor.
- (3) B_full − A_norad GA'sı sıfırı dışlıyor ve pozitif → "ek girdiler ileriye dönük testte ölçülebilir katkı verdi (…)";
  içeriyor → "ek girdilerin katkısı ileriye dönük testte de ölçülemedi". Bu sonuç başlık ve Öz'deki çerçeveyi belirler.
- Hiçbir model, eşik ya da politika bu veriye bakılarak değiştirilmez; değişirse sonuç "keşifsel" yazılır.

## 5. Ek — dondurulan dosyaların SHA-256 listesi
(gönderimden önce doldurulacak)
