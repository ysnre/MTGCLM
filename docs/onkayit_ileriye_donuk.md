# Ön kayıt — İleriye dönük değerlendirme, Temmuz–Kasım 2026

> **Bu dosya Tem–Kas 2026 verisi işlenmeden ve makale gönderilmeden ÖNCE commit edilmelidir.** Commit zamanı zaman damgasıdır.
> Mümkünse aynı anda Zenodo'ya ya da OSF'ye de yükleyin ve bağlantıyı makaledeki Sınırlılıklar cümlesine ekleyin.

## 1. Dondurulan bileşenler
- Modeller: `artifacts_v3/checkpoints/` içindeki B_full, B_norad, A_sat, A_norad, C_noawos, D_unet_jit (s1–s3) ağırlıkları
  (~~ve hgb_aux~~: 29 Ara 2026'da listeden çıkarıldı, B_norad eklendi; gerekçe §5).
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
Hesaplama: 29 Ara 2026, `artifacts_v3/checkpoints/` (Windows'ta denetim: `certutil -hashfile <dosya> SHA256`).

```
b4cbdf7de1fc059cfc0a432edf9471b8d7482d2e9753dbadbc296a9ce45e85e5  best_model_A_norad_s1__medium_flat.pth
565744e4bbbfe31a344d16f9faa33801c572e8cf456eb9682e2197a2b5f3bd3a  best_model_A_norad_s2__medium_flat.pth
8e12561605fcabce548152de20707a16856dd444f91892f2828e5b919b0d1f92  best_model_A_norad_s3__medium_flat.pth
a65dfbe2576ddcba31f333bf2ee64c6ca05cb163a1f47e5d5812b155934e9b05  best_model_A_sat_s1__medium_flat.pth
64d28d6309089870752428f297b840b718f7cba9600331017a04459272e5aa58  best_model_A_sat_s2__medium_flat.pth
35233426d8a5512e0a2a49ebc6eb64a730ed36791b69bd89265d10d9e998bd06  best_model_A_sat_s3__medium_flat.pth
2dc5c25439ffa99516311edf5cc6f33b371b622a74cde78ecb92c00ca230c63a  best_model_B_full_s1__medium_flat.pth
8863bf73f8f074ef5c7a7df72d3bea21406ed1e3811cab99b9d8ffa78c2bfae0  best_model_B_full_s2__medium_flat.pth
35d334de323d02c5281660fa1693cff235a27bedd516616e837c249fd30018d4  best_model_B_full_s3__medium_flat.pth
ab83e9cd120a26dcbbd6b16085fa359f7b3d36b26c0c3bca35e363bb790c6322  best_model_B_norad_s1__medium_flat.pth
609a5bc1c98b167af9f992c1e9807a44e077a5702c0555fd54d64615abd14802  best_model_B_norad_s2__medium_flat.pth
6e35263b8339eb344287e5e898fac431eb65fa607a0ddd0480eb31f7dffef6c4  best_model_B_norad_s3__medium_flat.pth
ae77f18cce3eb1d0bb279aaf613ac266d62d809c7a3d43c5f18bf1ad2f93bd4d  best_model_C_noawos_s1__medium_flat.pth
ed718d86fa37ac1ee88164cd753ef2bf70f56dbff9cba60ae46527e82776f44d  best_model_C_noawos_s2__medium_flat.pth
5e3be639d9cc95e8ec75e37e104551fe2d5438b3fa03aaa8c52e21cdf410b594  best_model_C_noawos_s3__medium_flat.pth
e6b6b2546202b0a693f8fbc56166296d651a2695a917c881d9ead984e009470a  best_model_D_unet_jit_s1__mtgunet.pth
f7874e2715490c66c132ea438ed17f9b1b1a4ff9f50dced5462d2860e004b16d  best_model_D_unet_jit_s2__mtgunet.pth
c84372d4b472330f603413ddc7475d8c88da58a9c035d41109b59c7f03722fb8  best_model_D_unet_jit_s3__mtgunet.pth
```

- **B_norad (29 Ara 2026 eki):** §3'ün 3. ölçüsü (B_full − B_norad) bu modeli kullanıyor, ama §1'deki listede unutulmuştu; veri işlenmeden önce
  eklendi.
- **hgb_aux listeden çıkarıldı (29 Ara 2026, veri işlenmeden önce):** HGB modeli diske hiç kaydedilmedi (`baselines.py` yalnız tahminleri
  yazar), bu yüzden dondurulduğu kanıtlanamaz. §3'teki birincil ölçülerin hiçbirinde kullanılmıyor; ölçüler ve karar kuralları değişmedi.
  İleride yeniden kurulup bu veride değerlendirilirse sonucu "keşifsel" yazılır.
