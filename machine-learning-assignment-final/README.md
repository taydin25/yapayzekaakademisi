El yazısı rakamları tanıma
Türkiye Yapay Zeka Akademisi · Makine Öğrenmesi Final Ödevi · Tunahan Aydın

Çalıştırmak için
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python assignment-final.py

Deney:
Sınıf oranları korunarak 1.077 eğitim, 360 doğrulama ve 360 test örneği ayrıldı. Eğitimde IQR kuralının işaretlediği 2.019 piksel değeri fiziksel sınırlar içindeydi. 
Özellikle çoğu zaman boş kalan kenarlardaki çizgileri kaybetmemek için bunları korudum. Eksik hücre yoktu. Olası eksikler için piksel medyanı kullanılıyor.
Toplam yoğunluk çizginin kapladığı alan hakkında bilgi verir. Ortadaki 4×4 alanın toplam yoğunluktaki payı, merkezi boş ve dolu şekilleri ayırt etmeye yardımcı olabilir.
Üst ve alt yarıların yoğunluğunu karşılaştırarak üretilen kategori (üst, alt, eşit) OneHotEncoder ile kodlandı. Sayısal girdiler standartlaştırıldı. 
VarianceThreshold son eğitimde üç sabit pikseli eledi. Pipeline her çapraz doğrulama turunda bu adımları yalnızca ilgili eğitim bölümüne uyarlar.

Doğrulama sonuçları: Her rakama eşit ağırlık vermek için seçim ölçütü makro F1 oldu. Precision ve recall da makro ortalamadır.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| SVM (RBF) | 0,9889 | 0,9894 | 0,9887 | 0,9888 |
| Logistic Regression | 0,9722 | 0,9732 | 0,9721 | 0,9724 |
| Random Forest | 0,9667 | 0,9672 | 0,9667 | 0,9666 |

SVM seçildikten sonra eğitim ve doğrulama verisi birleştirildi. GridSearchCV altı kombinasyonu beş katlı tabakalı çapraz doğrulamayla denedi. Varsayılan ayarlar (`C=1`, `gamma="scale"`) en yüksek ortalama makro F1'i verdi (0,9826). İkinci ayar 0,9825 aldığı için aradaki fark çok küçük.

Test ve hata analizi :SVM 352/360 doğru tahmin yaptı. Accuracy 0,9778, m precision 0,9788,  recall 0,9775 ve F1 0,9776 oldu. Karışıklık matrisinde sekiz hatanın altısı 8 ve 9 sınıflarında. İki 8, 1 olarak ve iki 9, 7 olarak okundu.

Soru :Hangi bölgeler etkili?
Cevap:Model sabit tutularak her 2×2 bölge test görüntüleri arasında on kez karıştırıldı. En büyük ortalama makro F1 kaybı, sıfırdan sayıldığında 2–3. satır ve 4–5. sütunların kesişiminde görüldü (0,0644).
Merkezin sağ üstündeki çizgiler model için önemli görünüyor. Karıştırma türetilen özellikleri de etkilediği için bu değer tek bir pikselin bağımsız katkısını ölçmez.
Örnekler yazara göre ayrılmadı. Yeni kişilerin el yazısında veya telefonla çekilen görüntülerde aynı başarı garanti edilemez. Ek özelliklerin katkısını ölçmek için aynı bölmelerle yalnızca ham pikselleri kullanan bir deney yapılabilir.
