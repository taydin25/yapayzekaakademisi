Program 300 örnek müşteri oluşturur. Müşterinin kalacağını (0) veya ayrılacağını (1) tahmin eder. Ayrı bir veri dosyası gerekmez.

Çalıştırma:
Proje klasöründe şu komutları çalıştırın. Python 3.12 ile test edildi.
python -m pip install --only-binary=:all: -r requirements.txt
python assignment-midterm.py

Sonuç:
180 müşteriyle eğitim yaptım. 60 müşteriyle iki modeli karşılaştırdım. Doğrulama F1 puanı Logistic Regression için 0,612, KNN için 0,429 oldu.
Logistic Regression daha iyi sonuç verdi. Bunun bir nedeni, örnek veride destek talebi arttıkça ayrılma riskinin düzenli artması olabilir.
Testte 60 müşteriden 48’i doğru tahmin edildi (%80). Model, ayrılan 23 müşterinin 14’ünü buldu ve 9’unu kaçırdı. Bu sonuçlar yapay veriye aittir.
