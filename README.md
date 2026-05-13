# Brain Tumor MRI Classification Framework

## Proje Açıklaması
Bu proje, Beyin Tümörü (Brain Tumor) MRI görüntülerini derin öğrenme teknikleri (Convolutional Neural Networks) kullanarak sınıflandırmak için tasarlanmış profesyonel bir makine öğrenmesi ve görüntü işleme çerçevesidir. Proje, görüntü işleme ve model eğitimi süreçlerini modüler bir `src/` mimarisine bölerek ölçeklenebilir ve okunabilir bir yapı sunar. Aynı zamanda modelin başarımını ölçmek için detaylı metrik hesaplamaları (Accuracy, Precision, Recall, F1-Score) ve Confusion Matrix (Karmaşıklık Matrisi) analizleri sunmaktadır.

## Kullanılan Teknolojiler
* **Python 3.x**: Geliştirme dili.
* **PyTorch & Torchvision**: Derin öğrenme modelinin oluşturulması ve eğitimi.
* **Scikit-Learn**: Değerlendirme metrikleri (Precision, Recall, F1-Score) ve Confusion Matrix hesaplamaları.
* **OpenCV & PIL (Pillow)**: Görüntü işleme ve veri ön işleme (preprocessing).
* **Matplotlib & Seaborn**: Kayıp (Loss) eğrileri ve Confusion Matrix grafiklerinin görselleştirilmesi.
* **Tkinter**: Kullanıcı dostu GUI (Arayüz) araçları.

## Dataset Yapısı
Projede kullanılan veri setini GitHub deposunda barındırmak yerine aşağıdaki Kaggle bağlantısından indirebilirsiniz:
[Brain Tumor MRI Dataset - Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Veri setini indirdikten sonra, proje kök dizininde `data/raw/` klasörü oluşturup veri setindeki sınıfları (glioma, meningioma, notumor, pituitary) doğrudan bu klasörün içine çıkarmanız gerekmektedir. Örnek veri hiyerarşisi aşağıdaki gibi olmalıdır:

```text
data/
├── raw/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── interim/
├── processed/
└── external/
```
Model, çalışma anında klasör isimlerini tarayarak sınıf etiketlerini ve boyutlarını otomatik olarak çıkarır.

## Kurulum Adımları
Projenin gereksinimlerini kurmak ve sistemi çalışır duruma getirmek için aşağıdaki adımları izleyin.

1. Proje dizinine terminalinizden giriş yapın:
   ```bash
   cd Brain-Tumor-MRI-Classification
   ```

2. Temiz bir kurulum için Python sanal ortamı (virtual environment) oluşturmanız önerilir:
   ```bash
   python -m venv venv
   # Windows için:
   venv\Scripts\activate
   # macOS/Linux için:
   source venv/bin/activate
   ```

3. **Requirements Kurulumu**: Projenin çalışması için gereken kütüphaneleri `requirements.txt` üzerinden yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

## Kullanım Kılavuzu

### Eğitim (Training) ve Test Komutları
Eğitim sürecini, parametre optimizasyonunu ve ardından gelecek testleri başlatmak için ana dizindeyken aşağıdaki komutu çalıştırabilirsiniz. `main.py` dosyası tüm pipeline'ı yönetir.

Otomatik donanım seçimi (sistemde GPU varsa GPU, yoksa CPU kullanılır) ile başlatmak için:
```bash
python main.py
```

Eğitimi ve değerlendirmeyi belirli bir donanım üzerinde (CPU veya GPU) zorlamak için `--device` parametresini kullanabilirsiniz:
```bash
# Sadece CPU kullanarak başlatmak için:
python main.py --device cpu

# Sadece GPU (CUDA) kullanarak başlatmak için:
python main.py --device cuda
```

*Not: Eğitim ve doğrulama süreçleri sırasında terminal üzerinde anlık kayıp (loss) değerlerini ve batch ilerlemesini gösteren dinamik bir ilerleme çubuğu (progress bar) bulunmaktadır.*

### GUI (Arayüz) Araçları
Eğitilen modelleri kullanarak tekli resim sınıflandırma testi (Inference) yapmak veya görüntü işleme araçlarını (Layering, Vanishing, Boundaries) kullanmak için ana arayüzü başlatın:

```bash
python src/gui/main_gui.py
```

## Model Mimarisi Açıklaması
Bu projede görsellerden uzamsal (spatial) özelliklerin en verimli şekilde çıkarılabilmesi için **Evrişimli Sinir Ağı (CNN - Convolutional Neural Network)** mimarisi tercih edilmiştir (`src/models/cnn.py`). 

* **Girdi Katmanı**: $224 \times 224$ boyutlarında 3 kanallı (RGB) MRI görüntüleri alır.
* **Evrişim (Conv) ve Havuzlama (Pooling)**: İlk blokta 64 filtreli ($3\times3$) Conv2D katmanı, ReLU aktivasyonu ve $2\times2$ MaxPool2D bulunur. İkinci blokta 128 filtreli Conv2D katmanı uygulanır. Bu katmanlar tümör sınırlarını ve doku farklılıklarını (texture) öğrenir.
* **Tam Bağlantılı (Fully Connected) Katmanlar**: Çıkarılan özellik haritaları 1 boyutlu tensöre düzleştirilir (Flatten). Ardından 512 nöronlu bir gizli katman ve %50 oranında **Dropout** katmanı kullanılarak aşırı öğrenmenin (Overfitting) önüne geçilir.
* **Çıktı Katmanı**: Veri setindeki sınıf sayısı kadar (örn. 4) nörona sahip bir Linear katman ile olasılık skorları üretilir.

## Hiperparametre Karşılaştırmaları ve Eğitim
Eğitim aşamasında modelin en iyi başarıyı elde edebilmesi için kod, otomatik olarak birden fazla hiperparametre kombinasyonunu (deney) arka arkaya çalıştırır:
1. **Deney 1 (Adam Optimizer)**: `Learning Rate = 0.0001`
2. **Deney 2 (SGD Optimizer)**: `Learning Rate = 0.001`, `Momentum = 0.9`

*Not: İstenirse bu hiperparametreler `src/training/experiments.py` içerisinden kolayca çoğaltılabilir.*

## Sonuç Analizi ve Çıktı Örnekleri
Eğitim ve değerlendirme tamamlandıktan sonra model başarımları metin dosyalarına yazdırılır ve terminalde aşağıdaki gibi bir çıktı elde edilir:

```text
--- Results for Exp1_Adam ---
Test Accuracy: 94.50%
Precision: 0.9460
Recall: 0.9450
F1-Score: 0.9452
Confusion matrix saved as confusion_matrix_Exp1_Adam.png
```

### Grafik Örnekleri (Kayıp Eğrileri)
Eğitim süreci bittiğinde `loss_curves.png` isimli bir grafik oluşturulur. Bu grafikte, hem eğitim (Train) hem de doğrulama (Validation) kayıplarının epoch'lar (dönemler) boyunca nasıl değiştiği görselleştirilir. Modelin veriyi ezberleyip ezberlemediği (Overfitting/Underfitting durumu) bu grafik üzerinden net şekilde analiz edilir.

### Confusion Matrix (Karmaşıklık Matrisi) Görselleri
Sadece Accuracy metriklerine bakmak yanıltıcı olabileceğinden, her bir deneyin ardından tahminlerin detaylarını gösteren `confusion_matrix_Exp1_Adam.png` (ve SGD için ayrı) görselleri çizdirilir. Bu ısı haritası (heatmap) sayesinde modelin örneğin *Glioma* tümörünü *Meningioma* ile ne kadar sıklıkla karıştırdığı ya da *Notumor* sınıfını ne kadar doğru tespit ettiği sınıfsal bazda analiz edilebilir.
