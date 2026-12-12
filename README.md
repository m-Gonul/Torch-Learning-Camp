# Torch Learning Camp

Python ve tensor programlamadan sıfırdan sinir ağı mimarileri kurmaya uzanan Türkçe PyTorch çalışma alanı. Öğrenme akışı [PyTorch Lab](https://github.com/m-Gonul/pytorch-lab) projesindeki elle hesaplama, Python, NumPy, PyTorch ve vektörizasyon adımlarını temel alır.

- İlk dört aşamada 24 ünite, 120 uygulamalı ders ve 24 ayrıntılı ünite projesi bulunur. Kalan aşamalar müfredat planı olarak listelenir.
- İlk üç aşama Python, NumPy, tensor ve autograd temelleri ile model bileşenleri, veri hatları, eğitim döngüsü, test ve deney tekrarlanabilirliğini işler.
- IV. aşamada CNN, ResNet, U-Net, RNN, LSTM, GRU, attention, Transformer, ViT, SSM, Mamba, GCN ve GAT mimarileri bileşenlerinden kurulur. [IV. aşamayı aç](https://m-gonul.github.io/Torch-Learning-Camp/#/mufredat/4)
- IV. aşamanın altı ünite projesi Python betiği ve Colab notebook’u olarak indirilebilir. Deneyler PyTorch kurulu bir CPU ortamında sentetik veriyle çalışır ve örnek JSON raporları proje sayfalarında yer alır. [Projeleri aç](https://m-gonul.github.io/Torch-Learning-Camp/#/projeler)
- Derslerde API kartları, 424 kod egzersizi, 803 kısa soru, mini projeler ve ustalık sınamaları bulunur.
- Her uygulamalı derste adım adım bir anlatım, parametre açıklamaları, değiştirilebilir örnek değerleri ve kod bulunur. Ara hesaplar örneğe göre değer çubukları, tablolar veya indeks haritalarıyla gösterilir. [İlk anlatımı aç](https://m-gonul.github.io/Torch-Learning-Camp/#/ders/1.1/anlatim)
- İlk dört aşamanın her dersi yaklaşık 120 dakikalık bir okuma ve uygulama oturumu içerir. Özgün Türkçe ders notları, adım adım tahta problemi, laboratuvar görevleri ve beklenen kanıtlar ders sayfalarındadır. [İlk ders notunu aç](https://m-gonul.github.io/Torch-Learning-Camp/#/ders/1.1/ders-notu)
- Üniversite ders notlarını, ödevleri ve tamamlayıcı okumaları ilgili derslerle birlikte kaynak dizininde bulabilirsin. [Açık ders kaynaklarını aç](https://m-gonul.github.io/Torch-Learning-Camp/#/kaynaklar/acik-dersler)
- Python ve NumPy kodu Pyodide ile tarayıcıda çalışır. PyTorch egzersizleri testleriyle birlikte Python dosyası veya Colab notebook’u olarak indirilebilir.
- Egzersiz bankası, API rehberi, aralıklı tekrar, hata defteri ve kaydedilmiş kodlar öğrenme akışını destekler. İlerleme tarayıcıdaki IndexedDB’de tutulur.
- Veri kütüphanesindeki beş küçük sentetik set CSV olarak indirilebilir. Üretim kodu ve deneylerde önerilen veri bölmeleri de aynı sayfalardadır.
- Kaynak kütüphanesinde 15 Türkçe çalışma rehberi ve 24 araştırma okuması yer alır.
- PyTorch Tutorials’ın Temel Bilgiler dizisi, micrograd rehberi ve 21 Tensor Puzzles bulmacası Türkçe okunabilir. PyTorch örnekleri Python dosyası olarak, çeviriler ve rehberler Markdown olarak indirilebilir.

## Yerelde açma

```sh
python -m http.server 8000 --directory docs
```

Tarayıcıda http://localhost:8000 adresini aç. Python motoru ilk çalıştırmada Pyodide dosyalarını CDN’den alır. Ders verisi `docs/data` altındaki JSON dosyalarındadır.

Çalışma oturumlarının kaynak metni `curriculum/sessions` dizinindedir. `python curriculum/sessions/build.py` komutuyla site verisini üret.

Adım adım örneklerin kaynakları `curriculum/walkthroughs` dizinindedir. NumPy ve PyTorch kurulu ortamda aşağıdaki komut örnekleri çalıştırır ve site için sonuç verisini yeniden üretir.

```sh
python curriculum/walkthroughs/build.py
```

## GitHub Pages

Site [GitHub Pages](https://m-gonul.github.io/Torch-Learning-Camp/) üzerinden yayındadır.

Depoda **Settings → Pages → Build and deployment → Deploy from a branch → main → /docs** yolunu seç ve **Save** düğmesine bas. Pages bağlantısı aynı ayar sayfasında görünür. Proje alt dizininde çalışması için dosya ve sayfa bağlantıları göreli tutularak hazırlandı.

Özel depolarda Pages desteği GitHub planına bağlıdır. Kişisel bir özel repo üzerinden yayınlanan GitHub Pages sitesinin kendisi herkese açık olabilir. [GitHub Pages yayın koşulları](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)

## Kaynaklar ve atıf

PyTorch Tutorials çeviri ve uyarlamaları, özgün sayfaların atfı ve BSD 3-Clause lisansı ile `docs/sources` altında yer alır. micrograd rehberi ve Tensor Puzzles uyarlaması, kendi MIT lisanslarıyla aynı dizindedir. Çalışma rehberleri ve araştırma notları Türkçe anlatım, deney önerileri ve özgün yayın bağlantıları içerir.
