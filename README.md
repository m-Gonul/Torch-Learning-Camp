# Torch Learning Camp

Tensor programlamadan araştırma ve sistem mühendisliğine uzanan Türkçe PyTorch çalışma alanı. Öğrenme akışı [PyTorch Lab](https://github.com/m-Gonul/pytorch-lab) projesindeki elle hesaplama, Python, NumPy, PyTorch ve vektörizasyon adımlarını temel alır.

- 8 aşama, 48 ünite, 240 ders başlığı ve 48 ünite projesi.
- İlk iki aşamanın 60 dersi Python ve tensor programlamadan autograd, sinir ağı modülleri, kayıp fonksiyonları ve optimizer’lara uzanır. Derslerde API kartları, alıştırmalar, mini projeler ve ustalık sınamaları bulunur.
- Üçüncü aşamada dataset mühendisliği, DataLoader ve eğitim döngüsü üniteleri ayrıntılı olarak işlenir.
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

## GitHub Pages

Depoda **Settings → Pages → Build and deployment → Deploy from a branch → main → /docs** yolunu seç ve **Save** düğmesine bas. Pages bağlantısı aynı ayar sayfasında görünür. Proje alt dizininde çalışması için dosya ve sayfa bağlantıları göreli tutularak hazırlandı.

Özel depolarda Pages desteği GitHub planına bağlıdır. Kişisel bir özel repo üzerinden yayınlanan GitHub Pages sitesinin kendisi herkese açık olabilir. [GitHub Pages yayın koşulları](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)

## Kaynaklar ve atıf

PyTorch Tutorials çeviri ve uyarlamaları, özgün sayfaların atfı ve BSD 3-Clause lisansı ile `docs/sources` altında yer alır. micrograd rehberi ve Tensor Puzzles uyarlaması, kendi MIT lisanslarıyla aynı dizindedir. Çalışma rehberleri ve araştırma notları Türkçe anlatım, deney önerileri ve özgün yayın bağlantıları içerir.
