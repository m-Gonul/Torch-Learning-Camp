# Torch Learning Camp

Tensor programlamadan araştırma ve sistem mühendisliğine uzanan Türkçe PyTorch çalışma alanı. Öğrenme akışı [PyTorch Lab](https://github.com/m-Gonul/pytorch-lab) projesindeki elle hesaplama, Python, NumPy, PyTorch ve vektörizasyon adımlarını temel alır.

- 8 aşama, 48 ünite, 240 ders başlığı ve 48 ünite projesi.
- 8 uygulamalı ders. Ünite 1 tamamlandı. Tensor şekilleri, gather ve autograd için ek dersler var.
- Python ve NumPy kodu Pyodide ile tarayıcıda çalışır. PyTorch egzersizleri testleriyle birlikte Python dosyası veya Colab notebook’u olarak indirilebilir.
- Kaynak kütüphanesi 15 Türkçe okuma rehberi ile PyTorch Tutorials’ın Temel Bilgiler ve Tensor’lar sayfalarının ve micrograd rehberinin çevirilerini içerir.

## Yerelde açma

```sh
python -m http.server 8000 --directory docs
```

Tarayıcıda http://localhost:8000 adresini aç. Python motoru ilk çalıştırmada Pyodide dosyalarını CDN’den alır. Ders verisi `docs/data` altındaki JSON dosyalarındadır.

## GitHub Pages

Depoda **Settings → Pages → Build and deployment → Deploy from a branch → main → /docs** yolunu seç ve **Save** düğmesine bas. Pages bağlantısı aynı ayar sayfasında görünür. Proje alt dizininde çalışması için dosya ve sayfa bağlantıları göreli tutularak hazırlandı.

Özel depolarda Pages desteği GitHub planına bağlıdır. Kişisel bir özel repo üzerinden yayınlanan GitHub Pages sitesinin kendisi herkese açık olabilir. [GitHub Pages yayın koşulları](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)

## Kaynaklar ve atıf

PyTorch Tutorials çevirileri, özgün sayfaların atfı ve BSD 3-Clause lisansı ile `docs/sources` altında yer alır. micrograd rehberinin Türkçe çevirisi ve MIT lisansı aynı dizindedir. Türkçe çalışma rehberleri özgün çalışma planı ve egzersiz içerir. Her rehber kaynak yayına bağlantı verir.
