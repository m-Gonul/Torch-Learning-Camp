# PyTorch · Temel Bilgileri Öğren

Yazarlar: Suraj Subramanian, Seth Juarez, Cassie Breviu, Dmitry Soshnikov ve Ari Bornstein.

Makine öğrenmesi iş akışlarının çoğunda verilerle çalışır, modeller kurar, model parametrelerini optimize eder ve eğitilmiş modelleri kaydederiz. Bu rehber, PyTorch ile uygulanmış eksiksiz bir makine öğrenmesi iş akışını tanıtır. Bağlantılar her kavramı daha ayrıntılı öğrenmeni sağlar.

FashionMNIST üzerinde bir sinir ağı eğiteceğiz. Ağ, giriş görselinin tişört/üst, pantolon, kazak, elbise, palto, sandalet, gömlek, spor ayakkabı, çanta veya bilekte bot sınıflarından hangisine ait olduğunu tahmin edecek.

Bu rehber, temel Python ve derin öğrenme kavramlarına aşina olduğunu varsayar.

## Eğitim kodunu çalıştırma

- Bulutta. Her bölümün üstündeki “Run in Google Colab” bağlantısı, kodu hazır bir ortamda çalıştırabileceğin entegre notebook'u açar.
- Yerelde. Önce [PyTorch ve TorchVision'ı kur](https://pytorch.org/get-started/locally/). Notebook'u indir veya kodu tercih ettiğin IDE'ye kopyala.

## Rehberi kullanma

Başka derin öğrenme framework'lerine aşinaysan PyTorch API'sine hızlıca alışmak için [Hızlı Başlangıç](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) ile başla. Framework'lerle ilk kez çalışıyorsan adım adım dizinin ilk bölümüne, Tensor'lar bölümüne geç.

1. [Tensor'lar (Türkçe)](#tensorlar)
2. [Veri setleri ve DataLoader'lar](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
3. [Dönüşümler](https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html)
4. [Model kurma](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
5. [Autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
6. [Optimizasyon](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
7. [Model kaydetme ve yükleme](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

## Tensor'lar

Tensor'lar, dizilere ve matrislere çok benzeyen özel veri yapılarıdır. PyTorch'ta bir modelin girdilerini, çıktılarını ve parametrelerini tensor'larla temsil ederiz. NumPy ndarray'lerine benzerler ve GPU ya da başka donanım hızlandırıcılarında çalışabilirler. Tensor ve NumPy dizileri çoğu zaman aynı bellek alanını kullanabilir, böylece kopyalama gerekmez. Tensor'lar otomatik türev için de optimize edilmiştir. ndarray'leri biliyorsan Tensor API sana tanıdık gelecektir.

### Tensor oluşturma

Tensor'ları doğrudan veriden üretebilirsin. PyTorch bu durumda veri tipini çıkarır. NumPy dizisi üzerinden de oluşturabilir veya bunun tersini yapabilirsin.

```python
import torch
import numpy as np

data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
```

Başka bir tensor'ı temel alan yeni tensor, açıkça değiştirmediğin özellikleri (shape ve dtype) korur.

```python
x_ones = torch.ones_like(x_data)
print("Birlerden oluşan tensor:", x_ones)
x_rand = torch.rand_like(x_data, dtype=torch.float)
print("Rastgele tensor:", x_rand)
```

Bir shape tuple'ı ile sabit veya rastgele değerler de üretebilirsin. Burada tuple, çıktı tensor'ının boyutlarını belirler.

```python
shape = (2, 3)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)
print(rand_tensor, ones_tensor, zeros_tensor)
```

### Tensor özellikleri

`shape` tensor boyutlarını, `dtype` veri tipini ve `device` tensor'ın tutulduğu aygıtı gösterir.

```python
tensor = torch.rand(3, 4)
print(f"Boyut: {tensor.shape}")
print(f"Veri tipi: {tensor.dtype}")
print(f"Aygıt: {tensor.device}")
```

### Tensor işlemleri

PyTorch, aritmetik, lineer cebir, transpoz, indeksleme, dilimleme ve örnekleme dahil [1.200'den fazla tensor işlemi](https://docs.pytorch.org/docs/stable/torch.html) sunar. Bu işlemler CPU ve CUDA, MPS, MTIA veya XPU gibi hızlandırıcılarda çalıştırılabilir. Colab kullanıyorsan Runtime > Change runtime type > GPU yoluyla bir hızlandırıcı ayırabilirsin.

Varsayılan ayarlarda tensor'lar CPU'da oluşturulur. Hızlandırıcı uygun olduğunda tensor'ı `.to` ile açıkça taşıyabilirsin. Büyük tensor'ları aygıtlar arasında kopyalamak zaman ve bellek açısından maliyetli olabilir.

```python
if torch.accelerator.is_available():
    tensor = tensor.to(torch.accelerator.current_accelerator())
```

NumPy benzeri indeksleme ve dilimleme ile ilk satırı, ilk sütunu ve son sütunu seçebilirsin.

```python
tensor = torch.ones(4, 4)
print("İlk satır:", tensor[0])
print("İlk sütun:", tensor[:, 0])
print("Son sütun:", tensor[..., -1])
tensor[:, 1] = 0
print(tensor)
```

`torch.cat`, tensor'ları mevcut bir boyut boyunca birleştirir. `torch.stack` ise birleştirme için yeni bir boyut açar.

```python
t1 = torch.cat([tensor, tensor, tensor], dim=1)
print(t1)
```

Aşağıdaki ilk üç sonuç, tensor ile transpozunun matris çarpımıdır. Son üç sonuç eleman bazında çarpımdır. Her grupta üç sonuç eşit olur.

```python
y1 = tensor @ tensor.T
y2 = tensor.matmul(tensor.T)
y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)

z1 = tensor * tensor
z2 = tensor.mul(tensor)
z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)
```

Tek elemanlı bir tensor'ı, örneğin bir toplamı, `item()` ile Python sayısına dönüştürebilirsin.

```python
agg = tensor.sum()
agg_item = agg.item()
print(agg_item, type(agg_item))
```

In-place işlemler sonucu operandın içine yazar ve adlarında `_` son eki bulunur. Örneğin `x.copy_(y)` ve `x.t_()` doğrudan x'i değiştirir. Böyle işlemler bellek tasarrufu sağlayabilir. Türev hesaplamasında gereken değerleri değiştirebildikleri için autograd ile kullanırken dikkatli olmak gerekir.

```python
print(tensor)
tensor.add_(5)
print(tensor)
```

### NumPy ile bellek paylaşımı

CPU'daki bir tensor ile bir NumPy dizisi aynı bellek alanını paylaşabilir. Taraflardan biri değişince diğeri de değişir.

```python
t = torch.ones(5)
n = t.numpy()
print("Tensor:", t)
print("NumPy:", n)
t.add_(1)
print("Tensor:", t)
print("NumPy:", n)

n = np.ones(5)
t = torch.from_numpy(n)
np.add(n, 1, out=n)
print("Tensor:", t)
print("NumPy:", n)
```

Türkçe çeviri ve uyarlama. Özgün metinler [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) ve [Tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html). PyTorch Tutorials kaynak kodu ve lisansı ilgili depo altında bulunur.
