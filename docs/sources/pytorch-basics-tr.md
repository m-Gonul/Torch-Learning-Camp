# PyTorch · Temel Bilgiler dizisi

Bu Türkçe çeviri ve uyarlama, PyTorch Tutorials'ın *Learn the Basics* dizisini izler. Yazarlar Suraj Subramanian, Seth Juarez, Cassie Breviu, Dmitry Soshnikov ve Ari Bornstein. Örnekleri çalıştırmak için [yerel PyTorch ve TorchVision kurulumu](https://pytorch.org/get-started/locally/) veya [Google Colab](https://colab.research.google.com/) kullanabilirsin. Bölümlerdeki kod bloklarını sırasıyla çalıştır veya bölümün Python dosyasını indir. Veri setleri bölümündeki örnek ayrıca NumPy, pandas ve Matplotlib kullanır. FashionMNIST ve önceden eğitilmiş model ağırlıkları ilk çalıştırmada indirilir.

- [Giriş ve tensor’lar](pytorch-tr.html)
- [Hızlı başlangıç](#hizli-baslangic)
- [Veri setleri ve DataLoader](#veri-setleri)
- [Dönüşümler](#donusumler)
- [Sinir ağı kurma](#sinir-agi)
- [Otomatik türev](#autograd)
- [Parametreleri optimize etme](#optimizasyon)
- [Modeli kaydetme ve yükleme](#kaydetme)

## Hızlı başlangıç {#hizli-baslangic}

Bu bölüm yaygın makine öğrenmesi görevlerinin PyTorch API’lerini bir araya getirir. Uçtan uca akışta önce veriyi hazırlar, ardından modeli kurar, eğitir, ölçer ve ağırlıklarını kaydederiz. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html)

### Verilerle çalışma

`torch.utils.data.Dataset` örnekleri ve etiketleri saklar. `torch.utils.data.DataLoader` veri setinin üzerinde dolaşılabilir bir arayüz kurar. TorchVision, CIFAR ve COCO dahil birçok görsel veri seti sunar. Burada 28 × 28 boyutlu gri tonlamalı giysi görsellerinden oluşan FashionMNIST’i kullanıyoruz. `transform` görsele, `target_transform` etiketine uygulanır.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

# Eğitim verisini indir.
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

# Test verisini indir.
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)
```

DataLoader örnekleri gruplandırabilir, rastgele sıraya koyabilir ve birden fazla işlemle yükleyebilir. Batch boyutu 64 olduğunda görseller `[N, C, H, W]`, etiketler `[N]` boyutundadır. Son grup genellikle daha küçüktür.

```python
batch_size = 64

# Veri yükleyicileri oluştur.
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in test_dataloader:
    print(f"X boyutu [N, C, H, W]: {X.shape}")
    print(f"y boyutu: {y.shape} {y.dtype}")
    break
```

### Modeli kurma

Ağı `nn.Module` sınıfından türet. Katmanları `__init__` içinde tanımla ve verinin bu katmanlardan nasıl geçeceğini `forward` içinde yaz. CUDA, MPS veya XPU gibi bir hızlandırıcı varsa modeli ve girdileri aynı aygıta taşı.

```python
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Kullanılan aygıt: {device}")

# Modeli tanımla.
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)
```

### Modeli eğitme ve ölçme

Kaybı `CrossEntropyLoss` ile hesapla. Bu fonksiyon modelin ham skorlarını (logit), hedef olarak da sınıf indislerini alır. SGD, geriye yayılımın ürettiği gradyanlarla parametreleri günceller. `zero_grad()` sonraki adıma geçmeden önce biriken gradyanları temizler.

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Tahmin kaybını hesapla.
        pred = model(X)
        loss = loss_fn(pred, y)

        # Geriye yayılım
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
```

Test sırasında `eval()` katmanların değerlendirme davranışını seçer. `no_grad()` işlemlerin türev grafına kaydedilmesini kapatır. Doğruluk için en yüksek logiti veren sınıfı gerçek etiketle karşılaştır. Bu örnekte ortalama kayıp batch ortalamalarının ortalaması olarak raporlanır. Örnek başına ortalama gerektiğinde her batch kaybını batch boyutuyla ağırlıklandır.

```python
def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test sonucu: \n Doğruluk: {(100*correct):>0.1f}%, Ortalama kayıp: {test_loss:>8f} \n")

epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)
print("Tamamlandı.")
```

### Modeli kaydetme ve yeniden kullanma

`state_dict`, öğrenilen parametreleri ve kalıcı tamponları içerir. Ağı yeniden oluşturup aynı sözlüğü yükle. Aşağıdaki çıkarım kodu test kümesinden tek örnek üzerinde tahmini sınıfı yazdırır.

```python
torch.save(model.state_dict(), "model.pth")
print("PyTorch model durumu model.pth dosyasına kaydedildi")

model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("model.pth", weights_only=True))

classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

model.eval()
x, y = test_data[0][0], test_data[0][1]
with torch.no_grad():
    x = x.to(device)
    pred = model(x)
    predicted, actual = classes[pred[0].argmax(0)], classes[y]
    print(f'Tahmin: "{predicted}", Gerçek: "{actual}"')
```

## Veri setleri ve DataLoader {#veri-setleri}

Veri işleme kodunu eğitim döngüsünden ayırmak, kodun okunabilirliğini ve tekrar kullanımını artırır. FashionMNIST’te 60.000 eğitim ve 10.000 test örneği vardır. Her örnek 28 × 28 piksel ve 10 sınıftan birine aittir. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)

### Hazır veri setini yükleme ve inceleme

`root` dosya konumunu, `train` bölmeyi, `download` eksik verinin indirilip indirilmeyeceğini belirler. Dönüşümde görüntü tensora çevrilir ve kayan nokta piksel değerleri 0–1 aralığına ölçeklenir. Liste gibi indeksleyerek bir örneği ve etiketini alabilirsin. Aşağıdaki örnek dokuz görüntüyü çizer.

```python
import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib.pyplot as plt

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

labels_map = {
    0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}
figure = plt.figure(figsize=(8, 8))
cols, rows = 3, 3
for i in range(1, cols * rows + 1):
    sample_idx = torch.randint(len(training_data), size=(1,)).item()
    img, label = training_data[sample_idx]
    figure.add_subplot(rows, cols, i)
    plt.title(labels_map[label])
    plt.axis("off")
    plt.imshow(img.squeeze(), cmap="gray")
plt.show()
```

### Dosyalarından özel bir Dataset oluşturma

İndeksle erişilen bir veri seti için üç metot yaz. `__init__` görüntü dizinini, CSV etiketlerini ve uygulanacak dönüşümleri saklar. `__len__` satır sayısını verir. `__getitem__` istenen satırdaki yolu bulur, görüntüyü `decode_image` ile tensor olarak okur ve iki dönüşümü uygular. Bu kod, başlık satırından sonra `tshirt1.jpg,0` biçiminde dosya adı ve sınıf etiketi içeren bir CSV bekler.

```python
import os
import pandas as pd
from torchvision.io import decode_image

class CustomImageDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = decode_image(img_path)
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label
```

### Örnekleri mini gruplar hâlinde okuma

`Dataset` tek tek örnek verir. `DataLoader` bunları mini gruplarda birleştirir. `shuffle=True` ile yeni bir iterasyon başladığında sıra karıştırılır. Yükleme işini ayrıca `num_workers` ile birden fazla işleme dağıtabilirsin.

```python
from torch.utils.data import DataLoader

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

# Görüntüyü ve etiketi göster.
train_features, train_labels = next(iter(train_dataloader))
print(f"Girdi grubunun boyutu: {train_features.size()}")
print(f"Etiket grubunun boyutu: {train_labels.size()}")
img = train_features[0].squeeze()
label = train_labels[0]
plt.imshow(img, cmap="gray")
plt.show()
print(f"Etiket: {label}")
```

## Dönüşümler {#donusumler}

Girdi verisi çoğu zaman eğitimin beklediği biçimde gelmez. TorchVision veri setlerinde `transform` girdiye, `target_transform` etikete bir fonksiyon uygular. FashionMNIST örneğinde girdiler PIL görüntüleri, etiketler ise tamsayılardır. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html)

```python
import torch
import torch.nn.functional as F
from torchvision import datasets
from torchvision.transforms import v2

ds = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
    target_transform=v2.Lambda(
        lambda y: F.one_hot(torch.tensor(y), num_classes=10).float()
    ),
)
```

### Görüntü için ToImage ve ToDtype

`v2.ToImage()` PIL görüntüsünü veya NumPy dizisini `tv_tensors.Image` türüne çevirir. `v2.ToDtype(torch.float32, scale=True)` veri tipini dönüştürür. FashionMNIST’in tamsayı piksel değerleri 0–255’ten 0–1’e ölçeklenir.

### Etiket için Lambda

`v2.Lambda` kendi fonksiyonunu dönüşüm olarak sarmalar. `one_hot(..., num_classes=10)` doğru sınıfa karşılık gelen elemanı 1 olan on elemanlı bir vektör üretir. `.float()` etiketi kayan nokta vektörüne çevirir. Kayıp fonksiyonu sınıf indisi bekliyorsa hızlı başlangıçtaki gibi özgün tamsayı etiketlerini kullanabilirsin.

## Sinir ağı kurma {#sinir-agi}

Sinir ağları veriye işlem uygulayan modüllerden oluşur. `torch.nn` bu yapı taşlarını sunar. Bir ağ da kendi içinde katmanlar barındıran bir `nn.Module` örneğidir. FashionMNIST’i sınıflandıran ağ üç doğrusal katman ve iki ReLU kullanır. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)

### Aygıtı seçme ve sınıfı tanımlama

Katmanları `__init__` içinde oluştur. `forward` metodu modelin girdiyi logitlere nasıl dönüştürdüğünü tanımlar. `model(X)` çağrısı `forward` metodunu ve modülün çağrı işlemlerini yürütür. Olasılıkları incelemek için sınıf ekseni boyunca softmax uygula.

```python
import torch
from torch import nn

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Kullanılan aygıt: {device}")

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)

X = torch.rand(1, 28, 28, device=device)
logits = model(X)
pred_probab = nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
print(f"Tahmin edilen sınıf: {y_pred}")
```

### Katmanları adım adım inceleme

Örnek grubu üç adet 28 × 28 görüntü içerir. `nn.Flatten`, ilk ekseni koruyup her görüntüyü 784 özellikli vektöre açar. `nn.Linear`, sakladığı ağırlık ve bias ile bu vektörü 20 özelliğe dönüştürür. ReLU negatif değerleri sıfıra indirir ve ağa doğrusal olmayan bir dönüşüm katar.

```python
input_image = torch.rand(3,28,28)
print(input_image.size())

flatten = nn.Flatten()
flat_image = flatten(input_image)
print(flat_image.size())

layer1 = nn.Linear(in_features=28*28, out_features=20)
hidden1 = layer1(flat_image)
print(hidden1.size())

print(f"ReLU öncesi: {hidden1}\n\n")
hidden1 = nn.ReLU()(hidden1)
print(f"ReLU sonrası: {hidden1}")
```

`nn.Sequential` modülleri sırasıyla çağırır. Son doğrusal katman örnek başına 10 ham skor üretir. `nn.Softmax(dim=1)` her örneğin sınıf olasılıklarını bire toplar. Eğitimde `CrossEntropyLoss` kullanırken girdisi olarak ham skorları ver.

```python
seq_modules = nn.Sequential(
    flatten,
    layer1,
    nn.ReLU(),
    nn.Linear(20, 10)
)
input_image = torch.rand(3,28,28)
logits = seq_modules(input_image)

softmax = nn.Softmax(dim=1)
pred_probab = softmax(logits)
```

### Parametreleri inceleme

`nn.Module` kendisine atanmış alt modülleri ve parametreleri kaydeder. `parameters()` parametreleri, `named_parameters()` ise her parametreyi adıyla birlikte verir.

```python
print(f"Model yapısı: {model}\n\n")

for name, param in model.named_parameters():
    print(f"Katman: {name} | Boyut: {param.size()} | Değerler: {param[:2]} \n")
```

## `torch.autograd` ile otomatik türev {#autograd}

Geriye yayılımda ağ parametrelerinin kayıp üzerindeki etkisini hesaplarız. `torch.autograd`, yürütülen tensor işlemlerini izleyerek bu gradyanları üretir. Aşağıdaki tek katmanlı ağda `x` girdi, `y` hedef, `w` ağırlık ve `b` bias değeridir. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)

### Tensor’lar, fonksiyonlar ve hesaplama grafı

`requires_grad=True` optimizasyon için türevi gereken ağırlıkları işaretler. Bunu sonradan `requires_grad_(True)` ile de ayarlayabilirsin. Her kayıtlı işlem ileri hesaplamayı ve gerektiğinde geri geçişteki türev hesabını tanımlar. Sonuç tensor’ındaki `grad_fn` geri geçiş işlevine bağlanır.

`x, w → matmul → + b → z → BCEWithLogits(z, y) → loss`

```python
import torch

x = torch.ones(5)  # girdi tensor’ı
y = torch.zeros(3)  # beklenen çıktı
w = torch.randn(5, 3, requires_grad=True)
b = torch.randn(3, requires_grad=True)
z = torch.matmul(x, w)+b
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)

print(f"z için gradyan fonksiyonu = {z.grad_fn}")
print(f"Kayıp için gradyan fonksiyonu = {loss.grad_fn}")
```

### Gradyanları hesaplama

`loss.backward()` skaler kayıptan başlayarak zincir kuralıyla `w.grad` ve `b.grad` alanlarına türevleri biriktirir. Bu alanlar varsayılan olarak türev izleyen yaprak tensor’larında tutulur. Ara tensor’un türevini gözlemek için geri geçişten önce `retain_grad()` çağırabilirsin. Aynı grafın saklanan ara verileri üzerinde birden çok geri geçiş gerekiyorsa önceki çağrıya `retain_graph=True` ver.

```python
loss.backward()
print(w.grad)
print(b.grad)
```

### Türev izlemeyi kapatma

`torch.no_grad()` bloğundaki işlemleri grafın dışında tutar. `detach()` mevcut bir tensor’dan türev bağlantısı olmayan bir görünüm döndürür. Yalnızca ileri geçiş yapılan çıkarımda işlem kaydı gerekmediğinden bellek kullanımı düşer. Bir parametreyi dondurmak için `requires_grad_(False)` kullanabilirsin.

```python
z = torch.matmul(x, w)+b
print(z.requires_grad)

with torch.no_grad():
    z = torch.matmul(x, w)+b
print(z.requires_grad)

z = torch.matmul(x, w)+b
z_det = z.detach()
print(z_det.requires_grad)
```

### Dinamik graf ve Jacobian çarpımları

PyTorch grafı ileri geçişte yürütülen işlemlerden kurar. Bu nedenle Python koşulları, giriş boyutu veya işlem dizisi iterasyonlar arasında değişebilir. Geri geçişte kayıtlı türev fonksiyonları çalışır ve katkılar zincir kuralıyla yapraklara aktarılır.

Vektör çıktılı bir `f` için Jacobian, her çıktı elemanının her girdi elemanına göre türevini tutar. `out.backward(v)`, tüm matrisi oluşturmadan vᵀJ çarpımını hesaplar. `v` ile `out` aynı boyutta olmalıdır. Skaler kayıpta seed değeri 1 varsayılır. Aşağıdaki ikinci çağrıda gradyan iki katına çıkar, çünkü yeni sonuç öncekinin üzerine eklenir.

```python
inp = torch.eye(4, 5, requires_grad=True)
out = (inp+1).pow(2).t()
out.backward(torch.ones_like(out), retain_graph=True)
print(f"İlk çağrı\n{inp.grad}")
out.backward(torch.ones_like(out), retain_graph=True)
print(f"\nİkinci çağrı\n{inp.grad}")
inp.grad.zero_()
out.backward(torch.ones_like(out), retain_graph=True)
print(f"\nGradyanlar sıfırlandıktan sonraki çağrı\n{inp.grad}")
```

[Autograd çalışma ilkeleri](https://docs.pytorch.org/docs/stable/notes/autograd.html)

## Model parametrelerini optimize etme {#optimizasyon}

Eğitim her adımda tahmin üretir, kaybı ölçer, kaybın model parametrelerine göre türevini toplar ve parametreleri günceller. Önce veri setini, DataLoader’ları ve sınıflandırma modelini hazırla. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

train_dataloader = DataLoader(training_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork()
```

### Hiperparametreler

Epoch sayısı eğitim veri setinin kaç kere dolaşılacağını belirler. Batch boyutu tek bir güncellemede kullanılan örnek sayısını belirler. Öğrenme oranı güncellemenin büyüklüğünü kontrol eder. Çok düşük bir oran öğrenmeyi yavaşlatabilir, çok yüksek bir oran eğitimi kararsızlaştırabilir.

```python
learning_rate = 1e-3
batch_size = 64
epochs = 5
```

### Kayıp ve optimizer

Kayıp fonksiyonu model çıktısının hedeften uzaklığını ölçer. Regresyonda ortalama karesel hata, sınıflandırmada çapraz entropi yaygın seçeneklerdir. `CrossEntropyLoss`, `LogSoftmax` ile `NLLLoss` adımlarını bir araya getirir. SGD, `model.parameters()` ile kaydedilen parametreleri gradyanlara göre ayarlar. Öğrenme problemine göre Adam ve RMSprop gibi başka optimizer’lar da seçilebilir.

### Eğitim ve değerlendirme döngüleri

Eğitim fonksiyonu her batch’te ileri geçişi ve kaybı hesaplar, `backward()` ile türevleri oluşturur, `step()` ile parametreleri günceller, `zero_grad()` ile birikimi temizler. Değerlendirme fonksiyonu `eval()` ile dropout ve batch normalization katmanlarını değerlendirme davranışına alır. Ardından gradyan kaydetmeden doğruluk ve kayıp raporlar.

```python
def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        # Tahmini ve kaybı hesapla.
        pred = model(X)
        loss = loss_fn(pred, y)

        # Geriye yayılım
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test sonucu: \n Doğruluk: {(100*correct):>0.1f}%, Ortalama kayıp: {test_loss:>8f} \n")
```

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

epochs = 10
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, loss_fn, optimizer)
    test_loop(test_dataloader, model, loss_fn)
print("Tamamlandı.")
```

Model seçimini ayrı bir doğrulama bölmesinde yapabilir, son performans ölçümüne kadar test kümesini ayırabilirsin. [Optimizer API’si](https://docs.pytorch.org/docs/stable/optim.html)

## Modeli kaydetme ve yükleme {#kaydetme}

Bir modelin parametrelerini dosyaya yazıp daha sonra aynı mimaride yeniden kullanabilirsin. Aşağıdaki örnek VGG16 kullanır. [Özgün bölüm](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

### Ağırlıkları kaydetme ve yükleme

Öğrenilmiş parametreleri ve kalıcı tamponları `state_dict` ile al ve `torch.save` ile dosyaya yaz. Yüklerken aynı mimariyi oluştur, dosyayı `weights_only=True` ile oku ve sözlüğü `load_state_dict` metoduna ver. Çıkarımdan önce `eval()` çağırarak dropout ve batch normalization davranışını sabitle.

```python
import torch
import torchvision.models as models

model = models.vgg16(weights='IMAGENET1K_V1')
torch.save(model.state_dict(), 'model_weights.pth')

model = models.vgg16() # Önceden eğitilmiş ağırlık kullanma.
model.load_state_dict(torch.load('model_weights.pth', weights_only=True))
model.eval()
```

### Mimariyle birlikte kaydetme

`torch.save(model, ...)` tüm modülü Python pickle biçiminde saklayan eski bir yöntemdir. Yüklenen nesnenin sınıf tanımı aynı import yolunda erişilebilir olmalıdır. Aşağıdaki yükleme satırını yalnızca kendin oluşturduğun veya kaynağına güvendiğin dosyalarla çalıştır. Taşınabilirlik için ağırlık sözlüğünü kaydetmek genellikle daha uygundur.

```python
torch.save(model, 'model.pth')

model = torch.load('model.pth', weights_only=False)
```

[Genel eğitim checkpoint’i](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)

## Atıf

Türkçe çeviri ve uyarlama. Kod ve bölüm sırası [PyTorch Tutorials kaynak deposundaki Learn the Basics dizisinden](https://github.com/pytorch/tutorials/tree/5277794075fd393cf24f139ac978f96bc06b5aa3/beginner_source/basics) alınmıştır. Eğitimin bazı çıktıları, görselleri ve tekrar eden kod parçaları kısaltılmıştır. [BSD 3-Clause lisansı](LICENSE-pytorch-tutorials.txt)
