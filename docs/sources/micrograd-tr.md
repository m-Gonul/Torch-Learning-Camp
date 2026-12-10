# micrograd

micrograd, küçük bir autograd motorudur. Dinamik olarak kurulan yönlü döngüsüz bir graf (DAG) üzerinde geriye yayılımı, yani ters modlu otomatik türevi uygular. Bunun üzerinde de PyTorch benzeri API'ye sahip küçük bir sinir ağı kütüphanesi sunar. Motor yaklaşık 100 satır, kütüphane yaklaşık 50 satırdır. Graf skaler değerler üzerinde çalışır. Örneğin bir nöronu oluşturan toplama ve çarpma işlemlerinin her biri ayrı düğüm olarak ele alınır. Demo notebook, bu işlemlerin ikili sınıflandırma yapan derin sinir ağları kurmaya yeterli olduğunu gösterir.

## Kurulum

```bash
pip install micrograd
```

## Kullanım örneği

Aşağıdaki yapay örnek, desteklenen birkaç işlemi aynı hesaplama grafında kullanır.

```python
from micrograd.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relu()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f

print(f'{g.data:.4f}')  # 24.7041, ileri geçişin sonucu
g.backward()
print(f'{a.grad:.4f}')  # 138.8338, dg/da değeri
print(f'{b.grad:.4f}')  # 645.5773, dg/db değeri
```

## Bir sinir ağı eğitme

[demo.ipynb](https://github.com/karpathy/micrograd/blob/master/demo.ipynb), bir MLP ile ikili sınıflandırmanın tam eğitim örneğini içerir. Modeli `micrograd.nn` modülünden oluştururuz, basit bir SVM max-margin loss'u yazarız ve SGD ile optimize ederiz. Örnekte her biri 16 nöron içeren iki gizli katman kullanılır. [Karar sınırı görseli](https://github.com/karpathy/micrograd/blob/master/moon_mlp.png) ay biçimli veri setindeki sonucu gösterir.

## Bir GPT eğitme

Daha ileri bir örnek için [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95), saf ve bağımlılıksız Python ile GPT-2 benzeri bir Transformer eğitir ve modelden örnekler üretir. Buradaki autograd motorunun daha verimli bir sürümünü kullanır. Her operatör için backward closure oluşturmak yerine ileri geçişte yerel gradyanları saklar. Algoritmanın tamamı tek dosyadadır. Daha ayrıntılı bir inceleme için [microgpt açıklamasını](https://karpathy.github.io/2026/02/12/microgpt/) oku.

## Grafı izleme ve görselleştirme

[trace_graph.ipynb](https://github.com/karpathy/micrograd/blob/master/trace_graph.ipynb), Graphviz görselleri üretir. Basit bir 2B nöron için aşağıdaki örnek `draw_dot` ile [hesaplama grafını](https://github.com/karpathy/micrograd/blob/master/gout.svg) çizer. Düğümde soldaki sayı veriyi, sağdaki sayı gradyanı gösterir.

```python
from micrograd.engine import Value
from micrograd import nn

n = nn.Neuron(2)
x = [Value(1.0), Value(-2.0)]
y = n(x)
dot = draw_dot(y)  # trace_graph.ipynb içinde tanımlanır
```

## Testleri çalıştırma

Birim testleri, hesaplanan gradyanları doğrulamak için [PyTorch](https://pytorch.org/) kullanır. PyTorch'u kurduktan sonra micrograd reposunun kökünde şunu çalıştır.

```bash
python -m pytest
```

Türkçe çeviri ve uyarlama. Özgün eser [Andrej Karpathy · micrograd README](https://github.com/karpathy/micrograd/blob/master/README.md) ve [MIT lisansı](./LICENSE-micrograd.txt).
