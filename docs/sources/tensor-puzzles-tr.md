# Tensor Puzzles · 21 tensor bulmacası

Sasha Rush ve Marcos Treviso’nun alıştırmalarının Türkçe uyarlaması. PyTorch veya NumPy öğrenirken her işlem için hazır bir fonksiyon aramak kolaydır. Tensor işlemlerinin ve yayınlamanın temel kurallarıyla bu işlemlerin çoğunu kendin kurabilirsin. Her bulmaca, küçük ve sınanabilir bir girdi üzerinde bir kütüphane işlemini yeniden yazmanı ister.

[Özgün notebook’u Colab’da aç](https://colab.research.google.com/github/srush/Tensor-Puzzles/blob/main/Tensor%20Puzzlers.ipynb) · [Özgün çözüm videosu](https://youtu.be/Hafo7hIl8MU)

Önce notebook’un kurulum hücrelerini çalıştır. Alıştırma kodunu notebook’ta ilgili hücreye yapıştırabilir veya Türkçe metni burada okuyup doğrudan notebook’taki hücreyi düzenleyebilirsin. `*_spec` fonksiyonları beklenen davranışı döngüyle tarif eder. Kendi kodunu `raise NotImplementedError` satırının yerine yaz, sonra `run_test(test_…)` çağrısını çalıştır.

## Kurallar

1. Yayınlamayı kullan. Örneğin [4] ve [5,1] biçimindeki iki tensor’un toplamı [5,4] biçimindedir.
2. Her çözümü en fazla 79 karakterlik bir satıra sığdırmayı dene.
3. `@`, aritmetik, karşılaştırma, `.shape`, indeksleme ve önceki bulmacalarda tanımladığın fonksiyonları kullanabilirsin.
4. Hazır `view`, `sum`, `take`, `squeeze` ve `tensor` çağrıları bulmaca çözümlerinde kapsam dışıdır.
5. Başlangıç yardımcıları `arange` ve `where` ile döngü ve koşulun küçük tensor karşılıklarını kur.

```python
def arange(i: int):
    "0 ile i arasındaki indisleri üret. i çıktıya dahil değildir."
    return torch.tensor(range(i))

def where(q, a, b):
    "q doğruysa a, yanlışsa b seç."
    return (q * a) + (~q) * b
```

Yayınlama örneği. `arange(3)[:, None]` bir [3,1] sütunu, `arange(2)` bir [2] vektörü oluşturur. Toplam her satır değeriyle her sütun değerini birleştirir.

- [1. ones](#bulmaca-1)
- [2. sum](#bulmaca-2)
- [3. outer](#bulmaca-3)
- [4. diag](#bulmaca-4)
- [5. eye](#bulmaca-5)
- [6. triu](#bulmaca-6)
- [7. cumsum](#bulmaca-7)
- [8. diff](#bulmaca-8)
- [9. vstack](#bulmaca-9)
- [10. roll](#bulmaca-10)
- [11. flip](#bulmaca-11)
- [12. compress](#bulmaca-12)
- [13. pad_to](#bulmaca-13)
- [14. sequence_mask](#bulmaca-14)
- [15. bincount](#bulmaca-15)
- [16. scatter_add](#bulmaca-16)
- [17. flatten](#bulmaca-17)
- [18. linspace](#bulmaca-18)
- [19. heaviside](#bulmaca-19)
- [20. repeat (1d)](#bulmaca-20)
- [21. bucketize](#bulmaca-21)

## Bulmaca 1 · `ones` {#bulmaca-1}

Bütün elemanları 1 olan bir vektör oluştur.

[ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html) API başvurusu.

```python
def ones_spec(out):
    for i in range(len(out)):
        out[i] = 1

def ones(i: int) -> TT["i"]:
    raise NotImplementedError

test_ones = make_test("one", ones, ones_spec, add_sizes=["i"])
```

## Bulmaca 2 · `sum` {#bulmaca-2}

Bir vektördeki elemanların toplamını hesapla. Sonucu tek elemanlı bir vektör olarak döndür.

[sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) API başvurusu.

```python
def sum_spec(a, out):
    out[0] = 0
    for i in range(len(a)):
        out[0] += a[i]

def sum(a: TT["i"]) -> TT[1]:
    raise NotImplementedError


test_sum = make_test("sum", sum, sum_spec)
```

## Bulmaca 3 · `outer` {#bulmaca-3}

İki vektörün dış çarpımını hesapla. Çıktının her hücresi ilgili iki elemanın çarpımıdır.

[outer](https://numpy.org/doc/stable/reference/generated/numpy.outer.html) API başvurusu.

```python
def outer_spec(a, b, out):
    for i in range(len(out)):
        for j in range(len(out[0])):
            out[i][j] = a[i] * b[j]

def outer(a: TT["i"], b: TT["j"]) -> TT["i", "j"]:
    raise NotImplementedError

test_outer = make_test("outer", outer, outer_spec)
```

## Bulmaca 4 · `diag` {#bulmaca-4}

Kare matrisin ana köşegenini bir vektör olarak çıkar.

[diag](https://numpy.org/doc/stable/reference/generated/numpy.diag.html) API başvurusu.

```python
def diag_spec(a, out):
    for i in range(len(a)):
        out[i] = a[i][i]

def diag(a: TT["i", "i"]) -> TT["i"]:
    raise NotImplementedError


test_diag = make_test("diag", diag, diag_spec)
```

## Bulmaca 5 · `eye` {#bulmaca-5}

Birim matris oluştur. Ana köşegen 1, diğer elemanlar 0 olmalı.

[eye](https://numpy.org/doc/stable/reference/generated/numpy.eye.html) API başvurusu.

```python
def eye_spec(out):
    for i in range(len(out)):
        out[i][i] = 1

def eye(j: int) -> TT["j", "j"]:
    raise NotImplementedError

test_eye = make_test("eye", eye, eye_spec, add_sizes=["j"])
```

## Bulmaca 6 · `triu` {#bulmaca-6}

Üst üçgen matrisi oluştur. Ana köşegenin altında 0, üzerinde ve köşegende 1 olmalı.

[triu](https://numpy.org/doc/stable/reference/generated/numpy.triu.html) API başvurusu.

```python
def triu_spec(out):
    for i in range(len(out)):
        for j in range(len(out)):
            if i <= j:
                out[i][j] = 1
            else:
                out[i][j] = 0

def triu(j: int) -> TT["j", "j"]:
    raise NotImplementedError


test_triu = make_test("triu", triu, triu_spec, add_sizes=["j"])
```

## Bulmaca 7 · `cumsum` {#bulmaca-7}

Vektörün birikimli toplamını hesapla.

[cumsum](https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html) API başvurusu.

```python
def cumsum_spec(a, out):
    total = 0
    for i in range(len(out)):
        out[i] = total + a[i]
        total += a[i]

def cumsum(a: TT["i"]) -> TT["i"]:
    raise NotImplementedError

test_cumsum = make_test("cumsum", cumsum, cumsum_spec)
```

## Bulmaca 8 · `diff` {#bulmaca-8}

İlk elemanı koru. Kalan her konuma mevcut eleman ile önceki elemanın farkını yaz.

[diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html) API başvurusu.

```python
def diff_spec(a, out):
    out[0] = a[0]
    for i in range(1, len(out)):
        out[i] = a[i] - a[i - 1]

def diff(a: TT["i"], i: int) -> TT["i"]:
    raise NotImplementedError

test_diff = make_test("diff", diff, diff_spec, add_sizes=["i"])
```

## Bulmaca 9 · `vstack` {#bulmaca-9}

İki vektörü satır olarak üst üste koyarak matris oluştur.

[vstack](https://numpy.org/doc/stable/reference/generated/numpy.vstack.html) API başvurusu.

```python
def vstack_spec(a, b, out):
    for i in range(len(out[0])):
        out[0][i] = a[i]
        out[1][i] = b[i]

def vstack(a: TT["i"], b: TT["i"]) -> TT[2, "i"]:
    raise NotImplementedError


test_vstack = make_test("vstack", vstack, vstack_spec)
```

## Bulmaca 10 · `roll` {#bulmaca-10}

Vektörü bir konum sola kaydır. İlk elemanı sona taşı.

[roll](https://numpy.org/doc/stable/reference/generated/numpy.roll.html) API başvurusu.

```python
def roll_spec(a, out):
    for i in range(len(out)):
        if i + 1 < len(out):
            out[i] = a[i + 1]
        else:
            out[i] = a[i + 1 - len(out)]

def roll(a: TT["i"], i: int) -> TT["i"]:
    raise NotImplementedError


test_roll = make_test("roll", roll, roll_spec, add_sizes=["i"])
```

## Bulmaca 11 · `flip` {#bulmaca-11}

Vektörün eleman sırasını tersine çevir.

[flip](https://numpy.org/doc/stable/reference/generated/numpy.flip.html) API başvurusu.

```python
def flip_spec(a, out):
    for i in range(len(out)):
        out[i] = a[len(out) - i - 1]

def flip(a: TT["i"], i: int) -> TT["i"]:
    raise NotImplementedError


test_flip = make_test("flip", flip, flip_spec, add_sizes=["i"])
```

## Bulmaca 12 · `compress` {#bulmaca-12}

Maskenin seçtiği elemanları sol tarafta, özgün sıralarında topla. Kalan konumları sıfır olarak bırak.

[compress](https://numpy.org/doc/stable/reference/generated/numpy.compress.html) API başvurusu.

```python
def compress_spec(g, v, out):
    j = 0
    for i in range(len(g)):
        if g[i]:
            out[j] = v[i]
            j += 1

def compress(g: TT["i", bool], v: TT["i"], i:int) -> TT["i"]:
    raise NotImplementedError


test_compress = make_test("compress", compress, compress_spec, add_sizes=["i"])
```

## Bulmaca 13 · `pad_to` {#bulmaca-13}

Hedef boyuta ulaşmak için vektörü kısalt veya sonuna 0 ekle.

```python
def pad_to_spec(a, out):
    for i in range(min(len(out), len(a))):
        out[i] = a[i]


def pad_to(a: TT["i"], i: int, j: int) -> TT["j"]:
    raise NotImplementedError


test_pad_to = make_test("pad_to", pad_to, pad_to_spec, add_sizes=["i", "j"])
```

## Bulmaca 14 · `sequence_mask` {#bulmaca-14}

Her dizinin geçerli önekini koru. Dizinin kalan konumlarına sıfır yaz.

[sequence_mask](https://www.tensorflow.org/api_docs/python/tf/sequence_mask) API başvurusu.

```python
def sequence_mask_spec(values, length, out):
    for i in range(len(out)):
        for j in range(len(out[0])):
            if j < length[i]:
                out[i][j] = values[i][j]
            else:
                out[i][j] = 0

def sequence_mask(values: TT["i", "j"], length: TT["i", int]) -> TT["i", "j"]:
    raise NotImplementedError


def constraint_set_length(d):
    d["length"] = d["length"] % d["values"].shape[1]
    return d


test_sequence = make_test("sequence_mask",
    sequence_mask, sequence_mask_spec, constraint=constraint_set_length
)
```

## Bulmaca 15 · `bincount` {#bulmaca-15}

Her tamsayının girdide kaç kez göründüğünü say.

[bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html) API başvurusu.

```python
def bincount_spec(a, out):
    for i in range(len(a)):
        out[a[i]] += 1

def bincount(a: TT["i"], j: int) -> TT["j"]:
    raise NotImplementedError


def constraint_set_max(d):
    d["a"] = d["a"] % d["return"].shape[0]
    return d


test_bincount = make_test("bincount",
    bincount, bincount_spec, add_sizes=["j"], constraint=constraint_set_max
)
```

## Bulmaca 16 · `scatter_add` {#bulmaca-16}

Aynı çıktı konumuna yönlendirilen değerleri topla.

[scatter_add](https://pytorch-scatter.readthedocs.io/en/1.3.0/functions/add.html) API başvurusu.

```python
def scatter_add_spec(values, link, out):
    for j in range(len(values)):
        out[link[j]] += values[j]

def scatter_add(values: TT["i"], link: TT["i"], j: int) -> TT["j"]:
    raise NotImplementedError


def constraint_set_max(d):
    d["link"] = d["link"] % d["return"].shape[0]
    return d


test_scatter_add = make_test("scatter_add",
    scatter_add, scatter_add_spec, add_sizes=["j"], constraint=constraint_set_max
)
```

## Bulmaca 17 · `flatten` {#bulmaca-17}

Bir matrisi satır sırasını koruyarak tek boyutlu bir vektöre dönüştür.

[flatten](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flatten.html) API başvurusu.

```python
def flatten_spec(a, out):
    k = 0
    for i in range(len(a)):
        for j in range(len(a[0])):
            out[k] = a[i][j]
            k += 1

def flatten(a: TT["i", "j"], i:int, j:int) -> TT["i * j"]:
    raise NotImplementedError

test_flatten = make_test("flatten", flatten, flatten_spec, add_sizes=["i", "j"])
```

## Bulmaca 18 · `linspace` {#bulmaca-18}

Başlangıç ve bitiş arasında eşit aralıklı değerler oluştur.

[linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html) API başvurusu.

```python
def linspace_spec(i, j, out):
    for k in range(len(out)):
        out[k] = float(i + (j - i) * k / max(1, len(out) - 1))

def linspace(i: TT[1], j: TT[1], n: int) -> TT["n", float]:
    raise NotImplementedError

test_linspace = make_test("linspace", linspace, linspace_spec, add_sizes=["n"])
```

## Bulmaca 19 · `heaviside` {#bulmaca-19}

Heaviside basamak fonksiyonunu uygula. Sıfırdaki değer ayrı bir argümanla verilir.

[heaviside](https://numpy.org/doc/stable/reference/generated/numpy.heaviside.html) API başvurusu.

```python
def heaviside_spec(a, b, out):
    for k in range(len(out)):
        if a[k] == 0:
            out[k] = b[k]
        else:
            out[k] = int(a[k] > 0)

def heaviside(a: TT["i"], b: TT["i"]) -> TT["i"]:
    raise NotImplementedError

test_heaviside = make_test("heaviside", heaviside, heaviside_spec)
```

## Bulmaca 20 · `repeat (1d)` {#bulmaca-20}

Bir boyutlu vektörü istenen sayıda satıra kopyalayarak bir matris oluştur.

[repeat](https://pytorch.org/docs/stable/generated/torch.Tensor.repeat.html) API başvurusu.

```python
def repeat_spec(a, d, out):
    for i in range(d[0]):
        for k in range(len(a)):
            out[i][k] = a[k]

def constraint_set(d):
    d["d"][0] = d["return"].shape[0]
    return d


def repeat(a: TT["i"], d: TT[1]) -> TT["d", "i"]:
    raise NotImplementedError

test_repeat = make_test("repeat", repeat, repeat_spec, constraint=constraint_set)
```

## Bulmaca 21 · `bucketize` {#bulmaca-21}

Her değer için kendisinden küçük veya kendisine eşit sınırların sayısını bul.

[bucketize](https://pytorch.org/docs/stable/generated/torch.bucketize.html) API başvurusu.

```python
def bucketize_spec(v, boundaries, out):
    for i, val in enumerate(v):
        out[i] = 0
        for j in range(len(boundaries)-1):
            if val >= boundaries[j]:
                out[i] = j + 1
        if val >= boundaries[-1]:
            out[i] = len(boundaries)


def constraint_set(d):
    d["boundaries"] = np.abs(d["boundaries"]).cumsum()
    return d


def bucketize(v: TT["i"], boundaries: TT["j"]) -> TT["i"]:
    raise NotImplementedError

test_bucketize = make_test("bucketize", bucketize, bucketize_spec,
                           constraint=constraint_set)
```

## Atıf

Kod ve bulmaca sırası [Tensor Puzzles README’sinden](https://github.com/srush/Tensor-Puzzles/blob/ad5069f7ef48523f733d445a7f94e93427d64f2d/README.md) alınmıştır. Özgün notebook çizimleri ve test çalıştırıcısını da içerir. Bu uyarlama açıklamaları Türkçeye çevirir. [MIT lisansı ve telif hakkı](LICENSE-tensor-puzzles.txt)
