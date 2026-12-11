reading('1.1',"""
    Atama ile mutasyonu satır satır ayıralım
    `a = [[1, 2], [3]]` yürüdüğünde bir dış liste ve iki ayrı iç liste oluşur. `b = a` satırı yeni liste oluşturmaz. İki ad aynı dış listeye bakar. Bu yüzden `b.append([8])` dış nesnenin uzunluğunu üçe çıkarırken a üzerinden de üç eleman görürüz. Ardından `b = [[0]]` yazarsak b adı yeni nesneye geçer, a önceki listesine bağlı kalır.
    
    Mutasyon mevcut nesnenin içeriğine yazar. Yeniden bağlama, yalnızca seçtiğin adın hangi nesneyi gösterdiğini değiştirir. Kimliği kontrol etmek için `a is b`, iki listenin içeriğini kıyaslamak için `a == b` kullan. Ayrı iki liste ilk anda eşit olabilir; bu eşitlik birinin diğerini etkileyeceğini söylemez.
---
    Sığ kopyada hangi bağlantılar kalır?
    `b = a.copy()` dış listeyi yeni bir nesneye taşır. İlk iç listenin referansı iki dış listede de kalır. Deneyde önce append uygula. a uzunluğu iki, b üç çıkar. Sonra `b[0][0] = 9` yaz. b[0] ve a[0] aynı satır olduğundan iki tarafta da ilk hücre 9 olur. Bir de `b[0] = [9, 2]` düşün. Bu çağrı mevcut iç listeyi düzenlemek yerine b’nin dış listesindeki ilk bağlantıyı değiştirir.
    
    `list.copy()` parametre almaz ve sığ kopya döndürür. `copy.deepcopy(obj)` verilen nesnenin iç ilişkilerini dolaşır. İsteğe bağlı memo, aynı nesneyi ikinci kez gördüğünde önceden oluşturulan kopyayı bulmakta kullanılır. Her iç eleman sayı gibi immutable ise satır başına `[row.copy() for row in a]` anlaşılır ve yeterli bir seçim olabilir. Satırda dict ya da başka liste varsa gereken yalıtımı bir alt seviyede de sınamalısın.
---
    Fonksiyona liste verdiğinde ne olur?
    `def edit(rows): rows[0][0] = 99` fonksiyonuna a verilirse yerel rows adı a’nın nesnesine bağlanır. Fonksiyonun çalışma alanı ayrı olsa da üzerine yazdığı nesne ortaktır. Girdiye dokunmadan sonuç üretmek gerekiyorsa kopyalamayı dönüşümün başında açık yap ve kopyayı döndür. Çağıranın hangi nesneyi değiştirebileceğini işlemin sözleşmesinde belirt.
    
    `def collect(value, cache=[])` biçiminde cache listenin varsayılanı fonksiyon tanımlanırken oluşur. İkinci çağrı ilk çağrının listesini tekrar kullanabilir. Yeni liste istiyorsan `cache=None` kullan ve işlevin içinde yalnız cache None ise yeni liste kur. Böylece kullanıcı açıkça bir liste geçirirse onu kullanma davranışı korunur.
---
    NumPy’de aynı soruyu bellekle sınayalım
    `x[:, 0]` ilk sütunu view olarak seçer. İki nokta üst üste her satır demektir, 0 ikinci eksendeki ilk sütundur. Tamsayıyla sütun seçmek o ekseni düşürür. `x[:, :1]` ilk sütunu alır ve sütun eksenini uzunluk 1 olarak korur. Her iki dilimle de ilk adımda veri kopyalanmadan aynı tampon okunabilir.
    
    `x[:, [0]]` tamsayı listesiyle indeksleme yaptığı için kopyadır. Depolamayı açıkça ayırmak için `x[:, 0].copy()` kullan. `ndarray.copy(order='C')` varsayılan olarak C düzenini hedefler. `order='F'` Fortran düzeni, `order='K'` kaynak bellek sırasına mümkün olduğunca yakın bir seçimdir. `np.shares_memory(a, b)` ile yazma öncesinde örtüşmeyi doğrula. Shape’lerin eşit olması depolamayı paylaştıklarını göstermez.
""")
show('1.1','NumPy sütununu önce oku, sonra yaz',"""
    import numpy as np

    x = np.array([[3, 5], [7, 9]])
    view = x[:, 0]
    isolated = x[:, [0]]
    print(view.shape, isolated.shape)
    print(np.shares_memory(x, view), np.shares_memory(x, isolated))

    view[0] = 12
    isolated[1, 0] = -1
    print(x.tolist())
    print(isolated.tolist())
""","İlk yazma x[0,0] hücresini 12 yapar. İkinci yazma yalnız isolated içindeki [1,0] konumunu −1 yapar. Dolayısıyla eğitim ve doğrulama için veri yalıtımını isimlerle değil, gerçekten seçilen kopyalama davranışıyla doğrularız.")
show('1.1','Varsayılan listeyi iki çağrıda izle',"""
    def collect(value, acc=None):
        if acc is None:
            acc = []
        acc.append(value)
        return acc

    outside = [10]
    print(collect(1))
    print(collect(2))
    print(collect(3, outside))
    print(outside)
""","İlk iki çağrı farklı listeler alır. Son çağrı dışarıdan verilen aynı listeyi değiştirir. Dış listenin de korunması gerekiyorsa append öncesinde acc.copy() yap ve bu kararı fonksiyonun sözleşmesine yaz.")

reading('1.2',"""
    Argümanların ilk bağlandığı yer
    `def apply(price, *, tax=0.0)` imzasında price hem konumsal hem isimle verilebilir. Yıldızdan sonraki tax yalnız isimle verilir. `apply(80, tax=0.18)` geçerlidir, `apply(80, 0.18)` çağrısı imzayı ihlal eder. İmza, ileride ayar eklerken yanlış sırada iki sayı vermeyi zorlaştırır.
    
    Örnekte make_discount(0.25) çağrısından sonra iç işlev dış parametreye erişmeyi sürdürür. Bu işlevi 80 ile çağırdığında önce 1−0,25=0,75 bulunur, sonra 80×0,75=60. İkinci bir factory çağrısı ayrı bir rate bağlamı oluşturur. Döngünün tek değişkenine kapanan işlevler ise çağrıldıkları anda aynı değişkenden son değeri okuyabilir.
---
    Bir çağrıyı sarmak
    Decorator, f yerine başka bir callable döndürür. Wrapper içindeki `*args` konumsal, `**kwargs` isimli girdileri toplar ve `f(*args, **kwargs)` bunları yeniden açar. Wrapper’ın f sonucunu `return` etmesi gerekir. `@wraps(f)` ile ad, belge ve içteki asıl işlev bağlantısı korunur. Varsayılan assigned ve updated metadata aktarımını yönetir ve çoğu wrapper’da değiştirilmelerine gerek yoktur.
---
    Context yöneticisinin çıkışını görünür yap
    `with session() as apply` satırında önce yield’e kadarki giriş çalışır, yield edilen değer apply olur. Blok bittiğinde yürütme yield sonrasına döner. Blok hata verirse hata yield noktasına taşınır, yine finally çalışır. Bu yüzden geçici işleme modu, dosya veya log oturumu gibi durumları eski haline getirme işini finally’e koyarız.
""")
show('1.2','Decorator orijinal adı ve sonucu korusun',"""
    from functools import wraps

    def log_call(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            print('çağrı', args, kwargs)
            return function(*args, **kwargs)
        return wrapper

    @log_call
    def gross(price, *, rate=0.1):
        return price * (1 + rate)

    print(gross.__name__)
    print(round(gross(100, rate=0.2), 2))
""","Dekorasyon sırasında wrapper üretilir. Log yalnız gross çağrıldığında yazılır. price args içinde, rate kwargs içinde görünür.")

reading('1.3',"""
    Kurucu parametresi ile çağrı parametresi
    `Scale(2)` bir ayar nesnesi oluşturur. Python `__init__(self, factor)` içinde factor değerini self.factor alanına yazar. Sonra `scaler(4)` çağrısı `__call__(self, value)` yoluyla value=4 gönderir. self işaret ettiği nesneden 2’yi bulur. Nesneyi başka girdide kullanınca factor tekrar verilmez.
---
    Bir pipeline’ın sözleşmesini yaz
    Zincirde Scale’ı önce koyarsan 4×2=8, sonra 8+5=13. Toplamayı önce koyarsan 4+5=9 ve 9×2=18. Doğru sıralama problemin tanımına bağlıdır. Normalize etmeden önce birim dönüşümü yapılabilir, fakat eşikleme normalizasyondan sonra farklı anlama gelir. Her dönüşüme girdi tipi, çıktı tipi ve yerinde yazıp yazmadığı bilgisini ekle.
    
    `self.steps = list(steps)` çağrısıyla dış listeyi ayırırsın. Böylece çağıran daha sonra steps listesine bir dönüşüm eklerse aktif pipeline etkilenmez. İçteki dönüşüm nesneleri hâlâ aynı nesnelerdir. Bir Scale nesnesinin factor alanı sonradan değişirse, bu nesneyi paylaşan pipeline’lar değişikliği görür.
---
    Yeni bir adım mı, yeni bir alt sınıf mı?
    Mevcut adımın arayüzü yeterliyse ters sıralama, ilave offset veya kırpma için ayrı nesneleri birleştir. `super().__init__` gerektiğinde mevcut sınıfın kurulum sözleşmesini korumak için kullanılır. PyTorch modüllerine geçtiğinde bu çağrı alt modüllerin ve parametrelerin kayıt edilebilmesini sağlar.
""")

reading('1.4',"""
    Bir öğeyi çekmeden önce neler hazır?
    `source = squares()` generator nesnesi döndürür. `next(source)` önce for döngüsünden x=0 alır, x*x hesaplar ve yield’e kadar ilerler. İkinci next çalışmayı yield’in sonrasından sürdürür. Arada x değeri ve döngünün konumu saklanır. Generatorün sonuna gelince next StopIteration verir; `next(source, None)` biçimi tükenmede seçilen varsayılanı döndürür.
---
    islice argümanlarını doğru yorumla
    `islice(iterator, stop)` ilk stop öğeyi açar. `islice(iterator, start, stop, step)` verdiğin aralığa göre öğeleri tüketir. start’tan önceki öğeler de kaynaktan çekilip atılır. step=2 aradaki değeri üretmeden ileri ışınlanma değildir; iterator bütün geçişleri yürütür. Eğer veri kaynağında dosya okuması veya ağ beklemesi varsa bu ayrım doğrudan süreye yansır.
---
    Batch’i akışta kur
    Örneğin beş kayıt ve batch boyutu iki olduğunda [0,1], [2,3], [4] olmak üzere üç grup çıkar. Son grup eksikse drop_last benzeri bir kararla bırakılabilir. Ayrı bir batch oluşturmak önceki gruptaki verilerin değişmesini önler. İşlem boyunca tek bir listeyi yield edip sonra clear edersen dışarıda saklanmış önceki batch de boş görünebilir.
""")
show('1.4','İlk batch’i çekmekle kaynağı tüketmek arasındaki fark',"""
    from itertools import islice

    source = iter(range(5))
    while True:
        batch = list(islice(source, 2))
        if not batch:
            break
        print(batch)
""","Her geçişte yalnız iki öğeye kadar tüketilir. Son eksik grubu da işler. Bir sonraki boş liste tükenme sinyalidir.")

reading('1.5',"""
    İlk sütunu elle standartlaştıralım
    Varsayılan seçimde ilk sensörün ölçümleri [2,4,6]. Ortalama (2+4+6)/3=4. Sapmalar [−2,0,2], kareler [4,0,4]. ddof=0 için varyans 8/3 ve std yaklaşık 1,633. İlk örneğin normalize edilmiş değeri (2−4)/1,633≈−1,225. Sitedeki matrisin sol üst hücresini bu sonuçla kıyasla.
    
    ddof=1 seçince ortalama aynı kalır, payda 3−1=2 ve std=2 olur. Böylece ilk değer −1 çıkar. axis=1 seçince ise aynı üç zaman boyunca toplamak yerine, her ölçüm satırındaki iki sensörü karşılaştırırsın. Bu farklı bir soruya cevap verir.
---
    NumPy çağrılarından çıktıya
    `np.asarray(data, dtype=np.float64)` listeyi sayısal diziye çevirir ve hesap türünü belirler. data zaten uygun bir NumPy dizisiyse yeni kopya gerekmeyebilir. `mean(axis=0, keepdims=True)` her özellik için ortalama çıkarır ve şekli (1,D) tutar. `std(axis=0, ddof=0, keepdims=True)` aynı shape’te ölçek verir. `x - mean` ifadesi tek satır mean’i her veri satırına yayınlar.
---
    Dönüşümün fit ve apply adımlarını ayır
    Eğitim ve doğrulama verisinin sütun sırası aynı olmalı. Train’den μ ve σ hesapla. Validation verisinin ortalaması farklı olsa da aynı μ ve σ’yı uygula; aksi halde validation dağılımını doğrudan kullanmış olursun. Sabit sütunda σ=0 için `np.where(std > 0, std, 1)` ile güvenli payda seçebilirsin. Böyle bir sütun training’de benzer değer taşıyorsa merkezleme sonucu sıfır olur.
""")

reading('2.1',"""
    Shape’i boyut isimleriyle birlikte oku
    `torch.tensor(7)` bir skaler üretir: shape boş, rank 0, numel 1. `torch.tensor([7])` ise length=1 olan rank 1 tensördür. Değer aynı görünse de `shape=()` ile `shape=(1,)` farklıdır. `[B,T,D]` genellikle batch, zaman ve özellik anlamına gelir. Shape’i görüp bu isimleri kodun sözleşmesine göre ver.
---
    stack ile eklenen boyutu elle izle
    a ve b 2×3 ise `stack((a,b), dim=0)` sonucu [2,2,3] ve `out[1,0,2]=b[0,2]`. `dim=2` ile [2,3,2] elde ederiz, aynı değer `out[0,2,1]`. `dim=-1` son yeni ekseni seçer. numel iki girdinin toplamıdır. `select(dim, index)` ilgili eksende tek değeri alarak ekseni kaldırır.
""")
reading('2.2',"""
    Girdi verisinin sahipliğini seç
    `torch.tensor(data, dtype=..., device=..., requires_grad=...)` yeni tensor üretir. dtype sayısal temsili, device depolama yerini, requires_grad gradyan takibini seçer. `torch.as_tensor(data, dtype=..., device=...)` uygun nesneyi tekrar kullanabilir. `from_numpy(array)` desteklenen NumPy türlerinde CPU tensörü ile aynı belleği paylaşır. Ekrandaki örnekte array değişince belli yolların çıktısı da bu nedenle değişir.
---
    Başlangıç değerinin güvenli olması
    `torch.zeros((2,3))` bilinen sıfır, `ones` bir, `full((2,3), 7)` sabit değer atar. `empty((2,3))` içeriği belirlemeden depolama ayırır. Her konumun daha sonra kesin yazıldığı gösterilemiyorsa empty ile başlayan hesap güvenli değildir. Örneğin tabloya bazı satırları `scatter_add` ile ekliyorsan önce zeros gerekir.
""")
reading('2.3',"""
    Aralığı hesap maliyetinden önce tanımla
    `arange(start, end, step)` ilk değerden başlayıp adım ekler. Pozitif adımda `end` üst sınırdır. `linspace(start, end, steps)` kaç konum istediğini alır. Beş nokta için 0 ve 1 arasına dört aralık sığar, fark 1/4 olur. arange aynı farkla çağrıldığında 1’i almaz. Emin olmak için shape ve son elemanı birlikte kontrol et.
---
    Rastgele akışın ait olduğu nesne
    `torch.rand((2,3), generator=g)` uniform, `randn` standart normal, `randint(low, high, size)` üst sınır hariç tam sayılar üretir. `g=torch.Generator().manual_seed(7)` bağımsız CPU akışı başlatır. Aynı g ile ikinci çekişte state ilerlemiş olur. İlk sonucu yeniden almak için yeni aynı seed’li generator veya kaydedilmiş generator state’i gerekir.
""")
reading('2.4',"""
    Bir dönüşüm iki kararı taşır
    `x.to(dtype=torch.float64, device='cpu')` sayısal gösterimi ve aygıtı ayrı belirler. `x.to(other)` çağrısında other’ın dtype ve device değerleri örnek alınır. Tip ve aygıt zaten aynıysa x dönebilir. `copy=True` aynı özellikler altında bile kopya ister. `non_blocking=True` mümkünse host beklemesini azaltma isteğidir; asenkronluk cihaz ve memory koşuluna bağlıdır.
---
    Doğru türü doğru role ata
    Öğrenilecek sayısal özellik ve parametreler float olmalıdır. Cross entropy sınıf indeksleri çoğu durumda long, maskeler bool tutulur. İlk deneyde int64 ile 2,9 değeri 2’ye iner. Sonradan float’a dönmek 2,9’u geri getirmez. `torch.promote_types(t1,t2)` türler arasında ortak türü söyler, ancak gerçek işlemlerin skaler, bölme ve özel kurallarını ayrı test et.
""")
reading('2.5',"""
    Önce boolean karar, ardından değer seçimi
    x=[0,2;0,5;0,7;0,9] gibi skorlarda eşik 0,5 ise ge olan üç değer doğrudur. `torch.ge(x,0.5)` karşılaştırma sonucunu bool tensör yapar. `torch.where(mask, 3*x, 0)` True olduğunda çarpılmış sayıyı alır. Üçüncü değerin sonucu 3×0,7=2,1, ilk konum 0. Eşiği 0,9 yapınca yalnız son skor seçilir.
---
    Aritmetik ve shape kuralları
    `torch.mul(input, other)` eleman bazında çarpım yapar. other skaler ise bütün input’a uygulanır, bir tensör ise şekiller broadcasting’e uymalıdır. `where(condition,input,other)` için üç operand da uyumlu olmalı. `where(condition)` ayrı bir overload’dur ve True indekslerinin tuple’ını döndürür. Python if dallanması ve tensör içindeki toplu seçim aynı sözleşmeyi kullanmaz.
""")
reading('3.1',"""
    Depolama adresini elle bul
    Kaynak [3,5] ve row-major stride [5,1]. `source[:,1::2]` seçimi sütun 1 ve 3’ü kullanır. Yeni shape [3,2], offset 1, stride [5,2]. Görünümde [2,1] hücresi storage üzerinde 1+2×5+1×2=13 konumuna gider. Kaynak arange olduğu için okunan değer de 13. Farklı kaynakta adres yine 13 olur ama içerik başka olabilir.
---
    stride ve offset’in ölçü birimi
    `stride(dim)` bir eksen boyunca bir konum adımının kaç eleman olduğunu döndürür. Parametresiz stride tüm eksenleri verir. `storage_offset()` görünümün depolama başlangıcına göre eleman ofsetidir. 4 byte elemanlarda byte uzaklığı hesaplamak için 4 ile çarpılır. Stride2, her zaman 2 byte demek değildir.
""")
reading('3.2',"""
    Düzleştirme sırasında yürüyüşe dikkat et
    `arange(6).reshape(2,3)` satırları [0,1,2] ve [3,4,5]. Transpose sonrasında mantıksal satırlar [0,3], [1,4], [2,5]. Bu yeni diziyi tek eksende okuma sırası 0,3,1,4,2,5. Art arda farklar 3,−2,3,−2,3 olduğundan tek sabit stride ile temsil edilemez. Bu yüzden view(-1) hata, reshape(-1) gerekirse kopya verir.
---
    Boyut seçen API’ler
    `flatten(start_dim=0, end_dim=-1)` belirtilen aralığı tek boyutta birleştirir. Batch’i korumak için start_dim=1. `unsqueeze(dim)` yeni tekli eksen ekler. `squeeze(dim)` verilen eksen uzunluğu 1 ise kaldırır. reshape ve view’da en fazla bir -1 yaz, PyTorch eksik uzunluğu toplam eleman sayısından tamamlasın.
""")
reading('3.3',"""
    Yerleşim ile eksen sırası
    NCHW shape [1,2,3,4] ve contiguous stride [24,12,4,1]. `permute(0,2,3,1)` sonucu shape [1,3,4,2] ve stride [24,4,1,12]. Girdinin kanal 1’ine geçmek hâlâ 12 storage elemanı ileri gitmektir. contiguous sonrasında son kanal ekseninin stride’ı 1 olur, ama sayıların mantıksal yerleri değişmez.
---
    Hangi API’yi nerede kullan?
    `transpose(dim0,dim1)` iki ekseni takas eder. `permute(dims)` bütün eksenlerin sırasını tanımlar. `movedim(source,destination)` seçilmiş ekseni hedefe taşır, diğerlerinin göreli sırasını korur. `contiguous(memory_format=...)` hedef yerleşimi ister. Hız için kopyalamadan önce downstream operatör ve bellek maliyetini kontrol et.
""")
reading('3.4',"""
    İki bağı ayrı ayrı sınayalım
    clone seçince aynı değerlerle başlarız, y’nin storage’ı yenidir. y’de güncelleme x’i değiştirmez. Bunun yanında clone işlemi x’e türev taşır. detach seçince y graf dışıdır fakat depolama ortak kalabilir. Bu örnekte y’ye 10 ekleyince x’in de değerleri yükselir. `detach().clone()` hem graf bağlantısını hem de bu storage paylaşımını bırakır.
---
    In-place adımını kısıtla
    Sonda alt çizgi olan add_, copy_ ve zero_ nesnenin değerini değiştirir. Eğitim parametresinde forward’dan sonra ara değer backward için kaydedildiyse bu değişiklik sürüm sayacı hatasına neden olabilir. Bir log örneği almak için önce graf bağını kes. Daha sonra asıl parametre değişecekse, log değerinin de değişmesini önlemek için ayrı kopyala.
""")
reading('3.5',"""
    Pencere sayılarını ve örtüşmeyi say
    Boy 7, size 3, step 2 için başlangıçlar 0,2,4. Pencereler [0,1,2], [2,3,4], [4,5,6]. 2 ve 4 konumları ikişer defa kullanılır. Çıktı pencere sayısı floor((7−3)/2)+1=3. stride normalde [2,1] olur; pencereyi ilerletmek iki, içindeki hücreyi ilerletmek bir storage adımıdır.
---
    Kontrollü görünüm tercih et
    `unfold(dimension,size,step)` belirtilen eksenin boyunu pencere sayısına çevirip sona pencere genişliği ekseni ekler. `as_strided(size,stride,storage_offset)` doğrudan depolama yürüyüşü tarif eder. Bu ikinci yöntem stride ve offset’i yanlış verirsen okunabilir olmayan adres veya örtüşme yaratabilir. Basit sliding window için unfold daha anlaşılır ve shape hesabı açıktır.
""")
reading('4.1',"""
    İndeks sırasını koşula göre seç
    `x[1:3,:]` satır 1 ve 2’yi, bütün sütunlarla seçer. Dolayısıyla [2,3] görünüm olur. `x[[1,2],:]` aynı sayıları bir seçim listesine göre toplar. İlk seçimin sonucu üzerinde yazınca kaynak değişebilir; ikincisi bir ara sonuç olarak değiştirildiğinde kaynak korunur. Doğrudan `x[[1,2],:] = …` ise orijinal tensöre atamadır.
---
    Eksen düşüşü ve ellipsis
    x[B,C,H,W] için `x[...,0]` son eksende 0 seçer ve W boyutu kalkar. `x[...,0:1]` aynı sayıları okuyup son boyutu 1 bırakır. İki gelişmiş indeks tensörü bir arada verildiğinde bunlar önce broadcast edilip aynı konumdaki satır ve sütunu eşler. Bütün satır-sütun kombinasyonlarını almak istiyorsan iki indeksin shape’lerini [R,1] ve [1,C] yap.
""")
reading('4.2',"""
    Geçerlilik maskesinden iki ayrı çıktı
    `mask=x>=4` örneğinde baştaki 1, 2 ve alttaki 2 False olur. `x[mask]` yalnız True değerleri 1B liste gibi taşır. `masked_fill(~mask,-1)` matrisi aynı shape’te bırakır ve False konumlara −1 yazar. İkinci seçim, sonraki katman sabit shape bekliyorsa kullanışlıdır.
---
    Koordinatı doğru biçimde taşı
    `torch.nonzero(mask, as_tuple=False)` [adet, rank] koordinat tablosu üretir. as_tuple=True her eksen için ayrı indeks vektörü döndürür ve `x[indices]` ile kullanılabilir. CUDA üzerinde nonzero sonuç boyutunu CPU’nun bilmesi gerektiğinde senkronizasyon oluşabilir. Bir performans kritik döngüde gereksiz koordinat çıkarma maliyetini ölç.
""")
reading('4.3',"""
    Gather’de bir hücreyi tek tek okuyalım
    x’in ilk satırı [10,20,30], index ilk satırı [2,0] ise y[0,0]=x[0,2]=30 ve y[0,1]=x[0,0]=10. dim=1, sütunların seçildiğini söylüyor. `gather(input,dim,index)` için index long ve input ile aynı rank’ta olmalı. Seçim dim dışındaki eksenlerde input’tan daha büyük olamaz. Çıktı shape’i index ile aynıdır.
---
    Yazma sırasında çakışmayı kararlaştır
    İki değer aynı sütuna giderse scatter_add ikisini de toplar. `scatter(dim,index,src)` tek bir değer yazma mantığıdır ve tekrarlı indeksler için kazanan değeri kabul ederek algoritma kurmak doğru olmaz. `index_select(dim,index)` tek ortak indeks vektörü ile bütün batch satırlarına aynı seçimleri uygular; gather satıra özel seçim tablolarını destekler.
""")
reading('4.4',"""
    Bir hedef satırına mesaj topla
    Hedef [0,2,2,0] olduğunda 0’a [2,4]+[4,6]=[6,10], 2’ye [6,2]+[0,8]=[6,10] gelir. Hedef 1 için giriş yoktur. Mean seçince iki dolu hedef [3,5], boş hedef [0,0] olur. Dereceyi `bincount(dst, minlength=N)` ile N’ye kadar tamamlayabilirsin.
---
    Benzer indeks API’lerinin sınırı
    `index_add(dim,index,source,alpha=1)` indeks başına bütün source slice’ını ekler. `scatter_reduce(dim,index,src,reduce,include_self)` sum, mean ve amax gibi indirgemeleri destekler. `take_along_dim(input,indices,dim)` argsort çıktısındaki indeksleri veri üzerinde kullanışlı biçimde uygular. `embedding(ids,weight)` ise [V,D] tablonun V ekseninde id satırlarını okur.
""")
reading('4.5',"""
    Eksen açma ve uzatma
    İki [3] vektörü `cat(...,dim=0)` ile [6] olur. `stack(...,dim=0)` ile [2,3], dim=1 ile [3,2]. İki durumda da 6 eleman vardır ama semantik farklıdır. pad ile (2,1) eklediğinde son eksenin başında iki, sonunda bir yeni değer çıkar. [2,3] için [2,6], [6] için [9] elde edilir.
---
    Ayırma ve tekrar sözleşmesi
    `split(x,[2,1],dim)` belirli uzunlukları, `chunk(x,2,dim)` yaklaşık eşit iki parçayı ister ve bazen daha az parça dönebilir. `expand` length 1 eksenlerde fiziksel veriyi tekrar etmez. `repeat` çoğaltılmış yeni değerler üretir. `F.pad` üzerinde mode ve value parametreleri dolgu kuralını seçer; constant, reflect ve replicate kenarlarda farklı sayılar üretir.
""")
reading('5.1',"""
    Sağdan hizalama kuralını uygula
    [2,3] + [3] için kısa şekli [1,3] gibi düşün. 3’ler eş, 1→2 genişler ve çıktı [2,3]. [2] vektörünü doğrudan eklemeyi denersen sağ eksende 3 ve 2 uyuşmaz. Satır başına ofset istiyorsan [2,1] biçimini oluştur ve sütun boyutunu yayınla.
---
    expand yalnız bir görünüm yaratabilir
    `b.expand(2,3)` size=1 olan ekseni uzun gösterir. `-1` mevcut uzunluğu korur. Yeni leading eksenler eklenebilir, mevcut size>1 eksen kendiliğinden farklı bir sayıya dönüşmez. Sonuç stride=0 taşıyabilir. Aynı kaynağı birden fazla hücre görüntülüyorsa in-place yazmadan önce clone kullan.
""")
reading('5.2',"""
    İndirgemeden önce ekseni isimlendir
    x=[[1,8],[3,4],[5,6]] için dim=0 toplamı [9,18]. dim=1 toplamı [9,7,11]. mean aynı grupları, onları oluşturan sayıya böler. `keepdim=True` azaltılan ekseni uzunluk 1 bırakır; X−mean gibi hesaplarda yayınlama otomatik olur.
---
    Varyansla en büyük değeri karıştırma
    İlk sütun [1,3,5] düzeninde ortalama 3 ve kare sapma toplamı 8. correction=0 için 8/3, correction=1 için 8/2. `std` varyansın kareköküdür. `amax(dim=0)` en büyük değerleri, `argmax(dim=0)` o değerleri taşıyan satır indekslerini verir. Eşit en büyük değerler birden fazlaysa argmax ilk konumu seçer.
""")
reading('5.3',"""
    Hücre başına K çarpım
    A[0]=[1,2,3], B[:,0]=[2,1,3]. C[0,0]=1×2+2×1+3×3=13. İçte aynı K uzunluğu iki operandın eşleşmesini sağlar, dış eksenler [M,N] kalır. C’nin ikinci hücresini seçmek için A satırı değişmez; yalnız B sütunu değişir.
---
    Batch işleminin parametresi kadar shape’i önemli
    `dot` iki vektör, `outer` bir vektörün her elemanını diğerinin her elemanıyla çarpar. `mm` ile [M,K]@[K,N]. `bmm` ile [B,M,K]@[B,K,N] ve B’nin iki tarafta eş olması beklenir. `matmul` batch shape’lerini broadcast edebilir. Tek örnekte çalışan matmul’u [B,T] ve [B,T,D] gibi gerçek shape’lerle yeniden dene.
""")
reading('5.4',"""
    Harflere fiziksel anlam ver
    `einsum('btd,bd->bt', x, w)` örneğinde d özellik ekseni üzerinde çarpıp toplar. b örneklerin birbirine karışmamasını sağlar ve t her zaman adımına ayrı skor verir. Harflerin sıradan çoğaltılması bir boyutun daha fazla kopyalanacağı anlamına gelmez. Çıktıdan düşen harf toplama eksenine dönüşür.
---
    Rearrange ile kontraksiyonu ayır
    `rearrange(x, 'b h w c -> b (h w) c')` uzamsal ızgarayı token dizisine çevirir ve eleman değerlerini toplamaz. Parantez eşit olmayan gruplara kendiliğinden bölünemez; geri dönüşte h ve w boyutlarını doğru ver. Önce şekil ve indeks eşitliğini kontrol et, sonra attention gibi bir kontraksiyon yaz.
""")
reading('5.5',"""
    Katsayı değişikliğinin nedenini çöz
    Birinci denklem x+y=2. İkinci denklem x+(1+ε)y=2+ε+fark. İlkini ikinciden çıkarınca εy=ε+fark ve y=1+fark/ε. ε=0,01, fark=0,05 ile y=6 ve x=−4. Bu çözüm her iki denklemi çok küçük kalanla sağlayabilir; hassas olduğu nokta b’deki gürültüdür.
---
    Operatörü problemin geometrisine göre seç
    `vector_norm(x,ord=2,dim=...)` vektör uzunluğunu verir. `solve(A,B)` kare ve terslenebilir A ister. `qr` Q dik sütunlar ve R üst üçgen verir. `svd(A,full_matrices=False)` singular değerleri büyüklük sırasıyla üretir. `eigh` gerçek simetrik veya Hermitian matris varsayar. Her ayrışmanın doğruluğunu yeniden kurma hatasıyla kontrol et.
""")
reading('6.1',"""
    Temsil hatasını küçük bir örnekte gör
    float16 için max sonlu değer 65504. 100000 dönüştürüldüğünde overflow sonucu infinity görülebilir. 10000 sonludur fakat komşu temsil edilen değerlerin adımı 1’den büyük olabilir. Bu durumda 10000+1 yine 10000 olur. eps, 1 yakınındaki aralıktır; her sayıda aynı mutlak uzaklığı göstermez.
---
    Dtype seçimi ve gözlem
    `finfo(dtype)` eps, min, max ve tiny değerlerini verir. tiny en küçük pozitif normal sayı; subnormal değerlerin varlığı ayrı bir konudur. `isfinite(x)` NaN, +∞ ve −∞ için False. Bir tensor’ün sonlu olduğunu gördüğünde hassasiyet kaybının olmadığını varsayma; küçük farkları referans bir float64 hesapla karşılaştır.
""")
reading('6.2',"""
    Üstelin neden taşabildiğini izle
    Logitlere 1000 eklediğinde hepsi yine aynı sıradadır. Ama exp(1001) float32 aralığının dışına çıkar. Sonucu bu üslerin toplamına bölersen inf/inf tanımsız olur. max çıkarınca en büyük logit sıfırdır ve exp(0)=1. Diğerleri negatif olduğundan üsleri (0,1] içinde kalır, payda en az 1 olur.
---
    API seçiminde çıktıyı düşün
    `softmax(x,dim)` olasılık, `log_softmax(x,dim)` log olasılık, `logsumexp(x,dim,keepdim)` toplamın stabil logaritmasını verir. Log olasılık gerektiğinde önce softmax, sonra log çağırmak çok küçük olasılıklarda sıfıra yuvarlanabilir. Attention’da dim son key ekseni, sınıflamada sınıf ekseni olmalıdır. Temperature pozitif ve logit biriminden bağımsız bir ölçek olmalı.
""")
reading('6.3',"""
    Sıralamada değer ve indeks birlikte taşınır
    [2,7,2,9,5] dizisinde largest=True ve k=2 için değerler [9,7], orijinal indeksler [3,1]. `sorted=True` seçilen k değeri sıralar. Tüm uzunluğu sıralamak için `sort(dim,descending,stable)` kullan. Eşit değerlerin sırası iş sözleşmesinde önemliyse stable sıralama ve gerekiyorsa ikinci anahtar kullan.
---
    Quantile ve histogram farklı çözünürlükler
    Sıralı dizi [2,2,5,7,9] ve q=0,9 için konum 3,6. Varsayılan linear ile 7+0,6×(9−7)=8,2. `quantile` giriş tümden indirgenebilir veya dim seçilebilir. Histogram bin kenarlarını ve bin başına sayımı döndürür. `bincount` ise negatif olmayan tamsayı id’leri sayar, sürekli aralık üretmez.
""")
reading('6.4',"""
    Dağılım parametresi bir örnek değildir
    Normal(loc=2, scale=0,5) için ε=[−1,0,1] karşılaştırma noktalarının sonuçları [1,5;2;2,5]. loc hepsini eşit kaydırır. scale gürültüyü genişletir. `log_prob(value)` belirli sayılardaki log yoğunluk değeridir; örnek değerle karıştırma. Sürekli dağılımda tek bir sayının olasılığı ile o noktadaki yoğunluk aynı kavram değildir.
---
    Gösterimleri birlikte taşı
    `sample(sample_shape)` seçilen örnek adedini öne ekler. `rsample` yeniden parametreleme destekleyen dağılımda parametreye türevli bir yol kurar. loc=[B,D] ile Normal’ın batch boyutları [B,D]. `Independent(normal,1)` son D eksenini tek olay olarak yorumlar ve log_prob’ları D üzerinde toplar. Bu shape değişimine göre loss’ta ikinci kez toplam almamaya dikkat et.
""")
reading('6.5',"""
    Toplam ile örnek başına ortalamayı ayır
    Sekiz noktayı üçerli işlediğinde parça boyları 3,3,2 olur. İlk parçanın 2/3, ikincinin 1/3, sonuncunun 2/2 isabet oranı varsa bunları eşit ağırlıkla ortalamak 2/3 yapar; doğru oran (2+1+2)/8=5/8. Düğüm boyunca biriktirdiğin iki sayı toplam başarı ve gözlem adedi olsun.
---
    Vektörizasyonun bellek maliyetini öngör
    Bir [N,D] ile [M,D] matrisi için tüm farkları açık oluşturmak [N,M,D] ara belleği gerektirir. `torch.cdist(x1,x2,p=2)` [N,M] uzaklıkları üretir, uygulama seçimi batch ve p değerine bağlıdır. Büyük M için bloklar halinde mesafe hesaplamak peak memory’yi düşürebilir. Zaman ve sayısal pariteyi birlikte ölç. Küçük negatif kare uzaklıklar oluşursa kaynağını kontrol edip gerekirse clamp_min(0) uygula.
""")
