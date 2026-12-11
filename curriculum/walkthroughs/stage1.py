def p(name, values, purpose):
    return name, values, purpose

def t(*args):
    walk(*args, engine='torch')

def n(*args):
    walk(*args, engine='numpy')

walk('1.1','Bir listeyi değiştirince hangi isimler etkilenir?','İki iç listeden oluşan a kullanıyorum. Önce b için bağlantıyı seçiyorum, sonra dış listeye ve iç listedeki elemana ayrı ayrı dokunuyorum. Bu iki değişiklik sığ kopyanın nerede yetersiz kaldığını gösteriyor.',
[p('yontem',['alias','copy','deepcopy'],'alias, b=a ile aynı nesneyi bağlar. list.copy() yeni dış liste kurar. deepcopy(a) iç listeleri de kopyalar.'),p('deger',[9,42],'b[0][0] konumuna yazılacak değer.')],"""
from copy import deepcopy
a = [[1, 2], [3]]
b = a if yontem == 'alias' else a.copy() if yontem == 'copy' else deepcopy(a)
step('Bağlantı', 'Dış ve iç listelerin kimliklerini ayrı ayrı karşılaştır.', {'dış liste ortak': a is b, 'ilk iç liste ortak': a[0] is b[0]})
b.append([8])
step('Dış listeye ekle', 'a ve b uzunluklarını sırayla oku. Uzunluk aynı kaldıysa iki isim de aynı dış listeyi görüyor olabilir.', [len(a), len(b)])
b[0][0] = deger
step('İç listeye yaz', 'Sonuç [a[0], b[0]]. Paylaşılan iç nesne iki isimden de değişmiş görünür.', [a[0], b[0]])
""",'is nesne kimliğini, == değer eşitliğini sorgular. Önce hangi seviyede yeni nesne gerektiğine karar ver.','b=a bir kopyalama çağrısı değildir. İç içe yapıda a.copy() dış seviyeyi ayırır.')

walk('1.2','Closure ile ayarı sakla, context ile temizliği yap','Bir indirim işlevi üretiyorum ve içinde kapanan oranı çağrı anında kullanıyorum. Sonra aynı işlevi bir context içinde çağırıyorum ve hata olsa bile finally adımını izliyorum.',
[p('oran',[0.1,0.25,0.5],'Fabrika fonksiyonuna verilen indirim oranı. Closure bu değere sonraki çağrılarda erişir.'),p('hata',[False,True],'True ise with bloğunda RuntimeError üretilir; __exit__ cleanup akışını tetikler.')],"""
from contextlib import contextmanager
def make_discount(rate):
    def apply(price):
        return price * (1 - rate)
    return apply
discount = make_discount(oran)
events = []
@contextmanager
def session():
    events.append('gir')
    try:
        yield discount
    finally:
        events.append('temizle')
step('Closure oluştur', 'make_discount oranı bağlar; apply henüz fiyat almamıştır.', oran)
try:
    with session() as apply:
        step('Fonksiyonu çağır', 'price=80 ve çıktı price × (1−rate). as apply, yield edilen nesneyi alır.', apply(80))
        if hata:
            raise RuntimeError('deneme')
except RuntimeError:
    events.append('hata yakalandı')
step('Bağlamdan çık', 'finally bloğu, varsa hata dışarı yayılmadan önce çalışır.', events)
""",'Fabrika ayarı tutar, çağrılan iç fonksiyon veriyi alır. Context manager kaynak ömrünü çevreler.','contextmanager ile yazılan işlev tam bir kez yield etmelidir. Temizliği finally içine koy.')

walk('1.3','Bir dönüşümü nesnelerden birleştir','Önce ölçümleri ölçekleyen ve sabit bir sayı ekleyen iki çağrılabilir nesne oluşturuyorum. Sonra sırayı değiştirip çıktının nasıl değiştiğini okuyorum.',
[p('carpan',[2,3,0],'Scale nesnesinin kurucusunda saklanan katsayı.'),p('sira',['ölçek→ekle','ekle→ölçek'],'Pipeline bileşenlerinin çağrılma sırası.')],"""
class Scale:
    def __init__(self, factor):
        self.factor = factor
    def __call__(self, value):
        return self.factor * value
class Add:
    def __init__(self, bias):
        self.bias = bias
    def __call__(self, value):
        return value + self.bias
chain = [Scale(carpan), Add(5)] if sira == 'ölçek→ekle' else [Add(5), Scale(carpan)]
value = 4
step('Girdiyi hazırla', 'value çağrı anında gelir, factor ve bias nesnelerin üzerinde saklanır.', value)
for transform in chain:
    value = transform(value)
    step(type(transform).__name__, 'transform(value) çağrısı __call__ metoduna gider.', value)
""",'Kompozisyon, küçük davranışları sırayla bağlar. İşlem sırası affine dönüşüm sabit terimini değiştirir.','callable(obj) yalnız çağrılabilirliği sorgular. Kabul edilen argüman ve çıktı sözleşmesi ayrıca test edilir.')

walk('1.4','Generator kaç değeri gerçekten üretir?','Bir sayaçla generator gövdesinin ne zaman çalıştığını kaydediyorum. islice ile ilk isteği yaptıktan sonra aynı iterator üzerinden kalan değerleri alıyorum.',
[p('adet',[1,3,6],'islice(iterator, stop) içindeki stop. İstenen üst sınır; kaynağın boyutunu aşarsa kaynak tükenir.')],"""
from itertools import islice
seen = []
def squares():
    for x in range(5):
        seen.append(x)
        yield x*x
it = squares()
step('Generator nesnesi', 'Çağrı bir iterator döndürür. İlk next gelene kadar sayaç boş.', seen.copy())
first = list(islice(it, adet))
step('İlk tüketim', 'İstenen kadar kaynak öğesi üretilir. Sonuç listedeki karelerdir.', first)
step('Aynı iteratorü sürdür', 'Sonraki okuma başa sarmaz. Bir önceki durma noktasından devam eder.', list(it))
""",'Iterator konumu tüketimle ilerler. Yeniden başlamak için yeni generator üret.','list(it) kalan her öğeyi belleğe alır ve sonsuz generator üzerinde tamamlanmaz.')

n('1.5','İki sensörün ölçümlerini vektörleştir','Satırlar ölçüm zamanı, sütunlar sensör. Ortalama ve standart sapmayı doğru eksende hesaplayıp standartlaştırmanın ilk satıra etkisini göstereceğim.',
[p('axis',[0,1],'0 her sütun için zaman boyunca, 1 her satır için sensörler boyunca indirger.'),p('ddof',[0,1],'Varyans paydası N−ddof. ddof=1 örnek varyansı için yaygın seçimdir.')],"""
import numpy as np
x = np.asarray([[2, 8], [4, 12], [6, 16]], dtype=np.float64)
step('Ölçüm matrisi', 'float64 bölme ve indirgeme için açık bir sayısal tür seçer.', x.tolist())
mean = np.mean(x, axis=axis, keepdims=True)
std = np.std(x, axis=axis, ddof=ddof, keepdims=True)
step('Ortalama', 'keepdims=True indirgenen boyutu 1 olarak saklar, sonraki broadcast mümkün olur.', mean.tolist())
step('Yayılım', 'Önce kare sapmalar toplanır, N−ddof ile bölünür, karekök alınır.', std.round(4).tolist())
step('Standartlaştır', '(x−mean)/std her hücreye uygulanır.', ((x-mean)/std).round(4).tolist())
""",'İndirgeme ekseni veri anlamıyla belirlenir. Aynı shape’te tekrar merkezlemek için keepdims yararlıdır.','Sabit sensörde std=0 olabilir. Böyle bir sütun için sıfıra bölme davranışını açık tanımla.')

t('2.1','Batch ekseni ne zaman oluşur?','Elimde iki tane 2×3 tablo var. stack ile yeni bir eksen açıp seçilen eksenin hem shape’i hem indeksleri nasıl etkilediğini okuyorum.',
[p('dim',[0,1,2],'torch.stack((a,b), dim=…) yeni eksenin yerini seçer. Diğer eksenler girdi sırasını korur.')],"""
import torch
a = torch.arange(6).reshape(2,3)
b = a + 10
step('Tek tablo', 'shape (satır, sütun) ve altı sayı.', a.tolist())
z = torch.stack((a,b), dim=dim)
step('Yeni shape', 'stack yeni boyut açtığı için rank 2’den 3’e çıkar.', list(z.shape))
step('İkinci tabloyu geri al', 'select, eklenen eksende indeks 1’i seçip ekseni kaldırır.', z.select(dim,1).tolist())
""",'dim() eksen sayısı, numel() hücre sayısı, shape ise her eksenin uzunluğudur.','stack girdilerin tüm boyutlarını eş ister. Var olan eksende uzatmak için cat kullanılır.')

t('2.2','NumPy verisini kopyala veya paylaş','Aynı NumPy dizisini üç API ile tensöre çevirip dönüşümden sonra NumPy tarafındaki ilk değeri değiştiriyorum.',
[p('api',['tensor','as_tensor','from_numpy'],'tensor açık kopya, from_numpy desteklenen NumPy dizisinde paylaşım, as_tensor uygun dtype/aygıtta paylaşım sağlar.'),p('yeni',[7,-3],'Dönüşümden sonra NumPy tarafına yazılan sayı.')],"""
import numpy as np
import torch
data = np.array([1.,2.,3.], dtype=np.float32)
x = getattr(torch,api)(data)
step('Dönüşümden önce', 'Üç API de başlangıçta aynı sayıları okur.', x.tolist())
data[0] = yeni
step('Kaynağı değiştir', 'NumPy verisinin yeni içeriği.', data.tolist())
step('Tensörü tekrar oku', 'Tensörün ilk değeri de değişiyorsa storage paylaşılmıştır.', x.tolist())
""",'Aynı değerler farklı storage’da bulunabilir. Aliasing’i mutasyonla sınamak yararlı bir kontrol.','Paylaşılan diziyi değiştirmek tensor’ü de etkiler. Farklı dtype veya device dönüşümünün kopya oluşturabileceğini kontrol et.')

t('2.3','Adım büyüklüğü mü, örnek sayısı mı?','0 ile 1 arasındaki ızgarayı arange ve linspace ile karşılaştırıp sağ ucun dahil edilmesini ve adım boyunu okuyorum.',
[p('yontem',['linspace','arange'],'linspace iki ucu içerir ve adet ister. arange adım büyüklüğü ister ve üst sınır hariçtir.'),p('adet',[3,5,6],'linspace için steps=adet. arange karşılaştırması için step=1/(adet−1).')],"""
import torch
step('Izgara sözleşmesi', 'Aynı span için nominal adım uzunluğu.', 1/(adet-1))
values = torch.linspace(0, 1, steps=adet) if yontem == 'linspace' else torch.arange(0, 1, step=1/(adet-1))
step('Üretilen konumlar', 'step ve steps farklı argümanlardır. Burada sağ uç davranışını gör.', [round(float(x),4) for x in values])
step('Gerçek boyut', 'Tensörde oluşan eleman sayısı; bu değer sonraki shape hesabına girer.', values.numel())
""",'Sabit sayıda örnek ve iki uç için linspace uygundur. Birim matris için torch.eye(n,m) köşegeni doldurur.','arange kayan nokta adımlarıyla sınır yuvarlamasına açık olabilir. Kesin indeksler için tamsayı aralığı kur.')

t('2.4','Dtype değişikliği kesirleri nasıl etkiler?','Kesirli, negatif ve pozitif üç sayıyı to ile dönüştürüyor, ardından float32 tensor ile toplandığında hangi türün çıktığını kontrol ediyorum.',
[p('hedef',['float32','float64','int64'],'Tensor.to(dtype=…) eleman gösterimini değiştirir. Aynı dtype ve device ile kopya gerekmez.')],"""
import torch
x = torch.tensor([-1.7,0.25,2.9], dtype=torch.float32)
step('Kaynak değerler', 'x dtype=float32, device=cpu.', [round(v,3) for v in x.tolist()])
y = x.to(dtype=getattr(torch,hedef))
step('Dönüştür', 'Tam sayıya dönüştürme kesir kısmını sıfıra doğru atar.', [round(v,3) for v in y.tolist()])
z = y + torch.ones_like(x) * 0.5
step('Tür yükseltme', 'Sonuç değerleri ve seçilen dtype.', {'sonuç':[round(v,3) for v in z.tolist()], 'dtype':str(z.dtype)})
""",'dtype sayının temsili, device depolamanın konumudur. to(dtype=…, device=…) iki kararı da taşıyabilir.','model.to(device) ile batch aynı aygıtta olmalı. Dtype dönüşümünü yanlışlıkla etiket ve özelliklere aynı biçimde uygulama.')

t('2.5','Eşik ile eleman bazında seçim','Dört skoru eşikle karşılaştırıp True konumlara ölçeklenmiş skoru, False konumlara sıfırı koyuyorum.',
[p('esik',[0.2,0.5,0.9],'torch.ge(x, eşik) için dahil alt sınır. Eşit değer de True.'),p('olcek',[1,3],'Seçilen kollarda kullanılan skaler çarpan.')],"""
import torch
x = torch.tensor([0.2, 0.5, 0.7, 0.9])
mask = torch.ge(x, esik)
step('Karşılaştırma', 'Her i için x[i] ≥ eşik hesaplanır.', mask.tolist())
positive = torch.mul(x, olcek)
step('True kolu', 'Skaler her elemana broadcast edilir.', [round(v,3) for v in positive.tolist()])
y = torch.where(mask, positive, torch.zeros_like(x))
step('Seçim', 'Her konuma mask True ise positive[i], aksi halde 0 yazılır.', [round(v,3) for v in y.tolist()])
""",'Aritmetik, bool maske üretimi ve seçim üç ayrı adımdır. Where her iki değer operandını da broadcast edebilir.','Tensor karşılaştırmasını Python if içinde doğrudan kullanırsan çok elemanlı bool belirsizliği oluşur.')

t('3.1','Mantıksal indeksten storage adresine git','Arange ile storage’a kendi indekslerini yazıyorum. Dilimlenmiş görünümde ilk ve son hücrenin adresini stride bağıntısıyla bulup tensor’den okunan değerle karşılaştırıyorum.',
[p('basla',[0,1,2],'İlk tutulan sütun. Sütun dilimi storage_offset değerini değiştirir.'),p('adim',[1,2],'Dilim adımı, son eksenin stride’ını büyütür.')],"""
import torch
source = torch.arange(15).reshape(3,5)
window = source[:,basla::adim]
step('Görünüm', 'storage_offset, shape ve stride birlikte okunur.', {'shape':list(window.shape),'stride':list(window.stride()),'offset':window.storage_offset()})
i,j = window.shape[0]-1, window.shape[1]-1
address = window.storage_offset() + i*window.stride(0) + j*window.stride(1)
step('Adres hesabı', f'offset + {i} × stride[0] + {j} × stride[1].', address)
step('Adreste okunan sayı', 'Kaynak arange olduğundan değer, hesaplanan storage indeksiyle eşittir.', int(window[i,j]))
""",'Stride her eksende bir artırmanın storage’daki eleman cinsinden maliyetidir.','shape tek başına fiziksel sırayı belirlemez. Offset dilimlemeden sonra genellikle sıfır olmayabilir.')

t('3.2','Shape değişince depolama ne olur?','Bir matrisin normal veya transpoze görünümünü düzleştiriyorum. view, reshape ve contiguous sonrası view sonuçlarını karşılaştırıyorum.',
[p('transpoz',[False,True],'True ise iki uzamsal eksenin stride’ları yer değiştirir.'),p('api',['view','reshape','contiguous+view'],'view mevcut stride düzenini ister. reshape gerektiğinde kopyalar. contiguous+view kopyalama kararını açık yapar.')],"""
import torch
x=torch.arange(6).reshape(2,3)
if transpoz:
    x=x.T
step('Başlangıç sözleşmesi','Boyut ve stride, aynı değerlerin okuma sırasını birlikte tanımlar.',{'shape':list(x.shape),'stride':list(x.stride())})
try:
    y=x.view(-1) if api=='view' else x.reshape(-1) if api=='reshape' else x.contiguous().view(-1)
    step('Mantıksal düz sıra','-1 uzunluğu eleman sayısından hesaplar.',y.tolist())
    step('Storage paritesi','Aynı data pointer ise burada yeni depolama yok.',x.untyped_storage().data_ptr()==y.untyped_storage().data_ptr())
except RuntimeError:
    step('View hatası','Düz sıra aynı stride düzeninde temsil edilemedi. reshape veya contiguous().view ile dene.','stride uyumsuz')
""",'View kopyasız dönüştürmenin mümkün olmasını şart koşar. Unsqueeze length=1 eksen ekler, squeeze(dim) yalnız ilgili singleton ekseni alır.','Batch=1 olabilen kodda squeeze() yerine hangi ekseni kaldıracağını belirt.')

t('3.3','NCHW, NHWC ve contiguous olma','Küçük dört boyutlu tensörü permute ile kanal sona taşıyorum. İsteğe bağlı fiziksel kopyanın shape ve stride’a etkisini ayırıyorum.',
[p('kopya',[False,True],'True ise permute sonrası contiguous() çağrılır.'),p('n',[1,2],'Batch ekseninin uzunluğu.')],"""
import torch
x=torch.arange(n*2*3*4).reshape(n,2,3,4)
step('NCHW', 'Eksenler batch, kanal, yükseklik ve genişlik.', list(x.shape))
y=x.permute(0,2,3,1)
step('NHWC görünümü', 'Dim sırası (0,2,3,1). Storage aynı kalır.', {'shape':list(y.shape),'stride':list(y.stride())})
z=y.contiguous() if kopya else y
step('Son fiziksel düzen', 'Contiguous çağrısı gerektiğinde yeni storage üretir. Mantıksal şekil korunur.', {'stride':list(z.stride()), 'contiguous':z.is_contiguous()})
""",'permute mantıksal eksenleri, contiguous fiziksel sıra gereksinimini yönetir. transpose iki eksen için kısa çağrıdır.','Virgüllerle yazılan permütasyon her ekseni bir kez içermeli. channels_last memory format bir NHWC shape değişimi değildir.')

t('3.4','clone ve detach farklı bağları koparır','Gradyan izlenen bir tensörden bir başka tensor oluşturup hem requires_grad hem storage durumuna bakıyorum.',
[p('api',['clone','detach','detach_clone'],'clone yeni storage fakat türev yolu. detach paylaşılan storage fakat kopuk türev. detach_clone ikisini ayırır.')],"""
import torch
x=torch.tensor([2.,3.],requires_grad=True)
y=x.clone() if api=='clone' else x.detach() if api=='detach' else x.detach().clone()
step('Graf bağı','y.requires_grad bize y üzerinden gradyan yolunu söyler.', y.requires_grad)
step('Storage bağı','data_ptr aynı ise değerlerin tutulduğu yer ortaktır.', x.data_ptr()==y.data_ptr())
with torch.no_grad():
    y.add_(10)
step('Yerinde ekleme sonrası','Birinci satır x, ikinci y. Paylaşım varsa ikisi de değişir.', [x.tolist(),y.tolist()])
""",'Türev ilişkisi ve bellek ilişkisi ayrı sorulardır. İkisini de test et.','Gerçek forward-backward arasında in-place mutasyon sürüm sayacı hatası oluşturabilir. Burada yalnız izolasyon davranışı gösteriliyor.')

t('3.5','Kayan pencereler hangi hücreleri paylaşır?','7 elemanlık bir diziyi unfold ile pencereliyorum. Pencerenin genişliğini ve adımını değiştirerek hem çıktı hem kapsama sayısını gösteriyorum.',
[p('size',[2,3,4],'Bir penceredeki eleman sayısı, Tensor.unfold dim=0 için size.'),p('step_size',[1,2,3],'Ardışık pencere başlangıçları arası mesafe. Python step işleviyle karışmaması için step_size adlı değişken.')],"""
import torch
x=torch.arange(7)
y=x.unfold(0,size,step_size)
step('Pencere başlangıçları','Başlangıç en çok length−size olabilir.',list(range(0,7-size+1,step_size)))
step('Görünen pencereler','Her satır aynı storage üzerindeki bir pencereyi okur.',y.tolist())
counts=torch.bincount(y.flatten(),minlength=7)
step('Kapsama','Birden büyük değerler aynı girdi konumunun birden çok pencerede bulunduğunu gösterir.',counts.tolist())
""",'Slide step < size ise pencereler örtüşür. İşlemi okuma görünümü olarak düşün.','Örtüşen view üzerinde in-place yazma aynı storage hücresine birden çok sonuç yazabilir.')

t('4.1','Dilim mi, indeks listesi mi?','Aynı satırları iki farklı seçimle alıp çıktı shape’ini ve bir hücreye yazmanın kaynağı etkileyip etkilemediğini test ediyorum.',
[p('yontem',['slice','list'],'Dilim temel indeksleme ve view, liste gelişmiş indeksleme ve yeni tensör üretir.'),p('baslangic',[0,1,2],'İlk alınan satır numarası. İki ardışık satır seçiyoruz.')],"""
import torch
x=torch.arange(12).reshape(4,3)
y=x[baslangic:baslangic+2,:] if yontem=='slice' else x[[baslangic,baslangic+1],:]
step('Seçim','İki yöntem de bu örnekte aynı mantıksal satırları okur.',y.tolist())
y[0,0]=-99
step('Çıktıya yaz','Seçilen tensor üzerinde ilk hücre güncellendi.',y.tolist())
step('Kaynağı oku','x[baslangic,0] değiştiyse seçilen sonuç kaynakla bağlı.',int(x[baslangic,0]))
""",'Slice stop indeksini içermez. Bir tamsayı indeksi ekseni düşürür, i:i+1 korur.','x[[indeksler]] sonradan değiştirildiğinde kaynak güncellenmez. x[[indeksler]]=değer ise ayrı bir indeksli atamadır.')

t('4.2','Eleman silmek ile maskelemek','Bir tabloyu eşikle karşılaştırıp nonzero koordinatlarını ve masked_fill sonrasındaki iki boyutlu düzeni birlikte inceliyorum.',
[p('esik',[2,4,6],'Tutulan değerler x>=eşik koşulunu sağlar.'),p('dolgu',[-1,0],'False konumlara yazılan değer. masked_fill True konumuna yazdığı için ~mask verilir.')],"""
import torch
x=torch.tensor([[1,4,2],[6,2,5]])
mask=x>=esik
step('Bool maske','Koşul her hücre için ayrı hesaplandı.',mask.tolist())
step('Koordinatlar','nonzero(as_tuple=False) her True konumu (satır,sütun) olarak döndürür.',torch.nonzero(mask,as_tuple=False).tolist())
step('Şekli koru','~mask dolgu uygulanacak konumları seçer.',x.masked_fill(~mask,dolgu).tolist())
step('Değerleri topla','x[mask] seçilen hücreleri bir vektörde döndürür.',x[mask].tolist())
""",'Maske için True anlamını isimle belirt. Shape koruyacaksan masked_fill veya where uygundur.','masked_fill maskesi yazılacak konumları seçer. Tutulacak konum maskesini doğrudan vermek ters etki yaratır.')

t('4.3','Aynı indeks iki kez gelince ne olur?','İki satırdan farklı sütunlar seçiyorum. Sonra seçilen değerleri scatter_add ile aynı koordinatlara geri topluyorum.',
[p('indeks',[('Farklı sütunlar',[[2,0],[1,2]]),('Tekrarlı sütunlar',[[1,1],[0,0]]),('Karışık',[[0,2],[2,2]])],'index shape’i [2,2] ve dtype long. Her satırdaki sayılar sütun adresleridir.')],"""
import torch
x=torch.tensor([[10,20,30],[40,50,60]])
idx=torch.tensor(indeks,dtype=torch.long)
step('İndeks matrisi','Satır sabit, her hücre sütun numarasını okur.',idx.tolist())
y=torch.gather(x,dim=1,index=idx)
step('Gather','y[i,j]=x[i,index[i,j]] eşitliğiyle okunur.',y.tolist())
restored=torch.zeros_like(x).scatter_add(1,idx,y)
step('Scatter add','Aynı hedef sütuna gelen katkılar toplanır.',restored.tolist())
""",'Gather okuma, scatter_add hedefte toplayarak yazma işlemidir. dim hangi eksendeki indeksi verdiğini belirtir.','Tekrar eden hedeflerle scatter yerine doğru reduction seç. scatter_add kaynak değerleri toplar.')

t('4.4','Mesajları satırlara topla','Dört iki boyutlu mesajı üç hedefe yönlendiriyorum. index_add ve mean reduction arasındaki farkı özellikle tekrarlı hedefte okuyorum.',
[p('hedef',[('Tekrarlı', [0,2,2,0]),('Tümü aynı',[1,1,1,1]),('Dağınık',[0,1,2,2])],'Her mesajın hedef satırı.'),p('reduce',['sum','mean'],'Toplam toplam katkıyı, mean gelen mesaj başına ortalamayı verir.')],"""
import torch
src=torch.tensor([[2.,4.],[6.,2.],[0.,8.],[4.,6.]])
dst=torch.tensor(hedef)
step('Mesaj ve adres','Her satır [hedef, özellik 0, özellik 1].',torch.cat((dst[:,None],src),dim=1).tolist())
total=torch.zeros(3,2).index_add(0,dst,src)
counts=torch.bincount(dst,minlength=3)
step('Gelen adet','Tekrar eden indeksler aynı satıra katkı verir.',counts.tolist())
y=total if reduce=='sum' else total/counts.clamp_min(1)[:,None]
step('Toplama sonucu','Mean için derece sıfırsa payda 1 seçiliyor, boş satır sıfır kalıyor.',y.tolist())
""",'index_add seçilen eksendeki tüm özellik satırlarını taşır. scatter_reduce indeksli ve esnek reduction yapar.','Ortalama için hedef başına derece gerekir. include_self=True ile başlangıç sıfırları da mean paydasına girebilir.')

t('4.5','Yeni eksen, tekrar ve padding arasındaki fark','Önce iki vektörü cat veya stack ile birleştiriyorum. Sonra son eksenin iki yanına ayrı padding ekleyip shape değişimini takip ediyorum.',
[p('yontem',['cat','stack'],'cat mevcut eksende uzatır. stack yeni eksen ekler.'),p('sol',[0,1,2],'F.pad(z, (sol, sağ)) son eksende sol dolguyu belirler. Sağ dolgu burada 1.')],"""
import torch
from torch.nn.functional import pad
a,b=torch.tensor([1,2,3]),torch.tensor([4,5,6])
z=torch.cat((a,b),dim=0) if yontem=='cat' else torch.stack((a,b),dim=0)
step('Birleştir','İki giriş de üç elemanlı. Sonuç rank ve içerik burada görünür.',z.tolist())
y=pad(z,(sol,1),value=-1)
step('Eksen sonlarına dolgu','(sol,sağ) son ekseni büyütür, batch ekseni etkilenmez.',y.tolist())
step('Yeni şekil','Her dolgu değeri eleman sayısını değiştirir.',list(y.shape))
""",'split boyut veya bölme listesi, chunk parça sayısı alır. expand size-1 ekseni stride=0 ile görünür büyütür; repeat gerçek tekrar üretir.','Padding tuple son eksenden başlar. stack ile cat’in şekilleri eşdeğer varsayılmamalı.')

t('5.1','Singleton eksenler nasıl eşleşiyor?','2×3 matrise satır bazlı veya sütun bazlı ofset ekliyorum. Hangi hücrelerin aynı ofseti tekrar kullandığına bakıyorum.',
[p('yon',['sütun','satır'],'Sütun ofseti [1,3], satır ofseti [2,1]. Sağdan hizalanan eksenlerde 1 genişler.'),p('k',[1,10,100],'Ofsetlerin ölçeği. Hangi eksenin hangi değeri taşıdığını görmeyi kolaylaştırır.')],"""
import torch
a=torch.tensor([[1,2,3],[4,5,6]])
b=torch.tensor([[1,2,3]])*k if yon=='sütun' else torch.tensor([[1],[2]])*k
step('Girdi şekilleri','a ve b boyutlarını sağdan hizala.',[list(a.shape),list(b.shape)])
wide=b.expand_as(a)
step('Sanal genişletme','Stride 0 olan eksende aynı kaynak değeri tekrar okunur.',wide.tolist())
step('Topla','Sonuç her elemanın kendi ofsetiyle toplamı.',(a+wide).tolist())
""",'İki eksen ya eşit olmalı ya da biri 1 olmalı. Eklenecek ekseni unsqueeze ile açık yerleştir.','expand yeni bellek ayırmaz. Ortak storage konumlarına dolaylı yazma yapma.')

t('5.2','Bir matrisi hangi yönde özetliyorsun?','Üç ölçüm ve iki özellik içeren matriste toplam, varyans ve en büyük elemanın indeksini aynı axis ile okuyorum.',
[p('dim',[0,1],'0 ölçümleri birleştirip özellikleri bırakır. 1 özellikleri birleştirip ölçümleri bırakır.'),p('correction',[0,1],'Varyans normalizasyonu N−correction. varsayılan torch.var için correction=1.')],"""
import torch
x=torch.tensor([[1.,8.],[3.,4.],[5.,6.]])
step('Toplam','keepdim=True indirgenen ekseni uzunluk 1 ile saklar.',x.sum(dim,keepdim=True).tolist())
step('Varyans','Kare sapmaların toplamı N−correction ile bölünür.',[round(v,4) for v in x.var(dim,correction=correction).tolist()])
step('Argmax','Değer değil, seçilen eksen içindeki indeks döner.',x.argmax(dim).tolist())
""",'amax değer, argmax indeks verir. İndirgeme sonrası broadcast için keepdim yararlı olabilir.','Tek elemanlı eksende correction=1 ile varyans tanımsız olabilir. Veri boyutunu önce kontrol et.')

t('5.3','Matris çarpımında çarpılan ve toplanan terimler','İki matrisin bir hücresini elle hesaplıyor, sonra aynı sonucu matmul ile kontrol ediyorum.',
[p('satir',[0,1],'A içinden kullanılacak satır indeksi.'),p('sutun',[0,1],'B içinden kullanılacak sütun indeksi.')],"""
import torch
a=torch.tensor([[1,2,3],[0,4,5]])
b=torch.tensor([[2,1],[1,0],[3,2]])
step('Seçilen vektörler','A satırı ve B sütunu. İç eksen uzunluğu 3.',[a[satir].tolist(),b[:,sutun].tolist()])
products=a[satir]*b[:,sutun]
step('Nokta çarpımı terimleri','Eşleşen iç indeksler eleman bazında çarpılır.',products.tolist())
step('Hücre sonucu','Toplam seçilen hücreyi verir.',int(products.sum()))
step('Tüm çıktı','(2×3) @ (3×2) → 2×2.',(a@b).tolist())
""",'dot 1B vektörlerde skaler, outer iki vektörden matris, mm yalnız 2B, bmm yalnız eşleşen batch’li 3B kullanır.','A*B eleman bazında işler. @ son iki eksende lineer cebir çarpımı yapar.')

t('5.4','einsum’da hangi harfler toplanıyor?','Bir matris üzerinde iki eşitlik kullanıyorum. Aynı i ve j etiketlerinin çıktı ifadesinde kalıp kalmaması sonucu değiştiriyor.',
[p('denklem',['ij->i','ij->j','ij,ij->'],'Çıktı tarafında görünmeyen harfler toplanır. Son seçenek eleman karelerinin toplamı için iki operand alır.')],"""
import torch
x=torch.tensor([[1,2,3],[4,5,6]])
step('Etiketli girdi','i iki satırı, j üç sütunu indisler.',x.tolist())
if denklem=='ij,ij->':
    y=torch.einsum(denklem,x,x)
    detail='Her i,j için x[i,j] × x[i,j], sonra bütün i,j üzerinde toplam.'
else:
    y=torch.einsum(denklem,x)
    detail='Okun sağında kalan etiket çıktı eksenidir, diğeri üzerinde toplam alınır.'
step('Kontraksiyon',detail,y.tolist())
step('Çıktı şekli','Boş boyut listesi skaler sonucu belirtir.',list(y.shape))
""",'Einsum, ismini verdiğin eksenlerle çarpma ve indirgeme yapar. rearrange yeniden düzenler, toplam almaz.','Çıktı etiketlerinin sırasını belirt. Eşleşen etiket uzunlukları uyumlu olmalı.')

t('5.5','Ax=b çözümü ve kalan hatayı denetle','İki doğrusal denklemi bir matriste yazıp x’i çözüyorum. Sonra Ax−b kalanı ile çözümü denetleyip koşullanmayı karşılaştırıyorum.',
[p('eps',[1.0,0.1,0.01],'İki denklem arasındaki bağımsızlığı ayarlayan küçük sayı. eps küçüldükçe matris tekilliğe yaklaşır.'),p('fark',[0.0,0.05],'İkinci b bileşenine eklenen ölçüm hatası.')],"""
import torch
A=torch.tensor([[1.,1.],[1.,1.+eps]],dtype=torch.double)
b=torch.tensor([2.,2.+eps+fark],dtype=torch.double)
step('Katsayı matrisi','Satırlar iki denklemin katsayılarını tutar.',A.tolist())
x=torch.linalg.solve(A,b)
step('Çözüm','solve(A,b) doğrudan x’i bulur, ters matrisi açıkça kurmaz.',[round(v,6) for v in x.tolist()])
step('Kontrol','Küçük kalan hata denklemin sağlandığını, yüksek koşul sayısı gürültü hassasiyetini gösterir.',{'residual_l2':round(float((A@x-b).norm()),10),'condition':round(float(torch.linalg.cond(A)),2)})
""",'A koşulsuz görünse bile küçük veri gürültüsü x’i değiştirebilir. SVD singular değerlerden koşul sayısını açıklar.','A tekilse solve başarısız olur. Eksik/fazla denklemli sistemlerde lstsq gibi uygun sözleşme seç.')

t('6.1','Aynı büyüklük farklı dtype’larda nasıl saklanır?','Bir sayıyı float tipine dönüştürüyor, sayının sonlu olup olmadığını ve bir eklemenin temsilde görünüp görünmediğini okuyorum.',
[p('dtype_name',['float16','bfloat16','float32'],'finfo seçilen türün max ve eps sınırlarını verir.'),p('value',[100.0,10000.0,100000.0],'Dönüşümün sınanacağı gerçek sayı.')],"""
import torch
dtype=getattr(torch,dtype_name)
limits=torch.finfo(dtype)
step('Dtype sınırları','max en büyük sonlu sayı, eps 1 çevresindeki temsil çözünürlüğü.',{'max':limits.max,'eps':limits.eps})
x=torch.tensor(value,dtype=dtype)
step('Saklanan değer','Dönüşüm yuvarlama veya overflow nedeniyle kaynak değerden farklı olabilir.',float(x) if torch.isfinite(x) else '∞')
z=x+1
step('Bir artırmayı dene','x+1 aynı saklanan değere yuvarlanabilir. Sonlu olmayan değerde fark anlamlı değil.',float(z-x) if torch.isfinite(z) else 'sonlu değil')
""",'Dinamik aralık ile mantissa hassasiyeti farklı özelliklerdir. BF16 geniş aralık ama daha az kesir biti sunar.','NaN ve infinity’yi loglamadan önce isfinite kontrol et. Dtype yükseltme önceki yuvarlamayı geri getirmez.')

t('6.2','Softmax maksimumu neden çıkarır?','Aynı skor aralıklarını koruyup tüm logitleri kaydırıyorum. Kararsız üs alma ile güvenli olasılık hesabını yan yana okuyorum.',
[p('offset',[0,50,1000],'Her logite eklenen ortak sabit. Göreli farkları korur.'),p('temperature',[0.5,1.0,2.0],'Pozitif sıcaklık. Logitleri böler, olasılıkların ne kadar sivri olduğunu değiştirir.')],"""
import torch
x=(torch.tensor([1.,2.,4.])+offset)/temperature
step('Ölçekli logits','Ortak offset göreli farkları korur. Temperature bu farkları ölçekler.',x.tolist())
raw=x.exp()
step('Naif exp','Float32 sınırı aşılırsa exp(x) sonlu olmayabilir.',[round(float(v),5) if torch.isfinite(v) else '∞' for v in raw])
z=x-x.max()
step('Stabil üsler','Maksimum çıkarılır, tüm üs girdileri ≤0 olur.',z.exp().tolist())
step('Olasılıklar','Stabil üsleri toplamlarına böl. log_softmax için x−logsumexp(x) kullanılır.',x.softmax(dim=0).tolist())
""",'x−max(x) ortak bir üs çarpanını normalizasyonda götürür. Temperature göreli farkları gerçekten değiştirir.','Softmax ekseni sınıf veya key ekseni olmalı. Tamamı maskeli −inf satırı ayrı ele al.')

t('6.3','Üst sıralar ile yüzdelik dilim farklı sorular','Aynı ölçümlerde top-k sırası ve quantile sınırını hesaplıyorum. Eşit değerlere geldiğimizde değer ile indeks sözleşmesini ayırıyorum.',
[p('k',[1,2,4],'topk için seçilen eleman sayısı.'),p('q',[0.25,0.5,0.9],'quantile için [0,1] oranı. Varsayılan lineer ara değer kuralı.')],"""
import torch
x=torch.tensor([2.,7.,2.,9.,5.])
step('Ölçümler','İndeks sırası giriş sırasıdır.',x.tolist())
values,indices=torch.topk(x,k,largest=True,sorted=True)
step('Üst elemanlar','Her satır [değer, orijinal indeks]. Eşit değerlerin sırası sabit olmayabilir.',list(zip(values.tolist(),indices.tolist())))
step('Quantile','Sıralı dizide q×(N−1) konumuna lineer enterpolasyon.',round(torch.quantile(x,q).item(),4))
step('Histogram','[0,10] aralığında 5 eşit bin. Her sayı bir aralığın sayımıdır.',torch.histogram(x,bins=5,range=(0,10)).hist.tolist())
""",'topk tam sıralamanın yalnız bir ucunu verir. Quantile bir eşik veya dağılım özeti verir.','Kayan noktalı histogram bin sınırlarını ve son sağ ucun dahil edilmesini belgele.')

t('6.4','Normal örneğini gürültü ve parametrelere ayır','Aynı ε örnekleri üzerinden konum ve ölçeği değiştiriyorum. Sonra bu örneğin ortalamaya göre gradyanının neden bir olduğunu gösteriyorum.',
[p('loc',[0.0,2.0,-2.0],'Normal(loc, scale): konum, örneklerin merkezini kaydırır.'),p('scale',[0.5,1.0,2.0],'Pozitif standart sapma, ε etkisini büyütür veya küçültür.')],"""
import torch
from torch.distributions import Normal
mu=torch.tensor(loc,requires_grad=True)
epsilon=torch.tensor([-1.,0.,1.])
step('Sabit gürültü','ε standart normalden geliyor varsaydığımız üç karşılaştırma noktası.',epsilon.tolist())
x=mu+scale*epsilon
step('Yeniden parametreleştir','x=loc+scale×ε. Normal.rsample bu türevli yapıyı kullanır.',x.tolist())
d=Normal(mu,torch.tensor(scale))
step('Log yoğunluk','log_prob(x), seçilen örneğe ilişkin yoğunluğu ölçer.',[round(v,4) for v in d.log_prob(x).tolist()])
x.sum().backward()
step('Gradyan','Üç örnek için dx/dloc=1 olduğu için toplam türev 3.',float(mu.grad))
""",'rsample gürültüye bağlı örneği türevlenebilir kurar. Independent ile batch eksenlerinin bir kısmı event eksenine çevrilir.','Normal scale pozitif olmalı. sample ile rsample aynı gradient sözleşmesine sahip değildir.')

n('6.5','Monte Carlo noktalarını parçalı işle','Kare içindeki noktaların birim çember içine düşüp düşmediğini sayıyorum. Parça boyutunu değiştirip aynı tahmini daha küçük ara tensörlerle elde ediyorum.',
[p('chunk',[2,4,8],'Bir defada işlenecek nokta sayısı. Son parça daha kısa olabilir.'),p('n_points',[8,16,32],'Tüm deneyin toplam örnek sayısı, aynı seed ile üretilir.')],"""
import numpy as np
rng=np.random.default_rng(6)
x=rng.uniform(-1,1,(n_points,2))
hits=[]
for at in range(0,n_points,chunk):
    batch=x[at:at+chunk]
    hits.append(int(((batch*batch).sum(axis=1)<=1).sum()))
step('Bir parça','İlk parça için x²+y² değerleri.',((x[:chunk]*x[:chunk]).sum(axis=1)).round(4).tolist())
step('İsabet sayıları','Her parçada x²+y² ≤ 1 koşulunu sağlayan noktalar sayıldı.',hits)
step('Pi tahmini','4 × toplam isabet / toplam nokta. Parça ortalamalarını eşit ağırlıkla birleştirme.',4*sum(hits)/n_points)
""",'Chunking veri üretiminden ayrı tasarlanmalı. Burada örnekler önce sabitleniyor, hesap parçası değişiyor.','Vektörizasyon döngü sayısını azaltırken geçici N×M tensör üretebilir; peak belleği ayrıca değerlendir.')
