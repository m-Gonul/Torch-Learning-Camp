t('13.1','İndeksle açılan veri ve dolaşılan akış','Beş kaydı hem Map-style Dataset hem de IterableDataset ile temsil ediyorum. Map rastgele satır seçiyor, iterable baştan sıralı ilerliyor.',
[p('index',[0,2,4],'Map dataset’in __getitem__ indeksi.'),p('take',[1,3],'Akıştan alınacak ilk öğe sayısı.')],"""
from itertools import islice
from torch.utils.data import Dataset,IterableDataset
class Table(Dataset):
    def __len__(self): return 5
    def __getitem__(self,i): return (i, i*i)
class Stream(IterableDataset):
    def __iter__(self):
        for i in range(5): yield (i,i*i)
step('Map okuma', 'Satır adresini verince yalnız ilgili kayıt okunabilir.', Table()[index])
step('Stream okuma', 'Iterator baştan sırayla öğe sunar.', list(islice(Stream(),take)))
step('Boyut seçimi', 'Map tipi örnek sayısını __len__ ile açıklar.',len(Table()))
""",'Sampler indeks istiyorsa map tipi uygun. Akış kendi sırasını üretmeli ve çok worker ile shard edilmelidir.','Map __getitem__ örneğini batch saymak veya iterable veriye map sampler vermek iki veri sözleşmesini karıştırır.')
reading('13.1',"""
    Map biçimi bir adres sözleşmesidir
    __getitem__(2) döndüğünde x=2 ve y=4 içeren üçüncü kaydı okursun. Bir dosya yolunu örnek adresi olarak saklayıp görüntüyü yalnız __getitem__ çağrısında açabilirsin. __len__ tüm örnek sayısını verir ve sampler’ın geçerli aralığı belirlemesine yardımcı olur. return alanlarının anahtarlarını, shape ve dtype’ını tutarlı kur.
---
    Akışın yeniden başlayabilmesi
    __iter__ içinde yeni bir iterator kurarsan sonraki epoch bağımsız başlayabilir. Generator nesnesini __init__ sırasında bir kez yaratıp sonra hep onu dönersen ikinci epoch boş kalabilir. Uzak veya sonsuz akışta dataset boyutu bilinmeyebilir; bu durumda eğitim döngüsünde adım bütçesini açık ver.
""")

t('13.2','Alt küme indeksleri hangi veri setine ait?','İki TensorDataset’i birleştiriyorum. Sonra permütasyonla train/validation indeksleri üretip seçilen örneğin gerçek kimliğini doğruluyorum.',
[p('train_size',[2,3,4],'Random split için ilk parçanın örnek sayısı.'),p('seed',[7,19],'Yerel generator seed’i. Parçaların sırasını etkiler.')],"""
import torch
from torch.utils.data import TensorDataset,ConcatDataset,random_split
left=TensorDataset(torch.tensor([10,11,12]))
right=TensorDataset(torch.tensor([20,21,22]))
all_data=ConcatDataset((left,right))
step('Global indeksler','İlk 3 indeks left, son 3 right dataset içindir.',[int(all_data[i][0]) for i in range(len(all_data))])
train,valid=random_split(all_data,[train_size,6-train_size],generator=torch.Generator().manual_seed(seed))
step('Subset adresleri','Train ve validation aynı kaynakta ayrık adresler seçiyor.',[train.indices,valid.indices])
step('Validation kayıtları','Subset yerel indeksini kaynak indeksine çevirir.',[int(valid[i][0]) for i in range(len(valid))])
""",'TensorDataset tensörleri ilk boyutta birlikte indeksler. ConcatDataset satırları peş peşe dizer.','Aynı hastaya, kullanıcıya veya oturuma ait kayıtlar varsa tek tek random_split sızıntı yaratabilir.')
reading('13.2',"""
    İki tür indeksin görevi
    ConcatDataset birleşiminde global 4, ilk bölüm 3 örnek olduğundan sağ dataset’in yerel 1’idir. Subset ise lokal k’yı indices[k] üzerinden bu global adrese çevirir. Toplam sıra değişince saklanmış indekslerin anlamı da değişir. Split artefact’inde dataset sürümü ve örnek kimliklerini kaydet.
---
    random_split nasıl kullanılmalı?
    random_split(dataset,lengths,generator=...) toplamı veri boyutuna eşit tam adetler veya toplamı 1 olan oranlar kabul eder. Oran kullanırken yuvarlama ve artan örneklerin dağıtımı gerçek adetleri etkiler. Transform’ları split’e göre ayırırken tek paylaşılan dataset nesnesinin transform alanını yerinde değiştirme; her bölüme kendi sarmalayıcısını kur.
""")

walk('13.3','Görüntü ve maskeye aynı flip’i uygula','İki satırlı bir resim ve sınıf maskesi üzerinde flip kararını bir kez alıyorum. Görüntüdeki sayısal ölçeklemeyi maskeden ayrı tutuyorum.',
[p('flip',[False,True],'Ortak yatay çevirme kararı, her satırı ters çevirir.'),p('scale',[1,255],'Görüntü yoğunluğuna uygulanan pozitif bölen. 255 byte pikseli [0,1] aralığına taşır.')],"""
image=[[5,100,200],[10,110,210]]
mask=[[0,0,1],[0,1,1]]
step('Ortada aynı geometri', 'İlk matris görüntü, ikinci maske.', [image,mask])
if flip:
    image=[row[::-1] for row in image]
    mask=[row[::-1] for row in mask]
step('Maskenin yeni konumu','Sınıf kodları yer değiştirir; değerler tam sayı kalır.',mask)
step('Görüntü ölçeği','Geometriden sonra yalnız görüntü sayısallaştırılır.',[[round(v/scale,4) for v in row] for row in image])
""",'Compose dönüşümleri sırayla çalıştırır. v2 görüntü ve maskeyi türlerine göre birlikte destekler.','Rastgele flip’i görüntü ve maske için ayrı çekmek etiket hizasını bozar.')
reading('13.3',"""
    Train ve validation’a aynı sözleşmeyi kur
    Training’de rastgele crop, flip ve renk oynaması olabilir. Validation için sabit çözünürlük ve aynı normalization parametreleri kullan. TorchVision v2 ToImage, girdiyi görüntü tipine taşır. ToDtype(torch.float32, scale=True) görüntü için uint8 yoğunlukları float ölçekle dönüştürür. Sınıf id içeren maske etiketlerini aynı şekilde 255’e bölme.
---
    Görsel dönüşümden sonra örnek kontrol
    İlk satırdaki sağ uç sınıf 1 ise yatay flip sonrasında sol uç 1 olmalı. Crop veya resize uygularsan maskede nearest ile sınıf değerlerini koru. Bbox ve maskelerin tiplerini doğru ilet ki rastgele geometrik parametreler paylaşılabilsin. Normalizasyon ortalama/std tahminini yalnız train üzerinden çıkar.
""")

walk('13.4','Aynı kaydı kaç defa gerçekten yüklüyorsun?','Ham okuma fonksiyonunu cache’leyip tekrar eden erişimleri sayıyorum. Küçük cache ile erişim sırasının cache hit oranını nasıl etkilediğini görüyoruz.',
[p('capacity',[0,1,3],'lru_cache(maxsize=…) en fazla bu kadar son kullanılan öğeyi tutar.'),p('order',[('Ardışık tekrar',[1,1,2,2,1]),('Dönüşümlü',[1,2,3,1,2])],'İşleme hattının örnek erişim sırası.')],"""
from functools import lru_cache
reads=[]
@lru_cache(maxsize=capacity)
def load(i):
    reads.append(i)
    return (i, i*i)
step('Erişim planı','Her sayı bir ham kayıt kimliği.',order)
result=[load(i) for i in order]
step('Gerçek okumalar','Cache’e denk gelmeyen kayıtlar load gövdesine girer.',reads)
step('Cache ölçümü','hits, misses ve currsize, tekrar davranışını açıklar.',load.cache_info()._asdict())
""",'Ham, deterministik dönüşüm cache’e daha uygun. Veri sürümü anahtarın bir parçası olmalı.','Cache’lenen mutable nesneye augment sırasında yazmak tekrar okunan ham örneği bozabilir.')
reading('13.4',"""
    Doğrulama, yavaş okumadan önce başlar
    Manifest’te id, yol, split ve beklenen shape alanlarını kontrol et. Dosyanın varlığını, bozuk decode’ları, sınıf aralığını ve duplicate id’leri ayrı raporla. Bir doğrulama örneğinin doğru görünmesi tüm veri kümesinin sağlam olduğunu kanıtlamaz. Hata veren örnekleri ayrı say ve işleme politikasını yaz.
---
    Cache’i deterministik noktaya yerleştir
    maxsize=1 ve [1,2,1] erişiminde ikinci kayıt birinciyi dışarı atar, son 1 yeniden okunur. `cache_info()` bu maliyeti görünür yapar. Worker süreçlerinin belleği ve cache’i genellikle ayrıdır. Rastgele crop sonucunu cache’lersen aynı örnek her epoch’ta sabit crop’a dönüşebilir.
""")

walk('13.5','Bir veri sızıntısını sayılarla yakala','Aynı kişiye ait ikişer kayıt var. Satır ve grup bazlı iki ayrımı karşılaştırıp örtüşen kişi kimliklerini ve normalization ortalamasını çıkarıyorum.',
[p('split',['row','group'],'row satırları ayırır, group aynı kişiyi tek bölüme koyar.'),p('fit',['train','all'],'Ortalamanın hangi veriden öğrenildiği.')],"""
rows=[('a',1),('a',3),('b',5),('b',7),('c',20),('c',22)]
train=rows[::2] if split=='row' else rows[:4]
valid=rows[1::2] if split=='row' else rows[4:]
step('Kişi örtüşmesi','Train ve validation kimlik kümelerinin kesişimi.',sorted({i for i,_ in train}&{i for i,_ in valid}))
ref=train if fit=='train' else rows
mean=sum(x for _,x in ref)/len(ref)
step('Fit edilmiş ortalama','all seçeneği validation değerlerini de istatistiğe katar.',mean)
step('Validation dönüşümü','Bu bölüm yeniden fit olmadan aynı ortalamayı çıkarmalı.',[v-mean for _,v in valid])
""",'Split önce gelir. Normalization, vocabulary, feature selection ve benzeri öğrenilen ön işlemler eğitimden fit edilir.','Aynı kişinin dosya adları farklı olsa da korelasyon devam eder. Grubu gerçek kaynak kimliğiyle tanımla.')
reading('13.5',"""
    Birim seçimi modelin genelleme sorusudur
    Yeni kişide çalışacak model için kişi bazlı split, ileri zaman için kronolojik split gerekir. Random split yalnız bağımsız ve aynı dağılımdan varsayılan kayıtlar için iyi bir başlangıçtır. Görüntünün yakın kopyaları veya kesilmiş parçaları aynı grupta kalabilir. Train ile validation grup kesişimi boş olmalıdır.
---
    Dağılım kaymasını rapora dahil et
    Örnekte c’nin özellikleri 20 ve 22, training ortalamasından uzak. Bu farkı otomatik normalization ile gizlemek yerine eksen başına train/validation istatistiklerini raporla. Test istatistiğine göre eşik ayarlamak testi seçim sürecine dahil eder. Kullanacağın eşiği validation’da belirle ve test protokolünü sabitle.
""")

t('14.1','Sampler indeks ne zaman batch olur?','Yedi örneğin sırasını belirli tutup BatchSampler ile grupluyorum. Son eksik batch’in tutulması veya düşürülmesinin gözlem sayısına etkisini görüyoruz.',
[p('batch_size',[2,3,4],'BatchSampler bir gruba en fazla bu sayıda indeks koyar.'),p('drop_last',[False,True],'Son küçük grubu düşürme kararı.')],"""
from torch.utils.data import BatchSampler,SequentialSampler
source=list(range(7))
step('Sampler sırası','SequentialSampler 0 ile 6 arasını sırayla verir.',list(SequentialSampler(source)))
groups=list(BatchSampler(SequentialSampler(source),batch_size,drop_last))
step('Batch indeksleri','BatchSampler indeksleri gruplar. Örnekleri buraya yüklemez.',groups)
step('Gerçek iş yükü','Group count ve tüketilen örnek sayısı.',[len(groups),sum(map(len,groups))])
""",'Sampler örnek adresini, batch_sampler adres gruplarını üretir. DataLoader örnekleri okuyup collate eder.','WeightedRandomSampler ağırlıklarını sınıf başına değil örnek başına bekler; replacement=True tekrar seçebilir.')
reading('14.1',"""
    Batch sayısını elle çıkar
    N=7 ve B=3 olunca [[0,1,2],[3,4,5],[6]]. drop_last=False üç güncelleme, True iki güncelleme planlar. II. durumda örnek 6 o epoch’ta kullanılmaz. Training’de sabit boy gerekebilir, validation’da son batch’i düşürmek metrik örnek kapsamını azaltır.
---
    Ayarları aynı katmana ver
    DataLoader(batch_sampler=…) özel grup listesi alır; batch_size, shuffle, sampler ve drop_last aynı anda ayrı verilmemelidir. `WeightedRandomSampler(weights,num_samples,replacement,generator)` dağılımı ve epoch başına çekiş sayısını seçer. Sampling ağırlığı modelin loss ağırlığına eşit değildir; biri hangi örneklerin okunduğunu, diğeri ne kadar gradient verdiğini değiştirir.
""")

t('14.2','Düzensiz dizileri pad ederek batch yap','Uzunlukları 3, 1 ve 2 olan üç diziyi pad_sequence ile ortak boyuta getiriyorum. Hangi konumların gerçek token olduğunu uzunluktan çıkarıyorum.',
[p('pad',[0,-1,99],'padding_value, eksik zaman hücrelerini doldurur.'),p('batch_first',[True,False],'True çıktı [B,T], False [T,B]. Maskenin yerleşimi de aynı olmalı.')],"""
import torch
from torch.nn.utils.rnn import pad_sequence
seq=[torch.tensor([3,4,5]),torch.tensor([8]),torch.tensor([6,7])]
lengths=torch.tensor([len(item) for item in seq])
step('Örnek uzunlukları','Her örneğin gerçek token adedi.',lengths.tolist())
batch=pad_sequence(seq,batch_first=batch_first,padding_value=pad)
step('Ortak batch','Eksik konumlar pad ile doldu.',batch.tolist())
mask=torch.arange(3)[None,:]<lengths[:,None]
step('Geçerli hücreler','Maskeyi uzunlukla üretmek pad şifresini gerçek token’dan ayırır.',(mask if batch_first else mask.T).tolist())
""",'collate_fn tek tek örnekleri bir batch tipine dönüştürür. ids, lengths ve mask döndürmek modeli sadeleştirir.','Pad maskesinde True anlamını API ile uyumlu seç. Loss’un bu hücreleri paydadan çıkardığını test et.')
reading('14.2',"""
    Varsayılan stack’in hata verdiği yeri anla
    [3], [1] ve [2] uzunluğunda tensörler aynı shape’te olmadığından doğrudan torch.stack çalışmaz. pad_sequence listeden maksimum T’yi çıkarır, daha kısa dizileri padding_value ile doldurur. trailing feature boyutları yine aynı olmalı. batch_first=False varsayılan zaman öncelikli düzendir; model girişine göre açıkça ayarla.
---
    collate’in çıkış sözleşmesini yaz
    Örnek tuple(ids,label) olarak geliyorsa collate önce unpack eder, uzunlukları kaydeder, ids’yi pad eder ve label’ları stack eder. Aynı uzunluk maskesini model ve loss aktarımında tut. Sequence length sıfır olabiliyorsa gerçek veri sözleşmesinde yasakla veya ayrı policy belirle.
""")

walk('14.3','Worker sayısı artınca kayıtlar tekrarlanıyor mu?','Dokuz akış kaydını worker’lar arasında stride ile dağıtıyorum. Her worker tüm akışı okursa oluşan tekrarları da aynı seçimde sayıyorum.',
[p('workers',[1,2,3,4],'Akışı paylaşan süreç sayısı. İç işleyişi görmek için burada süreç başlatmadan id’leri hesaplıyoruz.'),p('mode',['shard','tümü'],'shard worker_id’den başlayıp num_workers adım atar.')],"""
indices=list(range(9))
parts=[indices[wid::workers] if mode=='shard' else indices[:] for wid in range(workers)]
step('Worker kayıtları','Her alt liste tek bir worker’ın adresleri.',parts)
flat=[i for row in parts for i in row]
step('Tüketim denetimi','Toplam, benzersiz örnek ve tekrar sayısı.',[len(flat),len(set(flat)),len(flat)-len(set(flat))])
""",'IterableDataset.__iter__ içinde get_worker_info(), id ve num_workers kullanılarak shard seçilebilir.','Map dataset’te sampler zaten adresleri worker’lara verir; ikinci defa shard etmek veri kaybettirebilir.')
reading('14.3',"""
    Neden aynı akış birkaç kez çalışır?
    Worker’lar kendi dataset kopyalarıyla çalışabilir. IterableDataset.__iter__ her zaman baştan tüm kayıtları verirse her işlem aynı adrese ulaşır. Dokuz kayıt / iki worker için id=0 [0,2,4,6,8], id=1 [1,3,5,7] ayrımı tüm veriyi bir kez kapsar. worker_info None ise ana süreçteyiz; tüm akış tek tüketicide kalır.
---
    Worker başlangıcı ve seed
    DataLoader(num_workers=0) ana süreçte, >0 alt süreçlerde okur. worker_init_fn(worker_id) worker başlatıldığında ek kurulum yapabilirsin. NumPy veya Python random kullanıyorsan yerel seed’leri torch.initial_seed veya worker_info.seed’den türet. Spawn ortamında top-level fonksiyon ve main guard önemlidir. persistent_workers süreçleri epoch’lar arasında açık tutar.
""")

walk('14.4','Transfer ile hesap örtüşünce zaman çizelgesi','İki batch için basit bir zaman modeli kuruyorum. Transfer süresi ve hesap süresinin durumuna göre seri ve örtüşen toplamı karşılaştırıyorum.',
[p('transfer',[1,3,7],'Her batch transferinin varsayımsal milisaniyesi.'),p('compute',[2,5],'Her batch hesap süresi. Gerçek benchmark değil, bağımlılık modeli.')],"""
serial=[transfer,transfer+compute,2*transfer+compute,2*(transfer+compute)]
first_done=transfer+compute
second_ready=2*transfer
overlap_end=max(first_done,second_ready)+compute
step('Seri bitişler','T1, C1, T2, C2 bitiş zamanları.',serial)
step('Örtüşen senaryo','İlk hesap bitişi, ikinci transfer bitişi ve ikincinin hesap bitişi.',[first_done,second_ready,overlap_end])
step('Karşılaştırma','Seri süre, örtüşen süre, kazanım.',[serial[-1],overlap_end,serial[-1]-overlap_end])
""",'Pinned memory, non_blocking copy ve bağımsız stream gerekli koşulları sağlarsa transfer ve hesap örtüşebilir.','Yalnız non_blocking=True yazmak GPU üzerinde örtüşme garantisi vermez. Timeline ve senkronizasyonla ölç.')
reading('14.4',"""
    Kuyruk, sabitlenmiş bellek ve asenkronluk
    DataLoader(prefetch_factor=k,num_workers=w) worker başına gelecekteki batch hazırlığını ayarlar. w=0 iken worker prefetch parametresini kullanma. pin_memory=True, CPU tensörlerini GPU aktarımına uygun page-locked belleğe taşımayı dener. `x.to(device,non_blocking=True)` mümkün olan kopyayı host beklemesi azaltacak biçimde başlatır.
---
    Aynı anda hangi işler ilerliyor?
    Transfer 3, compute 5 ise seri 16, ideal overlap 13 ms. İkinci transfer t=6 biter ama hesap birincinin t=8 sonunu bekler. Takip eden t=13 olur. Cihaz stream’i, veri bağımlılıkları ve destek yoksa gerçek program seri yürüyebilir. H2D, dost batch hazırlığı ve compute sürelerini ayrı ölç.
""")

t('14.5','DistributedSampler hangi indeksleri çoğaltabilir?','Yedi kayıt ve iki veya üç rank ile sampler kullanıyorum. Tam bölünmeyen uzunlukta tamamlama ve düşürme farkını görüyoruz.',
[p('replicas',[2,3],'Toplam rank sayısı.'),p('drop_last',[False,True],'Eş rank uzunluğu için kuyruk düşürme veya indeks tekrarı.')],"""
from torch.utils.data.distributed import DistributedSampler
dataset=list(range(7))
parts=[list(DistributedSampler(dataset,num_replicas=replicas,rank=r,shuffle=False,drop_last=drop_last)) for r in range(replicas)]
step('Rank indeksleri','Global sıra rank adımıyla bölünür.',parts)
flat=[i for part in parts for i in part]
step('Kapsama','Benzersiz, toplam ve tekrarlı indeks sayısı.',[len(set(flat)),len(flat),len(flat)-len(set(flat))])
step('Eksik kayıtlar','drop_last=True ise bazı son kayıtlar bu epoch’ta yoktur.',sorted(set(dataset)-set(flat)))
""",'Shuffle açıksa her epoch başında sampler.set_epoch(epoch) çağır.','Evaluation’da sampler padding örnekleri tekrar ettirirse metriği id bazında tekilleştirmeyi planla.')
reading('14.5',"""
    Rank’ların eş uzunluğu
    N=7, replicas=3, drop_last=False için toplam iş 9 indekse çıkar. Başlangıçtan bazı indeksler tekrar edilir. Drop_last=True toplamı 6’ya düşürür. Neden her rank’ın aynı örnek adedine sahip olduğunu anlarsan train step sayısı ve değerlendirme paydası hatalarını ayırabilirsin.
---
    Shuffle ve profil
    `DistributedSampler(dataset,num_replicas,rank,shuffle,seed,drop_last)` bütün süreçlerde ortak seed ve farklı rank ister. `set_epoch(epoch)` shuffle sırasını değiştirir; worker seed mecazıyla karıştırma. DataLoader’dan next beklemesini model forward zamanından ayrı logla. Bellek veya ağ darboğazına göre worker, prefetch ve shard kararını ölçüme göre ver.
""")

t('15.1','İlk eğitim adımını baştan sona izle','Tek ağırlıkla iki sayıyı tahmin ediyorum. Kayıp, gradient ve yeni ağırlığı tek adımda çıkarıp aynı veriyle güncellemesiz gözlem yapıyorum.',
[p('lr',[0.02,0.1,0.3],'SGD öğrenme oranı.'),p('initial',[0.,1.,3.],'Parametrenin ilk değeri.')],"""
import torch
w=torch.nn.Parameter(torch.tensor(initial))
opt=torch.optim.SGD([w],lr=lr)
x=torch.tensor([1.,2.]); y=2*x
opt.zero_grad(set_to_none=True)
pred=w*x
loss=(pred-y).square().mean()
step('Forward ve loss','Önce tahminler, sonra örnek ortalaması MSE.',{'pred':pred.tolist(),'loss':loss.item()})
loss.backward()
step('Backward','Mean MSE türevi w.grad üzerinde birikir.',w.grad.item())
opt.step()
with torch.no_grad(): after=((w*x-y).square().mean()).item()
step('Step sonrası kontrol','Ağırlık ve yalnızca gözlenen sonraki kayıp.',[w.item(),after])
""",'Training güncellemesi ile validation ölçümünü ayrı fonksiyonlara koy.','Loss.item logging içindir. Python sayısına çevrilen değer üzerinde backward olmaz.')
reading('15.1',"""
    Hesabı bağımlılık sırasıyla çalıştır
    w=0, x=[1,2], y=[2,4]. Tahmin [0,0], hata [−2,−4], MSE=(4+16)/2=10. ∂L/∂w=(2×−2×1 + 2×−4×2)/2=−10. lr=0,1 ile w 1 olur ve yeni MSE 2,5’e düşer. Bu iki kayıp iki farklı parametre anına aittir.
---
    Döngüye uyarlarken
    zero_grad birikimi başlatır, model(x) prediction’sı üretir, loss beklenen input shape ve dtype ile hesaplanır, backward gradient’i yazar, step parametreyi değiştirir. Validation’da sizce ideal yeni ağırlık kullanılır ama optimizer çağrılmaz. Model modu, device transfer, ağırlıklı epoch ortalaması ve doğru split bu iskeleti gerçek deneye taşır.
""")

t('15.2','Train modu ile grad kaydını dört kombinasyonda dene','Dropout’u eğitim ve eval modunda çalıştırıp grad kaydını bağımsız açıp kapıyorum. Değer değişimi ve graf bayrağı ayrı ayrı görünüyor.',
[p('training',[True,False],'Dropout training bayrağı.'),p('record',[True,False],'torch.set_grad_enabled ile autograd kaydı.')],"""
import torch
torch.manual_seed(17)
layer=torch.nn.Dropout(.5)
layer.train(training)
x=torch.ones(8,requires_grad=True)
with torch.set_grad_enabled(record):
    y=layer(x)*2
step('Ayarlanan modlar','İlki layer.training, ikincisi grad kayıt seçimi.',[layer.training,record])
step('Çıktı değerleri','Train modunda dropout 0 ve ölçekli değerler verebilir.',y.tolist())
step('Graf durumu','requires_grad yalnız ikinci ayar ve girdi grafına bağlıdır.',y.requires_grad)
""",'Train/eval katman davranışını, no_grad veya set_grad_enabled grafı kontrol eder.','Örnek sayıları farklı batch accuracy değerlerini eşit ağırlıkla ortalama; doğru/toplam sayısını kullan.')
reading('15.2',"""
    Dört durumun anlamı
    Train+grad normal eğitim. Eval+grad, değerlendirme davranışı altında örneğin input gradient’i gerektiğinde işe yarar. Train+no_grad bir forward ölçümü olabilir ama BatchNorm running istatistiğini güncelleyebilir. Eval+no_grad klasik validation’dır. `model.train(False)` ile `model.eval()` aynı mode dönüşümünü sağlar.
---
    Metrik sayacını örnek ağırlıklı tut
    İlk batch 8/8, son batch 0/2 doğruysa doğruluk (8+0)/(8+2)=0,8. İki batch’in oranlarının ortalaması 0,5 ve yanlıştır. Token veya piksel metriklerinde payda geçerli maskelenmemiş öğe sayısıdır. Epoch sonunda tüm batch’lerden numerator ve denominator toplamı kullan.
""")

t('15.3','Eşit olmayan mikro batch’lerde gradient’i birleştir','Bir örnek ve üç örnekten oluşan iki mikro batch için naive mean ve gerçek toplam payda yöntemini karşılaştırıyorum.',
[p('normalization',['token','batch'],'token global geçerli eleman adedini kullanır. batch iki farklı büyüklükteki ortalamaya eşit ağırlık verir.')],"""
import torch
w=torch.tensor(0.,requires_grad=True)
targets=[torch.tensor([1.]),torch.tensor([2.,3.,4.])]
for ix,target in enumerate(targets,1):
    squared=(w-target).square()
    loss=squared.sum()/4 if normalization=='token' else squared.mean()/2
    loss.backward()
    step(f'Mikro batch {ix}','Bu backward’dan sonra aynı leaf alanındaki toplam gradient.',w.grad.item())
step('Tek büyük batch referansı','Dört hedef üzerinde ortalama gradient 2 × ortalama(0−target).',-5.0)
""",'Eşit olmayan batch boyutunda loss sum / toplam token ya da örnek adedi uygula.','Her mikro batch’te step veya zero_grad çağırırsan effective batch birleşmez.')
reading('15.3',"""
    Toplam üzerinden neden aynı gradient çıkar?
    İlk gradient katkısı −2, diğer üç örneğin toplamı −18. Toplam −20 ve payda 4, dolayısıyla −5. Küçük gruba ve büyük gruba aynı ağırlığı verirsen ilk örneğin ağırlığı 1/2, diğerlerinin her biri 1/6 olur ve gradient −4 çıkar. Doğru katsayı her biri 1/4’tür.
---
    Son pencere ve optimizer sırası
    Accumulation_steps değeri kaç micro batch’in tek optimizer adımına katkı verdiğini söyler. Son pencere daha küçük olabilir. Mean/steps formülü yalnız eşit payda ve tam pencere koşulunda doğrudan uygundur. Clipping ve scheduler adımı gerçek optimizer update noktasında çalışır. BatchNorm veya dropout açık olduğunda büyük batch forward davranışı yine birebir eşdeğer olmayabilir.
""")

t('15.4','Hangi optimizer hangi parametreyi değiştiriyor?','İki skaler parametreyi bir forward’da kullanıyorum. Sonra yalnız seçtiğim optimizer’ın parametresini güncelliyorum.',
[p('active',['left','right','both'],'Update çağrısı yapılacak optimizer veya ikisi.'),p('lr',[0.1,0.25],'Her iki bağımsız SGD’nin öğrenme oranı.')],"""
import torch
left=torch.nn.Parameter(torch.tensor(1.))
right=torch.nn.Parameter(torch.tensor(2.))
opt_l=torch.optim.SGD([left],lr=lr)
opt_r=torch.optim.SGD([right],lr=lr)
loss=(left+2*right-7).square()
loss.backward()
step('Hesaplanan gradient','Forward iki parametreyi kullandı.',[left.grad.item(),right.grad.item()])
if active in ('left','both'): opt_l.step()
if active in ('right','both'): opt_r.step()
step('Güncellenen parametreler','Yalnız step çağrılan optimizer grubu ağırlığı değiştirir.',[left.item(),right.item()])
""",'Gradient hesaplanması ve parametre güncellemesi ayrı işlemlerdir.','Optimizer grup id’leri çakışırsa aynı parametre iki kere değişebilir. Bir adımın eski gradient’leri temizlenmeli.')
reading('15.4',"""
    Modelde ortak ileri yol olabilir
    y=left+2right ve y−7=−2 iken türevler −4 ve −8. right optimizer’ı çalıştırılmazsa right için gradient hesaplanmış olsa da ağırlık 2 kalır. Bu, frozen ve non-frozen branch ayrımının ilk kontrolüdür.
---
    İki farklı hesaplama isteği
    Alternating optimization’da ilk optimizer step yeni parametreler üretir. İkinci loss yeni değerleri kullanacaksa fresh forward yap. Bazı alt grafikler için `requires_grad_(False)` veya detach hesap ve depolamayı azaltabilir; gradyanın hangi dalda kesileceğini açıkça göster. Parametre kesişimi için id listelerini karşılaştır.
""")

walk('15.5','Callback’lerin gördüğü epoch durumunu izle','El ile yazılmış küçük bir training state oluşturuyorum. Skorlar validation sonunda değiştikçe checkpoint ve erken durma olaylarının sırasına bakıyorum.',
[p('patience',[1,2,3],'Kaç ardışık iyileşmesiz epoch sonra durulacağı.'),p('scores',[('Geç toparlanma',[0.5,0.6,0.59,0.58,0.65]),('Sürekli artış',[0.5,0.55,0.6,0.65,0.7])],'Her epoch için örnek validation skoru, yüksek daha iyi.')],"""
best=-float('inf')
stale=0
events=[]
for epoch,score in enumerate(scores,1):
    events.append([epoch,'validation_end',score])
    if score>best:
        best,stale=score,0
        events.append([epoch,'checkpoint',best])
    else:
        stale+=1
        if stale>=patience:
            events.append([epoch,'stop',stale])
            break
step('Olay sırası','Checkpoint ve durma kararları validation sonrasında.',events)
step('En iyi skor','Checkpoint seçiminin izlediği değer.',best)
""",'Callback küçük bir event/state sözleşmesine dayanmalı ve callback sırası belirlenmeli.','Checkpoint kararını test setine bağlama. Early stopping state’ini resume davranışında unutma.')
reading('15.5',"""
    Olayların doğru zamanını seç
    on_batch_end gradient birikim penceresi bitmemişken update yapılmadığını bilmelidir. on_optimizer_step LR ve gradient normu loglayabilir. on_validation_end checkpoint ve early stopping için ölçüt artık hazırdır. Callback’lere epoch, global_step ve metrics alanları taşıyan küçük bir state ver. Modelin ağırlıklarını kim değiştirebilir açıkça belirle.
---
    Patience ile min_delta kararı
    Örnekte improvement için strict > kullanılır. Gerçekte çok küçük dalgalanmaları elemek için min_delta ekleyebilirsin. Patience=2 ise iki iyileşmesiz validation sonra dur. Resume sonrası best, stale ve epoch aynı olursa callback kararları aralıksız koşuyla eşleşir. Yan etki sırasını bir olay loguyla sınamak kolaydır.
""")

t('16.1','Yüksek büyüklükte 1 eklenince ne olur?','Bir sayıyı üç dtype ile saklayıp sonlu sayı sınırını ve eklemenin farkını ölçüyorum.',
[p('dtype_name',['float16','bfloat16','float32'],'Dtype temsil aralığı ve kesir hassasiyetini belirler.'),p('scale',[1.,256.,65536.],'İşleme giren büyüklük.')],"""
import torch
dtype=getattr(torch,dtype_name)
x=torch.tensor(scale,dtype=dtype)
info=torch.finfo(dtype)
step('Format sınırı','eps 1 çevresindeki çözünürlük, max ise sonlu üst sınır.',{'eps':info.eps,'max':info.max})
step('Saklanan başlangıç','Overflow durumunda ∞.',x.item() if x.isfinite() else '∞')
y=x+1
step('Fark','x ve y sonluysa y−x, 1 yerine 0’a yuvarlanabilir.',(y-x).item() if x.isfinite() and y.isfinite() else 'sonlu değil')
""",'BF16 geniş aralık, FP16 1 çevresinde daha hassas temsil sunabilir.','TF32 depolama dtype’ı değildir; uygun GPU’da float32 matmul hassasiyetini etkiler.')
reading('16.1',"""
    Aralık ve adım büyüklüğü
    FP16’nın sonlu üst sınırı 65504. BF16 65536’yı saklayabilir, ama bu büyüklükte 1 eklemek aradaki temsile sığmayabilir. eps 1 yakınındaki farkı söyler. Aynı işlemin iki dtype çıktısını float64 referansla karşılaştır.
---
    Matmul ve depolama kararı
    set_float32_matmul_precision highest, high veya medium seçimiyle iç hesap hassasiyetini etkiler. Tensor dtype’ı değişmez. Seçilen algoritma donanım ve ayarlara bağlı. Deneyde cihazı, torch sürümünü, dtype ve matmul ayarını birlikte kaydet.
""")
t('16.2','Autocast ve scale edilmiş gradient','CPU’da matmul yapıp dtype’ı okuyorum. Scaler açıkken gradient’i unscale öncesi ve sonrasında karşılaştırıyorum.',
[p('enabled',[True,False],'Autocast açıkken matmul BF16 olabilir. Scaler ayrı etkin kalır.'),p('init_scale',[8.,32.,128.],'Kayıp üzerinde başlangıç çarpanı.')],"""
import torch
w=torch.nn.Parameter(torch.tensor([[2.]]))
x=torch.tensor([[4.]])
opt=torch.optim.SGD([w],lr=.01)
scaler=torch.amp.GradScaler('cpu',init_scale=init_scale)
with torch.autocast('cpu',dtype=torch.bfloat16,enabled=enabled):
    pred=x@w
loss=pred.float().square().mean()
step('Forward dtype','Matmul ve loss türü.',[str(pred.dtype),str(loss.dtype)])
scaler.scale(loss).backward()
step('Ölçekli gradient','Backward loss×scale ile çalıştı.',w.grad.item())
scaler.unscale_(opt)
step('Unscale sonucu','Clipping veya optimizer öncesi gradient.',w.grad.item())
scaler.step(opt)
scaler.update()
step('Adım sonucu','Yeni parametre ve gelecek scale.',[w.item(),scaler.get_scale()])
""",'Autocast işlem dtype’ını, GradScaler gradient ölçeğini yönetir.','Her optimizer update için unscale_ yalnız bir kez çağrılır.')
reading('16.2',"""
    Bu ayarları birbirinden ayır
    autocast device_type, dtype, enabled ve cache_enabled ile işlem kapsamını açar. GradScaler init_scale, growth_factor, backoff_factor ve growth_interval ile sayısal ölçeği değiştirir. FP16’da küçük gradient’ler için yararlıdır; BF16 daha geniş aralık taşıdığından scaler çoğu BF16 düzeninde zorunlu olmaz.
---
    Uygulama sırası
    Forward ile loss, scale ve backward, gerekirse unscale ve clipping, scaler.step, scaler.update. Sonlu olmayan gradient görülürse scaler adımı atlayabilir. Gradient birikimi kullanırsan bütün mikro adımlar aynı scale altında tamamlanmalı ve unscale optimizer adımının hemen öncesinde yapılmalı.
""")
t('16.3','Overflow ve sıfıra yuvarlanma nerede?','Diziyi düşük hassasiyetle saklıyorum. Sonlu görünmekle küçük sayıların kaybolmaması aynı mı, test edelim.',
[p('dtype_name',['float16','bfloat16','float32'],'Saklama biçimi.'),p('multiplier',[1.,10.],'Ölçek çarpanı.')],"""
import torch
source=torch.tensor([1.e-9,1.e-5,1.,1.e4,1.e6])*multiplier
x=source.to(getattr(torch,dtype_name))
step('Kaynak','Float32 referans veri.',source.tolist())
step('Finite maskesi','isfinite NaN ve infinity için False.',x.isfinite().tolist())
step('Sıfıra yuvarlanma','Kaynak sıfır dışıyken sonuç sıfır ise kayıp var.',((source!=0)&(x==0)).tolist())
""",'Overflow, underflow ve NaN farklı birincil belirtilerdir.','Yalnız loss kontrolünden ilk bozulan katman anlaşılamayabilir.')
reading('16.3',"""
    Kontrol maskelerini görevine göre seç
    isfinite adım kararı, isnan tanımsız değer, isinf sonsuz değer için hızlı ayrım sağlar. 1e−9 FP16’ya çevrildiğinde sıfır olabilir ve yine finite kalır. Underflow ölçümünü float32 referansa göre yap. Raporunda sıfır sayısı ile infinity sayısını ayrı yaz.
---
    Hatanın ilk konumunu kaydet
    Input, tek katman output’u, loss ve unscaled gradient’i sırayla sınayarak ilk non-finite noktayı bul. Dtype değiştirince belirti kaybolsa da yanlış domain veya normalize edilmemiş veri sorunu duruyor olabilir. Küçük tekrar üretilebilir girdiyle nedenini doğrula.
""")
t('16.4','Sonlu gradient’i kırp, bozuk adımı atla','Geçersiz gradyanın optimizer state’ine ulaşmadan durdurulabileceği yeri gösteriyorum.',
[p('kind',['finite','inf','nan'],'Gradient örnek durumu.'),p('bound',[1.,5.],'max_norm.')],"""
import torch
w=torch.nn.Parameter(torch.tensor([1.,1.]))
opt=torch.optim.SGD([w],lr=.1)
g={'finite':[3.,4.],'inf':[3.,float('inf')],'nan':[3.,float('nan')]}[kind]
w.grad=torch.tensor(g)
step('Finite kontrolü','Gradient bileşenleri sonlu mu?',w.grad.isfinite().tolist())
if w.grad.isfinite().all():
    old=torch.nn.utils.clip_grad_norm_([w],bound)
    opt.step()
    step('Adım','Kırpma öncesi norm ve yeni ağırlık.',{'norm':old.item(),'weight':w.tolist()})
else:
    step('Atla','Parametreye yazılmadı.',w.tolist())
opt.zero_grad(set_to_none=True)
step('Temizlik','Yeni adım eski gradient ile başlamaz.',w.grad is None)
""",'Clipping büyük ama sonlu gradient için; finite guard geçersiz adım kararı içindir.','NaN sıfıra çevrildiğinde hatanın kaynağı ortadan kalkmış sayılmaz.')
reading('16.4',"""
    Kurtarma sırası
    Önce forward ve gradient sonluluğu. Geçersizse update uygulama. Sonlu ise clipping ve optimizer step çalışabilir. clip_grad_norm_ için error_if_nonfinite=True teşhiste hata oluşturur. Adam gibi optimizer’lar sayı hatasını state içine yayabileceğinden korumayı step’ten önce koy.
---
    Nedene göre düzelt
    Logit exp taşması stabil logsumexp, bölme paydası sıfırı geçerli maske, underflow daha geniş dtype veya scale gerektirebilir. Guard ilk başta zararlı kaydı durdurur. Bozulmadan önceki checkpoint ve yeniden üretilebilir girdiyi saklayarak değişikliğin gerçekten etkili olduğunu test et.
""")
t('16.5','Küçük terimleri daha geniş dtype ile topla','2048 ve iki küçük değeri FP16’da saklıyorum. Toplama dtype’ını ayarlayıp matematiksel sonucu kıyaslıyoruz.',
[p('sum_dtype',['float16','float32','float64'],'sum dtype parametresi.'),p('small',[0.25,0.5,1.],'İki küçük terimin her biri.')],"""
import torch
x=torch.tensor([2048.,small,small],dtype=torch.float16)
step('Depolanan terimler','Bu sayılar tek tek FP16 içinde temsil edildi.',x.tolist())
s=x.sum(dtype=getattr(torch,sum_dtype))
step('Toplam','Çıktı da seçilen dtype’da.',s.item())
step('Referansa fark','Matematiksel sonuç 2048+2×small.',s.item()-(2048+2*small))
""",'Accumulator ve çıktı dtype kararı, girdi depolama dtype’ından ayrılabilir.','Önceden kaybolmuş hassasiyet toplama sırasında geri gelmez.')
reading('16.5',"""
    Sayıların kaybolduğu aşamayı ayır
    2048 ve 0,25 ayrı ayrı saklanabilir. 2048,5 değerini çıktı FP16 tutarsa o büyüklükte daha kaba adıma yuvarlanabilir. float32 ile toplama sonucu daha ince ayrımı taşır. Önce FP16 toplama yapıp sadece çıktıyı float32’ye çevirmek aynı sonuç değildir.
---
    Hassasiyeti ölçüyle seç
    Ağırlık saklama, activation compute ve loss/metric reduction üç farklı seçimdir. Ortalama, var ve uzun sum işlemlerine daha geniş accumulator yarayabilir. Düşük dtype seçmeden önce hata bütçesini sayısal referansla ve gerçek input aralığında ölç.
""")

t('17.1','Shape ve değer testlerini sırayla yap','Referans [1,2] ile transpoze veya küçük sapmalı çıktıyı karşılaştırıyorum.',
[p('mistake',['none','shape','value'],'Çıktı sorunu türü.'),p('atol',[0.,0.001,0.02],'Mutlak tolerans. rtol=0.')],"""
import torch
reference=torch.tensor([[1.,2.]])
actual=reference.T if mistake=='shape' else reference+0.01 if mistake=='value' else reference.clone()
step('Shape çifti','Referans ve sonucun boyutları.',[list(reference.shape),list(actual.shape)])
if actual.shape==reference.shape:
    step('Mutlak fark','Aynı konumdaki sayılar.',(actual-reference).abs().flatten().tolist())
try:
    torch.testing.assert_close(actual,reference,atol=atol,rtol=0)
    outcome='geçti'
except AssertionError:
    outcome='başarısız'
step('Test kararı','Shape uyuşmazlığı toleransla çözülmez.',outcome)
""",'Shape, dtype, device ve değer eşitliği, testin farklı yüzleridir.','Yalnız toplam veya mean karşılaştırmak yanlış eksen sırasını gizleyebilir.')
reading('17.1',"""
    Toleransı sayıyla oku
    assert_close yaklaşık |actual−expected| ≤ atol+rtol×|expected| koşulunu sınar. Referans sıfıra yakınsa atol baskın. Boyut [1,2] yerine [2,1] olduğunda yüksek atol bunu düzeltmez. Üretim sözleşmesinde şekli model çıkışında açık assert ederek yerini netleştir.
---
    Test parametrizasyonu
    check_dtype ve check_device ancak sözleşme izin verdiğinde devre dışı kalmalı. equal_nan=True yalnızca iki tarafta da NaN beklediğini açıkça tarif ettiğinde anlamlıdır. Kare olmayan tensör, tek batch, maskeli satır ve eski veri örneklerine yer ver.
""")
t('17.2','Yanlış backward’ı sonlu farkla yakala','Forward aynı x² değerini döndürüyor. Backward 2 katsayısını unutunca gradcheck sonucu nasıl değişir?',
[p('correct',[True,False],'True: 2x, False: x.'),p('x0',[0.2,1.5,-2.],'Test noktası.')],"""
import torch
class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return x*x
    @staticmethod
    def backward(ctx,g):
        (x,)=ctx.saved_tensors
        return g*x*(2 if correct else 1)
x=torch.tensor(x0,dtype=torch.float64,requires_grad=True)
step('Forward','Her iki seçenek aynı sonucu döndürür.',Square.apply(x).item())
step('Analitik türev','Beklenen 2x.',2*x0)
step('Gradcheck','Analitik ve nümerik Jacobian kıyaslandı.',torch.autograd.gradcheck(Square.apply,(x,),raise_exception=False))
""",'Property testi girdinin dağılımına değil eşitlik, simetri veya permütasyon gibi sözleşmeye bakar.','Yalnız x=0 testinde x ve 2x aynı, hata gizlenir.')
reading('17.2',"""
    Birden çok nokta seç
    x=1,5 için gerçek türev 3, eksik katsayılı backward 1,5. x=−2 ve farklı upstream değerlerinde de test et. gradcheck sayısal epsilon ve tolerans parametreleri taşır. Yumuşak fonksiyon, double precision ve doğru eps ile başlayıp sınır noktaları ayrı tanımla.
---
    Eksen hatasının özelliği
    Batch örneklerinin sırasını değiştir, çıktıyı aynı permütasyona göre karşılaştır. Lineer operatörlerde T(a+b) ve T(a)+T(b) yakın olmalı. Örnekleri üretirken seed’i sabitleyip başarısız instance’ı kaydet. Hata tekrarlanabilir olursa doğrulanabilir bir regresyon testine dönüşür.
""")
t('17.3','İlk sonlu olmayan aktivasyonu ara','Karekök veya log girdisini değiştirerek sorunun loss’tan önceki hangi değerde başladığını görüyoruz.',
[p('mode',['sqrt','log','safe_log'],'Karekök x≥0, log x>0 domain ister. safe_log bu örnekte clamp uygular.'),p('value',[-1.,0.,4.],'Dönüşüm öncesi sayı.')],"""
import torch
x=torch.tensor(value)
y=x.sqrt() if mode=='sqrt' else x.log() if mode=='log' else x.clamp_min(1e-6).log()
step('Girdi','Bir girdi sonlu olsa da işlem domain’i dışında olabilir.',bool(x.isfinite()))
step('Ara aktivasyon','İlk non-finite sonucu burada ara.',{'finite':bool(y.isfinite()),'value':y.item() if y.isfinite() else 'sonlu değil'})
step('Kayıp sonluluğu','y² sonucu.',bool(y.square().isfinite()))
""",'Forward hook değer izler, detect_anomaly backward’a ilişkin forward traceback verir.','Clamp kullanınca negatif bölgede gradient değişir. Beklenen domain’i gizlememeli.')
reading('17.3',"""
    Önce forward sırasını incele
    x=0 için log(x)=−∞, negatife log ise NaN. Her ikisi loss’u bozabilir ama düzeltme aynı olmak zorunda değildir. Bare log yerine log_softmax veya stable loss kullanmak input sözleşmesine göre uygun olabilir. İlk kötü katmanda input özetini ve dtype’ı kaydet.
---
    Anomaly kontrolü ne zaman taşınır?
    detect_anomaly(check_nan=True) traceback izini ve backward denetimini açar, çalışma maliyetini artırır. Küçük problemde açık, normal eğitimde kapalı tut. Sadece NaN’ı değil inf’yi de kontrol etmek için explicit isfinite ekle.
""")
t('17.4','Sabit bir batch’i öğrenme testi','Üç noktayı tek bir lineer katmana tekrar veriyorum. Öğrenilebilir hedef ile karıştırılmış hedefi karşılaştırıyorum.',
[p('mode',['linear','shuffled'],'Doğrusal veya yerleri değişmiş hedef dizisi.'),p('steps',[1,8,25],'Optimizer adım sayısı.')],"""
import torch
from torch import nn
torch.manual_seed(7)
model=nn.Linear(1,1)
opt=torch.optim.SGD(model.parameters(),lr=.15)
x=torch.tensor([[0.],[1.],[2.]])
y=torch.tensor([[0.],[1.],[2.]]) if mode=='linear' else torch.tensor([[2.],[0.],[1.]])
step('Hedefler','Kapasite doğrusal y=w·x+b ile sınırlıdır.',y.flatten().tolist())
losses=[]
for _ in range(steps):
    opt.zero_grad(set_to_none=True)
    loss=(model(x)-y).square().mean()
    losses.append(loss.item())
    loss.backward()
    opt.step()
step('İlk ve son kayıp','Sabit batch’te eğitim boyunca ölçülen iki değer.',[losses[0],losses[-1]])
step('Son tahminler','Aynı girdinin güncel model sonucu.',model(x).detach().flatten().tolist())
""",'Overfit-one-batch, veri/etiket eşleşmesi ile update zincirini test eder.','Bu deney validation başarısı yerine yalnızca eğitim kabiliyetini ölçer.')
reading('17.4',"""
    Başarılabilir hedef seç
    y=x ilişkisi w=1 ve b=0 ile tam öğrenilebilir. Öğrenemiyorsa LR, gradient üyeliği, dtypelar, hedef shape ve optimizer.step çağrısını kontrol et. Shuffled hedef bu tek lineer katmanın kapasitesini aşabilir. Önce başarılabilir testle akışı, sonra zor örnekle kapasiteyi incele.
---
    Random-label sanity check
    Büyük model küçük rastgele etiketli training örneklerini ezberleyebilir. Validation’ın da yüksek olması sızıntı veya yanlış metric olasılığı doğurur. Kontrolün amacını ve kullanılacak split’i deneyden önce yaz.
""")
t('17.5','Float32 ile double referans parity','Küçük bir matris çarpımını double’da ve desteklenen cihazda float32’de karşılaştırıyorum.',
[p('scale',[1.,100.,10000.],'Girdi büyüklüğü.'),p('rtol',[1e-8,1e-5],'Göreli hata toleransı.')],"""
import torch
a=torch.tensor([[.1,.2],[.3,.4]],dtype=torch.double)*scale
ref=a@a.T
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
lower=a.to(device=device,dtype=torch.float32)
actual=(lower@lower.T).cpu().double()
step('Aygıt','Double referans CPU’da, float32 desteklenen cihazda.',str(device))
step('Mutlak hata','Karşılaştırma aynı dtype ve aygıta taşındı.',(actual-ref).abs().tolist())
step('Karar','atol=1e−7 ve seçilen rtol.',torch.allclose(actual,ref,atol=1e-7,rtol=rtol))
""",'CPU/GPU testinde input, ağırlık, mode ve precision ayarları aynı olmalı.','CUDA bulunmadığında CPU referansı sınanır, GPU paritesi ölçülmüş olmaz.')
reading('17.5',"""
    Karşılaştırmayı izole et
    Aynı seed iki cihazda aynı rastgele tensörü üretmek zorunda değildir. Input’u bir kez kur ve diğer aygıta taşı. Dropout’u kapatıp sabit dtype ve toleransla karşılaştır. Dtype farkı varsa sonuçları ortak referans tipine taşımak testte yalnız arithmetic hatayı ölçmeyi sağlar.
---
    Regresyon örneğini sakla
    Hata veren küçük girdiyi, shape ve beklenen sonucu kaydet. Sınırları boş ve tek elemanlı input, kare olmayan shape ve farklı büyüklükler ile genişlet. İlk olarak forward paritesini, ardından gradient ve gerekli state’i ayrı sonuca bağla.
""")

t('18.1','Seed ve generator state farkı','İlk çekiş sonrası state kaydediyorum. Seed reset ve state restore akışta ayrı yere dönüyor.',
[p('seed',[7,42,123],'Generator başlangıcı.'),p('restore',['state','seed','none'],'Snapshot, başlangıç veya kesintisiz ilerleme.')],"""
import torch
g=torch.Generator().manual_seed(seed)
first=torch.rand(2,generator=g)
snapshot=g.get_state()
second=torch.rand(2,generator=g)
if restore=='state': g.set_state(snapshot)
if restore=='seed': g.manual_seed(seed)
replay=torch.rand(2,generator=g)
step('İlk çekiş','Seed sonrası ilk iki değer.',first.tolist())
step('İkinci çekiş','Snapshot bundan hemen önce alındı.',second.tolist())
step('Son çekiş','State ikinciyi, seed birinciyi yeniden üretir.',replay.tolist())
""",'Seed başlangıcı, state akışın konumunu belirler.','Aynı seed cihaz ve kütüphane sürümü değişince bit eşitliği garantilemez.')
reading('18.1',"""
    Bağımsız akışlar kur
    Data split, model initialization ve augmentation için ayrı generator işe yarar. Model katmanı eklenince rastgele sayı çekişleri artsa bile split değişmesin. Python random, NumPy ve Torch farklı kaynaklardır. Aynı GPU’da bile kullanılan işlemlerin deterministik olup olmadığını ayrıca denetle.
---
    Tekrar üretilebilirliğin koşulunu yaz
    get_state o andaki generator durumunu, set_state sıradaki çekişi belirler. use_deterministic_algorithms uygun işlemlerde deterministik yol ister veya hata verir. Cihaz sürümü, seed, data hash, örnek sırası ve checkpoint RNG durumunu birlikte kaydet.
""")
t('18.2','Adam state’i olmadan resume ne değiştirir?','Aynı w’den devam ediyorum ama optimizer tamponlarının yüklenmesini değiştiriyorum. Üçüncü adımı aralıksız koşuyla kontrol et.',
[p('resume',['full','weights_only'],'full Adam durumunu taşır. weights_only yalnız w değerini başlatır.')],"""
import copy
import torch
w=torch.nn.Parameter(torch.tensor(0.))
opt=torch.optim.Adam([w],lr=.1)
for g in (1.,3.):
    w.grad=torch.tensor(g); opt.step()
saved=w.detach().clone()
state=copy.deepcopy(opt.state_dict())
step('Checkpoint','Ağırlık ve Adam adım düzeyi.',[saved.item(),opt.state[w]['step'].item()])
v=torch.nn.Parameter(saved.clone())
other=torch.optim.Adam([v],lr=.1)
if resume=='full': other.load_state_dict(state)
w.grad=torch.tensor(-1.); opt.step()
v.grad=torch.tensor(-1.); other.step()
step('Bir sonraki ağırlık','Aralıksız referans ve resume sonucu.',[w.item(),v.item()])
""",'Optimizer state momentleri, adımı ve grubun ayarlarını taşır.','model.state_dict tek başına eğitim noktasını tam kaydetmez.')
reading('18.2',"""
    Aynı w neden farklı güncellenir?
    Adam önce g=1 ve g=3 görmüştür. Üçüncü g=−1 olduğunda m ve v önceki gözlemlere bağlıdır. Yeni optimizer momentleri sıfır ve bias correction t=1 ile başlatır, bu yüzden sonuç değişebilir.
---
    Resume paritesini ölç
    Bir koşuyu aralıksız, diğerini iki batch sonra checkpoint’ten çalıştır. Weight, LR, loss, optimizer/scheduler, AMP scaler ve örnek sırası eşleşmeli. Anlık state_dict içeriğini disk veya derin kopyayla ayır. Resume sırasında yalnız güvenilen checkpoint kullan ve model mimarisi ile kayıt anahtarlarının uyuştuğunu doğrula.
""")
walk('18.3','Config hash’i anahtar sırasına bağlı mı?','Aynı ayarları farklı ekleme sırasıyla yazıp JSON canonical sıralamayı değiştiriyorum.',
[p('order',['lr_first','seed_first'],'Anahtar ekleme sırası.'),p('sort_keys',[True,False],'Serileştirme sırasında JSON anahtarlarını sırala.')],"""
import json
import hashlib
cfg={'lr':.01,'seed':18} if order=='lr_first' else {'seed':18,'lr':.01}
payload=json.dumps(cfg,sort_keys=sort_keys,separators=(',',':'),allow_nan=False)
step('Yazılan JSON','Hash’in alındığı byte dizisinin metni.',payload)
digest=hashlib.sha256(payload.encode('utf-8')).hexdigest()
step('Config kimliği','Aynı bytes aynı SHA-256 verir.',digest[:16])
step('JSONL olay örneği','Adım ve config kimliği aynı satırda.',{'step':3,'loss':.72,'cfg':digest[:16]})
""",'Config hash’i ayarları, run id ayrı koşu örneğini tanımlar.','Çalışmanın zaman damgasını canonical config’e katmak aynı ayarların hash’ini değiştirir.')
reading('18.3',"""
    Şekli değişmeyen metin üret
    sort_keys aynı anahtar kümesini sabit sıra ile yazar. separators boşlukları, encode UTF-8 byte karşılığını, allow_nan=False geçersiz float sınırını belirler. Hash kendisine verilen içeriği özetler. Veri sürümü ve kod commit’i config’te yoksa bunlar için ayrı alan sakla.
---
    Satır bazlı log kullanımı
    JSON Lines, her olay için bağımsız JSON nesnesi taşır. Run id, global step, split ve metric alanları düzenli olursa sonraki analiz kolaylaşır. Aynı config farklı seed veya timestamp ile yeniden koşulabilir; dosya adını yalnız config hash’ine bağlarsan eski sonucu üzerine yazma riski oluşur.
""")
walk('18.4','Ablation ve grid bütçesini say','LR, dropout ve seed kombinasyonlarını oluşturuyorum. Bir değişkeni izole ettiğimizde koşu sayısını tekrar hesaplıyoruz.',
[p('mode',['grid','ablation'],'Grid LR ve dropout’u birlikte tarar. Ablation LR’yi sabitler.'),p('seeds',[1,3,5],'Her config için tekrarlı seed sayısı.')],"""
from itertools import product
lr=[.001,.01] if mode=='grid' else [.001]
drop=[0.,.2]
configs=list(product(lr,drop))
step('Yapılandırmalar','Her satır lr ve dropout.',configs)
runs=list(product(lr,drop,range(seeds)))
step('Koşu sayısı','Config sayısı × seed adedi.',len(runs))
step('İlk plan satırları','Aynı seed farklı configte eşleştirilebilir.',runs[:6])
""",'Grid faktör etkileşimini arar, ablation tek değişikliğin etkisini izole eder.','Test skoruna bakarak en iyi config seçmek testin bağımsızlığını bozar.')
reading('18.4',"""
    Önce kontrollü bütçe
    İki LR × iki dropout × üç seed 12 koşu. LR ayarını sabitleyince altı kalır. itertools.product girdilerdeki seçeneklerin bütün Kartezyen çarpımını verir. Bir varyanta fazladan epoch vermek, artık yalnız dropout karşılaştırmadığın anlamına gelir.
---
    Takip edilebilir sonuç
    Her run için seed, split, parametreler, train token bütçesi ve checkpoint seçme kuralını kaydet. Ölçümleri eşleşen seed’lerle fark olarak çıkar. En iyi ayar validation’dan seçilir; test sonucu seçimin ardından değerlendirilir.
""")
walk('18.5','Ortalama ve bootstrap aralığını ayır','Altı seed skoruna bakıp merkez ve yayılımı ayrı hesaplıyorum. Geri koyarak örnekleme ile ortalama için aralık buluyoruz.',
[p('spread',['dar','geniş'],'Seed skorlarının yayılımı.'),p('repeats',[32,128,512],'Bootstrap tekrar sayısı.')],"""
from random import Random
from statistics import mean,stdev
scores=[.79,.80,.81,.78,.82,.80] if spread=='dar' else [.69,.78,.91,.73,.89,.82]
step('Seed skorları','Her sayı farklı bir koşu.',scores)
step('Özet','Ortalama ve örnek standart sapma.',[mean(scores),stdev(scores)])
rng=Random(18)
means=sorted(mean(rng.choices(scores,k=len(scores))) for _ in range(repeats))
bounds=[means[int(.025*(repeats-1))],means[int(.975*(repeats-1))]]
step('Yaklaşık bootstrap aralığı','Ortalamaların yaklaşık %2,5 ve %97,5 uçları.',bounds)
""",'Std seed değişkenliği, aralık tahmin edilen ortalama belirsizliği için bir özet.','Bootstrap tekrarı gerçek örnek adedini veya bağımsız gözlem sayısını artırmaz.')
reading('18.5',"""
    Özetleri birbirine karıştırma
    mean skor merkezini, stdev örnek yayılımını özetler ve stdev n−1 paydasını kullanır. Altı seed koşusunun tüm ham değerlerini de ver. Yalnız en iyi seed’i raporlamak modelin olağan performansını olduğundan yüksek gösterebilir.
---
    Farkları eşlenmiş durumda örnekle
    Random.choices her tekrarda veri adedi kadar skor çeker. İki yöntem aynı seed’lerde koştuysa bootstrap’i skor farklarına uygula. Çok küçük n için aralığın kaba olduğunu ve protokolün hangi bağımsızlık varsayımına dayandığını rapora yaz.
""")
