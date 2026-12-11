t('19.1','Bir konvolüsyon hücresini pencere üzerinden hesapla','Asimetrik çekirdek ile 1B cross-correlation kuruyorum. Padding, stride ve dilation her pencerede hangi elemanları seçtiğimizi belirliyor.',
[p('stride',[1,2],'Çıktı penceresinin girdi boyunca adımı.'),p('padding',[0,1],'Her iki sınıra eklenen sıfır hücresi.'),p('dilation',[1,2],'Çekirdek tap’leri arasındaki giriş adımı.')],"""
import torch
from torch.nn import functional as F
x=torch.tensor([1.,3.,2.,5.,1.,4.,0.])
w=torch.tensor([1.,0.,-1.])
effective=(len(w)-1)*dilation+1
padded=F.pad(x,(padding,padding))
starts=list(range(0,len(padded)-effective+1,stride))
windows=torch.stack([padded[i:i+effective:dilation] for i in starts])
step('Etkin pencere','Etkin kernel=(K−1)×dilation+1. Başlangıçlar padded dizinin indeksleri.',{'genişlik':effective,'başlangıç':starts})
step('Tap değerleri','Her satır bir çıktı konumu, sütunlar tap’ler.',windows.tolist())
step('Ağırlıklı terimler','Sütunlar [1,0,−1] ile çarpılır.',(windows*w).tolist())
step('Çıktı','Satır toplamı ile Conv1d aynı sonucu üretir.',F.conv1d(x[None,None],w[None,None],stride=stride,padding=padding,dilation=dilation).flatten().tolist())
""",'Conv2d aynı işlemi H ve W eksenlerinde yapar, giriş kanallarında da toplar.','PyTorch Conv1d/2d, kernel’i ters çevirmeden cross-correlation uygular.')
reading('19.1',"""
    İlk hücreyi elle hesapla
    Stride=1, padding=0 ve dilation=1 için ilk pencere [1,3,2]. Çarpımlar 1×1, 3×0 ve 2×−1. Toplam −1. Dilation=2 olunca aynı ilk konum [1,2,1] tap’lerini okur ve çıktı 0 olur. Dilation kernel’deki parametre adedini büyütmez; okunan girişler arasını açar.
---
    Conv2d parametre sözleşmesi
    Conv2d(in_channels,out_channels,kernel_size,stride,padding,dilation,groups,bias) NCHW okur. W shape [Cout,Cin/groups,Kh,Kw]. Tuple değerleri önce H sonra W için verilir. Her eksen için floor((I+2p−d(k−1)−1)/s)+1 ile O bulunur. Bias varsa her çıkış kanalına ayrı eklenir. Groups iki kanal sayısını da kalansız bölmeli.
""")

t('19.2','Unfold sütunundan konvolüsyon sonucuna','Bir 3×4 görüntünün 2×2 pencerelerini sütunlara aktarıyorum. Düz filtre ile matmul hesaplayıp fold’un örtüşmeleri topladığını görüyoruz.',
[p('stride',[1,2],'Ardışık patch başlangıç adımı.'),p('weight',[('Kenar',[1.,-1.,1.,-1.]),('Toplam',[1.,1.,1.,1.])],'Düz [C×Kh×Kw] filtre ağırlığı.')],"""
import torch
from torch.nn import functional as F
x=torch.arange(1.,13.).reshape(1,1,3,4)
columns=F.unfold(x,(2,2),stride=stride)
step('Pencereler','Her sütun düz bir 2×2 pencere, her satır kernel ofseti.',columns[0].tolist())
w=torch.tensor(weight)[None]
step('Matmul','w @ columns her patch için bir değer verir.',(w@columns)[0,0].tolist())
count=F.fold(torch.ones_like(columns),(3,4),(2,2),stride=stride)
step('Fold örtüşmesi','Bir giriş pikseline kaç pencere katkıda bulundu?',count[0,0].tolist())
""",'Fold katkıları toplar. Fold(unfold(x)) ancak örtüşme sayısıyla normalize edilince kapsanan pikselleri verir.','Matmul öncesi pencere ekseni ile düz özellik eksenini yer değiştirme.')
reading('19.2',"""
    Patch düzenini tekrar kur
    İlk pencere [[1,2],[5,6]], düz form [1,2,5,6]. Kenar filtresi çıktısı 1−2+5−6=−2. İkinci kolon bir sağdaki konumu, sonrakiler W sonrasında yeni satırı temsil eder. F.unfold(input,kernel_size,dilation,padding,stride) sonucu [N,C·Kh·Kw,L] üretir.
---
    Fold çıktı boyutunu nereden bilir?
    F.fold(input,output_size,kernel_size,dilation,padding,stride) son boyutu L olan sütunları verilen H,W’ye yerleştirir. Örtüşen konumlarda toplam alır. Aynı ayarla tensör birleri fold etmek divisor’ı üretir. Divisor sıfır olan piksellerde ilk değer geri alınamaz. Büyük görüntülerde açık im2col ara belleğini native Conv2d ile karşılaştır.
""")

t('19.3','Pooling çıktısı ve grup maliyeti','Küçük 2×4 haritaya iki pooling uyguluyorum, sonra kanal grubu seçiminin konvolüsyon parametre sayısını nasıl değiştirdiğini gösteriyorum.',
[p('pool',['max','avg'],'Max güçlü yanıtı, avg pencerenin ortalamasını taşır.'),p('groups',[1,2,4],'Cin=Cout=4. groups=4 depthwise filtre demektir.')],"""
import torch
from torch.nn import functional as F
x=torch.tensor([[[[1.,3.,2.,4.],[5.,0.,1.,2.]]]])
op=F.max_pool2d if pool=='max' else F.avg_pool2d
step('Pencereler','Stride 2 ile çakışmayan iki pencere.',[[1,3,5,0],[2,4,1,2]])
step('Pooling','Aynı shape’te farklı değerler elde edilir.',op(x,2,2).flatten().tolist())
conv=torch.nn.Conv2d(4,4,3,groups=groups,bias=False)
step('Parametre hesabı','Cout × Cin/groups × Kh × Kw.',{'shape':list(conv.weight.shape),'adet':conv.weight.numel()})
""",'Depthwise yalnız bağlı kanalı uzamsal işler. Pointwise 1×1 sonraki kanal karıştırmasını yapabilir.','Parametre azlığı her shape ve cihazda daha hızlı kernel demek değildir.')
reading('19.3',"""
    Pooling’i pencere üzerinde oku
    İlk 2×2 pencere [1,3;5,0] için max 5, ortalama 9/4=2,25. MaxPool2d(kernel_size,stride,padding,dilation,ceil_mode,return_indices) seçilen maksimumları, gerekiyorsa indekslerini verir. AvgPool2d’de count_include_pad paydanın padding’i saymasını belirler. AdaptiveAvgPool2d(output_size=1) her kanalı tek uzamsal değere indirir.
---
    Gruplu filtreye hangi kanallar bağlı?
    Cin=4 ve groups=2 ise iki grup içinde her çıkış yalnız iki girdi kanalı okur. Depthwise groups=4 ile her çıkış yalnız bir kanal görür. Depthwise multiplier Cout/Cin olabilir. 3×3 depthwise ve 1×1 pointwise toplamı dense 3×3’ten farklı arayüzlü bir ayrıştırmadır. Uygun kanal shape’inde ölçerek seç.
""")

t('19.4','Residual skip türeve ne ekler?','Küçük bir residual dalı skaler olarak öğreniyorum. Identity eklenince x’e göre türevdeki ikinci yol görünüyor.',
[p('skip',[False,True],'True için y=x+F(x), False için y=F(x).'),p('factor',[0.,.5,2.],'F(x)=factor·x. Ana dalın eğimi.')],"""
import torch
x=torch.tensor(2.,requires_grad=True)
branch=factor*x
identity=x if skip else torch.zeros_like(x)
step('İki dal','Ana dal değeri ve skip değeri.',[branch.item(),identity.item()])
y=torch.relu(branch+identity)
step('İleri çıktı','ReLU öncesi dallar toplanır.',y.item())
y.backward()
step('Geri katkı','Pozitif rejimde ana eğim + identity eğimi.',x.grad.item())
""",'Gerçek ResNet’te bloklar conv/norm içerir. Şekil değişirse skip projection lazımdır.','Residual gradient katkısı post-activation kapalı bölgesinde ReLU tarafından sıfırlanabilir.')
reading('19.4',"""
    İki dalı şekil üstünde eşleştir
    [B,16,32,32] girişini stride 2 ve 32 kanala çeviren ana dalın çıktısı [B,32,16,16]. Identity aynı shape’i vermez. Skip tarafında Conv2d(16,32,1,stride=2) ile projeksiyon kur. Dallar eş shape olmadan additive residual çalıştırma.
---
    Plain ve residual deney koşulu
    Düz modelde y=F(x), residual modelde y=F(x)+S(x). Identity katkısı türeve doğrudan bir yol ekler; optimization etkisini ölçmek için iki modelin training verisini, seed’lerini ve ana dal bütçesini yakın tut. Projection kullanılan blokların parametre farkını raporla.
""")

walk('19.5','Alıcı alanı katman katman büyüt','Ardışık iki veya üç katmanın girişte kaç konumu kapsadığını receptive field ve jump olarak hesaplıyorum.',
[p('stride',[1,2],'İlk katman stride. Sonrakilerin giriş koordinatı sıçramasını etkiler.'),p('dilation',[1,2,4],'İkinci katmanın tap mesafesi.')],"""
layers=[(3,stride,1),(3,1,dilation),(1,1,1)]
r,j=1,1
for i,(k,s,d) in enumerate(layers,1):
    growth=(k-1)*d*j
    r+=growth
    j*=s
    step(f'Katman {i}','Etkin alan artışı, toplam alan, komşu çıktı aralığı.',[growth,r,j])
""",'ConvNeXt geniş depthwise kernel ile uzamsal, pointwise MLP ile kanal kısımlarını ayırır.','Teorik alan, gerçek gradient duyarlılığı ve kenar padding etkisi farklı ölçülerdir.')
reading('19.5',"""
    Formülü doğru sırada güncelle
    r=1, j=1 başlar. İlk k=3 ve s=2 katmanında artış 2×1×1=2, r=3; bundan sonra j=2. İkinci k=3,d=2 katmanında artış 2×2×2=8 ve r=11. Dilation ilk stride yüzünden girişte daha büyük aralığa denk gelir.
---
    ConvNeXt’te eksen ve fiziksel düzen
    Depthwise 7×7 yerel uzamsal alanı büyütür. Kanal LayerNorm için tensörü [N,H,W,C] mantıksal sırasına almak yaygındır, sonra genişleyen Linear/GELU/daralan Linear gelir. channels_last fiziksel bellek formatı NCHW shape’i değiştirmez. Bu iki kavramı birbirinin yerine kullanma.
""")

t('20.1','Aynı piksel ızgarasında iki enterpolasyon','Köşelerde yalnız 0 ve 1 olan iki boyutlu görüntüyü grid_sample ile örnekliyorum. Koordinat, örnekleme ve align_corners etkilerini okuyorum.',
[p('mode',['nearest','bilinear'],'Nearest tek hücre, bilinear komşuların ağırlıklı birleşimi.'),p('at',[-1.,0.,0.5],'Normalize x koordinatı. y burada 0.'),p('align_corners',[True,False],'Uç koordinatların piksel merkezinde mi, dış sınırda mı hizalandığı.')],"""
import torch
from torch.nn.functional import grid_sample
img=torch.tensor([[[[0.,1.],[0.,1.]]]])
grid=torch.tensor([[[[at,0.]]]])
step('Görüntü','Sol sütun 0, sağ sütun 1.',img[0,0].tolist())
px=(at+1)/2 if align_corners else (at+1)-.5
step('Piksel koordinatı','2 piksel genişlikte fiziksel x dönüşümü.',px)
out=grid_sample(img,grid,mode=mode,align_corners=align_corners,padding_mode='border')
step('Örnek değeri','Bilinear ara değer üretebilir. Border, dış örnekleri kenara sıkıştırır.',out.item())
""",'Görüntü için bilinear, sınıf maskesi için nearest kullan.','Grid koordinat sırası x,y. Tensör boyutları H,W olduğu için bu ikisini karıştırma.')
reading('20.1',"""
    Grid koordinatını elle eşle
    W=2 ve align_corners=True iken normalize x=0, sütun 0,5; iki sütunun ortası olduğundan bilinear 0,5 üretir. x=0,5, sütun 0,75’e denk gelir ve 0,75 okunur. align_corners=False ile aynı x=0,5 fiziksel sütun 1 olur. padding_mode sınır dışında zeros, border veya reflection davranışını belirler.
---
    Dönüşümün iki veri türüne etkisi
    interpolate(input,size veya scale_factor,mode,align_corners,antialias) yeniden ölçekleme için grid_sample’dan daha doğrudan olabilir. antialias desteklenen küçültmelerde görüntü frekanslarını korumaya yardım eder. Sınıf maskesine bilinear uygularsan 0 ve 1 arasında yeni etiket üretirsin. Aynı rastgele geometrik dönüşümü iki tarafta ortak parametrelerle uygula.
""")

t('20.2','Transposed conv’da örtüşmeleri say','Birim ağırlıklı kernel ve birler olan girdide her çıkışa kaç kez katkı düştüğünü çizdiriyorum.',
[p('kernel',[2,3,4],'Transposed conv kernel genişliği.'),p('stride',[2,3],'Ardışık girdi konumlarının çıktı üzerindeki sıçraması.')],"""
import torch
from torch.nn.functional import conv_transpose1d
x=torch.ones(1,1,4)
w=torch.ones(1,1,kernel)
starts=[i*stride for i in range(x.shape[-1])]
step('Başlangıçlar','Her girdi elemanı kernel’i bu konuma bırakır.',starts)
out=conv_transpose1d(x,w,stride=stride)
step('Katkı sayısı','Örtüşen konumlar toplanır. Değerler bir olduğundan doğrudan sayımı görürüz.',out.flatten().tolist())
step('Çıktı uzunluğu','Padding=0, dilation=1 ve output_padding=0 için (I−1)s+k.',out.shape[-1])
""",'Transposed conv ileri operatörün adjoint’idir. Her zaman tersine çevirmez.','Output_padding, şekil belirsizliğini seçer. Öğrenilmiş yeni padding değerleri eklemez.')
reading('20.2',"""
    İki girdi katkısını elle taşı
    [1,1,1,1], stride=2, kernel=3 için patch başlangıçları [0,2,4,6]. İndeks 2 hem ilk hem ikinci patch ile örtüşür, dolayısıyla 2 okunur. Kernel 2 ve stride 2’de bu örtüşme yoktur.
---
    Decoder şekli kararı
    ConvTranspose2d(in_channels,out_channels,kernel_size,stride,padding,output_padding,groups,bias,dilation) için çıkış (I−1)s−2p+d(k−1)+output_padding+1. Skip haritası tek kenar uzunluğundaysa explicit output_size veya interpolate(size=skip.shape[-2:]) ile hizala. Resize+conv seçeneğini sabit ve impulse girdilerle checkerboard açısından karşılaştır.
""")

t('20.3','Skip bağlantısında shape sözleşmesini doğrula','Bottleneck’i hedef uzamsal boyuta büyütüp U-Net concat ve FPN sum yollarını karşılaştırıyorum.',
[p('mode',['concat','sum'],'Concat kanalları toplar. Sum için kanalların eşit olması gerekir.'),p('height',[7,8],'Skip hedef yüksekliği, tek veya çift sayı.')],"""
import torch
from torch.nn.functional import interpolate
x=torch.ones(1,4,3,4)
skip=torch.full((1,2,height,9),2.)
up=interpolate(x,size=skip.shape[-2:],mode='nearest')
step('Hizalanmış boyutlar','Decoder ve skip artık aynı H,W’de.',[list(up.shape),list(skip.shape)])
merged=torch.cat((up,skip),dim=1) if mode=='concat' else up[:,:2]+skip
step('Birleşen boyut','Sum için örnekte ilk iki decoder kanalı seçildi. Gerçek FPN’de 1×1 projection tipik.',list(merged.shape))
step('Piksel vektörü','Concat iki kaynağı saklar. Sum aynı kanalları toplar.',merged[0,:,0,0].tolist())
""",'U-Net skip, encoder’ın yüksek çözünürlükteki ayrıntısını decoder’a getirir. FPN top-down semantiğini lateral bağlantıyla toplar.','scale_factor=2 tek H,W için hedefi kaçırabilir. size’ı skip tensor’ünden al.')
reading('20.3',"""
    Yükseklik ve kanalı ayrı düşün
    Bottleneck [1,4,3,4], skip [1,2,7,9]. upsample hedefi size=(7,9), sonuç [1,4,7,9]. cat(dim=1) [1,6,7,9] verir. Sonraki conv’un Cin değeri 6 olmalı. FPN lateral projection çıkışı iki kanal ise iki dal [1,2,7,9] ile toplanabilir.
---
    Encoder kayıt sırasını denetle
    Derin validator’da skip’leri downsample’dan önce saklayıp decoder’da ters sırayla oku. Concatenation ardından bir conv iki dalı karıştırır. FPN’nin her piramit seviyesinde farklı çözünürlük kalır. Görevdeki küçük nesne ve sınır hatalarını seviyeye göre ayrı incele.
""")

walk('20.4','İki kutunun IoU’su ve NMS kararı','Sürekli xyxy koordinatlarında eksen kesişimlerini hesaplıyorum. İki kutu için skor sırası ve IoU eşiğinden NMS kararı çıkıyor.',
[p('shift',[0,1,2,3],'İkinci kutunun x yönündeki ofseti.'),p('threshold',[0.2,0.5,0.8],'IoU bu değerden büyükse düşük skorlu kutu bastırılır.')],"""
a=[0,0,2,2]; b=[shift,0,shift+2,2]
iw=max(0,min(a[2],b[2])-max(a[0],b[0]))
ih=max(0,min(a[3],b[3])-max(a[1],b[1]))
step('xyxy kutuları','Sol üst ve sağ alt sınırlar. a skoru b’den büyük kabul edildi.',[a,b])
intersection=iw*ih
union=4+4-intersection
step('Alan hesabı','Kesişim ve birleşim.',[intersection,union])
iou=intersection/union
step('NMS kararı','Eşik eşitliğinde bu örnek bastırmaz.',{'IoU':iou,'tutulan':[0] if iou>threshold else [0,1]})
""",'NMS sıralı greedy seçim yapar. mAP ise tahminlerin GT ile eşleşme kalitesini ayrı ölçer.','xywh genişlik ve yüksekliği sağ alt koordinat gibi kullanma.')
reading('20.4',"""
    Birleşimi iki alanı toplamaktan çıkar
    Shift=1 ise x kesişim aralığı [1,2], uzunluğu 1. y aralığı [0,2], yüksekliği 2. Kesişim 2, her alan 4, birleşim 4+4−2=6. IoU 1/3. NMS threshold=0,2 için a tutulur, b bastırılır. Eşik 0,5 ise ikisi de kalır.
---
    API ve ölçek protokolü
    torchvision.ops.nms(boxes,scores,iou_threshold) aynı sınıfa ait xyxy kutular ve aynı sayıda skor alır. Sınıflar tek çağrıda bağımsız işlenecekse batched_nms sınıf id de alır. Bir kutunun valid x2>x1, y2>y1 koşulunu kontrol et, resize sonrası koordinatları dönüştür. Eşit skorların seçim sırası cihazlar arası aynı olmayabilir.
""")

walk('20.5','Segmentation’da Dice ve IoU paydaları','Küçük bir piksel tahminini hedef maskeyle karşılaştırıyorum. Eşik değişince confusion sayıları mIoU ve Dice’a yansıyor.',
[p('threshold',[0.25,0.5,0.75],'Ön plan olasılığı bu eşikten büyük/eşitse prediction 1.'),p('ignore',[False,True],'True ise son piksel metric dışı.')],"""
probs=[.05,.8,.3,.65,.9,.4]
t=[0,1,1,0,1,0]
pairs=[(truth,int(prob>=threshold)) for truth,prob in zip(t,probs)]
if ignore: pairs=pairs[:-1]
step('Piksel karşılıkları','Her satır [hedef,tahmin].',pairs)
tp=sum(a==b==1 for a,b in pairs)
fp=sum(a==0 and b==1 for a,b in pairs)
fn=sum(a==1 and b==0 for a,b in pairs)
tn=sum(a==b==0 for a,b in pairs)
step('Confusion','Satırlar gerçek sınıf, sütunlar tahmin.',[[tn,fp],[fn,tp]])
step('Ön plan ölçümleri','IoU TP/(TP+FP+FN), Dice 2TP/(2TP+FP+FN).',{'IoU':tp/(tp+fp+fn),'Dice':2*tp/(2*tp+fp+fn)})
""",'Piksel başına kayıp logits kullanır. Hard metric eşik veya argmax sonrası maskeden ölçülür.','ignore_index işaretini loss ve metrikte aynı uygula, boş sınıf politikasını raporla.')
reading('20.5',"""
    Dice ve IoU aynı confusion’dan geliyor
    Eşik 0,5 iken TP=2, FP=1, FN=1, TN=2. Foreground IoU 2/4=0,5. Dice 4/(4+1+1)=2/3. mIoU için background IoU’yu da hesaplayıp geçerli sınıfların ortalamasını alırsın. Birleşim 0 ise sınıf atlama veya ayrı tanım protokolün parçasıdır.
---
    Kayba verilecek shape
    Binary logits [N,1,H,W] ve float hedef aynı shape. BCEWithLogitsLoss ham logits’ten stabil hesap yapar, sigmoid’i önce çağırma. Multiclass CE logits [N,C,H,W], long hedef [N,H,W]. Soft Dice, sigmoid/softmax olasılıklarını toplar; eşiği loss içinde kullanmaz. Weight ve pos_weight eksenlerinin maskeye doğru broadcast ettiğini kontrol et.
""")

walk('21.1','Next-token hedefini ve maskeyi elde et','Dizileri pad etmeden önce bir adım kaydırıyorum. Çıktı hedefi maskesi yalnız gerçek token çiftlerini sayıma alıyor.',
[p('pad',[0,-1,99],'Sağ dolgu için token id.'),p('length',[2,3,4],'İkinci dizinin seçilecek gerçek uzunluğu.')],"""
raw=[[4,6,9,2,3],[8,5,7,4][:length]]
x=[row[:-1] for row in raw]; y=[row[1:] for row in raw]
size=max(map(len,x))
step('Kaydırmadan önce','Her satır özgün token dizisi.',raw)
step('Input ve target','Her kayıt için input token t, target token t+1.',{'input':x,'target':y})
step('Pad target ve maske','Hedef uzunluğu özgün uzunluğun bir eksiği.',{'target':[row+[pad]*(size-len(row)) for row in y], 'valid':[[i<len(row) for i in range(size)] for row in y]})
""",'Perplexity paydası geçerli hedef token sayısıdır.','Maskeyi girdi boyuna göre değil kaydırılmış hedef boyuna göre kur.')
reading('21.1',"""
    Shape’te token ve feature farklıdır
    [B,T] long token id embedding’e girer ve [B,T,D] float olur. Batch-first ile zaman ekseni 1. pad_sequence bir ortak T üretir fakat gerçek lengths ayrı taşınmalı. Girdi [4,6,9] ise x=[4,6], y=[6,9]. Başlangıç veya EOS ekliyorsan tekrar uzunluk ve hedefi test et.
---
    Loss’ta doğru payda
    Bir kayıt dört, diğeri bir geçerli target içeriyorsa toplam NLL’i beşe böl. İki kayıt loss’larının ortalaması örnek ağırlıklıdır, token ağırlıklı değildir. Padding id vocabulary’ye ait olsa bile ignore_index veya mask ile çıkar. Farklı uzunluklar çoksa benzer uzunluklu örnekleri aynı gruba al.
""")

t('21.2','RNN state’ini ve birikimli gradyanı izle','Üç zaman adımında tanh recurrence hesaplıyorum. Detach ile geçmişin gradient yolunu son adımdan kesmenin etkisini görüyoruz.',
[p('weight',[0.5,1.,1.5],'Önceki hidden state’in katsayısı.'),p('truncate',[False,True],'True ise her adımın state’i sonraki adımda detach edilir.')],"""
import torch
x=torch.tensor([.2,.4,-.1],requires_grad=True)
h=torch.tensor(0.)
for i,item in enumerate(x):
    old=h.detach() if truncate else h
    h=(weight*old+item).tanh()
    step(f'Zaman {i}','h_t = tanh(w·h_prev + x_t).',h.item())
h.backward()
step('Girdi gradient’leri','Son state loss için zaman adımlarına iletilen katkılar.',x.grad.tolist())
""",'Ağırlıklar bütün zamanlarda paylaşılır, state ardışık akar.','Detach değer değişikliğine değil geri yayılımın sınırına neden olur.')
reading('21.2',"""
    Forward’daki üç bağı sırayla yaz
    Vanilla RNN’de h_t=tanh(x_t W_ihᵀ+b_ih+h_{t−1}W_hhᵀ+b_hh). h0 sıfır veya taşınan durum. Bir adımlık x [B,D], h [B,H]. torch.nn.RNN(input_size,hidden_size,num_layers,nonlinearity,bias,batch_first,dropout,bidirectional) bu yapıyı dizi boyunca yürütür. batch_first input/output’u değiştirir, h_n eksenini değiştirmez.
---
    BPTT zincirinin uzunluğu
    Son h’nin ilk x’e etkisi aradaki tanh türevleri ve recurrent ağırlıkların tekrar çarpımına bağlıdır. Bu çarpımlar çok küçük veya büyük olabilir. Truncated BPTT’de her zaman adımı değil belirli chunk sınırında detach yapmak daha pratiktir. Hidden değerini ileri taşımak ile gradient geçmişini taşımak ayrı karardır.
""")

t('21.3','LSTM forget gate açık veya kapalıyken c ne olur?','Tek verilen gate değerlerinden i,f,g,o hesaplayıp c ve h güncellemelerini görüyoruz; ardından GRU’nun z karışımı için sayı üretiyorum.',
[p('forget_logit',[-3.,0.,3.],'Forget gate ön aktivasyonu f=sigmoid(logit).'),p('previous',[0.,1.,3.],'Önceki LSTM cell state c_prev ve GRU örneği için eski h.')],"""
import torch
f=torch.sigmoid(torch.tensor(forget_logit))
i,o,g=.5,.8,.6
step('Gate’ler','[i,f,g,o] sırası ve f değeri.',[i,f.item(),g,o])
c=f*previous+i*g
h=o*c.tanh()
step('LSTM state','Yeni c ve dışarı okunan h.',[c.item(),h.item()])
new=(1-f)*g+f*previous
step('GRU karışımı','Aynı sigmoid örneğinde update z=f, candidate=g.',new.item())
""",'LSTM ayrı c,h taşır. GRU tek h ve farklı reset/update yolları kullanır.','Native LSTM gate sırası i,f,g,o; PyTorch GRU r,z,n. Ağırlık aktarımında sırayı kontrol et.')
reading('21.3',"""
    Bellek ve çıktı ayrı
    i giriş katsayısı, f saklama katsayısı, g aday, o çıktı katsayısı. c=f·c_prev+i·g. h=o·tanh(c). f≈1 ve i≈0 olursa cell state büyük ölçüde korunur, o küçükse h yine az olabilir. LSTMCell(input_size,hidden_size,bias) bir timestep’te (h,c) alır ve döndürür.
---
    GRU’da candidate terimini ayır
    PyTorch GRU’da n=tanh(x_n+r·h_n_linear), sonraki h=(1−z)·n+z·h_prev. z yüksekse eski h korunur. Bazı kaynaklar reset’i recurrent matris çarpımından önce uygular; iki formül genel olarak aynı değildir. Kendi hücrenin forward ve gradient’ini ilgili native referansla aynı gate sırası ve bias sözleşmesinde sınamalısın.
""")

t('21.4','Pack ve unpack ile hangi satırlar gerçekten çalışır?','İki değişken uzunluklu diziyi pack ediyorum. Batch size izi ve unpack edilmiş pad değerleri ile son geçerli konumu okuyorum.',
[p('short',[1,2,3],'İkinci dizinin gerçek uzunluğu.'),p('padding',[0.,-1.],'Unpack sonrasında eksik konumlara yazılan değer.')],"""
import torch
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
x=torch.tensor([[1.,2.,3.,4.],[5.,6.,7.,8.]])
lengths=torch.tensor([4,short])
packet=pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False)
step('Aktif batch adetleri','Her zamanda kaç örnek gerçekten işlendi?',packet.batch_sizes.tolist())
step('Packed veri','Zaman adımında aktif örneklerin sıralı değerleri.',packet.data.tolist())
unpacked,_=pad_packed_sequence(packet,batch_first=True,padding_value=padding)
step('Unpack ve son geçerli hücre','Her örnekte index length−1.',{'batch':unpacked.tolist(),'last':unpacked[torch.arange(2),lengths-1].tolist()})
""",'Packed input verimli hesap, maskeli loss doğru ölçüm sağlar.','En son T−1 sütunu kısa dizi için gerçek son state değildir.')
reading('21.4',"""
    pack_padded_sequence sözleşmesi
    input [B,T,features], lengths CPU Tensor veya liste, batch_first=True. Sabit örnekte lengths [4,1] olunca batch_sizes [2,1,1,1]. Bazı uzunluklar sırasızsa enforce_sorted=False iç sıralamayı yönetir. Uzunluklar pozitif olmalı. pad_packed_sequence total_length ile sabit T’ye pad edebilir.
---
    Bidirectional hidden’ı doğru oku
    h_n shape [layers×directions,B,H]. Son epoch state’ini [layers,directions,B,H] şeklinde aç ve iki yönü ayrı çıkar. Bidirectional model gelecek konumları da okuduğu için causal dil modelinde bilgi sızıntısı yaratır. Sınıflandırma veya offline encoder gibi iki yönlü bağlamın uygun olduğu görevlerde kullan.
""")

t('21.5','Causal Conv1d geleceği neden okumaz?','Son iki girdiyi artırıyorum. Sol padding kullanan kernel’in önceki çıktıları değişmemeli.',
[p('dilation',[1,2,3],'Kernel tap’lerinin zaman aralığı.'),p('side',['left','symmetric'],'Causal left pad ya da karşılaştırmak için simetrik pad.')],"""
import torch
from torch.nn import functional as F
x=torch.arange(1.,9.).reshape(1,1,8)
w=torch.tensor([[[1.,0.,-1.]]])
p=2*dilation
bounds=(p,0) if side=='left' else (p//2,p-p//2)
original=F.conv1d(F.pad(x,bounds),w,dilation=dilation)
modified=x.clone(); modified[:,:,-2:]+=100
alt=F.conv1d(F.pad(modified,bounds),w,dilation=dilation)
step('Padding','Sol ve sağ konum sayısı.',list(bounds))
step('Çıktı farkı','Yalnız gelecekteki iki input değerini değiştirdik.',(alt-original).flatten().tolist())
step('Prefix kontrolü','İlk altı konumun korunması causal kuraldır.',torch.equal(original[:,:,:6],alt[:,:,:6]))
""",'Sol pad d·(K−1) ise y_t yalnız t ve geçmişi görür.','Simetrik padding çıktı shape’ini doğru tutabilir fakat geleceği kapatmaz.')
reading('21.5',"""
    Zaman boyutunu son eksene taşı
    Conv1d girdi [B,C,T] bekler. Embedding veya feature [B,T,C] ise önce transpose(1,2). Dilation 2 ve kernel 3 için t konumunda t−4,t−2,t tap’leri, 4 sol pad yardımıyla kullanılır. Tahmin hedefi next step ise target kaydırması yine bir adım uygulanır.
---
    Eğitim ve streaming performansı
    TCN tüm hazır girişleri paralel işler. RNN h_t hesaplanmadan h_{t+1} üretilemez. Streaming’de TCN her katmanın yakın geçmiş buffer’ı, RNN tek adım state’ini taşır. Birini seçerken havuzlanan throughput ve online tek adım gecikmesini ayrı ölç.
""")

t('22.1','Bir query üç key’den neyi toplar?','İki farklı sorgu yönü veriyorum. QKᵀ skorları, softmax ağırlıkları ve V katkılarını tek sorgu için elle ayırıyoruz.',
[p('direction',[('Birinci anahtar',[2.,0.]),('İkinci anahtar',[0.,2.]),('Eşit',[1.,1.])],'Q yönü, hangi key ile nokta çarpımı yükselteceğimizi belirler.'),p('value_scale',[1.,3.],'V değerlerini ölçekler, QK skoruna dokunmaz.')],"""
import torch
q=torch.tensor([direction])
k=torch.tensor([[1.,0.],[0.,1.],[-1.,-1.]])
v=torch.tensor([[4.],[8.],[-3.]])*value_scale
score=q@k.T
prob=score.softmax(-1)
step('Skorlar','Her key için q0·k0+q1·k1.',score[0].tolist())
step('Olasılık ağırlıkları','Toplamı 1 olan softmax key ekseninde.',prob[0].tolist())
step('Value katkıları','Her key için ağırlık×value.',(prob[0]*v[:,0]).tolist())
step('Retrieval sonucu','Value katkıları toplanır.',(prob@v).item())
""",'Key eşleştirme, value taşınan içerik. Dv, Dk’den farklı olabilir.','Softmax’ı query ekseninde alırsan her query key’ler üzerinden normalize edilmez.')
reading('22.1',"""
    Diktörtgen skor matrisi
    Q[B,Lq,Dk], K[B,Lk,Dk] ve V[B,Lk,Dv]. K son iki ekseni yer değiştirdikten sonra [B,Dk,Lk], Q ile matmul sonucu [B,Lq,Lk]. Her query’nin Lk değeri normalize edilir. [B,Lq,Lk]@[B,Lk,Dv] sonucu [B,Lq,Dv]. Lq ile Lk eşit olmak zorunda değildir.
---
    Value değişikliği neden ağırlığı değiştirmez?
    direction=[2,0] için skor [2,0,−2]. V’yi iki kat yapsan skor aynı ve sonuç iki kat. K’yi değiştirirsen skor değişebilir ama taşınan içerik V’den okunur. Tek key olduğunda olasılık 1’dir. Böyle küçük örnekler yerleşim ve softmax hatalarını hızlı yakalar.
""")

t('22.2','√D ile normalizasyonun etkisini ölç','Aynı query ve key değerleri farklı boyutlara tekrar ediliyor. Scaled ve unscaled olasılıkların nasıl sivrildiğini görüyoruz.',
[p('d',[2,8,32],'Query/key head dimension.'),p('scaled',[True,False],'True ise skor /√D. False yalnız pedagojik karşılaştırma.')],"""
import torch
from torch.nn.functional import scaled_dot_product_attention
q=torch.ones(1,d)
k=torch.stack((torch.ones(d),torch.zeros(d),torch.full((d,),-.25)))
v=torch.tensor([[1.],[4.],[9.]])
score=q@k.T
scale=d**-.5 if scaled else 1.
step('Ham skor','Bu kontrollü girdide dot product D ile büyür.',score[0].tolist())
prob=(score*scale).softmax(-1)
step('Ağırlıklar','Skorlar scale çarpanı sonrasında normalize edildi.',prob[0].tolist())
step('Native SDPA','Aynı scale verilirse dönen weighted value.',scaled_dot_product_attention(q[None],k[None],v[None],scale=scale).item())
""",'Bağımsız birim varyans assumption altında skor ölçeği √D ile büyür.','Bölme için Lk değil head feature D kullanılır.')
reading('22.2',"""
    Skor ölçeğinden gradient’e
    Başlangıçta q ve k bileşenleri bağımsız, sıfır ortalama ve birim varyans varsayılırsa dot product D bağımsız terimi toplar ve varyans D olur. √D’ye bölmek standart sapmayı 1’e yaklaştırır. Bu örnekte bilerek aynı değerler tekrarlandığından ham skor D ile doğrusal büyür; amaç sayısal sivrilmeyi görmek.
---
    SDPA çağrısını kur
    scaled_dot_product_attention(query,key,value,attn_mask=None,dropout_p=0.0,is_causal=False,scale=None,enable_gqa=False) genellikle [B,H,L,D] alır. scale None ile 1/√D. Referans yaz: QKᵀ · scale, mask, key ekseninde softmax, @V. Output’un yanında aynı upstream gradient ile Q,K,V türevlerini de karşılaştır.
""")

t('22.3','Cache ofsetiyle causal maske çiz','Üç query ve geçmiş key’ler için bool izin matrisini kuruyorum. Padding ve yanlış ofsetin hangi hücreleri kapattığını deneyelim.',
[p('past',[0,2,4],'Cache içindeki önceki key adedi.'),p('use_offset',[True,False],'True query konumları past+i. False sol üst üçgen karşılaştırması.'),p('padding',[0,1],'Sondaki geçersiz key adedi.')],"""
import torch
L=3
q=torch.arange(L)+(past if use_offset else 0)
k=torch.arange(L+past)
causal=k[None,:]<=q[:,None]
step('Mutlak konumlar','Query ve key sıraları.',{'query':q.tolist(),'key':k.tolist()})
step('Causal izin','True, key[j]≤query[i] ise.',causal.tolist())
valid=k<L+past-padding
allowed=causal & valid[None,:]
step('Birleşik maske','Causal ve gerçek key koşulları AND.',allowed.tolist())
""",'SDPA bool mask True=izin; MultiheadAttention bool mask True=engelle.','Lq≠Lk halinde mutlak query ofsetini doğru hizala.')
reading('22.3',"""
    Cache ile ızgara neden dikdörtgen?
    past=2 ve üç yeni token olduğunda query konumları [2,3,4], key konumları [0,1,2,3,4]. İlk satır ilk üç key’e bakabilmeli. Query indeksi 0,1,2 alınırsa yanlış sol üst maskede ilk satır yalnız key 0’a bakar. Bu hata full prefix ile cached logits parite testinde görülür.
---
    Tümü kapalı satırın davranışı
    Additive mask izinli için 0, kapalı için −∞. Tamamen kapalı satırda düz softmax NaN üretir. Referans hesapta softmax öncesi o satıra sıfır skor ver, ardından olasılıkların tamamını sıfırla. Kullanılan SDPA backend’inin boş satır davranışını küçük testle doğrula. Padded query’yi loss’tan da çıkar.
""")

walk('22.4','MHA, GQA ve MQA head eşlemesini çiz','Sekiz query head için 8, 2 veya 1 KV head seçiyorum. Eşlemeyi ve teorik KV cache byte değerini gösteriyorum.',
[p('kv_heads',[8,2,1],'8 MHA, 2 GQA, 1 MQA. Hq 8 sabit.'),p('tokens',[16,64,128],'Cache uzunluğu. Batch 1, head dim 16, FP16 2 byte.')],"""
hq=8
group=hq//kv_heads
mapping=[i//group for i in range(hq)]
step('Query → KV eşleme','Sıra query head id, değer onun KV head id’si.',mapping)
bytes_used=2*tokens*kv_heads*16*2
step('Cache byte hesabı','K ve V birlikte iki tensör, tek katman ve tek örnek.',bytes_used)
step('Açık tekrar karşılaştırması','repeat_interleave referansı geçici olarak K,V’yi Hq head’e genişletebilir.',2*tokens*hq*16*2)
""",'Referans gruplamayı repeat_interleave ile gösterir. Native GQA desteği cihaz/backend seçimine bağlı.','repeat ile repeat_interleave head sırasını farklı üretir.')
reading('22.4',"""
    Başları nasıl yerleştiriyoruz?
    Q projection sonrası [B,L,Hq,Dh], attention için transpose ile [B,Hq,L,Dh]. K ve V [B,Hkv,L,Dh]. Hq tam Hkv katı olmalı. Hq=8 Hkv=2 için Q0–3 KV0, Q4–7 KV1 kullanır. Attention sonucu head ve token eksenlerini geri taşıyıp [B,L,Hq·Dv] birleştirilir.
---
    Ölçülmüş performans ve teorik maliyet
    Cache 2×B×L×Hkv×Dh×byte (Dk=Dv). Açık repeat bu tasarrufu geçici bellekte azaltabilir. Native SDPA enable_gqa=True için backend, Dv ve dtype kısıtlarını kontrol et. Doğruluğu head başına farklı sentinel value’ları ile sınayıp hız ve peak allocation’ı ayrı ölç.
""")

walk('22.5','Cross-attention skor matrisi ne kadar yer tutar?','Decoder sorgu sayısı ile encoder bellek uzunluğunu değiştiriyorum. Teorik naif ara tensör belleğini hesaplıyoruz.',
[p('lq',[4,16,64],'Decoder query uzunluğu.'),p('lk',[16,64,256],'Encoder key/value uzunluğu.'),p('bytes_per',[2,4],'Eleman başına byte. 2 FP16/BF16, 4 FP32.')],"""
batch,heads,dv=2,4,16
step('Skor tensörü shape','B, head, decoder query ve encoder key.',[batch,heads,lq,lk])
step('Teorik score belleği','Yalnızca bir açık score matrisi. Probability ayrı materialize edilebilir.',batch*heads*lq*lk*bytes_per)
step('Çıktı shape’i','Key uzunluğu @V ile indirgenir, query uzunluğu kalır.',[batch,heads,lq,dv])
""",'Fused backend tam skor matrisini belleğe yazmadan hesaplayabilir.','Formüldeki skor byte değeri gerçek peak memory ölçüsü değildir.')
reading('22.5',"""
    Cross ile self attention kaynağı
    Self attention’da Q,K,V aynı token dizisinden gelir. Cross attention’da Q decoder, K ve V encoder belleğinden çıkar. Encoder’da padding maskesi key eksenine yayılır. Decoder causal maskesi kendi self-attention katmanında farklı bir sözleşmedir.
---
    Hesap ve bellek ölçümünü ayır
    Naif [B,H,Lq,Lk] score eleman sayısı uzunluklarla çarpılır. Bloklu kernel ara probability ve score belleğini azaltabilir ama teorik çarpım hâlâ maliyet göstergesidir. Aygıt, dtype, mask, head dim, ısınma ve senkronizasyonu sabit tut. sdpa_kernel ile backend seçmeye çalışırken desteklenen kombinasyonları kaydet.
""")

walk('23.1','RoPE açısını bir vektör üzerinde gör','İki boyutlu bir query ve key’i konuma göre döndürüyorum. Birlikte kaydırınca nokta çarpımının neden yalnız göreli konuma bağlı kaldığını okuyalım.',
[p('query_pos',[0,1,3],'Query mutlak konumu.'),p('key_pos',[0,1,2],'Key mutlak konumu.'),p('freq',[0.25,1.0],'Her konum adımı başına radyan.')],"""
import math
q=[math.cos(query_pos*freq),math.sin(query_pos*freq)]
k=[math.cos(key_pos*freq),math.sin(key_pos*freq)]
step('Döndürülmüş vektörler','Başlangıç (1,0). Her satır [cos θ,sin θ].',[q,k])
dot=sum(x*y for x,y in zip(q,k))
step('QK skoru','İki birim vektörün dot product’ı açı farkının cos değeridir.',dot)
step('Göreli ifade','İki konumu birlikte kaydırırsan fark korunur.',math.cos((query_pos-key_pos)*freq))
""",'RoPE Q ve K çiftlerini döndürür. ALiBi score’a key uzaklığına bağlı bias ekler.','Cache’de rotary position id’lerini sıfırlamak full prefix paritesini bozar.')
reading('23.1',"""
    Aynı içerik, farklı konum sinyali
    Learned embedding tablo pozisyonunu token embedding’e toplar. Sinusoidal yöntemde her çifte farklı frekansta sin/cos eklenir; tabloda öğrenilmiş max position sınırı yoktur ama uzun bağlam başarısı garanti edilmez. RoPE bu sin/cos’ları Q,K çiftlerinin dönüşümünde kullanır. V değeri standart rota içinde döndürülmez.
---
    ALiBi ve bölümleme politikası
    ALiBi causal j≤i konumlarında skor’a −slope×(i−j) ekler; slope head’e göre seçilir. Pad ve BOS/EOS konum id kurallarını açık tut. Bir modelin prefill ve cache geçişleri aynı mutlak RoPE ofsetini kullanmalı. Positional yöntemleri sabit model ve eğitim uzunluğunda, sonra daha uzun heldout dizilerde ayrı karşılaştır.
""")

t('23.2','Encoder ve decoder aynı tokenlara bakabilir mi?','Üç tokenlı bir girdide encoder self, decoder causal ve encoder-decoder cross attention erişim matrislerini karşılaştırıyorum.',
[p('kind',['encoder','decoder','cross'],'Encoder iki yönlü, decoder causal, cross encoder belleğine erişir.'),p('pad_last',[False,True],'Son key pozisyonu geçersiz olsun.')],"""
import torch
lq,lk=3,4 if kind=='cross' else 3
query=torch.arange(lq)
key=torch.arange(lk)
mask=(key[None,:]<=query[:,None]) if kind=='decoder' else torch.ones(lq,lk,dtype=torch.bool)
step('Kaynak uzunlukları','Lq target sorgu; Lk self veya encoder kaynağı.',[lq,lk])
if pad_last: mask[:,-1]=False
step('İzin matrisi','Satır query, sütun key. Causal ve padding ayrı kurallardır.',mask.tolist())
step('Residual şekli','Attention sonrası query zaman ekseni korunur. B=1,D=8.',[1,lq,8])
""",'Decoder self-attention ve cross-attention aynı block’ta farklı çağrılar olarak durabilir.','Decoder’da gelecek target token’ların açık olması next-token ölçümünü geçersiz kılar.')
reading('23.2',"""
    Üç model yolunu sırala
    Encoder: embedding+position → self-attention → FFN. Decoder-only: embedding+position → causal self-attention → FFN → vocab logits. Encoder-decoder’da decoder causal self-attention’dan sonra encoder memory’ye ayrı cross-attention yapar. Norm, residual ve dropout her alt blokta tasarıma göre yer alır.
---
    Mock diziden gerçek shape’e
    Decoder x=[B,L,D], vocab output [B,L,V]. Loss için target [B,L] long, CE’ye önce softmax çağırma. ModuleList katmanları kayıt altında tutar, forward döngüsünü sen yazarsın. Üç test kur: padding key etkisizliği, decoder prefix invariance ve cross-attention’da Lq≠Lk şekli.
""")

t('23.3','Norm sırası residual sonucu nasıl değiştirir?','Aynı x ve basit affine alt dal ile pre-norm ve post-norm hesaplıyorum. Normun hangi vektörü gördüğünü adım adım ayırıyorum.',
[p('mode',['pre','post'],'Pre x+F(Norm(x)); post Norm(x+F(x)).'),p('factor',[.5,1.,2.],'Basit alt fonksiyonun lineer katsayısı.')],"""
import torch
from torch.nn.functional import layer_norm
x=torch.tensor([1.,2.,4.])
norm=lambda v:layer_norm(v,(3,))
source=norm(x) if mode=='pre' else x
step('Alt dal girdisi','Pre-norm önce x’i merkezler ve ölçekler.',source.tolist())
branch=factor*source+1
summed=x+branch
step('Residual toplam','Identity x ile F(source) toplanır.',summed.tolist())
step('Blok çıktısı','Post-norm toplamı normalize eder.',(summed if mode=='pre' else norm(summed)).tolist())
""",'SwiGLU ayrı değer ve SiLU gate projeksiyonları kullanır.','Pre/post norm kıyasına final norm, init, dropout ve öğrenme oranı ayarlarını da kaydet.')
reading('23.3',"""
    Norm yerini ve boyutunu izole et
    Pre-norm’da x identity kola dokunmadan gider, F(Norm(x)) yan dalı oluşur. Post-norm toplam y’de mean/std hesaplar. Bu nedenle identity katkısı son normun türevinden geçer. LayerNorm son feature ekseni üzerinde ortalama çıkarır, RMSNorm çıkarmaz. Norm eps ve dtype küçük normlarda önemli.
---
    FFN üzerinde yapmak istediğin işi seç
    Normal FFN Linear(D,Dff), GELU, Linear(Dff,D). SwiGLU (a,b)=iki projeksiyon, down(a·SiLU(b)). Aynı Dff ile üç doğrusal ağırlık kullanıldığından parametre sayısı artar. Parametre bütçesi eşlemesi için Dff ayarını ayrı seç. Tek token FFN’i kendi başına test edip sonra residual içinde çalıştır.
""")

t('23.4','Görüntüden patch token çıkar','8×8 tek kanallı küçük görüntünün patch grid’ini oluşturuyor, ilk patch içeriğini ve CLS dahil token sayısını gösteriyorum.',
[p('patch',[2,4,8],'Patch kenarı. Aynı değeri kernel ve stride olarak kullanıyoruz.'),p('cls',[True,False],'Başına öğrenilebilir bir CLS slotu eklenip eklenmeyeceği.')],"""
import torch
from torch.nn.functional import unfold
x=torch.arange(64.).reshape(1,1,8,8)
patches=unfold(x,kernel_size=patch,stride=patch).transpose(1,2)
step('Patch grid','Bir patch satır ve sütun sayısı.',[8//patch,8//patch])
step('İlk patch','İlk düz vektörü orijinal uzamsal patch’e geri aç.',patches[0,0].reshape(patch,patch).tolist())
tokens=patches.shape[1]+int(cls)
step('Attention boyutu','CLS dahil token adedi ve tek head için score hücre adedi.',[tokens,tokens*tokens])
""",'Conv2d kernel=stride=P, düz patch + shared linear projection ile aynı işlemi temsil edebilir.','Positional embedding grid’ini değiştirirken CLS satırını patch ızgarasından ayrı tut.')
reading('23.4',"""
    Patch başına özellikleri say
    8×8 ve P=2 ile 4×4=16 patch, CLS varsa 17 token. İlk patch [0,1;8,9], düz sıra [0,1,8,9]. RGB olsaydı uzunluk 3×P². Embedding projeksiyonu bu vektörü D boyutuna taşır. Çıktı [B,N,D] olup classifier CLS veya uygun pooling okur.
---
    Patch ve çözünürlük seçimi
    Boyut P’ye bölünemiyorsa crop/pad kararını açık uygula. P yarıya düşerse token sayısı yaklaşık dört, naif score alanı 16 kat olur. Konum tablosunda CLS tek satırdır; 2B patch grid’ini yeniden boyutlandırırken önce onu ayır. Sonra patch sırasının H×W reshape ile eşleştiğini parite testiyle doğrula.
""")

t('23.5','Sampling filtresi ve KV cache ofseti','Dört logitten greedy, top-k ve sıcaklık rotasını gösteriyorum. Sonrasında aynı adımın cache içinde görebildiği key pozisyonlarını çıkarıyorum.',
[p('k',[1,2,4],'topk ile tutulan aday sayısı. k=1 greedy gibi davranır.'),p('temperature',[0.5,1.,2.],'Logit bölücüsü. Küçülünce dağılım sivrilir.'),p('past',[0,4],'Prefill’den gelen token sayısı. Bir yeni query var.')],"""
import torch
logits=torch.tensor([3.,2.,1.,0.])
values,indices=torch.topk(logits,k)
prob=(values/temperature).softmax(-1)
step('Tutulan tokenlar','Orijinal vocabulary id’leri.',indices.tolist())
step('Yeniden normalize','Tutulan küme üzerinde logits/temperature softmax.',prob.tolist())
step('Cache key izinleri','Query mutlak past konumunda, tek adımda önceki ve kendi K/V’sini görür.',list(range(past+1)))
""",'Prefill prompt K/V’lerini üretir, decode her adımda yeni K/V ekler.','Top-p birikimli olasılık eşiği, top-k sabit aday sayısıdır.')
reading('23.5',"""
    Önce logits, sonra çekiliş
    Greedy argmax seçer. Top-k en yüksek k logit’i alıp softmax ile tekrar normalize eder. Top-p olasılıkları sıralar, cumsum p’yi ilk geçen token da dahil olacak biçimde en küçük prefix’i tutar. Temperature>0 verilmelidir. EOS veya max_new_tokens durma kuralını dinamik context sınırıyla birlikte uygula.
---
    K/V önbelleğini doğrula
    Tek yeni query tüm mevcut geçmiş key’leri görebilir; chunk sorguları j≤past+i kuralı ister. Her layer kendi K/V’sini taşır. Full prefix ve cache çıktısında dropout kapalıyken logits paritesi test et. Prefill latency ile decode tokens/s ve cache belleğini ayrı raporla.
""")

walk('24.1','Diyagonal SSM’de A’nın sönümünü izle','Tek state için ZOH katsayılarını hesaplıyorum. Sabit örnekleme ve impulse girdisiyle state’in zamana göre azalmasını gösteriyorum.',
[p('a',[-2.,-0.2,0.],'Sürekli state katsayısı. Negatif A sönümlü. Sıfır integratör.'),p('dt',[0.1,0.5,1.],'Örnekleme aralığı Δ.')],"""
import math
ad=math.exp(a*dt)
bd=math.expm1(a*dt)/a if a else dt
step('Ayrık parametreler','A_bar=e^(a·dt), B_bar=expm1(a·dt)/a. Sürekli B=1.',[ad,bd])
h=0
states=[]
for u in [1,0,0,0,0]:
    h=ad*h+bd*u
    states.append(h)
step('Impulse yanıtı','Önce bir giriş, sonra dört sıfır. C=1, D=0.',states)
""",'ZOH her aralıkta girdiyi sabit kabul eder. Adım değişirse ayrık katsayılar değişir.','a=0’da formülü 0/0 bırakma, dt limitini al.')
reading('24.1',"""
    Sürekli durumdan ayrık adıma
    dh/dt=A h+B u, y=C h+D u. Δ aralığında u sabitse A_bar=exp(ΔA), B_bar=∫ exp(sA)B ds. Diyagonal tek modda A<0 ile 0<A_bar<1. Sıfırdan impulse verince ilk state B_bar, sonraki state’ler A_bar ile her adım sönümlenir.
---
    Sayısal kararlılık ve yorum
    a küçükken exp(aΔ)−1 farkı yuvarlanabilir, expm1 bu farkı doğrudan hesaplar. A=0 limiti B_bar=ΔB. Yoğun A için matrix_exp veya blok yöntemi gerekir. Sabit parametreli lineer sistemin impulse yanıtı convolution çekirdeği olabilir; başlangıç state’i sıfır dışıysa ek homojen katkıyı hesaba kat.
""")

walk('24.2','Affine prefix scan neden sırayı korur?','Üç affine dönüşümü zaman sırasıyla bileştiriyorum. Soldan ve sağdan parantezleyip sonra dönüşümleri ters sıraya koymanın etkisini karşılaştırıyorum.',
[p('h0',[0.,1.,3.],'İlk state.'),p('middle',[0.,.5,2.],'Orta dönüşümün a katsayısı.')],"""
def compose(left,right):
    a,b=left
    c,d=right
    return c*a,d+c*b
F=(2.,1.)
G=(middle,3.)
H=(.5,-1.)
prefix=compose(F,G)
step('İlk iki dönüşüm','G(F(h)) katsayıları [a,b].',list(prefix))
left=compose(prefix,H)
right=compose(F,compose(G,H))
step('Parantez karşılaştırması','H∘G∘F aynı zaman sırası iki grupla da aynı.',[list(left),list(right)])
reverse=compose(compose(H,G),F)
step('State karşılaştırması','Doğru sıra ile ters sıra sonucunu h0’da karşılaştır.',[left[0]*h0+left[1],reverse[0]*h0+reverse[1]])
""",'Affine bileşim associative ama commutative değildir.','Doubling adımında yeni a’yı erken b güncellemesinde kullanma; eski snapshot gerekir.')
reading('24.2',"""
    Bileşimi elle çıkar
    F(h)=a·h+b ve G(h)=c·h+d. G(F(h))=ca·h+(c·b+d). Sürekli her konumun prefix’ini görmek için bu çiftleri tara. Identity (1,0). Parantezi değiştirebilirsin ama G ve F’nin sırasını ters çeviremezsin. Dense A matrisleri söz konusuysa A_R A_L sırası daha da önemlidir.
---
    İş ve bağımlılık derinliği
    Doubling uzaklıkları 1,2,4... değiştirir. O(log T) tur ve O(T log T) iş olabilir. Work-efficient scan toplam işi azaltır. Hız farkı bellek, kernel ve T’ye bağlıdır. Float’da farklı parantezleme yuvarlama farkı oluşturur. Serial referans ile çıktı ve gradient’i double ve seçilen toleransla karşılaştır.
""")

walk('24.3','Selective SSM hangi tokenı belleğe yazar?','Üç tokenı aynı A ile okuyor, işaretli tokena farklı delta veriyorum. State kaydı ve token başına readout katsayısını izliyoruz.',
[p('marked',[0,1,2],'Büyük delta verilen zaman adımı.'),p('delta_high',[0.25,1.0,2.0],'İşaretli adımın zaman ölçeği. Diğerlerinde 0,05.')],"""
import math
u=[.2,1.,-.4]
h=0.
for t,value in enumerate(u):
    dt=delta_high if t==marked else .05
    decay=math.exp(-.2*dt)
    drive=dt*value
    h=decay*h+drive
    c=.5 if t==marked else 1.
    step(f'Adım {t}','[delta, decay, giriş katkısı, yeni h, C_t·h].',[dt,decay,drive,h,c*h])
""",'Selective katman girdiden Δ,B,C üretir ve state’i zamanla farklı günceller.','Bu öğretici ΔB girişi tam ZOH B_bar formülü ile aynı değildir.')
reading('24.3',"""
    Yazma ve unutmayı bir adımda gözle
    delta büyükse exp(ΔA) negatif A için küçülür; geçmiş daha hızlı sönebilir. Aynı anda burada kullanılan ΔB·u giriş katkısı büyür. C_t yalnız okuma ağırlığıdır, state update’ini değiştirmek zorunda değildir. Örnekte işaretli tokenın yerini değiştirerek son h’nin neden değiştiğini izle.
---
    Mamba bileşenlerini konumlandır
    Input projection sonrası kısa causal depthwise Conv ve SiLU, selective parameter projection ve selective scan gelir. Ayrı gate ile output projection residual blok tamamlar. Bu ders saf PyTorch referansı gösterir. Hız karşılaştırırken resmî fused kernel ile bu açık geri yayılım yolunun bellek ve zaman maliyetini ayrı raporla.
""")

t('24.4','Düğümleri numaralandır, mesajı hedefte topla','Yönlü kenar listesinden source değerlerini gather edip destination satırlarında index_add uyguluyorum.',
[p('duplicate',[False,True],'True ise 0→1 kenarı iki kez yazılır.'),p('aggregation',['sum','mean'],'Mean her hedefe gelen mesajların sayısına böler.')],"""
import torch
values=torch.tensor([2.,0.,6.,10.])
src=torch.tensor([0,2,1]+([0] if duplicate else []))
dst=torch.tensor([1,1,3]+([1] if duplicate else []))
step('Kenar mesajları','Her satır [source,destination,değer].',list(zip(src.tolist(),dst.tolist(),values[src].tolist())))
total=torch.zeros_like(values).index_add(0,dst,values[src])
degree=torch.bincount(dst,minlength=4)
step('Hedef derecesi','Gelen kenar adedi. İzole hedef 0 olacaktır.',degree.tolist())
step('Agregasyon','İzole düğüm için güvenli payda 1.',(total if aggregation=='sum' else total/degree.clamp_min(1)).tolist())
""",'Message passing: gather, mesaj fonksiyonu, commutative aggregate, güncelleme.','Aynı hedefe önceden yazılmış değeri ezmek sum veya mean ile aynı değildir.')
reading('24.4',"""
    Yönü küçük grafla test et
    edge_index[0]=src, edge_index[1]=dst. 0→1 ve 2→1 mesajlarında kaynak özellikleri [2,6]. Toplam 8, mean 4. Duplicate 0→1 gelirse toplam 10 ve mean 10/3. Yönsüz graf genellikle iki yönü de edge list’te temsil eder.
---
    Eşdeğerlik ve izole düğüm
    Düğüm id’lerini permüte edince edge_list’i de aynı dönüşümle yeniden yaz. Node çıktısı aynı permütasyonu izlemeli. Toplama kenar sırasına duyarsız, ancak duplicate’ler katkı sayılır. İzole düğüm agregasyonu sıfır olabilir; self-loop veya kendi özelliği için ayrı update dalı kurabilirsin.
""")

t('24.5','GCN ve GAT aynı komşuları nasıl ağırlıklandırır?','Üç düğümün ortasındaki hedefe komşu katkılarını çıkarıyorum. Self-loop ve attention logit değişince normalizasyonu karşılaştırıyoruz.',
[p('mode',['gcn','gat'],'GCN derece, GAT hedefe gelen logit softmax kullanır.'),p('self_loop',[True,False],'Orta düğümü kendi mesajına kat.'),p('favor',[0.,2.],'GAT’te sağ komşunun skor ofseti.')],"""
import torch
values=torch.tensor([2.,4.,8.])
neighbors=[0,1,2] if self_loop else [0,2]
degree=torch.tensor([2.,3.,2.]) if self_loop else torch.tensor([1.,2.,1.])
if mode=='gcn':
    weights=(degree[neighbors]*degree[1]).rsqrt()
else:
    logits=torch.tensor([0.,1.,favor])[neighbors]
    weights=logits.softmax(-1)
step('Orta düğümün mesajları','Komşu indeksleri ve özellik değerleri.',{'indeks':neighbors,'değer':values[neighbors].tolist()})
step('Kenar katsayıları','GCN simetrik derece. GAT softmax hedef başına.',weights.tolist())
step('Toplanan özellik','Ağırlıklı mesaj toplamı.',(weights*values[neighbors]).sum().item())
""",'Ayrık graph batch’te ikinci grafın edge indekslerine önceki toplam düğüm sayısını ekle.','GAT softmax’ını bütün graph edge’leri üzerinde alma; normalize her hedefe ayrı yapılır.')
reading('24.5',"""
    Symmetric degree ile softmax farklı normalizasyonlar
    Self-loop varken orta degree 3, uçlar 2. 0→1 katsayısı 1/√(2×3), 1→1 ise 1/3. Toplam katsayıların 1 olması gerekmez. GAT skorları LeakyReLU sonrası aynı hedefin giriş kenarlarında softmax edilir. Bu örnekte direkt skor veriyoruz; gerçek model src ve dst projeksiyonlarından öğrenir.
---
    İndeks ofseti ve değerlendirme
    N=3 graf ardından 2 düğümlü ikinci grafik gelirse ikinci edge 0→1, birleşimde 3→4 olur. batch_id[src]==batch_id[dst] testi graf sızıntısını yakalar. Cora transductive eğitimde bağlantılar görülebilir ancak loss yalnız train_mask etiketleri üzerinden hesaplanır. Validation ile seçimi yap ve test skorunu sonra ölç.
""")
