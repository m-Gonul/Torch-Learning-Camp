t('7.1','Grafın her dalında türevi izle','x değerini iki kola gönderiyorum: doğrusal z=ax+b ve karesel k=z². Yerel türevleri ayrı hesaplayıp x.grad ile karşılaştırıyorum.',
[p('x0',[-2.,0.,3.],'Türevin hesaplandığı leaf değeri.'),p('a',[1.,2.,-3.],'Doğrusal katmanın eğimi dz/dx.')],"""
import torch
x=torch.tensor(x0,requires_grad=True)
z=a*x+1
y=z.square()
step('Forward','z=ax+1 ile y=z². Önce ara değer, sonra skaler çıktı.',[z.item(),y.item()])
step('Yerel türevler','dy/dz=2z ve dz/dx=a.',[2*z.item(),a])
y.backward()
step('Zincir kuralı','x.grad=(2z)×a.',x.grad.item())
""",'Her yolun yerel türevlerini çarp, bir girdiye gelen birden fazla yol varsa katkıları topla.','Skaler olmayan backward çıktısı için seed gradient gerekir. Türevlenebilir hesapta item() ile bir dalı koparma.')

t('7.2','Ara tensörün .grad alanı ne zaman dolar?','x leaf tensöründen u=3x ve y=u² oluşturuyorum. u üzerinde retain_grad seçimini değiştirip leaf ve ara tensör gradyanlarını ayırıyorum.',
[p('retain',[False,True],'u.retain_grad() ara tensör gradient’ini .grad alanında saklar.'),p('x0',[1.,2.,-2.],'Analitik gradyanın okunacağı x değeri.')],"""
import torch
x=torch.tensor(x0,requires_grad=True)
u=3*x
if retain:
    u.retain_grad()
step('Leaf ve ara değer','x doğrudan oluşturuldu. u çarpım sonucu: is_leaf bayrakları.',[x.is_leaf,u.is_leaf])
u.square().backward()
step('Leaf gradyanı','dy/dx=2u×3. Leaf .grad alanına otomatik birikir.',float(x.grad))
step('Ara gradyan','retain_grad varsa dy/du=2u sayısını okuyabilirsin.',float(u.grad) if retain else 'saklanmadı')
""",'grad_fn grafı kuran işlemi, is_leaf birikim noktasını gösterir. requires_grad_ ile izlemeyi açık başlatabilirsin.','Ara tensörde .grad olmaması türevin hiç hesaplanmadığı anlamına gelmez. Saklanmasını ayrıca iste.')

t('7.3','İkinci backward aynı .grad alanını nasıl değiştirir?','İki ayrı forward yapıp aynı leaf parametreye yazıyorum. Mikro adımlar arasında gradyanı sıfırlamanın etkisini gösteriyorum.',
[p('reset',[False,True],'İkinci backward öncesi x.grad=None yap.'),p('multiplier',[1.,2.,4.],'İkinci forward kaybının katsayısı.')],"""
import torch
x=torch.tensor(2.,requires_grad=True)
x.square().backward()
step('Birinci backward','dy/dx=2x, x.grad başlangıçta boştu.',x.grad.item())
if reset:
    x.grad=None
step('İki çağrı arası','Reset varsa sonraki gradient yeni bir alanla başlar.',None if x.grad is None else x.grad.item())
(multiplier*x).backward()
step('Son gradient','İkinci katkı katsayıdır. Reset olmadıysa önceki 4’e eklenir.',x.grad.item())
""",'Yeni forward yeni geçici graf kurar. retain_graph=True aynı grafı tekrar kullanabilmek için saklar.','retain_graph gradient sıfırlamaz ve bellek maliyetini artırabilir. Adım sınırını zero_grad ile yönet.')

t('7.4','VJP ve JVP farklı vektörlere cevap verir','f(x,y)=[x²+y,3y] için Jacobian’ı elle yazıyor, sonra Jv ve Jᵀu ürünlerini autograd ile hesaplıyorum.',
[p('v',[('Yalnız x',[1.,0.]),('Yalnız y',[0.,1.]),('Karışık',[1.,2.])],'JVP’nin girdi uzayındaki yönü. Tangent shape’i x ile aynı.'),p('u',[('İlk çıktı',[1.,0.]),('Her iki çıktı',[1.,1.])],'VJP’nin çıktı uzayındaki ağırlığı. grad_outputs shape’i f(x) ile aynı.')],"""
import torch
from torch.func import jvp
def f(x):
    return torch.stack((x[0].square()+x[1],3*x[1]))
x=torch.tensor([2.,1.],requires_grad=True)
step('Jacobian','Satırlar çıktıları, sütunlar girdileri temsil eder.',[[4,1],[0,3]])
_,forward=jvp(f,(x,),(torch.tensor(v),))
step('JVP','Girdi yönü v ile Jv. Sonuç çıktı uzayındadır.',forward.tolist())
(reverse,)=torch.autograd.grad(f(x),x,grad_outputs=torch.tensor(u))
step('VJP','Çıktı ağırlığı u ile Jᵀu. Sonuç girdi uzayındadır.',reverse.tolist())
""",'JVP bir yönün ileri duyarlılığını, VJP bir çıktı ağırlığının geriye etkisini verir.','autograd.grad sonucu döndürür; .grad birikimi için backward kullanılır.')

t('7.5','Tahmin yolunda hangi kayıtlar tutulur?','Aynı x üzerinde dört yürütme biçiminde y=(2x)² hesaplıyorum. Sonuç değeri aynı kalsa da graf ve inference özelliği değişiyor.',
[p('mode',['default','detach','no_grad','inference_mode'],'detach tek bir tensörün eski graf bağını keser. no_grad ve inference_mode bir kod bloğuna çalışır.')],"""
import torch
x=torch.tensor(3.,requires_grad=True)
if mode=='detach':
    y=(2*x.detach()).square()
elif mode=='no_grad':
    with torch.no_grad(): y=(2*x).square()
elif mode=='inference_mode':
    with torch.inference_mode(): y=(2*x).square()
else:
    y=(2*x).square()
step('İleri değer','Her yol aynı aritmetik değeri üretir.',y.item())
step('Kayıt bayrakları','requires_grad backward bağını, is_inference inference tensor özelliğini gösterir.',{'requires_grad':y.requires_grad,'is_inference':y.is_inference()})
if y.requires_grad:
    y.backward()
step('Leaf sonucu','Backward yolu varsa x.grad sayısal değer alır.',x.grad.item() if x.grad is not None else None)
""",'model.eval() davranış modunu değiştirir. Graf kaydını durdurmak için no_grad/inference_mode ayrıca seçilir.','detach yeni storage kopyası oluşturmayı garanti etmez. inference tensor’lerini eğitim grafına geri sokma kararını test et.')

t('8.1','Gradient ile Hessian arasındaki adım','f(x,y)=x²+xy+3y² için önce iki bileşenli gradient’i, sonra bu gradient’in Jacobian’ı olan Hessian’ı hesaplıyorum.',
[p('x0',[0.,1.,2.],'Birinci koordinat.'),p('y0',[-1.,0.,2.],'İkinci koordinat.')],"""
import torch
from torch.func import jacrev,hessian
def f(v):
    x,y=v
    return x*x+x*y+3*y*y
v=torch.tensor([x0,y0])
step('Fonksiyon değeri','Seçilen noktada skaler f.',f(v).item())
step('Gradyan','[2x+y, x+6y]. Fonksiyonun tüm girdilere duyarlılığı.',jacrev(f)(v).tolist())
step('Hessian','Gradyanın her satırının x ve y türevi. İkinci derecede sabit matris.',hessian(f)(v).tolist())
""",'Jacobian çok çıktı için satır başına bir duyarlılık, Hessian skaler fonksiyon için ikinci mertebe duyarlılık taşır.','ReLU kırılma noktasında klasik ikinci türev varsayma. Kıyas için pürüzsüz bir fonksiyon seç.')

t('8.2','Aynı Jacobian’ı iki türev modu ile kur','Bir vektör dönüşümünde girdi ve çıktı boyutlarını değiştiriyorum. jacfwd ve jacrev sonuçlarının eşitliğini kontrol edip hangi yönlerin işlendiğini sayıyorum.',
[p('sizes',[('Az girdi, çok çıktı',(2,4)),('Çok girdi, az çıktı',(4,2)),('Kare',(3,3))],'İlk sayı giriş boyutu, ikinci sayı çıktı boyutu.')],"""
import torch
from torch.func import jacfwd,jacrev
ins,outs=sizes
matrix=torch.arange(1.,1+ins*outs).reshape(outs,ins)
x=torch.ones(ins)
def f(v):
    return matrix@v.square()
step('Boyut sözleşmesi','J shape [çıktı, girdi].',[outs,ins])
forward=jacfwd(f)(x)
reverse=jacrev(f)(x)
step('İki modun sonucu','x=1 iken J=2×matrix. Satır/kolon düzeni aynı.',forward.tolist())
step('Kavramsal yön sayısı','Forward girdi baz yönlerini, reverse çıktı baz yönlerini izler.',{'JVP_yönü':ins,'VJP_yönü':outs,'parite':torch.allclose(forward,reverse)})
""",'Az girdi için forward veya az çıktı için reverse sık kullanılan ilk tahmindir. Gerçek süreye vektörizasyon ve operatör desteği etki eder.','Fonksiyonu iki modda çağırırken rastgelelik ve in-place state değişiminin karşılaştırmayı bozmadığını doğrula.')

t('8.3','Forward ile backward sözleşmesini kendin yaz','Bir küp işlemini özel autograd.Function olarak yazıyorum. Geri çağrıda üst katmandan gelen gradient ile yerel türevi çarpıyorum.',
[p('x0',[-2.,1.,3.],'Forward içindeki girdi.'),p('upstream',[1.,2.,-1.],'backward sırasında çıkışa uygulanacak çarpan.')],"""
import torch
class Cube(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return x**3
    @staticmethod
    def backward(ctx,grad_out):
        (x,)=ctx.saved_tensors
        return grad_out*3*x.square()
x=torch.tensor(x0,requires_grad=True)
y=Cube.apply(x)
step('Forward','y=x³. x backward için kaydedildi.',y.item())
step('Yerel türev','dy/dx=3x².',3*x0*x0)
y.backward(torch.tensor(upstream))
step('Geri dönen değer','grad_out × dy/dx tek girdi için döner.',x.grad.item())
""",'Bir forward girdisi başına bir backward dönüşü gerekir. Türevlenmeyen veya gerekli olmayan argümanda None dönebilirsin.','Cube.forward doğrudan çağrılırsa autograd.Function bağlantısı kurulmaz. apply kullan.')

t('8.4','Merkezi fark ile analitik türevi karşılaştır','sin(x) için cos(x) türevini referans alıyorum. Epsilon büyüyüp küçüldükçe merkezi fark hatasının nasıl değiştiğini göreceksin.',
[p('eps',[0.1,0.001,1e-8],'Merkezi farkın iki değerlendirmesi arasındaki yarım uzaklık.'),p('dtype_name',['float64','float32'],'Yakın sin değerlerinin çıkarılmasında kullanılacak precision.')],"""
import torch
x=torch.tensor(0.7,dtype=getattr(torch,dtype_name),requires_grad=True)
y=x.sin()
(analytic,)=torch.autograd.grad(y,x)
left,right=(x-eps).sin(),(x+eps).sin()
step('İki forward','f(x−ε) ve f(x+ε), sırayla.',[left.item(),right.item()])
estimate=(right-left)/(2*eps)
step('Karşılaştırma','Analitik gradient ve merkezi fark tahmini.',[analytic.item(),estimate.item()])
step('Mutlak hata','Epsilon aşırı küçükse float32’de iki nokta ayırt edilemeyebilir.',abs(estimate.item()-analytic.item()))
""",'gradcheck sayısal Jacobian ile backward’ı kıyaslar. gradgradcheck ikinci düzey yolu sınar.','Double precision ve ReLU gibi kırılma noktalarından uzak test girdileri kullan.')

t('8.5','Bir hook gradient’i nerede değiştirir?','Aradaki u=2x tensörüne hook bağlıyorum. Geriye gelen dy/du değerini kaydedip ölçekliyorum, x.grad farkını görüyorum.',
[p('scale',[0.,0.5,1.,2.],'Hook’un döndürdüğü yeni gradient = gelen gradient × scale.')],"""
import torch
x=torch.tensor(3.,requires_grad=True)
u=2*x
seen=[]
def scale_gradient(grad):
    seen.append(grad.item())
    return grad*scale
handle=u.register_hook(scale_gradient)
u.square().backward()
step('Hook girdisi','y=u² için dy/du=2u.',seen)
step('Dönüştürülen gradient','Hook u için gelen gradient’i ölçekledi.',seen[0]*scale)
step('Leaf gradyanı','dx yoluna kalan yerel katsayı du/dx=2.',x.grad.item())
handle.remove()
""",'Tensor hook çağrı anında gelen gradient’i izlemek için kullanılabilir. Saved tensor hook’ları backward’a taşınan tensörlerin paketlenmesini yönetir.','Hook’u training adımına tekrar tekrar eklersen müdahaleler birikir. İşin bitince handle.remove() çağır.')

t('9.1','Modülü çağırmak ile forward çağırmak','Küçük bir nn.Module yazıp ona forward hook bağlıyorum. model(x) ve model.forward(x) girişlerinin same sonucu üretmesine rağmen hook davranışını ayırıyorum.',
[p('method',['call','forward'],'call yolu Module.__call__ mekanizmasını ve hook’ları kullanır.'),p('x0',[1.,3.,-2.],'forward için skaler girdi.')],"""
import torch
from torch import nn
class Affine(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.tensor(2.))
    def forward(self,x):
        return self.weight*x+1
model=Affine()
events=[]
hook=model.register_forward_hook(lambda module,args,out:events.append(float(out.detach())))
x=torch.tensor(x0)
step('Kayıtlı parametre','super().__init__ ve Parameter, ağırlığı named_parameters içinde görünür kılar.',[name for name,_ in model.named_parameters()])
y=model(x) if method=='call' else model.forward(x)
step('Forward','x×weight+1.',y.item())
step('Hook olayları','__call__ yolu forward sonrasında hook çalıştırır.',events)
hook.remove()
""",'forward hesaplamayı tanımlar, model(x) modül yaşam döngüsünü işletir.','Katman veya Parameter eklemeden önce super().__init__ çağır.')

t('9.2','Ağırlık, buffer ve sıradan özellik','Bir ağırlık ve iki sabit sayıyı farklı şekillerde kayıt ediyorum. Modeli dtype değişimine sokup hangisinin taşındığını ve checkpoint anahtarlarını görüyorum.',
[p('persistent',[True,False],'register_buffer(name,tensor,persistent=…): state_dict’e girip girmeyeceğini belirler.')],"""
import torch
from torch import nn
m=nn.Module()
m.weight=nn.Parameter(torch.tensor([2.]))
m.register_buffer('offset',torch.tensor([1.]),persistent=persistent)
m.local=torch.tensor([3.])
step('Optimizer görünümü','Yalnız named_parameters olarak kayıt edilen weight.',list(dict(m.named_parameters())))
step('Checkpoint görünümü','Persistent buffer ve parametreler state_dict anahtarı olur.',list(m.state_dict()))
m.to(dtype=torch.float64)
step('Dtype taşıma','Sırayla weight, buffer ve normal attribute.',[str(m.weight.dtype),str(m.offset.dtype),str(m.local.dtype)])
""",'Buffer optimizasyona girmeden device/dtype yönetimine katılır. Persistent=False checkpoint dışı geçici durum içindir.','register_buffer gradyanı otomatik kapatmanın adı değildir. Tensörün requires_grad seçimini gerektiğinde ayrıca yap.')

t('9.3','Liste içindeki katmanlar kayda giriyor mu?','Aynı tipte iki doğrusal katmanı düz Python listesi veya ModuleList ile saklıyorum. Forward’u kodlayıp optimizer’a görünürlüğü karşılaştırıyorum.',
[p('container',['module_list','liste','sequential'],'ModuleList kaydeder ama çağrı sırasını sen yazarsın. Sequential sırayı kendi forward’unda yürütür.')],"""
import torch
from torch import nn
torch.manual_seed(1)
layers=[nn.Linear(2,3),nn.Linear(3,1)]
m=nn.Module()
m.blocks=nn.ModuleList(layers) if container=='module_list' else nn.Sequential(*layers) if container=='sequential' else layers
step('Parametreler','Düz liste içindeki çocuk modüller m tarafından keşfedilmez.',list(dict(m.named_parameters())))
x=torch.ones(1,2)
y=m.blocks(x) if container=='sequential' else m.blocks[1](m.blocks[0](x))
step('Boyut izle','[1,2] → [1,3] → [1,1].',list(y.shape))
step('Toplam ağırlık','Optimizer m.parameters() ile bu sayıda eleman görür.',sum(p.numel() for p in m.parameters()))
""",'ModuleList dinamik sıralama, ModuleDict isimle seçim ve ParameterList ham Parameter dizisi için kullanılır.','Python listesiyle forward çalışabilir ama optimizer, checkpoint ve .to dönüşümleri çocuk katmanı görmeyebilir.')

t('9.4','İki katmanın aynı ağırlığı paylaşması','İki Linear katmanın ağırlığını ya bağlayarak paylaştırıyor ya da aynı değerleri kopyalıyorum. Sonra yalnız ilk ağırlığı güncelliyorum.',
[p('tied',[True,False],'True ise b.weight=a.weight aynı Parameter nesnesini paylaşır, False ise yalnız değerler aynıdır.')],"""
import torch
from torch import nn
m=nn.Module()
m.a,m.b=nn.Linear(2,1,bias=False),nn.Linear(2,1,bias=False)
with torch.no_grad():
    m.a.weight.fill_(1)
    m.b.weight.copy_(m.a.weight)
if tied:
    m.b.weight=m.a.weight
step('Checkpoint anahtarları','İki modül adı da state_dict içinde görünür.',list(m.state_dict()))
step('Parameter kimliği','named_parameters varsayılan olarak paylaşılmış aynı nesneyi bir kez sayar.',list(dict(m.named_parameters())))
with torch.no_grad(): m.a.weight.add_(3)
step('Güncellemenin etkisi','a ve b ağırlık satırları.',[m.a.weight[0].tolist(),m.b.weight[0].tolist()])
""",'Weight tying mimari nesne paylaşımıdır. Checkpoint’i yüklemeden önce aynı paylaşımı kur.','state_dict() değerleri canlı storage’a bağlı olabilir. Anlık durum gerekiyorsa clone/deepcopy veya güvenli serileştirme kullan.')

t('9.5','Bir forward hook çıktıyı nasıl gözler?','Linear katmanı belirli bir ağırlıkla çalıştırıyorum. Forward hook içinde giriş ve çıkışı kaydediyor, istenirse çıkış çarpanı uyguluyorum.',
[p('factor',[1.,0.5,2.],'Hook None döndürürse çıktıyı korur. Buradaki çarpan 1 değilse yeni çıktıyı döndürür.')],"""
import torch
from torch import nn
unit=nn.Linear(2,1,bias=False)
with torch.no_grad(): unit.weight.copy_(torch.tensor([[2.,3.]]))
seen={}
def inspect(module,args,out):
    seen.update(girdi=args[0].tolist(),ham_cikis=out.tolist())
    if factor!=1:
        return out*factor
handle=unit.register_forward_hook(inspect)
result=unit(torch.tensor([[1.,4.]]))
step('Hook kayıtları','Önce ham y=1×2+4×3 okunur. args bir tuple.',seen)
step('Çağıranın aldığı değer','Hook None yerine tensor döndürürse modül çıktısı yer değiştirir.',result.item())
handle.remove()
""",'Forward hook gözlem ve dönüşüm, parametrization ağırlık uzayına bir kısıt eklemek için kullanılan ayrı yollardır.','Hook içinde graf referansı uzun süre tutulursa bellek büyür. Log için detach kullan, handle’ı kaldır.')

t('10.1','Bir Linear katmanın tek çıktı hücresini elle hesapla','x=[2,3] ve iki çıkışlı bir W kuruyorum. Her satırın ürettiği skoru ve bias eklendikten sonraki değeri ayırıyorum.',
[p('bias',[True,False],'Bias etkinse çıkış özelliği başına b_j eklenir.'),p('x1',[3.,0.,-3.],'İkinci giriş özelliğinin değeri.')],"""
import torch
from torch.nn.functional import linear
x=torch.tensor([[2.,x1]])
w=torch.tensor([[1.,2.],[-1.,3.]])
b=torch.tensor([0.5,-1.]) if bias else None
step('Ağırlık satırları','W shape [out_features,in_features]. Her satır ayrı çıktı birimidir.',w.tolist())
step('Nokta çarpımı terimleri','İlk sonuç 2×w00 ve x1×w01 toplamına dayanır.',(x[0]*w[0]).tolist())
step('İki çıktı','F.linear(x,w,b) = x @ w.T + b. Bias satırlar boyunca broadcast edilir.',linear(x,w,b)[0].tolist())
""",'Linear baştaki batch ve zaman boyutlarını korur, son özellik boyutunu dönüştürür.','Matmulda W yönünü kontrol et. nn.Linear ağırlığı [out,in] tutar.')

t('10.2','Aktivasyon eğrisi ve yerel türevi','Negatiften pozitife beş girdiye farklı aktivasyonlar uyguluyorum. Değerlerle birlikte backward duyarlılığını çizdiriyorum.',
[p('activation',['relu','gelu','silu','sigmoid','tanh'],'ReLU negatifleri sıfırlar. GELU ve SiLU pürüzsüz kapı, sigmoid [0,1], tanh [−1,1] aralığına yaklaştırır.'),p('scale',[1.,2.],'Girdi noktalarının ölçeği. Büyük değerler sigmoid ve tanh’ı doyuma iter.')],"""
import torch
from torch.nn import functional as F
x=(torch.tensor([-2.,-1.,0.,1.,2.])*scale).requires_grad_()
fn={'relu':F.relu,'gelu':F.gelu,'silu':F.silu,'sigmoid':torch.sigmoid,'tanh':torch.tanh}[activation]
y=fn(x)
step('Örnek noktalar','Her çubuk ayrı girdi konumu.',x.tolist())
step('Aktivasyon','GELU yaklaşık x·Φ(x), SiLU x·sigmoid(x).',[round(v,5) for v in y.tolist()])
y.sum().backward()
step('Yerel türev','Çıktıları toplamamız her elemanın kendi duyarlılığını ölçek 1 ile gösterir.',[round(v,5) for v in x.grad.tolist()])
""",'Aktivasyon ve loss farklı rollerdedir. GLU iki dala ayırır ve değer dalını sigmoid gate ile çarpar.','ReLU’nun sıfır noktasında PyTorch bir alt türev seçer. Bu bir klasik türev noktası değildir.')

t('10.3','Fan hesabı ile ağırlık aralığını tahmin et','Giriş ve çıkış genişliklerini seçip Xavier ve Kaiming uniform aralıklarını türetiyorum. Sonra sabit seed ile çekilen ağırlık yayılımını kontrol ediyorum.',
[p('mode',['xavier','kaiming'],'Xavier iki fan’ı, Kaiming fan_in ve ReLU gain’i kullanır.'),p('fan_in',[8,32,64],'Linear ağırlığının sütun sayısı. fan_out=32 sabit.')],"""
import math
import torch
torch.manual_seed(7)
w=torch.empty(32,fan_in)
if mode=='xavier':
    bound=math.sqrt(6/(fan_in+32))
    torch.nn.init.xavier_uniform_(w)
else:
    bound=math.sqrt(6/fan_in)
    torch.nn.init.kaiming_uniform_(w,mode='fan_in',nonlinearity='relu')
step('Fanlar','İlk sayı fan_in, ikincisi fan_out.',[fan_in,32])
step('Teorik uniform aralık','Xavier gain=1, Kaiming ReLU gain=√2.',[-bound,bound])
step('Örnek ağırlık istatistiği','Aynı seed ile çekilmiş min, max ve std.',[w.min().item(),w.max().item(),w.std().item()])
""",'Fan seçimi katmanın bağlantı yönüne ve aktivasyona göre yapılır. orthogonal_ ağırlık matrisinin ilgili eksenlerini ortogonal başlatır.','Kaiming formülünü W transpoze kullanılan özel katmanda doğrudan uygulamadan matris sözleşmesini kontrol et.')

t('10.4','Norm hangi eksenlerden istatistik topluyor?','2 örnek, 2 kanal ve 2 zaman konumundan oluşan tensörü dört yöntemle normalize ediyorum. İstatistiğin hangi gruba ait olduğunu takip et.',
[p('method',['batch','layer','group','rms'],'BatchNorm her kanal için batch ve zamanı, LayerNorm son eksenleri, GroupNorm örnek içi kanal gruplarını kullanır. RMSNorm ortalama çıkarmaz.')],"""
import torch
from torch import nn
x=torch.tensor([[[1.,3.],[5.,7.]],[[2.,4.],[10.,12.]]])
layers={'batch':nn.BatchNorm1d(2,affine=False),'layer':nn.LayerNorm((2,2),elementwise_affine=False),
        'group':nn.GroupNorm(2,2,affine=False),'rms':nn.RMSNorm((2,2),elementwise_affine=False)}
y=layers[method](x)
step('Birinci örnek girdisi','İki satır kanal, sütunlar zaman.',x[0].tolist())
step('Birinci örnek normalize','Aynı girdinin seçilen normalization ile çıktısı.',y[0].round(decimals=5).tolist())
step('Kanal başına batch ortalaması','BatchNorm burada kanal başına yaklaşık sıfır verir.',y.mean((0,2)).round(decimals=5).tolist())
""",'Normalization şekli kadar istatistik eksenini de değiştirir. BatchNorm eğitimde batch, değerlendirmede running istatistikleri kullanır.','BatchNorm momentum’u running istatistiğin katsayısıdır; optimizer momentum ile aynı denklem değildir.')

t('10.5','Dropout olasılığı ve eval modu','Birlerin olduğu vektörü dropout’tan geçiriyorum. p ve training değişince sıfır sayısını ve kalan elemanın ölçeğini görüyorum.',
[p('drop',[0.0,0.25,0.5],'Dropout(p): her elemanın bırakılma olasılığı. Kalanlar eğitimde 1/(1−p) ile çarpılır.'),p('training',[True,False],'True eğitim, False değerlendirme davranışı.')],"""
import torch
from torch.nn.functional import dropout
torch.manual_seed(31)
x=torch.ones(8)
y=dropout(x,p=drop,training=training)
step('Girdi','Tüm aktivasyonlar 1 ve şekil sabit.',x.tolist())
step('Maskelenmiş değerler','Sıfırlar bırakılan elemanlar, diğerleri ölçeklenmiş değerler.',y.tolist())
step('Örnek ortalaması','Eğitimde beklenti korunur. Tek örnek ortalamasının 1 olması gerekmez.',y.mean().item())
""",'Dropout eleman, stochastic depth genellikle dal düzeyinde maske uygular. Residual yol x+F(x) kimlik katkısını korur.','Module.eval() nn.Dropout’u kapatır. F.dropout çağrısında training bayrağını açık olarak modele bağla.')

t('11.1','Tek büyük hata üç kaybı nasıl değiştirir?','Bir küçük ve bir büyük regresyon hatası kullanıyorum. MSE, MAE ve Huber’in eleman bazındaki cezalarını ortalamadan önce görüyorum.',
[p('outlier',[1.,4.,8.],'İkinci örneğin tahmin−hedef farkı.'),p('delta',[0.5,1.,2.],'Huber eşiği. Küçük hata dörtgen, büyük hata doğrusal bölgede.')],"""
import torch
from torch.nn import functional as F
pred=torch.tensor([0.5,outlier])
target=torch.zeros_like(pred)
step('Hatalar','Tahmin − hedef.',pred.tolist())
losses=torch.stack((F.mse_loss(pred,target,reduction='none'),F.l1_loss(pred,target,reduction='none'),F.huber_loss(pred,target,reduction='none',delta=delta)))
step('Öğe bazında kayıp','Satırlar MSE, MAE ve Huber. Sütunlar iki örnek.',losses.tolist())
step('Mean reduction','Sırayla MSE, MAE, Huber ortalaması.',losses.mean(1).tolist())
""",'Huber küçük hatada 0,5e², büyük hatada δ·(|e|−0,5δ) verir. delta birim ve veri ölçeğiyle uyumlu olmalı.','reduction=mean eleman sayısı ile böler. Değişken maskeli batch’lerde gerçek paydanın doğru olduğundan emin ol.')

t('11.2','Cross-entropy hedef sınıf olasılığından nerede gelir?','Üç sınıflı skorlardan önce log-probability çıkarıyorum, sonra hedef sınıfın negatif log olasılığını CE ve NLL ile doğruluyorum.',
[p('target_id',[0,1,2],'[0,2] arasında class index. CrossEntropyLoss long hedef bekler.'),p('margin',[0.0,2.0,6.0],'Birinci sınıfa verilen ek logit. Hedef aynı sınıfsa CE düşebilir.')],"""
import torch
from torch.nn import functional as F
x=torch.tensor([[margin,1.,-1.]])
target=torch.tensor([target_id],dtype=torch.long)
logp=x.log_softmax(1)
step('Sınıf olasılıkları','Softmax normalizasyonu üç logit üzerinden yapılır.',logp.exp()[0].tolist())
step('Hedefin log olasılığı','NLL doğru sınıfın log olasılığını işaret değiştirerek alır.',(-logp[0,target_id]).item())
step('İki API sonucu','CE ham logit, NLL log probability bekler.',[F.cross_entropy(x,target).item(),F.nll_loss(logp,target).item()])
""",'CE log_softmax + NLL’yi birleştirir. Bağımsız binary etiketler için BCEWithLogitsLoss sigmoid ve BCE’yi sayısal kararlı biçimde birleştirir.','CrossEntropy’ye softmax çıktısı verme. BCEWithLogitsLoss hedefi logits ile aynı shape’te float ister.')

t('11.3','Pozitif etiket ağırlığı hangi örneği büyütür?','İki bağımsız üç etiketli kayıt için BCEWithLogits kullanıyorum. Aynı ağırlık seçiminin pozitif ve negatif hücreleri farklı etkilediğini göreceksin.',
[p('positive_weight',[1.,2.,5.],'pos_weight pozitif hedef terimine çarpan uygular. Burada bütün label’larda aynı katsayı.'),p('logit',[0.,2.,-2.],'İlk label için skor. Pozitif target ilk satır ve negatif target ikinci satır.')],"""
import torch
from torch.nn import functional as F
x=torch.tensor([[logit,0.,0.],[logit,0.,0.]])
y=torch.tensor([[1.,0.,1.],[0.,1.,0.]])
step('Bağımsız hedefler','Bir satırda birden fazla pozitif etiket olabilir.',y.tolist())
loss=F.binary_cross_entropy_with_logits(x,y,pos_weight=torch.full((3,),positive_weight),reduction='none')
step('Ağırlıklı cezalar','Pozitif hedefin cezası büyütülür, negatif terime aynı çarpan uygulanmaz.',loss.tolist())
step('Örnek ortalamaları','Her kayıt için üç etiketi ayrı ortala.',loss.mean(1).tolist())
""",'Softmax sınıfları yarıştırır. Multi-label için sigmoid her etiketi ayrı değerlendirir. Focal loss kolay örneği (1−p_t)^γ ile bastırır.','pos_weight ile sample weight aynı şey değildir. Class weight ve pozitif ağırlık raporda ayrı yazılmalı.')

t('11.4','Triplet marjı ne zaman kayıp üretir?','Anchor sıfır, positive yakın ve negative değişken. Önce iki L2 uzaklık çıkarıyorum, sonra margin eşiğinin hinge kısmını gösteriyorum.',
[p('negative',[1.,2.,4.],'Negatif örneğin anchor’a uzaklığı.'),p('margin',[0.5,1.,2.],'Negatifin pozitiften en az ne kadar uzak olması gerektiği.')],"""
import torch
from torch.nn.functional import triplet_margin_loss
a=torch.tensor([[0.,0.]])
p=torch.tensor([[1.,0.]])
n=torch.tensor([[negative,0.]])
dp=(a-p).norm(dim=-1)
dn=(a-n).norm(dim=-1)
step('İki uzaklık','Sırayla d(anchor,positive), d(anchor,negative).',[dp.item(),dn.item()])
step('Marj ihlali','d_pos−d_neg+margin. Pozitifse kısıt sağlanmıyor.',(dp-dn+margin).item())
step('Hinge kaybı','max(0,ihlâl). eps=0 sadece bu basit örnekte seçildi.',triplet_margin_loss(a,p,n,margin=margin,p=2,eps=0).item())
""",'Triplet yön ve uzaklık karşılaştırır. margin_ranking_loss iki skor arasındaki yönlü farkı cezalandırır. KL için input log dağılım ve target olasılık sözleşmesini kontrol et.','Tüm negatifler kolay seçilirse margin kaybı sıfır kalabilir. Negative sampling veri protokolünün parçasıdır.')

t('11.5','Maskeli kayıp için gerçek payda','Dört karesel hata oluşturuyorum. Bazı öğeleri maskeliyorum. Sıfırla çarpıp dört elemana bölmenin neden farklı sonuç verdiğini gösteriyorum.',
[p('mask',[('Hepsi',[True,True,True,True]),('İlk iki',[True,True,False,False]),('Hiçbiri',[False,False,False,False])],'True olan öğeler ortalamaya girer.')],"""
import torch
x=torch.tensor([1.,2.,3.,4.],requires_grad=True)
valid=torch.tensor(mask)
each=x.square()
step('Eleman kayıpları','reduction=none davranışı. Henüz ortalama yok.',each.tolist())
numerator=(each*valid).sum()
denominator=valid.sum().clamp_min(1)
step('Maskeli oran','Toplam kayıp ve güvenli geçerli adet.',[numerator.item(),denominator.item()])
loss=numerator/denominator
loss.backward()
step('Gradient','Maskelenmiş konumlarda gradient sıfırdır.',x.grad.tolist())
""",'Maskeyi loss ve metrikte aynı tanımla. Boş bölmede sıfır kayıp ve 0 gradient burada seçilen politikadır.','Ayrık argmax üzerinden doğrudan geriye yayılım bekleme. Differentiable olasılık tabanlı vekil kayıp kullan.')

t('12.1','Öğrenme oranı SGD adımını nasıl değiştirir?','Tek parametre için f=(w−3)² kaybını kuruyorum. Üç adımı aynı x başlangıcından izleyip öğrenme oranının durağanlık veya salınıma etkisini görüyorum.',
[p('lr',[0.1,0.5,0.9,1.1],'SGD adım çarpanı η. w←w−η∇f. Bu kuadratikte lr≥1 yakınsamayı bozar.')],"""
import torch
w=torch.nn.Parameter(torch.tensor(0.))
opt=torch.optim.SGD([w],lr=lr)
step('Başlangıç','Hedef minimum w=3.',w.item())
for i in range(3):
    opt.zero_grad(set_to_none=True)
    loss=(w-3).square()
    loss.backward()
    grad=w.grad.item()
    opt.step()
    step(f'Adım {i+1}','Sırayla güncelleme öncesi loss, gradient ve sonraki w.',[loss.item(),grad,w.item()])
""",'Aynı sabit pozitif eğrilikte η, güncellemenin minimumun hangi tarafına düştüğünü belirler.','zero_grad çağrısının yerini değiştirmek gradient birikimi davranışını değiştirir.')

t('12.2','Zıt gradyanlarda momentum tamponunu izle','Aynı üç gradienti iki farklı yöntemle optimizer’a veriyorum. Momentum tamponu ile gerçek kullanılan güncelleme yönünü karşılaştırıyorum.',
[p('momentum',[0.0,0.5,0.9],'Önceki hızın katsayısı.'),p('mode',['classic','nesterov'],'Nesterov için PyTorch momentum>0 ve dampening=0 ister. Momentum sıfırsa demo normal SGD’ye düşer.')],"""
import torch
w=torch.nn.Parameter(torch.tensor(0.))
opt=torch.optim.SGD([w],lr=0.1,momentum=momentum,nesterov=mode=='nesterov' and momentum>0)
for ix,g in enumerate([2.,-1.,2.],1):
    w.grad=torch.tensor(g)
    before=w.item()
    opt.step()
    state=opt.state[w].get('momentum_buffer')
    step(f'Adım {ix}','Ham g, momentum tamponu ve (w_eski−w_yeni)/lr ile etkin yön.',{'g':g,'tampon':state.item() if state is not None else None,'etkin_yön':round((before-w.item())/0.1,5)})
""",'Dampening=0 için tampon v=μv+g, klasik güncelleme yönü v, PyTorch Nesterov yönü g+μv.','Nesterov seçeneği ilk adımda bile klasik momentum ile aynı yönü kullanmayabilir.')

t('12.3','Adam ve AdamW ilk iki adımda ne kaydeder?','Aynı w ve gradient dizisiyle iki optimizer’ı çalıştırıp exp_avg, exp_avg_sq ve ağırlığı yan yana izliyorum.',
[p('algorithm',['adam','adamw','rmsprop'],'Adam ve AdamW iki EMA taşır. RMSprop karelerin EMA’sıyla ölçekler.'),p('decay',[0.0,0.1],'weight_decay. AdamW parametreyi ayrı küçültür, klasik Adam gradient’e L2 terimi ekler.')],"""
import torch
w=torch.nn.Parameter(torch.tensor(2.))
cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW,'rmsprop':torch.optim.RMSprop}[algorithm]
opt=cls([w],lr=0.05,weight_decay=decay)
for i,g in enumerate([1.,-0.5,1.],1):
    w.grad=torch.tensor(g)
    opt.step()
    state={key:round(value.item(),6) for key,value in opt.state[w].items() if isinstance(value,torch.Tensor)}
    step(f'Adım {i}','Optimizer state, girdi gradient ve güncellenmiş parametre.',{'g':g,'w':round(w.item(),6),**state})
""",'betas momentum ve kare EMA’larını, eps bölme emniyetini kontrol eder. Adam bias correction erken adımlarda EMA’yı düzeltir.','AdamW ve L2 eşitliği adaptif optimizer’da genel olarak geçerli değildir. Optimizer state’i resume için kaydet.')

t('12.4','Warmup hangi adımda hangi LR’yi kullanır?','LinearLR ile başlangıç katsayısını ve adım sayısını değiştiriyorum. Logda ilk satır kullanılan başlangıç oranı, sonra her optimizer adımından sonraki oran.',
[p('start_factor',[0.1,0.5,1.0],'İlk LR = base_lr × start_factor.'),p('total_iters',[1,3,5],'Lineer geçişin kaç scheduler.step çağrısında tamamlanacağı.')],"""
import torch
w=torch.nn.Parameter(torch.tensor(1.))
opt=torch.optim.SGD([w],lr=.2)
scheduler=torch.optim.lr_scheduler.LinearLR(opt,start_factor=start_factor,end_factor=1.,total_iters=total_iters)
step('İlk adım LR','Scheduler hazırlandıktan sonra optimizer grubunun oranı.',opt.param_groups[0]['lr'])
rates=[]
for _ in range(6):
    w.grad=torch.tensor(1.)
    opt.step()
    scheduler.step()
    rates.append(round(opt.param_groups[0]['lr'],5))
step('Sonraki LR dizisi','Her değer optimizer.step ardından scheduler.step ile sonraki adıma hazırlandı.',rates)
""",'Optimizer param_groups her grubun LR ve decay ayarını taşır. Warmup adım birimini optimizer update ile eşleştir.','scheduler.step’i optimizer.step’ten önce çağırmak başlangıç oranını atlayabilir.')

t('12.5','Gradient norm clipping vektörü nasıl ölçekler?','İki parametre için [3,4] gradienti oluşturuyorum. Norm kırpma ve eleman bazında kırpmanın geometrisini karşılaştırıyorum.',
[p('bound',[1.,3.,5.],'Norm için max_norm, value için clip_value.'),p('mode',['norm','value'],'Norm aynı skalerle ölçekler. Value her koordinatı ayrı kırpar.')],"""
import torch
w=torch.nn.Parameter(torch.zeros(2))
w.grad=torch.tensor([3.,4.])
step('Önce','Norm √(3²+4²)=5.',w.grad.tolist())
if mode=='norm':
    torch.nn.utils.clip_grad_norm_([w],max_norm=bound)
else:
    torch.nn.utils.clip_grad_value_([w],clip_value=bound)
step('Sonra','Norm korunacak yönü tek katsayıyla, value bileşenleri ayrı değiştirir.',w.grad.tolist())
step('Ölçülen L2 norm','Yeni gradient uzunluğu.',w.grad.norm().item())
""",'Norm clipping eşiği gradient normudur, weight decay parametre düzenlileştirmesidir.','AMP ile ölçekli gradient’te clip yapmadan önce scaler.unscale_ çağır.')
