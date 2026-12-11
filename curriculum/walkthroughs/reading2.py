reading('7.1',"""
    Bir local türevi elle başlat
    a=2, x=3 olduğunda z=7 ve y=49. z biraz artarsa y yaklaşık 2z=14 kat artar. x bir miktar artınca z iki kat etkilenir. Bu iki katsayının çarpımı 28’dir. Bias sabiti hesapta vardır ama x’e göre türevi sıfır, b’ye göre türevi birdir. b de izlenen bir leaf olsaydı b.grad=14 olurdu.
---
    Çıktıdaki ağırlığı geriye taşı
    `loss.backward(gradient=None)` skaler için 1 başlangıç türevini alır. `y` bir batch vektörü olsaydı `y.sum().backward()` her örneğe 1, `y.mean().backward()` her örneğe 1/B ağırlık verir. Aynı x birden fazla düğüme bağlanıyorsa geriye gelen katkılar toplanır. Örnekte y+3x kullanarak son gradient’e 3 eklendiğini kontrol et.
""")
reading('7.2',"""
    Leaf olup olmamak neden önemli?
    `x=torch.tensor(2., requires_grad=True)` kullanıcı tarafından doğrudan oluşturuldu ve grafın leaf’idir. `u=3*x` bir işleme sahiptir; grad_fn çarpım düğümünü gösterir. `u.retain_grad()` ile backward u’nun 2u değerini .grad’a yazar. Bu çağrı u’yu leaf’e dönüştürmez; yalnız gözlem ekler.
---
    Yeni bir serbest parametre kurmak
    Bir işlemden elde edilen değeri önceki grafa bağlamadan optimize etmek istiyorsan `candidate = u.detach().clone().requires_grad_()`. detach eski bağı, clone storage paylaşımını ayırır, requires_grad_ yeni takip başlatır. `x.to(...)` dtype/device değiştirirse işlem sonucu bir non-leaf oluşabilir; eğitim parametresini beklediğin aygıtta doğrudan kur veya Module.to yolunu kullan.
""")
reading('7.3',"""
    Backward grafı ve .grad tamponu
    İlk forward y=x², x=2 için gradient 4. İkinci, yeni forward 3x ise gradient 3. Sıfırlama yoksa x.grad 7 olur. Sıfırlarsan 3. Bu birikim ayrı forward’larda da olur. PyTorch default backward sırasında ara tensörleri bırakabilir; aynı y üzerinde başka backward isteyen kodun ihtiyaç duyduğu grafı saklaması gerekir.
---
    Sıfır gradient ile None aynı durum değildir
    `optimizer.zero_grad(set_to_none=True)` tamponu None bırakır. O parametre sonraki hesapta kullanılmazsa optimizer genellikle onu atlar. Sıfır tensör olarak bırakıldığında momentum veya weight decay nedeniyle güncelleme sürebilir. retain_graph yeniden hesaplamayı önleyebilir; create_graph hesaplanan türevin de türevlenebilmesi içindir. Birini diğerinin yerine kullanma.
""")
reading('7.4',"""
    İki çarpım, iki farklı soru
    Jacobian [[4,1],[0,3]]. v=[1,2] iken Jv=[6,6]; girdi x’e 1, y’ye 2 yönünde gidildiğinde iki çıktının değişimini ölçer. u=[1,1] iken Jᵀu=[4,4]; iki çıktının toplamının girdilere etkisidir. Birinci çıktı ve ikinci çıktı sayısı burada eşit olduğundan shape hatasını gizler; kare olmayan bir fonksiyonla da dene.
---
    Çağrı parametrelerinin eşleşmesi
    `torch.func.jvp(f, primals, tangents)` primals ve tangents tuple’larında aynı yapı ve shape ister. Primal çıktı ve directional derivative döner. `autograd.grad(outputs, inputs, grad_outputs=...)` çıktıya gelen vektör ağırlığını verir, hesaplanan gradient tuple olarak döner. Bir girdinin kullanılmaması hatayı tetikliyorsa gerçekten bağlantısız olup olmadığını kontrol et, sonra allow_unused seçeneğini değerlendir.
""")
reading('7.5',"""
    Üç farklı kapatma noktası
    detach belirli bir tensor ile üretilen eski graf bağını keser, kaynak değerini paylaşabilir. no_grad bağlamında gerçekleştirilen işlemler backward grafına yazılmaz. inference_mode buna ek olarak view tracking ve sürüm sayacı güncellemelerinin bazılarını devre dışı bırakır ve daha kısıtlı tensor’ler üretir.
---
    Mode değişikliğini tahminle eşleştir
    Dropout eval modunda rastgele eleme yapmaz, BatchNorm running istatistik kullanır. `model.eval()` bunların modunu değiştirir, gradient kaydını tek başına durdurmaz. Validation için `model.eval()` ile `with torch.inference_mode(): …` birlikte kullanılabilir. Ardından eğitim sürecekse `model.train()` geri çağrılır.
""")
reading('8.1',"""
    Skalerden vektöre, vektörden matrise
    x=1 ve y=2 için f=1+2+12=15. Gradient’in birinci bileşeni 2x+y=4, ikincisi x+6y=13. Bileşenleri yeniden türetince 2,1 ve 1,6 satırları çıkar. Yumuşak bu polinomda karışık ikinci türevler eşittir.
---
    Tüm Hessian gerektiğinde hesapla
    `hessian(f)(inputs)` girdi boyutu D ise D×D matris üretir. D büyükse bellek maliyeti ağırdır. Bir optimizasyon yönünün eğriliği için H matrisi yerine Hv hesabı yeterli olabilir. Hessian doğrulamasında yalnız şekle bakma; basit çapraz terim xy kullanarak off-diagonal katkının doğru yerde olduğuna bak.
""")
reading('8.2',"""
    Sütun ve satır çıkarmanın maliyeti
    2 girdi ve 4 çıktı olduğunda J 4×2. İki girdi birim yönü JVP ile sütunları, dört çıktı birim ağırlığı VJP ile satırları üretir. jacfwd ve jacrev bu mantığı birleştirir. Uygulama vektörizasyon yapabildiğinden bu yön sayıları kernel çağrılarının tam sayısı değildir.
---
    Mode seçiminden önce parite
    Aynı fonksiyon referansıyla küçük double tensörde jacfwd ve jacrev doğrula. Fonksiyon purity gerektiriyorsa global buffer güncellemesi, rastgele işlem ve in-place yazma sorun çıkarabilir. `argnums` ile hangi girişte türev istendiğini seç. Yalnız tek yön gerekiyorsa tam Jacobian üretmek yerine doğrudan jvp veya vjp yap.
""")
reading('8.3',"""
    ctx’ye neyi kaydetmelisin?
    Cube.forward, x³ döndürür. Backward için x yeterli. `ctx.save_for_backward(x)` tensörü autograd’ın saklama mekanizmasına verir. Sayısal sabitler gerekirse ctx alanına doğrudan yazılır. Yalnız ihtiyaç duyulanları tutmak aktivasyon belleğini sınırlamaya yardım eder.
---
    Upstream gradient mutlaka çarpılır
    x=3 ve upstream=2 için yerel 3x²=27, geri dönen 54. Sadece 27 döndüren kod, skaler kayıp 1 seed ile sınandığında geçer ama zincirin genelinde yanlıştır. Forward’a ikinci bir beta argümanı eklediğinde backward iki sonuç döndürür. Türev hesaplanmayacak beta için None kullan.
""")
reading('8.4',"""
    Epsilon iki hata arasında bir denge
    [f(x+ε)−f(x−ε)]/(2ε), x çevresindeki eğimi yaklaştırır. Çok büyük ε eğriliği hesaba karıştırır. Çok küçük ε’de iki yakın forward aynı sayıya yuvarlanabilir ve bölüm 0 verir. float64’e geçmek bu yuvarlanma eşiğini küçültür. Yine de epsilon’u birkaç değerle tara.
---
    Gradcheck imzasının okunması
    `gradcheck(func, inputs, eps=..., atol=..., rtol=...)` func’ın türevini finite difference ile karşılaştırır. Inputs genellikle double precision ve requires_grad=True. atol sıfır etrafında izin verilen mutlak, rtol referansa göre göreli hatadır. gradgradcheck aynı düşünceyi türevin türevine uygular. Kırılma noktasında klasik sayısal türevi referans sayma.
""")
reading('8.5',"""
    Hook ile ürün arasındaki konumu çiz
    y=(2x)², x=3. u’ya gelen 12, scale=0,5 ile 6 yapılır ve x yolunda 2 ile çarpıldığında x.grad=12. Hook sonda çalışıp x.grad’ı metaforik olarak kesmez; eklediğin tensor düğümündeki gradient’i alır. Aynı u’ya farklı sıralarda birden çok müdahale edersen sonuç sıra bağımlı olabilir.
---
    Saklanan tensörü değiştirmek farklı bir arayüz
    `saved_tensors_hooks(pack_hook, unpack_hook)` forward sırasında backward için saklanan tensörleri paketleyebilir. unpack aynı içeriği tekrar vermelidir. Yanlış dtype/değer getirirsen araç gradient sonucunu değiştirir. Yalnızca log istiyorsan Tensor.register_hook’u None döndürerek kullan ve müdahaleyi açıkça kapat.
""")
reading('9.1',"""
    Bir model örneğinin iki aşaması
    `Affine()` kurucu çalıştırır ve Parameter kayıt eder. `model(x)` forward çalıştırır ve girdiye bağlı değer döndürür. Katmanı her forward çağrısında yeniden kurarsan yeni parametreler üretilir, daha önceki optimizer onları bilmez. Kurucu modeli tanımlamalı, forward mevcut bileşenleri kullanmalı.
---
    __call__ yolu bir arayüz garantisidir
    Wrapper, forward pre-hook ve forward hook’ları çağırır. Doğrudan forward aynı aritmetiği döndürebilir ama bu kayıt zincirinden geçmez. Raporda bir hook tetiklenmiyorsa önce `model(x)` kullanıldığını, ardından hook’un doğru alt modüle takıldığını kontrol et.
""")
reading('9.2',"""
    Hangi normalizasyon state’i nereye konur?
    Öğrenilen scale ve bias Parameter olur. Validation’da kullanılan running mean gibi, optimizer’a gitmeden model ile taşınması gereken bilgi buffer olur. Yalnız Python yapılandırması için normal attribute kullanabilirsin. Bir tensor’ü normal attribute olarak koyarsan .to ile otomatik aygıt değiştirmez.
---
    Kayıt ve checkpoint sözleşmesi
    `register_buffer(name, tensor, persistent=True)` Tensor veya None kabul eder. None buffer varsayılan olarak state_dict’e girmez. persistent=False olanlar cihazla taşınabilir fakat checkpoint dışındadır. Eğitimde kullanılan ancak tekrar üretilebilir sabit maskeler bu seçime uyabilir. Buffer’ı listedeki başka modellerle paylaşacaksan sahiplik sözleşmesini test et.
""")
reading('9.3',"""
    Üç container’ın forward rolü
    Sequential her önceki çıktıyı sıradaki katmana geçirir. ModuleList kendisi ileri çağrı sağlamaz; index veya for ile açık çağırırsın. ModuleDict isimlerden seçim yapar, örneğin `self.heads[task](features)`. Sadece Parameter saklamak için ParameterList kullanılabilir. Kayıtlı her alt modül named_modules içinde görülür.
---
    Eğitimde görünmeyen parametreyi teşhis et
    Modelin değer üretmesi eğitimin doğru olduğu anlamına gelmez. `sum(p.numel() for p in model.parameters())` ve `state_dict().keys()` bu demo için beklenen katmanları göstermeli. Katmanı ModuleList’e ekledikten sonra mevcut optimizer daha önce kurulduysa yeni parametre grubunu ekle veya optimizer’ı uygun state ile yeniden kur.
""")
reading('9.4',"""
    Checkpoint anahtarı ile nesne kimliği
    state_dict ağırlıkları modül yoluna göre isimlendirir. İki anahtar aynı Parameter’a bakabilir. Kopyalı modelde ise iki Parameter değer olarak eşit olsa da farklı güncellenir. Decoder embedding ağırlığını output projection ile bağlamak istiyorsan şekiller [vocab,dim] uyumlu olmalı ve ikinci atama yeni nesne yaratmamalı.
---
    Yükleme öncesi sözleşmeyi kontrol et
    `load_state_dict(state, strict=True)` eksik/fazla anahtarları hata kabul eder. strict=False kullanıldığında missing_keys ve unexpected_keys’i oku, boyut uyumsuzluğu ayrı hata olabilir. Bu yöntem dosyadaki değerleri kurduğun mimariye taşır. Weight sharing’i mimaride açık kur ve yüklemeden sonra is ile sınayarak kontrol et.
""")
reading('9.5',"""
    Hook imzasını amacına göre seç
    `register_forward_hook(hook, with_kwargs=False)` varsayılan imzası module, args, output. with_kwargs=True ise kwargs da hook’a gelir. Ham output üzerinde detached kopya kaydetmek gözlemdir. Yeni output döndürmek model davranışını değiştirir. Birden çok hook varsa sıralama ve prepend seçeneği fark yaratabilir.
---
    Ağırlığı parametrizasyonla türet
    Hook output’u gözlüyorsa aktif ağırlığı kısıtlamak için `parametrize.register_parametrization(module, 'weight', transform)` kullanılır. Örneğin pozitif bir W için softplus dönüşümü kaydedilir. Optimizer orijinal Parameter’ı günceller, ileri hesap dönüştürülmüş ağırlığı görür. Checkpoint’in parametrization yapısı ile asıl model tasarımının uyumunu doğrula.
""")
reading('10.1',"""
    İkinci bir çıktı satırı daha hesapla
    x=[2,3] iken ilk ağırlık satırı [1,2] ile 2+6=8, bias 0,5 ise 8,5. İkinci satır [−1,3] ile −2+9=7, bias −1 ise 6. Çarpımın her bileşeni giriş özelliğinin o çıktı birimine katkısını temsil eder.
---
    Linear kurucusu ile fonksiyonel çağrı
    `nn.Linear(in_features,out_features,bias=True,device=...,dtype=...)` W ve isteğe bağlı b’yi oluşturur. `F.linear(input,weight,bias=None)` dışarıdan iletilen tensörlerle hesaplar. [B,T,in] girdi için [B,T,out] döner. Toplam parametre sayısı in×out artı bias varsa out. Aktivasyon eklenecekse bu katman logits üretmeye devam eder; Loss öncesi ayrıca seçilir.
""")
reading('10.2',"""
    Negatif girdide kullanılan kapı
    ReLU için f(−1)=0 ve türev 0. Sigmoid(−1)≈0,269; çıktı pozitif ama türev s(1−s)≈0,197. SiLU(−1)≈−0,269, çünkü değeri sigmoid gate ile çarpar. GELU’da gate yaklaşık standart normal CDF’dir. Tanh çıktı işaretini koruyup −1 ve 1 arasında doyar.
---
    Parametrelerin gerçek etkisi
    `F.gelu(x, approximate='none')` varsayılan tam tanıma yakındır, approximate='tanh' farklı yaklaşık formül kullanır. `F.relu(x,inplace=True)` aynı depolamaya yazabilir ve autograd kayıtlarıyla uyuşmazlık yaratabilir. `F.glu(x,dim=-1)` ilgili ekseni iki eşit parçaya böldüğü için boyut ikiye bölünebilir olmalı. Sadece loss gerektiriyorsa sigmoidi output’a koy.
""")
reading('10.3',"""
    Aralığı fan değerlerinden türet
    fan_in=32 ve fan_out=32 için Xavier uniform sınırı √(6/64)≈0,306. Kaiming uniform ReLU, fan_in=32 için √(6/32)≈0,433. Uniform [−a,a] varyansı a²/3, bu yüzden daha geniş sınır daha yüksek başlangıç varyansı verir. Kaiming ReLU’nun kestiği aktivasyonları dikkate alır.
---
    Fonksiyon parametrelerini bilinçli ver
    `xavier_uniform_(tensor,gain=1)` gain ile aralığı ölçekler. `kaiming_uniform_(tensor,a=...,mode='fan_in',nonlinearity='relu')` LeakyReLU için a’nın eğimini alabilir, mode fan seçer. `orthogonal_(tensor,gain=1)` ilk ekseni satır, kalanları düzleştirilmiş sütun sayar. Hepsi in-place başlatma yapar. Öğrenilmiş checkpoint’e yüklemeden sonra initializer çağırmak eğitimden gelen ağırlıkları siler.
""")
reading('10.4',"""
    Birinci örneğin normalize değerini bul
    İlk örnek [1,3;5,7]. LayerNorm((2,2)) bu dört sayıda ortalama 4 ve biased varyans 5 bulur. İlk değer (1−4)/√(5+eps)≈−1,342. GroupNorm(2,2) her kanalı kendi iki sayısıyla normalleştirir, ilk kanal [−1,1] olur. BatchNorm’da birinci kanalın istatistiğinde ikinci örnek de vardır.
---
    Axis, eps ve affine kararları
    BatchNorm1d(num_features, eps, momentum, affine, track_running_stats) C ekseninin genişliğini alır. LayerNorm(normalized_shape, eps, elementwise_affine) son belirtilen boyutları indirger. GroupNorm(num_groups,num_channels) için C, grup sayısına bölünür. RMSNorm, ortalama çıkarmadan RMS ile böler. eps paydada küçük sayıları kararlı tutar, affine kapalıysa scale ve bias öğrenilmez.
""")
reading('10.5',"""
    Beklentiyi ölçekle koru
    p=0,5 ile eleman yarı olasılıkla 0, yarı olasılıkla 2 olur. Beklenen değer 0,5×0+0,5×2=1. Tek maskede tam yarısı düşmek zorunda değildir. eval’de bu maske kurulmaz ve bütün girdiler aynı değeri korur.
---
    Maskenin hangi birime ait olduğunu belirt
    `Dropout(p,inplace=False)` eleman maskesi. `Dropout2d` uygun formatta kanal düzeyi maskeleme yapar. Stochastic depth bir residual dalın tümünü seçilmiş bir seviyede bırakabilir, kimlik skip’i taşır. Model eval modu ile fonksiyonel dropout’un training bayrağını eşleştir; değerlendirmede örnekleri rastgele elemek istiyorsan bu deney kararını ayrı olarak raporla.
""")
reading('11.1',"""
    Hata büyürken türeve bak
    e=4 için MSE 16, MAE 4. delta=1 Huber 1×(4−0,5)=3,5. e=0,5 için Huber 0,5×0,25=0,125. MSE’nin gradient’i 2e büyür, MAE’nin işarete göre sabit, Huber’in büyük bölgede ±δ ile sınırlıdır. Bu fark aykırı değerlerin güncellemeye etkisini açıklar.
---
    Reduction ve ölçek
    `mse_loss(input,target,reduction='none'|'mean'|'sum')` aynı eleman hatalarını farklı biçimde birleştirir. mean tüm elemanları sayar. `huber_loss(...,delta=...)` δ pozitif olmalı. `SmoothL1Loss(beta)` benzer geçişi beta ayarıyla verir ama Huber ile ölçek ilişkisini kontrol et. Hedef birimini değiştirirsen delta’yı aynı sayıda bırakmanın etkisini yeniden ölç.
""")
reading('11.2',"""
    Üç logitten tek kayıp al
    x=[2,1,−1] için exp değerleri yaklaşık [7,389;2,718;0,368]. Payda 10,475. Hedef sınıf 0 ise p≈0,705, kayıp −log(p)≈0,349. Başka hedef seçince aynı olasılıklar arasından başka hücre okunur. CE bu hesabı sayısal kararlı logsumexp ile birleştirir.
---
    Üç loss girişini ayır
    CrossEntropyLoss(weight, ignore_index, reduction, label_smoothing), ham logitler ve çoğunlukla long sınıf id ister. NLLLoss log olasılık tüketir. BCEWithLogitsLoss aynı shape’te target, isteğe bağlı element weight ve pos_weight alır. BCE’ye sigmoid veya CE’ye softmax’ı önceden uygulama; bu fonksiyonların logits beklediği yerleri açık tut.
""")
reading('11.3',"""
    Pozitif ve negatif terimlerin etkisini ayrı gör
    z=0 ise sigmoid(z)=0,5. Pozitif etiket için −log(0,5)=0,693, pos_weight=5 olunca bu terim 3,466. Negatif örnekte −log(1−0,5)=0,693 kalır. Bu ayar karar eşiğini kendiliğinden seçmez. Validation’da precision-recall ve amaçlanan eşikle performansı kontrol et.
---
    Sınıf ağırlığı ve focal loss
    CrossEntropyWeight vektörü C sınıf ağırlığı taşır. Focal loss’ta γ arttıkça yüksek p_t ile kolay örnekler (1−p_t)^γ yüzünden daha az katkı verir. α kullanılıyorsa sınıf ya da pozitif/negatif oranıyla neyi dengelediğini belirt. Multi-label ağırlığı label eksenine doğru broadcast et, batch sırasına yanlış eşleme yapma.
""")
reading('11.4',"""
    Geometri ve marj
    Pozitif uzaklık 1, negatif 2 ve margin 0,5 ise 1−2+0,5=−0,5, hinge 0. Margin 2 olursa 1−2+2=1 ve gradyan etkinleşir. `p` Minkowski norm derecesidir. `swap=True` pozitif ile negatif arasındaki mesafeyi de ele alarak ihlal ölçüsünü değiştirebilir.
---
    KL ve ranking nerede seçilir?
    `F.kl_div(input,target,reduction='batchmean',log_target=False)` input log olasılık, target olasılık ister. log_target=True ile target da log uzayındadır. KL simetrik değildir. `margin_ranking_loss(x1,x2,y,margin)` y=+1 ise x1’in x2’den büyük olmasını ister. Hedef dağılım veya eşleşme türü göreve göre belirlenir.
""")
reading('11.5',"""
    Maskeyi pay ve paydada aynı uygula
    İlk iki hata 1 ve 4 geçerli ise numerator=5, denominator=2, loss=2,5. Dört eleman üzerinden mean kullansaydın 1,25 olurdu. Gradient geçerli öğelerde [1,2] ve diğerlerinde sıfır olur, çünkü her kare kayıp 2’ye bölündü. Tüm maskenin False olduğu durumda bu örnek sıfır kayıp seçer; eğitim adımını atlamak da ayrı ve açık bir politika olabilir.
---
    Diferansiyellenebilir vekil seç
    Accuracy, hard argmax sonrası doğru sayısı verir; logits’in küçük değişimi çoğu zaman bu sayıyı değiştirmez. Cross entropy gibi bir loss doğru sınıfa verilen olasılık değiştiği sürece gradyan taşır. Metric’i raporla, training objective’i ayrı yapılandır ve maskeleri her ikisinde de tutarlı kullan.
""")
reading('12.1',"""
    Bir adımın her bileşenini izle
    w=0, f=(w−3)²=9, gradient 2(w−3)=−6. lr=0,1 ise güncelleme 0−0,1×(−6)=0,6. Minimuma ulaşmak için gradient tekrar yeni w’de hesaplanır. lr=0,9 iken ilk adım 5,4, yani minimumun öte tarafına geçer. Sonraki gradient işaret değiştirir ama hata büyüklüğü yavaş küçülebilir.
---
    SGD çağrısından epoch’a
    `SGD(params, lr, momentum=0, weight_decay=0)` verilen Parameter grubunu yönetir. Bir mini batch gradient’i tahminidir; lr değiştirince gradient gürültüsü ve curvature birlikte etki eder. Eğitim döngüsünde önce zero_grad, forward, loss ve backward, sonra step. Validation ölçümü model güncellemeden yapılır.
""")
reading('12.2',"""
    Tampondan kullanılan yönü hesapla
    İlk g=2, v=2. μ=0,5 ve ikinci g=−1 olduğunda v=0,5×2−1=0. Klasik momentum o adımda durur. PyTorch Nesterov yönü g+μv=−1 olur. İlk adım tamponun kurulması, sonraki adımların ise önceki yönü taşıması nedeniyle logda ikisini ayrı sütunda tut.
---
    Uygulama ayrıntıları
    `SGD(momentum=..., dampening=..., nesterov=...)` için dampening sonraki g’nin tampon katkısını azaltabilir. PyTorch Nesterov daima pozitif momentum ve sıfır dampening ister. Adaptif optimizasyon, farklı koordinatlar için kare gradient istatistiği gibi başka bir ölçek ekler. Momentum girdisi ortak katsayıyla geçmiş yönleri etkiler.
""")
reading('12.3',"""
    İki moment farklı şeyler ölçer
    m=β₁m+(1−β₁)g yönü, v=β₂v+(1−β₂)g² büyüklük ölçeğini biriktirir. İlk adımlarda sıfırdan başlayan EMA yanlılığını m/(1−β₁^t), v/(1−β₂^t) ile düzeltirsin. Güncelleme m̂/(√v̂+eps) ile ölçeklenir. RMSprop tipik kullanımı kare ortalamayı tutar ve Adam’ın iki düzeltmesini kullanmaz.
---
    AdamW hangi sırada ayrılır?
    Adam klasik weight_decay’i w terimini gradient içine ekleyerek anlara yansıtır. AdamW shrink’i w←w(1−ηλ) şeklinde ayrı uygular. LR, betas, eps ve weight_decay’i raporda ayrı sakla. Aynı parametre değeriyle checkpoint’i başlatmak yeterli olmayabilir, çünkü exp_avg ve exp_avg_sq geçmiş adımları taşır.
""")
reading('12.4',"""
    Başlangıç LR ile logdaki sonrakini ayır
    base_lr=0,2 ve start_factor=0,1 ise ilk adım LR 0,02. total_iters=3 ise her scheduled update’de faktor 0,3 artar. Sırasıyla 0,02, 0,08, 0,14 ve 0,20 değerlerini görürsün. Scheduler.step sonrası loglanan sayı bir sonraki optimizer adımına aittir.
---
    Parametre grupları ve resume
    `SGD([{'params': body}, {'params': head, 'lr': 0.01}], lr=0.001)` iki grubun oranını ayırır. Scheduler uygulanınca her grup kendi base LR çarpanıyla hareket edebilir. Parametreler çakışmadan gruplandırılmalı. Kaydetme sırasında optimizer ile scheduler state’ini birlikte al; yeniden başlatınca elapsed step’in kaybolmadığını son LR loguyla doğrula.
""")
reading('12.5',"""
    Aynı başlangıç gradient’ini iki şekilde kırp
    [3,4] L2=5. max_norm=3 ile çarpan 3/5, sonuç [1,8;2,4] ve norm≈3. clip_value=3 ile sonuç [3,3], norm √18≈4,243; yön de değişmiştir. Böylece aynı sayı farklı bir kuralı tarif eder.
---
    Kırpma doğru zamanda uygulanmalı
    `clip_grad_norm_(parameters,max_norm,norm_type=2,error_if_nonfinite=False)` toplam normu hesaplayıp gerekirse ölçekler. clip_grad_value_ her koordinatı [-value,value] aralığına alır. Backward ve optimizer.step arasına koy, AMP’de unscale ardından yap. Kırpma öncesi normu loglamak, yüksek LR veya kötü ölçekli girdiyi teşhis etmeyi sağlar.
""")
