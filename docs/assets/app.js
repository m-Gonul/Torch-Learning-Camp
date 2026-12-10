const main = document.querySelector("#main");
const side = document.querySelector("#sidebar");
const menu = document.querySelector("#menu");
const dialog = document.querySelector("#search-dialog");
const query = document.querySelector("#global-query");
const results = document.querySelector("#search-results");
const start = "#/ders/1.1";
const repo = "https://github.com/m-Gonul/Torch-Learning-Camp";
const mode = { python: "Python · tarayıcı", numpy: "NumPy · tarayıcı", torch: "PyTorch · yerel veya Colab" };
const steps = ["Elle tahmin", "Python döngüsü", "NumPy", "PyTorch", "Vektörizasyon"];
let curriculum, sources, lessons, worker, timer, activeCancel;
let state = { done: {}, code: {}, last: "" };
try {
  const saved = JSON.parse(localStorage.getItem("torch-camp-v1"));
  if (saved) state = { ...state, ...saved };
} catch {
  // The site remains usable in memory when storage is disabled.
}

function save() {
  try { localStorage.setItem("torch-camp-v1", JSON.stringify(state)); } catch { /* ephemeral session */ }
}

const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (character) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[character]));
const inline = (value) => escapeHTML(value).replace(/`([^`]+)`/g, "<code>$1</code>");
const normalize = (value) => value.toLocaleLowerCase("tr-TR").replaceAll("ı", "i")
  .normalize("NFD").replace(/\p{Diacritic}/gu, "");
const pad = (number) => String(number).padStart(2, "0");
const links = (items) => items.length
  ? `<div class="links">${items.map(({ title, url }) => `<a href="${escapeHTML(url)}">${escapeHTML(title)} ↗</a>`).join("")}</div>`
  : "";
const stepList = () => `<div class="steps">${steps.map((step) => `<span>${step}</span>`).join("")}</div>`;
const head = (section, title, lead) =>
  `<header class="page-head"><p class="eyebrow">${section}</p><h1>${title}</h1><p class="lede">${lead}</p></header>`;

async function json(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function progress() {
  const completed = Object.keys(lessons).filter((id) => state.done[id]).length;
  document.querySelector("#side-progress").innerHTML = `
    <div class="meter-label"><span>İlerlemen</span><b>${completed} / ${Object.keys(lessons).length}</b></div>
    <progress aria-label="Tamamlanan uygulamalı dersler" value="${completed}" max="${Object.keys(lessons).length}"></progress>`;
}

function home() {
  const current = lessons[state.last];
  const cards = [
    ["01", "Python ile başla", "Referanslar, generator’lar ve NumPy ile araştırma kodunun temelini kur.", start, "İlk dersi aç"],
    ["02", "Tensor ve autograd", "Shape tahmini yap, gather ile değer seç ve gradient’i doğrula.", "#/lab", "Laboratuvarı aç"],
    ["03", "Kaynak kütüphanesi", "Ders, makale ve dokümantasyon arasında Türkçe çalışma rehberleriyle gezin.", "#/kaynaklar", "Kaynakları aç"],
  ];
  return `
    <section class="hero">
      <div><p class="eyebrow">Türkçe · uygulamalı PyTorch</p>
      <h1>Deneyerek öğren. <em>PyTorch ile geliştir.</em></h1>
      <p>Tensor programlamadan model eğitimine, araştırma replikasyonundan GPU kernel’larına uzanan bir çalışma alanı.</p>
      <div class="actions"><a class="button primary" href="${current ? `#/ders/${state.last}` : start}">${current ? "Derse devam et" : "İlk derse başla"} →</a><a class="button" href="#/mufredat">Müfredatı incele</a></div></div>
      <div class="hero-diagram" role="img" aria-label="Örnek hesaplama grafı. w 2, x 3, b 1 iken z 7, y 49 ve w gradyanı 42.">
        <div class="graph" aria-hidden="true">
          <span class="node"><b>weight</b>w = 2</span><span class="node"><b>input</b>x = 3</span><span class="node"><b>bias</b>b = 1</span>
          <span class="graph-arrow">↘</span><span class="graph-arrow">↓</span><span class="graph-arrow">↙</span>
          <span class="graph-arrow">z = w·x + b</span><span class="node hot"><b>forward</b>z = 7</span><span class="node"><b>square</b>y = 49</span>
          <span class="graph-arrow forward">← backward · ∂y/∂w = 42</span>
        </div>
      </div>
    </section>
    <div class="stats" aria-label="Eğitim kapsamı">
      ${[[curriculum.stages.length,"aşama"],[curriculum.units.length,"ünite"],[240,"ders başlığı"],[Object.keys(lessons).length,"uygulamalı ders"]].map(([number,label]) => `<div class="stat"><b>${number}</b><span>${label}</span></div>`).join("")}
    </div>
    <section><div class="section-title"><h2>Çalışmaya başla</h2><a href="#/yontem">Eğitim yöntemi →</a></div>
      <div class="grid">${cards.map(([number,title,lead,url,cta])=>`<a class="card" href="${url}"><span class="number">${number}</span><h3>${title}</h3><p>${lead}</p><div class="card-foot">${cta} →</div></a>`).join("")}</div>
    </section>
    <section><div class="section-title"><h2>Öğrenme yolu</h2><a href="#/mufredat">Tüm aşamalar →</a></div>
      <div class="grid">${curriculum.stages.slice(0,3).map(([roman,title],i)=>`<a class="card" href="#/mufredat/${i+1}"><span class="number">AŞAMA ${roman}</span><h3>${title}</h3><p>Ünite ${i*6+1}–${i*6+6} · 30 ders başlığı</p></a>`).join("")}</div>
    </section>`;
}

function lessonsList(items) {
  return `<ol class="lesson-list">${items.map(({id,title})=>`
    <li><a href="#/ders/${id}"><code>${id}</code> ${inline(lessons[id]?.title || title)}
    <span class="badge ${lessons[id] ? "" : "pending"}">${state.done[id] ? "Tamamlandı" : lessons[id] ? "Uygulamalı" : "Ders planı"}</span></a></li>`).join("")}</ol>`;
}

function catalog(initial) {
  main.innerHTML = head("Müfredat", "Öğrenme yolu", "8 aşama, 48 ünite ve 240 ders başlığı. Uygulamalı dersleri aç veya kalan konuların planını incele.") +
    `<div class="controls"><input id="filter" type="search" aria-label="Müfredat filtresi" placeholder="Konu veya ders numarası"><select id="stage" aria-label="Aşamayı filtrele"><option value="">Tüm aşamalar</option>
    ${curriculum.stages.map(([roman,title],i)=>`<option value="${i+1}">${roman} · ${title}</option>`).join("")}</select>
    <label class="button"><input id="ready" type="checkbox"> Uygulamalı dersler</label></div><div id="catalog"></div>`;
  const filter = main.querySelector("#filter");
  const stage = main.querySelector("#stage");
  const ready = main.querySelector("#ready");
  stage.value = curriculum.stages[Number(initial)-1] ? initial : "";
  function update() {
    const term = normalize(filter.value.trim());
    const groups = curriculum.stages.map(([roman,title,hours],i) => {
      if (stage.value && Number(stage.value) !== i+1) return "";
      const rows = curriculum.units.filter((unit) => unit.stage === i).map((unit) => {
        const unitMatch = normalize(`${unit.id} ${unit.title} ${unit.original}`).includes(term);
        const items = unit.lessons.filter(({id,title}) => (!ready.checked || lessons[id])
          && (unitMatch || normalize(`${id} ${title} ${lessons[id]?.title || ""}`).includes(term)));
        if (!items.length) return "";
        return `<article class="card"><span class="number">ÜNİTE ${pad(unit.id)}</span><h3>${unit.title}</h3>${lessonsList(items)}
          <a href="#/projeler/${unit.id}">Ünite projesi →</a></article>`;
      }).join("");
      return rows ? `<section><div class="section-title"><h2>${roman}. ${title}</h2><span>~${hours} saat</span></div><div class="grid unit-grid">${rows}</div></section>` : "";
    });
    document.querySelector("#catalog").innerHTML = groups.join("") || "<p>Eşleşen ders bulunamadı.</p>";
  }
  filter.addEventListener("input",update);
  stage.addEventListener("change",update);
  ready.addEventListener("change",update);
  update();
}

function editor(exercise, key) {
  const isNative = exercise.engine === "torch";
  return `<section class="card editor" data-editor="${key}"><p class="eyebrow">${mode[exercise.engine]}</p>
    <h3>${exercise.title}</h3><p>${inline(exercise.prompt)}</p>
    <label for="code-${key}">Kod</label><textarea id="code-${key}" spellcheck="false" autocapitalize="off" autocomplete="off" rows="8">${escapeHTML(state.code[key] ?? exercise.starter)}</textarea>
    <div class="actions">
      ${isNative ? '<button class="button primary" data-act="download">Kontrollerle .py indir</button><button class="button" data-act="notebook">.ipynb indir</button><a href="https://colab.research.google.com/">Colab ↗</a>' :
      '<button class="button primary" data-act="run">Çalıştır</button><button class="button" data-act="stop" disabled>Durdur</button><button class="button" data-act="download">.py indir</button>'}
      <button class="button" data-act="reset">Başlangıç kodu</button>
    </div>
    ${isNative ? '<p>Dosyayı PyTorch kurulu ortamda <code>python dosya.py</code> ile çalıştır veya notebook’u Colab’a yükle.</p>' : '<pre class="result" role="status" aria-live="polite">Çıktı burada görünecek.</pre>'}
    ${exercise.hint ? `<details><summary>İpucu</summary><p>${inline(exercise.hint)}</p></details>
      <details><summary>Çözümü göster</summary><pre>${escapeHTML(exercise.solution)}</pre></details>` : ""}
  </section>`;
}

function download(filename, payload, type="text/plain;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([payload], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function checkedScript(code, tests) {
  if (!tests) return code;
  return `${code.trimEnd()}\n\nstudent_source = ${JSON.stringify(code)}\n\n# Otomatik kontroller\n${tests.trimEnd()}\nprint("Tüm kontroller geçti.")\n`;
}

function setupEditor(exercise, key) {
  const panel = main.querySelector(`[data-editor="${key}"]`);
  const area = panel.querySelector("textarea");
  const output = panel.querySelector(".result");
  const run = panel.querySelector('[data-act="run"]');
  const stop = panel.querySelector('[data-act="stop"]');
  const update = () => { state.code[key] = area.value; save(); };
  area.addEventListener("input",update);
  panel.addEventListener("click",({target}) => {
    const file = `torch-camp-${key}`;
    switch (target.dataset.act) {
      case "reset":
        area.value = exercise.starter;
        update();
        break;
      case "download":
        download(`${file}.py`, checkedScript(area.value, exercise.tests));
        break;
      case "notebook":
        download(`${file}.ipynb`, JSON.stringify({
          nbformat:4, nbformat_minor:5,
          metadata:{kernelspec:{language:"python",display_name:"Python 3",name:"python3"}},
          cells:[
            { id:"readme",cell_type:"markdown",metadata:{},source:[`# ${exercise.title}\n`,exercise.prompt] },
            { id:"exercise",cell_type:"code",metadata:{},execution_count:null,outputs:[],source:checkedScript(area.value,exercise.tests).match(/[^\n]*\n|[^\n]+/g) || [] }
          ]
        },null,2),"application/json");
        break;
      case "stop":
        activeCancel?.();
        break;
      case "run": {
        activeCancel?.();
        output.className = "result";
        output.textContent = "Python ortamı yükleniyor veya kod çalışıyor…";
        run.disabled = true;
        stop.disabled = false;
        function finish(ok, message) {
          clearTimeout(timer);
          output.className = `result ${ok ? "pass" : "error"}`;
          output.textContent = message;
          run.disabled = false;
          stop.disabled = true;
          activeCancel = null;
        }
        function cancel(message) {
          worker?.terminate();
          worker = null;
          finish(false, message);
        }
        activeCancel = () => cancel("Çalıştırma durduruldu.");
        try {
          worker ??= new Worker(new URL("./worker.js", import.meta.url));
          worker.onmessage = ({data}) => {
            const status = data.ok ? exercise.tests ? "Tüm kontroller geçti." : "Kod tamamlandı." : "Hata oluştu.";
            finish(data.ok, [status, data.output].filter(Boolean).join("\n\n"));
          };
          worker.onerror = () => cancel("Python motoru başlatılamadı. Bağlantıyı kontrol edip yeniden dene.");
          timer = setTimeout(() => cancel("Çalıştırma zaman aşımına uğradı."), 90000);
          worker.postMessage({code:area.value, tests:exercise.tests, engine:exercise.engine});
        } catch {
          cancel("Python motoru başlatılamadı.");
        }
        break;
      }
    }
  });
}

function lessonPage(id) {
  const unit = curriculum.units.find((item) => item.lessons.some((entry)=>entry.id === id));
  if (!unit) return missing();
  const entry = unit.lessons.find((item) => item.id === id);
  const lesson = lessons[id];
  main.innerHTML = `<div class="article"><a href="#/mufredat/${unit.stage+1}">← Müfredat</a>
    ${head(`Ünite ${unit.id} · Ders ${id}`, inline(lesson?.title || entry.title), lesson?.lead || "Müfredattaki bu dersin uygulamalı içeriği hazırlanmayı bekliyor. Ünite başlıkları, proje tanımı ve ilgili okumalar aşağıda.")}`
    + (lesson ? `
    <h2>Kazanımlar</h2><ul>${lesson.goals.map(goal=>`<li>${goal}</li>`).join("")}</ul>
    <h2>Temel kavramlar</h2>${lesson.sections.map(([title,body])=>`<h3>${title}</h3><p>${inline(body)}</p>`).join("")}
    ${id === "4.3" ? gather() : ""}
    <h2>Önce tahmin et</h2><form id="prediction" class="card">
      <label for="prediction-answer">${inline(lesson.question)}</label>
      <div class="controls"><input id="prediction-answer" type="text" inputmode="decimal" required><button class="button">Kontrol et</button></div>
      <p id="prediction-output" role="status"></p></form>
    <h2>Uygulama ve hata ayıklama</h2>
    ${lesson.exercises.map((exercise,i)=>editor(exercise,`${id}-${i}`)).join("")}
    <h2>Mini proje</h2><div class="card"><p>${lesson.project}</p></div>
    <h2>Tekrar sorusu</h2><p>${lesson.review}</p>
    <button class="button primary" id="mark">${state.done[id] ? "Tamamlandı · geri al" : "Dersi tamamlandı olarak işaretle"}</button>` : `<h2>Ünite dersleri</h2>${lessonsList(unit.lessons)}`)
    + `<div class="section-title"><h2>İlgili içerik</h2></div><a href="#/projeler/${unit.id}">Ünite projesi →</a>${links(unit.links)}
    <div class="links">${sources.filter(source=>source.units.split(", ").includes(String(unit.id))).map(source=>`<a href="#/kaynaklar/${sources.indexOf(source)+1}">${escapeHTML(source.name)} →</a>`).join("")}</div>
    <div class="actions">${nextLesson(id)}</div></div>`;
  if (!lesson) return;
  state.last = id;
  save();
  if (id === "4.3") setupGather();
  main.querySelector("#prediction").addEventListener("submit",event => {
    event.preventDefault();
    const answer = main.querySelector("#prediction-answer").value.trim();
    const result = main.querySelector("#prediction-output");
    const correct = answer === lesson.answer;
    result.className = correct ? "pass" : "error";
    result.textContent = correct ? `Doğru. ${lesson.reasoning}` : "Sonucu tekrar hesapla.";
  });
  lesson.exercises.forEach((exercise,i)=>setupEditor(exercise,`${id}-${i}`));
  const mark = main.querySelector("#mark");
  mark.addEventListener("click",()=> {
    state.done[id] = !state.done[id];
    mark.textContent = state.done[id] ? "Tamamlandı · geri al" : "Dersi tamamlandı olarak işaretle";
    save();
    progress();
  });
}

function nextLesson(id) {
  const items = curriculum.units.flatMap((item)=>item.lessons);
  const index = items.findIndex((item)=>item.id === id);
  return [[items[index-1],"← Önceki ders"],[items[index+1],"Sonraki ders →"]].map(([item,label]) =>
    item ? `<a class="button" href="#/ders/${item.id}">${label}</a>` : "").join("");
}

function projectPage(id) {
  const unit = curriculum.units.find((item) => String(item.id) === id);
  if (id && !unit) return missing();
  if (unit) {
    main.innerHTML = `<div class="article"><a href="#/projeler">← Projeler</a>
      ${head(`Yerel proje · Ünite ${unit.id}`, inline(unit.project), escapeHTML(unit.title))}
      <h2>Görev</h2><p class="project-text">${inline(unit.brief)}</p>
      ${unit.toy ? `<h2>Ders içi fikirler</h2><p>${inline(unit.toy)}</p>` : ""}
      ${unit.id === 1 ? "<h2>Kabul ölçütleri</h2><ul><li>Deterministik regression ve classification verisi üret. Seed’i çağrıda seçilebilir yap.</li><li>Train istatistikleri ile validation’ı normalize et. Sıfır varyanslı feature’ı ve eksik batch’i test et.</li><li>Iris’te accuracy ve Diabetes’ta MAE raporla. Sabit seed ile veri bölmelerini ve baseline’ı yeniden oluşturabil.</li></ul>" : ""}
      <h2>Modül bağlantıları</h2>${lessonsList(unit.lessons)}${links(unit.links)}
      <p><a href="#/yontem">Proje değerlendirme ölçütleri →</a></p></div>`;
    return;
  }
  main.innerHTML = head("Native Lab", "Ünite projeleri", "Her ünite, kendi ortamında tamamlayabileceğin bir kilometre taşıyla biter.") +
    `<div class="grid">${curriculum.units.map((item)=>`<a class="card" href="#/projeler/${item.id}"><span class="number">ÜNİTE ${pad(item.id)}</span><h3>${inline(item.project)}</h3><p>${item.title}</p></a>`).join("")}</div>`;
}

function sourcePage(id) {
  const source = sources[Number(id)-1];
  if (id && !source) return missing();
  if (source) {
    const extra = source.extra?.[1];
    main.innerHTML = `<div class="article"><a href="#/kaynaklar">← Kaynaklar</a>
      ${head("Türkçe çalışma rehberi",escapeHTML(source.name),source.topic)}
      <h2>Okuma sırası</h2><p>${source.read}</p><h2>Uygulama</h2><p>${source.practice}</p>
      <h2>Kendini sına</h2><p>${source.check}</p><h2>Müfredat bağlantıları</h2>
      <div class="links">${source.units.split(", ").map(id=>`<a href="#/ders/${id}.1">Ünite ${id} →</a>`).join("")}</div>
      <div class="actions"><a class="button primary" href="${escapeHTML(source.url)}">Özgün kaynağı aç ↗</a>
      ${extra ? `<a class="button" href="${escapeHTML(extra)}">${escapeHTML(source.extra[0])} ↗</a>` : ""}</div></div>`;
    return;
  }
  main.innerHTML = head("Başvuru", "Kaynak kütüphanesi", "15 ana kaynak için Türkçe okuma sırası, özgün uygulama önerisi ve müfredat bağlantıları.") +
    `<div class="actions"><a class="button primary" href="./sources/pytorch-tr.html">PyTorch · Türkçe çevirileri oku →</a><a class="button" href="./sources/micrograd-tr.html">micrograd · Türkçe →</a></div>
    <div class="section-title"><h2>Okuma rehberleri</h2></div>
    <div class="grid">${sources.map((item,i)=>`<article class="card"><p class="eyebrow">${item.type}</p><h3>${escapeHTML(item.name)}</h3><p>${item.topic}</p>
    <div class="links"><a href="#/kaynaklar/${i+1}">Türkçe rehber →</a><a href="${escapeHTML(item.url)}">Özgün kaynak ↗</a></div></article>`).join("")}</div>`;
}

const exampleMatrix = [[10,20,30,40],[50,60,70,80],[90,100,110,120]];
function gather() {
  return `<section class="card" id="gather"><p class="eyebrow">Görsel simülasyon · torch.gather</p>
    <h3>Her satırdan bir sütun seç</h3><p><code>output[i, 0] = X[i, index[i, 0]]</code></p>
    <div class="controls">${[0,1,2].map(row=>`<label>Satır ${row} <select aria-label="Satır ${row} indeksi">${[0,1,2,3].map(col=>`<option ${col===row ? "selected" : ""}>${col}</option>`).join("")}</select></label>`).join("")}</div>
    <div id="matrix"></div><p id="gather-output" role="status"></p></section>`;
}
function setupGather() {
  const panel = main.querySelector("#gather");
  const select = [...panel.querySelectorAll("select")];
  function update() {
    const cells = select.map((item)=>Number(item.value));
    panel.querySelector("#matrix").innerHTML = `<div class="matrix" aria-label="Girdi matrisi">${exampleMatrix.map((row,i)=>
      row.map((value,col)=>`<span class="${col===cells[i] ? "selected" : ""}">${value}</span>`).join("")).join("")}</div>`;
    panel.querySelector("#gather-output").textContent = `Çıktı (3, 1) → [${exampleMatrix.map((row,i)=>row[cells[i]]).join(", ")}]`;
  }
  select.forEach((item)=>item.addEventListener("change",update));
  update();
}

function labs() {
  const playground = { title:"Python çalışma alanı",engine:"numpy",prompt:"Python ve NumPy kodunu kendi tarayıcında çalıştır.",
    starter:"import numpy as np\n\nx = np.arange(6).reshape(2, 3)\nprint(x.mean(axis=0))\n", tests:"" };
  main.innerHTML = `<div class="article">${head("Browser Lab", "Laboratuvar", "Küçük Python ve NumPy deneyleri yap. Native PyTorch egzersizlerine ders sayfasından ulaş.")}
    ${gather()}<div class="links"><a href="#/ders/4.3">Gather dersi →</a><a href="#/ders/7.1">Autograd dersi →</a></div>
    <h2>Serbest çalışma</h2>${editor(playground,"playground")}</div>`;
  setupGather();
  setupEditor(playground,"playground");
}

function method() {
  main.innerHTML = `<div class="article">${head("Eğitim yöntemi","Nasıl çalışılır?","Bir çıktıyı önce tahmin et, sonra kodla ve test et. Uygulama türü, dersin konusuna göre değişir.")}
    ${stepList()}
    <h2>Çalıştırma ortamları</h2>
    <ul><li><b>Browser Lab.</b> Python ve NumPy, Web Worker içinde çalışır. İlk çalıştırmada Pyodide indirilir.</li>
    <li><b>Görsel laboratuvar.</b> Tensor ve indeks davranışlarını parametre değiştirerek incele.</li>
    <li><b>Native Lab.</b> Gerçek PyTorch, CUDA ve Triton deneylerini kendi ortamında yap. Uygulamalı derslerden Python dosyası veya Colab notebook’u indir.</li></ul>
    <h2>Bir derste çalış</h2><ol><li>Girdinin shape’ini ve beklenen çıktıyı yaz.</li><li>Başlangıç kodunu tamamla. Testten dönen ilk hatayı düzelt.</li><li>Sınır durumu ekle ve mini projeye aktar.</li><li>Tekrar sorusunu çözdükten sonra dersi tamamlandı olarak işaretle.</li></ol>
    <h2>Projeyi değerlendir</h2><p>Doğruluk %25, bağımsız implementasyon %15, test ve sınır durumları %15, mimari ve okunabilirlik %10, sayısal kararlılık %10, verimlilik %10, yeniden üretilebilirlik %10 ve dokümantasyon %5. Hedef 85/100 ve temel doğruluk testlerinin geçmesi.</p>
    <h2>Tekrar ve ilerleme</h2><p>1, 3, 7, 14 ve 30 gün arayla önce kısa tahmini, sonra bağımsız problem ve debugging’i tekrarla. Kod ve tamamlanma durumu tarayıcıda kaydedilir. Dersler serbest sırada açılabilir.</p>
    <div class="links"><a href="https://m-gonul.github.io/pytorch-lab/">PyTorch Lab ↗</a><a href="${repo}">Kamp deposu ↗</a></div></div>`;
}

function missing() {
  main.innerHTML = head("Sayfa", "Bu sayfa bulunamadı", 'Müfredattan bir ders seç veya <a href="#/">çalışma alanına dön</a>.');
}

function render() {
  if (!curriculum) return;
  if (location.hash === "#main") { main.focus(); return; }
  activeCancel?.();
  const [,path,id] = location.hash.split("/");
  const nav = {mufredat:"curriculum", ders:"curriculum", lab:"labs", projeler:"projects", kaynaklar:"sources", yontem:"method"}[path] || "home";
  side.querySelectorAll("[data-nav]").forEach((link)=> {
    if (link.dataset.nav === nav) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  });
  side.classList.remove("open");
  menu.setAttribute("aria-expanded","false");
  switch (path) {
    case undefined: case "": main.innerHTML = home(); break;
    case "mufredat": catalog(id); break;
    case "ders": lessonPage(id); break;
    case "lab": labs(); break;
    case "projeler": projectPage(id); break;
    case "kaynaklar": sourcePage(id); break;
    case "yontem": method(); break;
    default: missing();
  }
  progress();
  document.title = `${main.querySelector("h1")?.innerText?.replace(/\s+/g," ") || "Türkçe PyTorch"} · Torch Learning Camp`;
}

function search() {
  const term = normalize(query.value.trim());
  if (!curriculum || !term) { results.innerHTML = ""; return; }
  const items = curriculum.units.flatMap(unit=>[
    [`Ünite ${unit.id} · ${unit.title}`, `#/ders/${unit.id}.1`],
    [unit.project, `#/projeler/${unit.id}`],
    ...unit.lessons.map(({id,title})=>[`${id} · ${lessons[id]?.title || title}`, `#/ders/${id}`, title])
  ]).concat(sources.map((source,i)=>[source.name,`#/kaynaklar/${i+1}`,source.topic]));
  const matches = items.filter(([title,,extra])=>normalize(`${title} ${extra || ""}`).includes(term)).slice(0,24);
  results.innerHTML = matches.map(([title,href])=>`<a href="${href}">${escapeHTML(title.replaceAll("`",""))}</a>`).join("") || "<p>Sonuç bulunamadı.</p>";
}
function openSearch() {
  if (dialog.open) return;
  dialog.showModal();
  query.focus();
}
document.querySelector("#search-open").addEventListener("click",openSearch);
menu.addEventListener("click",()=>menu.setAttribute("aria-expanded",String(side.classList.toggle("open"))));
query.addEventListener("input",search);
results.addEventListener("click",({target})=>{ if (target.closest("a")) dialog.close(); });
document.addEventListener("keydown",(event)=>{
  if (event.key === "/" && !event.target.matches("input,textarea,select,[contenteditable]")) {
    event.preventDefault();
    openSearch();
  }
});
addEventListener("hashchange",()=>{ render(); if (location.hash !== "#main") { window.scrollTo(0,0); main.focus(); } });

try {
  [curriculum,lessons,sources] = await Promise.all([
    json("../data/curriculum.json"),json("../data/lessons.json"),json("../data/sources.json")
  ]);
  render();
} catch (error) {
  console.error(error);
  main.innerHTML = "<h1>İçerik yüklenemedi</h1><p>Sayfayı bir HTTP sunucusu veya GitHub Pages üzerinden açıp yeniden yükle.</p>";
}
