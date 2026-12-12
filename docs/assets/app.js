import { restore, save, state } from "./storage.js";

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
let curriculum, sources, research, lessons, projects, datasets, walkthroughs, academic, worker, timer, activeCancel;

const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (character) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[character]));
const inline = (value) => escapeHTML(value).replace(/`([^`]+)`/g, "<code>$1</code>");
const prose = (text) => text.split("\n\n").map(paragraph => `<p>${inline(paragraph)}</p>`).join("");
const bullets = (items) => `<ul>${items.map(item => `<li>${inline(item)}</li>`).join("")}</ul>`;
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

function referenceLinks(items) {
  return links(items.map(item => {
    const resource = research.find(entry => entry.url === item.url);
    return resource ? { title: `${item.title} · Türkçe okuma notu`, url: researchRoute(resource) } : item;
  }));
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
      <p>Python ve tensor programlamadan model eğitimine ve sıfırdan sinir ağı mimarileri kurmaya uzanan bir çalışma alanı.</p>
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
      <div class="grid">${curriculum.stages.slice(0,4).map(([roman,title],i)=>`<a class="card" href="#/mufredat/${i+1}"><span class="number">AŞAMA ${roman}</span><h3>${title}</h3><p>Ünite ${i*6+1}–${i*6+6} · 30 uygulamalı ders</p></a>`).join("")}</div>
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
  const hints = exercise.hints ?? (exercise.hint ? [exercise.hint] : []);
  return `<section class="card editor" id="egzersiz-${key}" data-editor="${key}" tabindex="-1">
    <p class="eyebrow">${mode[exercise.engine]}${exercise.level ? ` · ${exercise.level}` : ""}</p>
    <h3>${inline(exercise.title)}</h3>${prose(exercise.prompt)}
    <label for="code-${key}">Kod</label><textarea id="code-${key}" spellcheck="false" autocapitalize="off" autocomplete="off" rows="8">${escapeHTML(state.code[key] ?? exercise.starter)}</textarea>
    <div class="actions">
      ${isNative ? `<button class="button primary" data-act="download">${exercise.tests ? "Kontrollerle .py indir" : ".py indir"}</button><button class="button" data-act="notebook">.ipynb indir</button><a href="https://colab.research.google.com/">Colab ↗</a>` :
      '<button class="button primary" data-act="run">Çalıştır</button><button class="button" data-act="stop" disabled>Durdur</button><button class="button" data-act="download">.py indir</button>'}
      <button class="button" data-act="reset">Başlangıç kodu</button>
    </div>
    ${isNative ? '<p>Dosyayı PyTorch kurulu ortamda <code>python dosya.py</code> ile çalıştır veya notebook’u Colab’a yükle.</p>' : '<pre class="result" role="status" aria-live="polite">Çıktı burada görünecek.</pre>'}
    ${hints.map((hint, index) => `<details><summary>${hints.length > 1 ? `İpucu ${index+1}` : "İpucu"}</summary>${prose(hint)}</details>`).join("")}
    ${exercise.solution ? `<details><summary>Çözümü göster</summary><pre>${escapeHTML(exercise.solution)}</pre></details>` : ""}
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

function notebookCode(id, source) {
  return { id, cell_type: "code", metadata: {}, execution_count: null, outputs: [],
    source: source.match(/[^\n]*\n|[^\n]+/g) || [] };
}

function notebookHeading(id, source) {
  return { id, cell_type: "markdown", metadata: {}, source };
}

function downloadNotebook(file, cells) {
  download(`${file}.ipynb`, JSON.stringify({
    nbformat: 4, nbformat_minor: 5,
    metadata: { kernelspec: { language: "python", display_name: "Python 3", name: "python3" } },
    cells,
  }, null, 2), "application/json");
}

function checkedScript(code, tests) {
  if (!tests) return code;
  return `${code.trimEnd()}\n\nstudent_source = ${JSON.stringify(code)}\n\n# Otomatik kontroller\n${tests.trimEnd()}\nprint("Tüm kontroller geçti.")\n`;
}

function setupEditor(exercise, key, persist = true) {
  const panel = main.querySelector(`[data-editor="${key}"]`);
  const area = panel.querySelector("textarea");
  const output = panel.querySelector(".result");
  const run = panel.querySelector('[data-act="run"]');
  const stop = panel.querySelector('[data-act="stop"]');
  const update = () => {
    if (persist) save("code", key, area.value);
  };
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
        downloadNotebook(file, [
          notebookHeading("readme", [`# ${exercise.title}\n`, exercise.prompt]),
          notebookCode("exercise", checkedScript(area.value, exercise.tests)),
        ]);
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
            if (data.ok && exercise.tests) save("checks", key, true);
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

const phases = [
  ["micro", "API mikro laboratuvarları"],
  ["guided", "Yönlendirmeli uygulama"],
  ["independent", "Bağımsız uygulama"],
  ["debug", "Hata ayıklama laboratuvarı"],
  ["project", "Mini proje"],
];
const activities = (lesson, id) => (lesson.exercises || []).map((item, index) => ({
  ...item, key: `${id}-${index}`, phase: item.phase || "guided",
}));
const questions = (lesson, id) => (lesson.questions || []).map((item, index) => ({
  ...item, key: `${id}-q${index + 1}`,
}));

function questionCard(item) {
  const prefix = `question-${item.key}`;
  const choices = item.options
    ? item.options.map((text, index) => `<label class="choice"><input type="radio" name="answer" value="${index}" required> ${inline(text)}</label>`).join("")
    : `<label for="${prefix}-answer">Yanıtın</label><input id="${prefix}-answer" name="answer" autocomplete="off" required>`;
  return `<form id="egzersiz-${item.key}" class="card question" data-question="${item.key}" tabindex="-1">
    <p class="eyebrow">${escapeHTML(item.type)} · ${escapeHTML(item.level)}</p>
    <fieldset><legend>${inline(item.prompt)}</legend><div class="answer-fields">${choices}</div></fieldset>
    <div class="actions"><button class="button">Kontrol et</button><span class="badge" ${state.checks[item.key] ? "" : "hidden"}>Doğrulandı</span></div>
    <p class="question-result" role="status"></p>
    <details><summary>Yanıtı aç</summary><p>${inline(item.options ? item.options[item.answer] : item.answer)}. ${inline(item.explain)}</p></details>
  </form>`;
}

function bindQuestions(items) {
  for (const item of items) {
    const form = main.querySelector(`[data-question="${item.key}"]`);
    form.addEventListener("submit", event => {
      event.preventDefault();
      const answer = new FormData(form).get("answer");
      const canonical = text => normalize(String(text).trim()).replaceAll("−", "-").replace(/\s+/g, "");
      const actual = canonical(answer);
      const expected = canonical(item.answer);
      const decimal = /^[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)$/;
      const numeric = value => Number(value.replace(",", "."));
      const correct = actual === expected || (decimal.test(actual) && decimal.test(expected) && numeric(actual) === numeric(expected));
      if (correct) {
        save("checks", item.key, true);
        form.querySelector(".badge").hidden = false;
      }
      const output = form.querySelector(".question-result");
      output.className = `question-result ${correct ? "pass" : "error"}`;
      output.textContent = correct ? "Doğru." : "Henüz doğru değil. Girdi ve ara değerleri tekrar kontrol et.";
    });
  }
}

function apiCard(item) {
  return `<article class="card api-card"><p class="eyebrow">${escapeHTML(item.depth || "D1–D2")}</p>
    <h3>${inline(item.name)}</h3><pre><code>${escapeHTML(item.signature)}</code></pre>
    ${prose(item.contract)}
    <pre><code>${escapeHTML(item.example)}</code></pre>
    <div class="api-notes"><p><strong>Sınır durumları ve hatalar</strong> ${inline(item.edge)}</p>
    <p><strong>Benzer seçenekler</strong> ${inline(item.alternatives)}</p></div>
    <a href="${escapeHTML(item.url)}">API dokümantasyonu ↗</a></article>`;
}

const traceNumber = new Intl.NumberFormat("tr-TR", { maximumSignificantDigits: 6 });
const traceValue = value => typeof value === "number" ? traceNumber.format(value) :
  typeof value === "boolean" ? String(value) : value === null ? "—" : value;

function traceResult(value) {
  if (Array.isArray(value) && value.length && value.length <= 12 && value.every(item => typeof item === "number")) {
    const extent = Math.max(...value.map(Math.abs), Number.MIN_VALUE);
    return `<div class="trace-bars" aria-label="Değer çubukları">${value.map((entry, index) => {
      const span = Math.abs(entry) / extent * 50;
      const start = entry < 0 ? 50 - span : 50;
      return `<div class="trace-bar"><span>[${index}]</span><div class="trace-track" aria-hidden="true"><i style="--start:${start}%;--span:${span}%"></i></div><code>${traceValue(entry)}</code></div>`;
    }).join("")}</div>`;
  }
  if (Array.isArray(value) && value.length && value.every(row =>
    Array.isArray(row) && row.every(item => item === null || ["number", "string", "boolean"].includes(typeof item)))) {
    const columns = Math.max(...value.map(row => row.length));
    if (columns && columns <= 12 && value.every(row => row.length === columns)) {
      const headers = Array.from({ length: columns }, (_, i) => `<th scope="col">[${i}]</th>`).join("");
      const rows = value.map((row, i) => `<tr><th scope="row">[${i}]</th>${row.map(item =>
        `<td>${escapeHTML(traceValue(item))}</td>`).join("")}</tr>`).join("");
      return `<div class="table-wrap"><table aria-label="Ara sonuç tablosu"><thead><tr><th scope="col">Satır</th>${headers}</tr></thead><tbody>${rows}</tbody></table></div>`;
    }
  }
  if (value && typeof value === "object" && !Array.isArray(value)) {
    return `<dl class="trace-fields">${Object.entries(value).map(([key, field]) =>
      `<div><dt>${escapeHTML(key)}</dt><dd><code>${escapeHTML(typeof field === "object" && field !== null ? JSON.stringify(field) : traceValue(field))}</code></dd></div>`).join("")}</dl>`;
  }
  return `<p class="trace-value"><code>${escapeHTML(Array.isArray(value) ? JSON.stringify(value) : traceValue(value))}</code></p>`;
}

function walkthroughCode(walk, selections) {
  return walk.controls.map((control, index) => `${control.name} = ${control.options[selections[index]].python}`)
    .join("\n") + "\n\n" + walk.script;
}

function walkthroughExercise(walk, script) {
  return {
    engine: walk.engine,
    title: "Örneğin çalıştırılabilir kodu",
    prompt: "Üstteki seçimleri aktarabilir veya ilk satırlardaki değerleri kendin değiştirebilirsin.",
    starter: 'def step(title, explanation, value):\n    print(title, value)\n\n' + script + '\n',
    tests: "",
  };
}

function lessonWalkthrough(walk, id) {
  const script = walkthroughCode(walk, walk.controls.map(() => 0));
  return `<section class="lesson-walk" id="anlatim" tabindex="-1" aria-labelledby="walk-title">
    <h2 id="walk-title">Adım adım ders anlatımı</h2>
    <h3>${inline(walk.title)}</h3>${prose(walk.intro)}
    <div class="card">
      <h3>Parametreleri değiştir</h3>
      <div class="trace-controls">${walk.controls.map((control, index) =>
        `<div><label for="walk-param-${index}"><code>${escapeHTML(control.name)}</code></label>
        <select id="walk-param-${index}" aria-describedby="walk-help-${index}">
          ${control.options.map((option, i) => `<option value="${i}">${escapeHTML(option.label)}</option>`).join("")}
        </select><p id="walk-help-${index}">${inline(control.description)}</p></div>`).join("")}</div>
      <ol class="walk-trace" aria-label="Hesap adımları"></ol>
      <p class="sr-only" data-walk-status role="status"></p>
      <h3>Kodda karşılığı</h3><pre><code data-walk-code></code></pre>
      ${prose(walk.insight)}
      <p><strong>Sık yapılan hata</strong> ${inline(walk.pitfall)}</p>
    </div>
    <details class="walk-run"><summary>Kodu çalıştır veya değiştir</summary>
      <div class="actions"><button class="button" type="button" data-walk-copy>Seçili parametreleri editöre aktar</button></div>
      ${editor(walkthroughExercise(walk, script), `anlatim-${id}`)}
    </details>
    ${(walk.reading ?? []).map(({heading, body}) => `<h3>${inline(heading)}</h3>${prose(body)}`).join("")}
    ${(walk.examples ?? []).map(example => `<article class="card walk-example"><h3>${inline(example.title)}</h3>
      <pre><code>${escapeHTML(example.code)}</code></pre><h4>Çıktı</h4><pre>${escapeHTML(example.output)}</pre>
      ${prose(example.explanation)}</article>`).join("")}
  </section>`;
}

function setupWalkthrough(walk, id) {
  const panel = main.querySelector("#anlatim");
  const choices = [...panel.querySelectorAll(".trace-controls select")];
  const trace = panel.querySelector(".walk-trace");
  const code = panel.querySelector("[data-walk-code]");
  const status = panel.querySelector("[data-walk-status]");
  const key = `anlatim-${id}`;
  const editing = walkthroughExercise(walk, "");
  const area = panel.querySelector("textarea");
  function update() {
    const selections = choices.map(input => Number(input.value));
    const example = walk.cases[selections.join("/")];
    const script = walkthroughCode(walk, selections);
    trace.innerHTML = example.map(step => `<li><h4>${inline(step.title)}</h4>${prose(step.explain)}${traceResult(step.value)}</li>`).join("");
    status.textContent = `Hesap adımları güncellendi. ${choices.map(input => input.selectedOptions[0].textContent).join(", ")}.`;
    code.textContent = script;
    editing.starter = walkthroughExercise(walk, script).starter;
  }
  choices.forEach(choice => choice.addEventListener("change", update));
  panel.querySelector("[data-walk-copy]").addEventListener("click", () => {
    area.value = editing.starter;
    area.focus();
  });
  update();
  setupEditor(editing, key, false);
}

const sessionPlan = [
  ["0–10 dk", "Ön koşulları hatırla", "baslangic"],
  ["10–45 dk", "Ders notunu ve çözümü incele", "ders-notu"],
  ["45–70 dk", "Etkileşimli örneği çalıştır", "anlatim"],
  ["70–108 dk", "Laboratuvar görevlerini çöz", "atolye"],
  ["108–120 dk", "Son soruyu ve ustalık sınamasını çöz", "oturum-sonu"],
];

function sessionReading(key) {
  const source = academic.sources[key];
  return `<li><strong>${escapeHTML(source.institution)} · ${escapeHTML(source.course)}</strong>
    <p>${inline(source.focus)}</p>
    <a href="${escapeHTML(source.url)}">${escapeHTML(source.section)} ↗</a></li>`;
}

function sessionNotes(session, id) {
  return `<section id="ders-notu" class="session-notes" tabindex="-1" aria-labelledby="session-title">
    <h2 id="session-title">Ders notu ve çalışma planı</h2>
    <p>Okuma, çözülmüş örnekler ve uygulama için yaklaşık 120 dakika ayır.</p>
    <ol class="session-plan">${sessionPlan.map(([time, label, target]) =>
      `<li><a href="#/ders/${id}/${target}"><span>${time}</span> ${label}</a></li>`).join("")}</ol>
    ${session.notes.map(({title, body}) => `<h3>${inline(title)}</h3>${prose(body)}`).join("")}
    <div class="card"><h3>Tahta problemi</h3>${prose(session.problem)}
      <details class="session-answer"><summary>Adım adım çözümü göster</summary>${prose(session.solution)}</details>
    </div>
    <h3>İlgili açık ders okumaları</h3>
    <ul class="session-readings">${session.sources.map(sessionReading).join("")}</ul>
  </section>`;
}

function sessionLab(session, id) {
  return `<section id="atolye" class="card session-lab" tabindex="-1" aria-labelledby="lab-title">
    <h2 id="lab-title">Ders laboratuvarı</h2>
    <ol>${session.tasks.map(task => `<li>${inline(task)}</li>`).join("")}</ol>
    <h3>Beklenen kanıt</h3>${prose(session.evidence)}
    <div class="actions"><a class="button" href="#/ders/${id}/mikro">Kod editörlerine geç</a>
    <button class="button" type="button" data-session-download>Ders notu ve görevleri indir</button></div>
  </section>`;
}

function downloadSession(session, lesson, id) {
  const paragraphs = [
    `# ${id} · ${lesson.title}`,
    "## Çalışma planı",
    sessionPlan.map(([time, label]) => `- ${time} · ${label}`).join("\n"),
    ...session.notes.flatMap(({title, body}) => [`## ${title}`, body]),
    "## Tahta problemi", session.problem,
    "## Çözüm", session.solution,
    "## Laboratuvar", session.tasks.map((task, index) => `${index+1}. ${task}`).join("\n"),
    "## Beklenen kanıt", session.evidence,
    "## Oturum sonu sorusu", session.exit,
    "## İlgili açık ders okumaları",
    session.sources.map(key => {
      const item = academic.sources[key];
      return `- ${item.institution} · ${item.course}. ${item.focus} [${item.section}](${item.url})`;
    }).join("\n"),
    `[Etkileşimli ders](https://m-gonul.github.io/Torch-Learning-Camp/#/ders/${id})`,
  ];
  download(`torch-camp-ders-${id}.md`, paragraphs.join("\n\n")+"\n", "text/markdown;charset=utf-8");
}

function detailedLesson(lesson, id) {
  const walk = walkthroughs[id];
  const session = academic.sessions[id];
  const navigation = [["temel","Temel kavramlar"],["mikro","API ve uygulama"],["proje","Mini proje"],["sinama","Kendini sına"]];
  if (walk) navigation.unshift(["anlatim","Adım adım anlatım"]);
  if (session) {
    navigation.unshift(["ders-notu","Ders notu"],["atolye","Ders laboratuvarı"]);
  }
  const exercises = activities(lesson, id);
  const checks = questions(lesson, id);
  const renderChecks = phase => checks.filter(item => item.phase === phase).map(questionCard).join("");
  const renderEditors = phase => exercises.filter(item => item.phase === phase).map(item => editor(item, item.key)).join("");
  const demo = lesson.intuition?.length ? `<div class="card lesson-demo">
    <label for="lesson-example">Örneği değiştir</label>
    <select id="lesson-example">${lesson.intuition.map(([name], index) => `<option value="${index}">${escapeHTML(name)}</option>`).join("")}</select>
    <p id="lesson-example-result" role="status"></p></div>` : "";
  return `
    <nav class="lesson-nav" aria-label="Ders bölümleri">
      ${navigation.map(([slug, label]) =>
        `<a class="button" href="#/ders/${id}/${slug}">${label}</a>`).join("")}
    </nav>
    <h2 id="baslangic" tabindex="-1">Ön koşul tekrarı</h2>
    ${lesson.prior.length ? `<div class="links">${lesson.prior.map(previous =>
      `<a href="#/ders/${previous}">${previous} · ${inline(lessons[previous]?.title || "Önceki konu")}${state.done[previous] ? " ✓" : ""}</a>`).join("")}</div>` : ""}
    ${prose(lesson.refresh)}
    <h2>Problem ve kazanımlar</h2>${prose(lesson.scenario)}${bullets(lesson.goals)}
    ${session ? sessionNotes(session, id) : ""}
    ${walk ? lessonWalkthrough(walk, id) : ""}
    ${session ? sessionLab(session, id) : ""}
    <h2>Sezgi ve tahmin</h2>
    ${id === "4.3" ? gather() : ""}${id === "5.1" ? broadcasting() : ""}
    ${["3.1","3.5"].includes(id) ? strideLab() : ""}
    ${id === "7.1" ? gradientLab() : ""}
    ${["12.1","12.2"].includes(id) ? optimizerLab() : ""}
    ${id === "19.1" ? convolutionLab() : ""}
    ${id === "22.3" ? attentionMaskLab() : ""}
    ${demo}${renderChecks("intuition")}
    <h2 id="temel" tabindex="-1">Teknik temeller</h2>
    ${lesson.sections.map(([title, body]) => `<h3>${inline(title)}</h3>${prose(body)}`).join("")}
    <h2 id="mikro" tabindex="-1">API mikro laboratuvarları</h2>
    ${lesson.api?.map(apiCard).join("") || ""}
    ${renderChecks("micro")}${renderEditors("micro")}
    ${phases.slice(1, -1).map(([phase, title]) =>
      `<h2>${title}</h2>${renderChecks(phase)}${renderEditors(phase)}`).join("")}
    <h2 id="proje" tabindex="-1">Mini proje</h2>
    <div class="card">${prose(lesson.project)}${bullets(lesson.tasks)}
    ${links(datasets.filter(dataset => dataset.lesson === id)
      .map(dataset => ({ title: dataset.title, url: `#/veri/${dataset.id}` })))}</div>${renderEditors("project")}
    <h2>Mühendislik notları</h2>${bullets(lesson.engineering)}
    ${session ? `<h2 id="oturum-sonu" tabindex="-1">Oturum sonu sorusu</h2>${prose(session.exit)}` : ""}
    <h2 id="sinama" tabindex="-1">Ustalık sınaması</h2>${renderChecks("mastery")}
    <h2>Başvuru kartı</h2>
    <div class="card">${bullets(lesson.takeaways)}${links(lesson.references)}
      <p><strong>Sonraki tekrar için</strong> ${inline(lesson.review)}</p></div>`;
}

function lessonPage(id) {
  const unit = curriculum.units.find((item) => item.lessons.some((entry)=>entry.id === id));
  if (!unit) return missing();
  const entry = unit.lessons.find((item) => item.id === id);
  const lesson = lessons[id];
  main.innerHTML = `<div class="article"><a href="#/mufredat/${unit.stage+1}">← Müfredat</a>
    ${head(`Ünite ${unit.id} · Ders ${id}`, inline(lesson?.title || entry.title), lesson?.lead || "Müfredattaki bu dersin uygulamalı içeriği hazırlanmayı bekliyor. Ünite başlıkları, proje tanımı ve ilgili okumalar aşağıda.")}`
    + (lesson?.scenario ? detailedLesson(lesson, id) +
      `<button class="button primary" id="mark">${state.done[id] ? "Tamamlandı · geri al" : "Dersi tamamlandı olarak işaretle"}</button>`
    : lesson ? `
    <h2>Kazanımlar</h2><ul>${lesson.goals.map(goal=>`<li>${goal}</li>`).join("")}</ul>
    <h2>Temel kavramlar</h2>${lesson.sections.map(([title,body])=>`<h3>${title}</h3><p>${inline(body)}</p>`).join("")}
    ${id === "4.3" ? gather() : ""}
    ${id === "5.1" ? broadcasting() : ""}
    <h2>Önce tahmin et</h2><form id="prediction" class="card">
      <label for="prediction-answer">${inline(lesson.question)}</label>
      <div class="controls"><input id="prediction-answer" type="text" inputmode="decimal" required><button class="button">Kontrol et</button></div>
      <p id="prediction-output" role="status"></p></form>
    <h2>Uygulama ve hata ayıklama</h2>
    ${lesson.exercises.map((exercise,i)=>editor(exercise,`${id}-${i}`)).join("")}
    <h2>Mini proje</h2><div class="card"><p>${lesson.project}</p></div>
    <h2>Tekrar sorusu</h2><p>${lesson.review}</p>
    <button class="button primary" id="mark">${state.done[id] ? "Tamamlandı · geri al" : "Dersi tamamlandı olarak işaretle"}</button>` : `<h2>Ünite dersleri</h2>${lessonsList(unit.lessons)}`)
    + (lesson ? `<details class="mistake-note"><summary>Hata defterim</summary>
      <label for="mistake">Hata, nedeni ve bir sonraki kontrolün</label>
      <textarea id="mistake" rows="4">${escapeHTML(state.notes[id] || "")}</textarea></details>` : "")
    + `<div class="section-title"><h2>İlgili içerik</h2></div><a href="#/projeler/${unit.id}">Ünite projesi →</a>${referenceLinks(unit.links)}
    <div class="links">${sources.filter(source=>source.units.split(", ").includes(String(unit.id))).map(source=>`<a href="#/kaynaklar/${sources.indexOf(source)+1}">${escapeHTML(source.name)} →</a>`).join("")}</div>
    <div class="actions">${nextLesson(id)}</div></div>`;
  if (!lesson) return;
  save("last", null, id);
  const note = main.querySelector("#mistake");
  note.addEventListener("input", () => save("notes", id, note.value));
  main.querySelector("[data-session-download]")?.addEventListener("click",
    () => downloadSession(academic.sessions[id], lesson, id));
  if (walkthroughs[id]) setupWalkthrough(walkthroughs[id], id);
  if (id === "4.3") setupGather();
  if (id === "5.1") setupBroadcasting();
  if (main.querySelector("#stride-lab")) setupStrideLab();
  if (main.querySelector("#gradient-lab")) setupGradientLab();
  if (main.querySelector("#optimizer-lab")) setupOptimizerLab();
  if (id === "19.1") setupConvolutionLab();
  if (id === "22.3") setupAttentionMaskLab();
  const demo = main.querySelector("#lesson-example");
  if (demo) {
    const show = () => main.querySelector("#lesson-example-result").innerHTML = inline(lesson.intuition[Number(demo.value)][1]);
    demo.addEventListener("change", show);
    show();
  }
  main.querySelector("#prediction")?.addEventListener("submit",event => {
    event.preventDefault();
    const answer = main.querySelector("#prediction-answer").value.trim();
    const result = main.querySelector("#prediction-output");
    const correct = answer === lesson.answer;
    result.className = correct ? "pass" : "error";
    result.textContent = correct ? `Doğru. ${lesson.reasoning}` : "Sonucu tekrar hesapla.";
  });
  activities(lesson, id).forEach(exercise => setupEditor(exercise, exercise.key));
  bindQuestions(questions(lesson, id));
  const mark = main.querySelector("#mark");
  mark.addEventListener("click",()=> {
    save("done", id, !state.done[id]);
    save("reviews", id, state.done[id] ? { from: Date.now(), step: 0 } : null);
    mark.textContent = state.done[id] ? "Tamamlandı · geri al" : "Dersi tamamlandı olarak işaretle";
    progress();
  });
}

function nextLesson(id) {
  const items = curriculum.units.flatMap((item)=>item.lessons);
  const index = items.findIndex((item)=>item.id === id);
  const previous = items[index-1];
  const next = items[index+1];
  const previousLink = previous ? `<a class="button" href="#/ders/${previous.id}">← Önceki ders</a>` : "";
  if (!next) return previousLink;
  if (lessons[id] && !lessons[next.id]) {
    const unit = curriculum.units.find(item => item.lessons.some(entry => entry.id === id));
    return previousLink + `<a class="button" href="#/mufredat/${unit.stage+1}">Aşama müfredatına dön →</a>`;
  }
  return previousLink + `<a class="button" href="#/ders/${next.id}">Sonraki ders →</a>`;
}

function projectPage(id) {
  const unit = curriculum.units.find((item) => String(item.id) === id);
  if (id && !unit) return missing();
  if (unit) {
    const details = projects[unit.id];
    main.innerHTML = `<div class="article"><a href="#/projeler">← Projeler</a>
      ${head(`Yerel proje · Ünite ${unit.id}`, inline(unit.project), escapeHTML(unit.title))}
      <h2>Görev</h2><p class="project-text">${inline(unit.brief)}</p>
      ${details?.lab ? projectLab(details.lab) : ""}
      ${unit.toy ? `<h2>Ders içi fikirler</h2><p>${inline(unit.toy)}</p>` : ""}
      ${details ? `
      <h2>Veri ve ortam</h2>${prose(details.data)}
      <h2>Geliştirme adımları</h2>${bullets(details.steps)}
      <h2>Kabul ölçütleri</h2>${bullets(details.criteria)}
      <h2>Test ve rapor</h2>${bullets(details.report)}${links(details.links)}
      ` : ""}
      <h2>Modül bağlantıları</h2>${lessonsList(unit.lessons)}${referenceLinks(unit.links)}
      <p><a href="#/yontem">Proje değerlendirme ölçütleri →</a></p></div>`;
    if (details?.lab) setupProjectLab(details.lab, unit.project);
    return;
  }
  main.innerHTML = head("Native Lab", "Ünite projeleri", "Her ünite, kendi ortamında tamamlayabileceğin bir kilometre taşıyla biter.") +
    `<div class="grid">${curriculum.units.map((item)=>`<a class="card" href="#/projeler/${item.id}"><span class="number">ÜNİTE ${pad(item.id)}</span><h3>${inline(item.project)}</h3><p>${item.title}</p>${projects[item.id]?.lab ? '<span class="badge">Python ve Colab laboratuvarı</span>' : ""}</a>`).join("")}</div>`;
}

function projectLab(lab) {
  const file = escapeHTML(lab.file);
  return `<section class="card" id="project-lab" aria-labelledby="project-lab-title">
    <h2 id="project-lab-title">Çalıştırılabilir deney</h2>
    ${prose(lab.summary)}
    <div class="actions">
      <a class="button primary" href="./projects/${file}.py" download>Python indir</a>
      <button class="button" type="button" data-project-notebook>Colab notebook’u indir</button>
      <a class="button" href="./projects/${file}.json" download>Örnek JSON raporu</a>
    </div>
    <p role="status" data-project-status></p>
    <details data-project-source><summary>Python kodunu sitede oku</summary><pre><code></code></pre></details>
    <h3>Deneyi çalıştır</h3>
    <p>Python dosyası PyTorch kurulu bir ortamda çalışır. Notebook’u Colab’a yükleyip hücreleri sırayla çalıştırabilirsin. Varsayılan veri kod tarafından üretilir.</p>
    <pre><code>${escapeHTML(lab.command)}</code></pre>
    <ol>${lab.steps.map(step => `<li>${inline(step)}</li>`).join("")}</ol>
    <h3>Deneyi genişlet</h3>${prose(lab.experiment)}
  </section>`;
}

function projectNotebook(source, title, summary) {
  const entry = source.lastIndexOf('\nif __name__ == "__main__":');
  if (entry === -1) throw new Error("Python giriş noktası bulunamadı.");
  const [imports, ...sections] = source.slice(0, entry).split(/^# %% (.+)$/m);
  const cells = [
    notebookHeading("readme", `# ${title}\n\n${summary}`),
    notebookCode("imports", imports.trim()),
  ];
  for (let index = 0; index < sections.length; index += 2) {
    cells.push(notebookHeading(`heading-${index}`, `## ${sections[index]}`));
    cells.push(notebookCode(`code-${index}`, sections[index + 1].trim()));
  }
  cells.push(notebookHeading("run-heading", "## Deneyi başlat\n\nKomut satırı seçeneklerini liste olarak main işlevine verebilirsin."));
  cells.push(notebookCode("run", "main([])"));
  return cells;
}

function setupProjectLab(lab, title) {
  const panel = main.querySelector("#project-lab");
  const sourceDetails = panel.querySelector("[data-project-source]");
  const code = sourceDetails.querySelector("code");
  const status = panel.querySelector("[data-project-status]");
  const button = panel.querySelector("[data-project-notebook]");
  let sourceRequest;

  function getSource() {
    sourceRequest ??= fetch(`./projects/${lab.file}.py`).then(response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.text();
    }).catch(error => {
      sourceRequest = undefined;
      throw error;
    });
    return sourceRequest;
  }

  sourceDetails.addEventListener("toggle", async () => {
    if (!sourceDetails.open) return;
    code.textContent = "Kod yükleniyor…";
    try {
      code.textContent = await getSource();
    } catch {
      code.textContent = "Kod yüklenemedi. Ayrıntıyı kapatıp yeniden açabilir veya Python dosyasını indirebilirsin.";
    }
  });
  button.addEventListener("click", async () => {
    status.textContent = "Notebook hazırlanıyor…";
    button.disabled = true;
    try {
      downloadNotebook(lab.file, projectNotebook(await getSource(), title, lab.summary));
      status.textContent = "Notebook indirmesi başlatıldı.";
    } catch {
      status.textContent = "Notebook hazırlanamadı. Yeniden deneyebilirsin.";
    } finally {
      button.disabled = false;
    }
  });
}

const basicsPath = "./sources/pytorch-basics-tr.html";
const researchRoute = (entry) => `#/kaynaklar/arastirma/${entry.id}`;
const translatedSections = [
  ["Giriş ve tensor’lar", "./sources/pytorch-tr.html"],
  ["Hızlı başlangıç", `${basicsPath}#hizli-baslangic`],
  ["Veri setleri ve DataLoader", `${basicsPath}#veri-setleri`],
  ["Dönüşümler", `${basicsPath}#donusumler`],
  ["Sinir ağı kurma", `${basicsPath}#sinir-agi`],
  ["Otomatik türev", `${basicsPath}#autograd`],
  ["Parametreleri optimize etme", `${basicsPath}#optimizasyon`],
  ["Modeli kaydetme ve yükleme", `${basicsPath}#kaydetme`],
  ["micrograd rehberi", "./sources/micrograd-tr.html"],
  ["Tensor Puzzles · 21 bulmaca", "./sources/tensor-puzzles-tr.html"],
];

function unitLinks(units) {
  return `<div class="links">${units.map(id => `<a href="#/ders/${id}.1">Ünite ${id} →</a>`).join("")}</div>`;
}

function sourceGuide(id) {
  const source = /^\d+$/.test(id) ? sources[Number(id) - 1] : null;
  if (!source) return missing();
  const sections = [...source.sections, ["Okuma sırası", source.read], ["Uygulama", source.practice], ["Kendini sına", source.check]];
  const units = source.units.split(", ");
  main.innerHTML = `<article class="article"><a href="#/kaynaklar">← Kaynaklar</a>
    ${head("Türkçe çalışma rehberi", escapeHTML(source.name), escapeHTML(source.topic))}
    ${sections.map(([title, body]) => `<h2>${escapeHTML(title)}</h2><p>${inline(body)}</p>`).join("")}
    <h2>Müfredat bağlantıları</h2>${unitLinks(units)}
    <div class="actions">
      ${source.extra ? `<a class="button primary" href="${escapeHTML(source.extra[1])}">${escapeHTML(source.extra[0])} →</a>` : ""}
      <a class="button" href="${escapeHTML(source.url)}">Özgün kaynağı aç ↗</a>
      <button class="button" id="save-guide" type="button">Markdown indir</button>
    </div></article>`;
  main.querySelector("#save-guide").addEventListener("click", () => {
    const body = sections.map(([title, text]) => `## ${title}\n\n${text}`).join("\n\n");
    download(`torch-camp-kaynak-${id}.md`, `# ${source.name}\n\n${source.topic}\n\n${body}\n\n[Özgün kaynak](${source.url})\n`);
  });
}

function researchPage(id) {
  const entry = research.find(item => item.id === id);
  if (!entry) return missing();
  main.innerHTML = `<article class="article"><a href="#/kaynaklar/arastirma">← Araştırma okumaları</a>
    ${head("Türkçe okuma notu", escapeHTML(entry.heading), escapeHTML(entry.title))}
    <h2>Temel fikir</h2><p>${inline(entry.summary)}</p>
    <h2>Deney önerisi</h2><p>${inline(entry.practice)}</p>
    <h2>Müfredat bağlantıları</h2>${unitLinks(entry.units)}
    <div class="actions"><a class="button primary" href="${escapeHTML(entry.url)}">Özgün yayını aç ↗</a></div></article>`;
}

function sourceLibrary(initialGroup = "") {
  main.innerHTML = head("Başvuru", "Kaynak kütüphanesi", "PyTorch çevirilerini, Türkçe çalışma rehberlerini ve araştırma notlarını sitede oku.") + `
    <div class="links"><a href="#/kaynaklar/acik-dersler">Üniversite dersleri ve ek okumalar →</a></div>
    <div class="controls"><input id="source-query" type="search" aria-label="Kaynaklarda ara" placeholder="Kaynak, makale veya kavram ara">
    <select id="source-kind" aria-label="Kaynak türü">
      <option value="">Tüm kaynaklar</option>
      <option value="ceviriler">Çeviri ve uyarlamalar</option>
      <option value="rehberler">Çalışma rehberleri</option>
      <option value="arastirma">Araştırma okumaları</option>
    </select></div><div id="source-results"></div>`;
  const filter = main.querySelector("#source-query");
  const kind = main.querySelector("#source-kind");
  const output = main.querySelector("#source-results");
  kind.value = initialGroup;

  function update() {
    const term = normalize(filter.value.trim());
    const matches = (value) => normalize(value).includes(term);
    const groups = [
      ["ceviriler", "Çeviri ve uyarlamalar", translatedSections.filter(([title]) => matches(`PyTorch Tutorials çeviri ${title}`)).map(([title, url]) =>
        `<a class="button" href="${url}">${escapeHTML(title)} →</a>`), "actions"],
      ["rehberler", "Çalışma rehberleri", sources.map((item, index) => matches(`${item.name} ${item.type} ${item.topic} ${item.sections.flat().join(" ")}`) ?
        `<article class="card"><p class="eyebrow">${escapeHTML(item.type)}</p><h3>${escapeHTML(item.name)}</h3><p>${escapeHTML(item.topic)}</p>
        <div class="links"><a href="#/kaynaklar/${index+1}">Türkçe rehber →</a><a href="${escapeHTML(item.url)}">Özgün kaynak ↗</a></div></article>` : ""), "grid"],
      ["arastirma", "Araştırma okumaları", research.filter(item => matches(`${item.title} ${item.heading} ${item.summary}`)).map(item =>
        `<a class="card" href="${researchRoute(item)}"><h3>${escapeHTML(item.heading)}</h3><p>${escapeHTML(item.title)}</p><span class="card-foot">Türkçe okuma notu →</span></a>`), "grid"],
    ];
    output.innerHTML = groups.map(([value, title, items, style]) =>
      (!kind.value || kind.value === value) && items.some(Boolean) ?
        `<section><div class="section-title"><h2>${title}</h2></div><div class="${style}">${items.join("")}</div></section>` : ""
    ).join("") || "<p>Eşleşen kaynak bulunamadı.</p>";
  }
  filter.addEventListener("input", update);
  kind.addEventListener("change", update);
  update();
}

function academicLibrary() {
  const readings = Object.entries(academic.sources);
  const institutions = [...new Set(readings.map(([, source]) => source.institution))]
    .sort((a, b) => a.localeCompare(b, "tr"));
  const usage = {};
  for (const [id, session] of Object.entries(academic.sessions)) {
    for (const key of session.sources) (usage[key] ??= []).push(id);
  }
  main.innerHTML = `<a href="#/kaynaklar">← Kaynak kütüphanesi</a>`
    + head("Kaynaklar", "Üniversite dersleri ve ek okumalar",
      "Derslerde başvurulan üniversite notlarını, ödevleri ve ek okumaları özgün bağlantılarıyla incele.")
    + `<div class="controls">
      <input id="academic-query" type="search" aria-label="Açık ders okumalarında ara" placeholder="Kurum, ders veya konu ara">
      <select id="academic-institution" aria-label="Kuruma göre filtrele"><option value="">Tüm kurumlar</option>
      ${institutions.map(name => `<option>${escapeHTML(name)}</option>`).join("")}</select>
    </div><p id="academic-count" role="status"></p><div id="academic-results" class="grid"></div>`;
  const filter = main.querySelector("#academic-query");
  const institution = main.querySelector("#academic-institution");
  const output = main.querySelector("#academic-results");
  function update() {
    const term = normalize(filter.value.trim());
    const filtered = readings.filter(([, source]) => (!institution.value || source.institution === institution.value)
      && normalize(`${source.institution} ${source.course} ${source.section} ${source.focus}`).includes(term));
    main.querySelector("#academic-count").textContent = `${filtered.length} okuma`;
    output.innerHTML = filtered.map(([key, source]) => `<article class="card">
      <p class="eyebrow">${escapeHTML(source.institution)}</p>
      <h3>${inline(source.section)}</h3><p>${escapeHTML(source.course)}</p>${prose(source.focus)}
      <p><a href="${escapeHTML(source.url)}">Özgün materyali aç ↗</a></p>
      <details><summary>İlgili dersler · ${usage[key].length}</summary>
        <ul>${usage[key].map(id => `<li><a href="#/ders/${id}/ders-notu">${id} · ${inline(lessons[id].title)}</a></li>`).join("")}</ul>
      </details></article>`).join("") || "<p>Eşleşen kaynak bulunamadı.</p>";
  }
  filter.addEventListener("input", update);
  institution.addEventListener("change", update);
  update();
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

function broadcasting() {
  const shapes = [[1, 1], [1, 2], [1, 3], [2, 1], [2, 3], [3, 1], [3, 2]];
  return `<section class="card" id="broadcasting"><h3>Yayınlama simülatörü</h3>
    <p>A ve B’nin boyutlarını seç. Eşit eksenler ve boyutu 1 olan eksenler birlikte toplanabilir.</p>
    <div class="controls">${[[ "A", "2,1" ], [ "B", "1,3" ]].map(([name, initial]) =>
      `<label>${name} boyutu <select>${shapes.map(shape =>
        `<option value="${shape}" ${String(shape) === initial ? "selected" : ""}>(${shape.join(", ")})</option>`).join("")}</select></label>`).join("")}</div>
    <div class="broadcast-matrices"></div>
    <p class="broadcast-message" role="status"></p></section>`;
}

function setupBroadcasting() {
  const panel = main.querySelector("#broadcasting");
  const shapes = [...panel.querySelectorAll("select")];
  const grids = panel.querySelector(".broadcast-matrices");
  const message = panel.querySelector(".broadcast-message");

  function matrix(label, rows, cols, value) {
    const cells = Array.from({ length: rows * cols }, (_, i) =>
      `<span>${value(Math.floor(i / cols), i % cols)}</span>`).join("");
    return `<div><b>${label}</b><div class="matrix" style="--cols:${cols}">${cells}</div></div>`;
  }

  function update() {
    const [[ar, ac], [br, bc]] = shapes.map(select => select.value.split(",").map(Number));
    const a = (row, col) => 10 * (row + 1) + col;
    const b = (row, col) => row * bc + col + 1;
    grids.innerHTML = matrix("A", ar, ac, a) + matrix("B", br, bc, b);
    const compatible = (left, right) => left === right || left === 1 || right === 1;
    if (!compatible(ar, br) || !compatible(ac, bc)) {
      message.textContent = "Boyutlar uyumsuz. Her eksende boyutlar eşit olmalı veya bir taraf 1 olmalı.";
      return;
    }
    const rows = Math.max(ar, br);
    const cols = Math.max(ac, bc);
    grids.insertAdjacentHTML("beforeend", matrix("A + B", rows, cols, (row, col) =>
      a(row % ar, col % ac) + b(row % br, col % bc)));
    message.textContent = `Sonuç boyutu (${rows}, ${cols}).`;
  }

  shapes.forEach(select => select.addEventListener("change", update));
  update();
}

function labs() {
  const playground = { title:"Python çalışma alanı",engine:"numpy",prompt:"Python ve NumPy kodunu kendi tarayıcında çalıştır.",
    starter:"import numpy as np\n\nx = np.arange(6).reshape(2, 3)\nprint(x.mean(axis=0))\n", tests:"" };
  main.innerHTML = `<div class="article">${head("Browser Lab", "Laboratuvar", "Küçük Python ve NumPy deneyleri yap. Native PyTorch egzersizlerine ders sayfasından ulaş.")}
    ${gather()}<div class="links"><a href="#/ders/4.3">Gather dersi →</a><a href="#/ders/7.1">Autograd dersi →</a></div>
    <h2>Tensor belleği</h2>${strideLab()}<div class="links"><a href="#/ders/3.1">Stride ve storage dersi →</a></div>
    <h2>Tensor boyutları</h2>${broadcasting()}<div class="links"><a href="#/ders/5.1">Yayınlama dersi →</a></div>
    <h2>Otomatik türev</h2>${gradientLab()}<div class="links"><a href="#/ders/7.1">Zincir kuralı dersi →</a></div>
    <h2>Optimizasyon</h2>${optimizerLab()}<div class="links"><a href="#/ders/12.2">Momentum dersi →</a></div>
    <h2>Konvolüsyon</h2>${convolutionLab()}<div class="links"><a href="#/ders/19.1">Konvolüsyon dersi →</a></div>
    <h2>Attention</h2>${attentionMaskLab()}<div class="links"><a href="#/ders/22.3">Attention maskeleri dersi →</a></div>
    <h2>Serbest çalışma</h2>${editor(playground,"playground")}</div>`;
  setupGather();
  setupStrideLab();
  setupBroadcasting();
  setupGradientLab();
  setupOptimizerLab();
  setupConvolutionLab();
  setupAttentionMaskLab();
  setupEditor(playground,"playground");
}

function convolutionLab() {
  return `<section class="card" id="convolution-lab">
    <h3>Konvolüsyon pencereleri</h3>
    <p>Girdi uzunluğu 7, çekirdek [1, 0, −1]. Bir çıktı seçip hangi girdi indekslerinin kullanıldığını gör.</p>
    <div class="controls">
      <label>Stride <select name="stride"><option>1</option><option>2</option><option>3</option></select></label>
      <label>Padding <select name="padding"><option>0</option><option>1</option><option>2</option></select></label>
      <label>Dilation <select name="dilation"><option>1</option><option>2</option><option>3</option></select></label>
      <label>Çıktı indeksi <select name="position"></select></label>
    </div><div class="table-wrap" id="convolution-window"></div>
    <p id="convolution-result" role="status"></p>
  </section>`;
}

function setupConvolutionLab() {
  const panel = main.querySelector("#convolution-lab");
  const position = panel.querySelector('[name="position"]');
  const signal = [1, 3, 2, 5, 1, 4, 0];
  const kernel = [1, 0, -1];

  function update() {
    const stride = Number(panel.querySelector('[name="stride"]').value);
    const padding = Number(panel.querySelector('[name="padding"]').value);
    const dilation = Number(panel.querySelector('[name="dilation"]').value);
    const field = dilation * (kernel.length - 1) + 1;
    const size = Math.floor((signal.length + 2 * padding - field) / stride) + 1;
    const selected = Math.min(Number(position.value), size - 1);
    position.innerHTML = Array.from({length: size}, (_, index) => `<option>${index}</option>`).join("");
    position.value = String(selected);

    const indices = kernel.map((_, index) => selected * stride - padding + index * dilation);
    const values = indices.map(index => signal[index] ?? 0);
    const product = values.reduce((sum, value, index) => sum + value * kernel[index], 0);
    panel.querySelector("#convolution-window").innerHTML = `
      <table aria-label="Seçilen konvolüsyon penceresi">
        <tr><th scope="row">Girdi indeksi</th>${indices.map(index => `<td>${index}</td>`).join("")}</tr>
        <tr><th scope="row">Girdi değeri</th>${values.map(value => `<td>${value}</td>`).join("")}</tr>
        <tr><th scope="row">Ağırlık</th>${kernel.map(value => `<td>${value}</td>`).join("")}</tr>
      </table>`;
    panel.querySelector("#convolution-result").textContent =
      `Etkin genişlik ${field}, çıktı uzunluğu ${size}. y[${selected}] = ${product}.`;
  }

  panel.addEventListener("change", update);
  update();
}

function attentionMaskLab() {
  return `<section class="card" id="attention-mask-lab">
    <h3>Causal attention ve KV cache</h3>
    <p>Üç yeni query, cache’teki geçmiş key’ler ve aynı chunk içindeki key’lerle eşleşir.</p>
    <div class="controls">
      <label>Geçmiş token <select name="past"><option>0</option><option>1</option><option>2</option><option>3</option></select></label>
      <label>Son padding key <select name="padding-keys"><option>0</option><option>1</option><option>2</option></select></label>
    </div><div class="table-wrap" id="attention-permissions"></div>
    <p id="attention-mask-result" role="status"></p>
  </section>`;
}

function setupAttentionMaskLab() {
  const panel = main.querySelector("#attention-mask-lab");
  function update() {
    const past = Number(panel.querySelector('[name="past"]').value);
    const padding = Number(panel.querySelector('[name="padding-keys"]').value);
    const queryCount = 3;
    const keys = Array.from({length: past + queryCount}, (_, key) => key);
    const queries = keys.slice(past);
    panel.querySelector("#attention-permissions").innerHTML = `
      <table aria-label="Query ve key izin matrisi">
        <thead><tr><th scope="col">Query</th>${keys.map(key => `<th scope="col">K${key}</th>`).join("")}</tr></thead>
        <tbody>${queries.map(query => `<tr><th scope="row">Q${query}</th>${keys.map(key =>
          `<td>${key >= keys.length - padding ? "Pad" : key <= query ? "Açık" : "Gelecek"}</td>`).join("")}</tr>`).join("")}</tbody>
      </table>`;
    panel.querySelector("#attention-mask-result").textContent =
      `Bool izin maskesi, ${queryCount} × ${keys.length}. Açık hücreler SDPA için True değerini alır.`;
  }
  panel.addEventListener("change", update);
  update();
}

const strideExamples = [
  { title:"2×3 contiguous matris", shape:[2,3], stride:[3,1], offset:0 },
  { title:"İlk sütun çıkarıldı", shape:[2,2], stride:[3,1], offset:1 },
  { title:"Transpose", shape:[3,2], stride:[1,3], offset:0 },
  { title:"Örtüşen pencereler", shape:[3,3], stride:[1,1], offset:0 },
];

function strideLab() {
  return `<section class="card" id="stride-lab"><h3>Stride ve storage simülatörü</h3>
    <div class="controls"><label>Görünüm <select>${strideExamples.map((example,index) =>
      `<option value="${index}">${example.title}</option>`).join("")}</select></label></div>
    <p id="stride-contract"></p><div class="broadcast-matrices">
      <div><b>Mantıksal tensor</b><div id="stride-matrix" class="matrix"></div></div>
      <div><b>Storage konumları</b><div id="stride-storage" class="matrix" style="--cols:6"></div></div>
    </div><p id="stride-result" role="status"></p></section>`;
}

function setupStrideLab() {
  const panel = main.querySelector("#stride-lab");
  const select = panel.querySelector("select");
  const matrix = panel.querySelector("#stride-matrix");
  const storage = panel.querySelector("#stride-storage");
  const address = (example, row, col) => example.offset + row * example.stride[0] + col * example.stride[1];

  function highlight(cell) {
    const current = strideExamples[Number(select.value)];
    const [row, col] = cell.dataset.coordinate.split(" ");
    const position = Number(cell.dataset.address);
    matrix.querySelectorAll("button").forEach(button => {
      button.setAttribute("aria-pressed", String(button === cell));
      button.classList.toggle("selected", Number(button.dataset.address) === position);
    });
    storage.querySelectorAll("span").forEach((item, index) => item.classList.toggle("selected", index === position));
    panel.querySelector("#stride-result").textContent =
      `(${row}, ${col}) → ${current.offset} + ${row} × ${current.stride[0]} + ${col} × ${current.stride[1]} = ${position}. Aynı storage konumunu kullanan hücreler işaretli.`;
  }

  function update() {
    const example = strideExamples[Number(select.value)];
    const [rows, cols] = example.shape;
    panel.querySelector("#stride-contract").textContent =
      `Shape (${example.shape.join(", ")}), stride (${example.stride.join(", ")}), offset ${example.offset}`;
    matrix.style.setProperty("--cols", cols);
    matrix.innerHTML = Array.from({ length: rows * cols }, (_, index) => {
      const row = Math.floor(index / cols);
      const col = index % cols;
      const position = address(example, row, col);
      return `<button type="button" aria-label="Hücre ${row}, ${col}" data-coordinate="${row} ${col}" data-address="${position}">${position}</button>`;
    }).join("");
    storage.innerHTML = Array.from({ length: 6 }, (_, index) => `<span>${index}</span>`).join("");
    highlight(matrix.querySelector("button"));
  }

  matrix.addEventListener("click", event => {
    if (event.target.matches("button")) highlight(event.target);
  });
  select.addEventListener("change", update);
  update();
}

function gradientLab() {
  return `<section class="card" id="gradient-lab"><h3>Gradyan akışı simülatörü</h3>
    <p><code>z = w × x + b</code> ve <code>y = z²</code>. Yaprak değerlerini değiştir, ardından her kola yayılan türevi izle.</p>
    <div class="controls range-controls">${[["w",2],["x",3],["b",1]].map(([name, value]) =>
      `<label>${name} <input type="range" min="-4" max="4" value="${value}" name="${name}">
      <output>${value}</output></label>`).join("")}</div>
    <p class="gradient-values" role="status"></p><p class="gradient-result" role="status"></p></section>`;
}

function setupGradientLab() {
  const panel = main.querySelector("#gradient-lab");
  const inputs = [...panel.querySelectorAll("input")];
  function update() {
    const [w, x, b] = inputs.map(input => {
      input.nextElementSibling.textContent = input.value;
      return input.valueAsNumber;
    });
    const z = w * x + b;
    const dyDz = 2 * z;
    panel.querySelector(".gradient-values").textContent = `İleri geçiş · z = ${z}, y = ${z*z}`;
    panel.querySelector(".gradient-result").textContent =
      `Geri geçiş · ∂y/∂z = ${dyDz}, ∂y/∂w = ${dyDz*x}, ∂y/∂x = ${dyDz*w}, ∂y/∂b = ${dyDz}`;
  }
  inputs.forEach(input => input.addEventListener("input", update));
  update();
}

function optimizerLab() {
  return `<section class="card" id="optimizer-lab"><h3>SGD ve momentum yörüngesi</h3>
    <p>Her iki yöntem <code>w = 3</code> ile başlar ve <code>L = w²</code> üzerinde altı adım atar.</p>
    <div class="controls range-controls">
      <label>Öğrenme oranı <input name="lr" type="range" min="0.05" max="1.25" step="0.05" value="0.2"><output>0.20</output></label>
      <label>Momentum <input name="mu" type="range" min="0" max="0.95" step="0.05" value="0.5"><output>0.50</output></label>
    </div>
    <div class="table-wrap"><table><thead><tr><th scope="col">Adım</th><th scope="col">SGD ağırlığı</th>
      <th scope="col">Momentum ağırlığı</th><th scope="col">Momentum buffer</th></tr></thead><tbody></tbody></table></div></section>`;
}

function setupOptimizerLab() {
  const panel = main.querySelector("#optimizer-lab");
  const inputs = [...panel.querySelectorAll("input")];
  function update() {
    const [rate, momentum] = inputs.map(input => {
      input.nextElementSibling.textContent = input.valueAsNumber.toFixed(2);
      return input.valueAsNumber;
    });
    let sgd = 3;
    let accelerated = 3;
    let buffer = 0;
    const rows = [[0, sgd, accelerated, buffer]];
    for (let step = 1; step <= 6; step++) {
      sgd -= rate * 2 * sgd;
      buffer = momentum * buffer + 2 * accelerated;
      accelerated -= rate * buffer;
      rows.push([step, sgd, accelerated, buffer]);
    }
    panel.querySelector("tbody").innerHTML = rows.map(([step, ...values]) => `<tr><th scope="row">${step}</th>
      ${values.map(value => `<td>${value.toFixed(4)}</td>`).join("")}</tr>`).join("");
  }
  inputs.forEach(input => input.addEventListener("input", update));
  update();
}

function practiceBank() {
  const entries = Object.entries(lessons).flatMap(([id, lesson]) => [
    ...questions(lesson, id).map(item => ({ ...item, label: item.prompt, id })),
    ...activities(lesson, id).map(item => ({
      ...item, label: item.title, id, type: phases.find(([phase]) => phase === item.phase)[1], level: item.level || "E2",
    })),
  ]);
  main.innerHTML = head("Alıştırmalar", "Egzersiz bankası", "Konu, soru tipi ve zorluk seçerek doğrudan bir alıştırmaya geç.") + `
    <div class="controls">
      <input id="practice-query" type="search" aria-label="Egzersiz ara" placeholder="Konu veya ders numarası">
      <select id="practice-level" aria-label="Zorluk"><option value="">Tüm düzeyler</option>${["E0","E1","E2","E3","E4","E5"].map(level => `<option>${level}</option>`).join("")}</select>
      <select id="practice-type" aria-label="Egzersiz tipi"><option value="">Tüm türler</option>${[...new Set(entries.map(item => item.type))].sort((a,b) => a.localeCompare(b, "tr")).map(type => `<option>${escapeHTML(type)}</option>`).join("")}</select>
    </div><p id="practice-count" role="status"></p><div class="practice-list" id="practice-items"></div>`;
  const query = main.querySelector("#practice-query");
  const level = main.querySelector("#practice-level");
  const kind = main.querySelector("#practice-type");
  const items = main.querySelector("#practice-items");
  const count = main.querySelector("#practice-count");
  function update() {
    const term = normalize(query.value.trim());
    const visible = entries.filter(item => (!level.value || item.level === level.value)
      && (!kind.value || item.type === kind.value)
      && normalize(`${item.id} ${lessons[item.id].title} ${item.label}`).includes(term));
    count.textContent = `${visible.length} egzersiz`;
    items.innerHTML = visible.map(item => `<a href="#/ders/${item.id}/egzersiz-${item.key}" class="card practice-item">
      <span>${inline(item.label)}</span><small>${item.id} · ${escapeHTML(item.type)} · ${item.level}
      ${state.checks[item.key] ? " · Doğrulandı" : ""}</small></a>`).join("");
  }
  query.addEventListener("input", update);
  level.addEventListener("change", update);
  kind.addEventListener("change", update);
  update();
}

const apiEntries = () => Object.entries(lessons).flatMap(([id, lesson]) =>
  (lesson.api || []).map((item, index) => ({ ...item, id, index: index + 1 })));

function apiLibrary(id, index) {
  const entries = apiEntries();
  if (id) {
    const item = entries.find(entry => entry.id === id && String(entry.index) === index);
    if (!item) return missing();
    main.innerHTML = `<article class="article"><a href="#/api">← API rehberi</a>
      ${head("API rehberi", inline(item.name), "İmza, girdi ve çıktı sözleşmesi, örnek ve sınır durumları.")}
      ${apiCard(item)}<div class="links"><a href="#/ders/${id}/mikro">İlk anlatıldığı ders ve mikro laboratuvar →</a></div></article>`;
    return;
  }
  main.innerHTML = head("Başvuru", "API rehberi", "Bir fonksiyonun sözleşmesini ve ilk uygulamasını bul.") +
    '<div class="controls"><input id="api-query" type="search" aria-label="API ara" placeholder="Örnek: torch.tensor veya stride"></div><div class="grid" id="api-list"></div>';
  const input = main.querySelector("#api-query");
  const list = main.querySelector("#api-list");
  function update() {
    const term = normalize(input.value.trim());
    list.innerHTML = entries.filter(item => normalize(`${item.name} ${item.contract}`).includes(term))
      .map(item => `<a class="card" href="#/api/${item.id}/${item.index}"><h3>${inline(item.name)}</h3>
      <p>Ders ${item.id} · ${inline(lessons[item.id].title)}</p></a>`).join("") || "<p>Eşleşen fonksiyon bulunamadı.</p>";
  }
  input.addEventListener("input", update);
  update();
}

const reviewDays = [1, 3, 7, 14, 30];
const day = 86400000;

function masteryLevel(lesson, id) {
  const practice = activities(lesson, id);
  const checks = questions(lesson, id);
  const passed = item => state.checks[item.key];
  const recall = checks.filter(item => item.phase === "mastery");
  const independent = practice.filter(item => item.phase === "independent");
  const debugAndTransfer = practice.filter(item => ["debug", "project"].includes(item.phase));
  if (!state.done[id] && !practice.some(passed) && !checks.some(passed)) return 0;
  if (!independent.some(passed) && (!recall.length || !recall.every(passed))) return 1;
  const reviewed = state.reviews[id]?.step || 0;
  if (reviewed < 1 || !recall.length || !recall.every(passed)) return 2;
  return reviewed >= 2 && debugAndTransfer.length && debugAndTransfer.every(passed) ? 4 : 3;
}

function dashboard() {
  const lessonsById = Object.entries(lessons);
  const pendingReviews = lessonsById.flatMap(([id, lesson]) => {
    const review = state.reviews[id];
    if (!review || review.step >= reviewDays.length) return [];
    return [{ id, lesson, ...review, due: review.from + reviewDays[review.step] * day }];
  }).sort((left, right) => left.due - right.due);
  const notes = lessonsById.filter(([id]) => state.notes[id]?.trim());
  const savedCode = lessonsById.flatMap(([id, lesson]) => activities(lesson, id)
    .filter(item => Object.hasOwn(state.code, item.key)).map(item => ({ ...item, id })));
  const date = new Intl.DateTimeFormat("tr-TR", { dateStyle: "medium" });
  main.innerHTML = head("Çalışma alanı", "İlerlemem", "Kaydedilen yanıtları, tekrar tarihlerini, notlarını ve kodunu bu tarayıcıda gör.") + `
    <div class="section-title"><h2>Ustalık haritası</h2></div>
    <p>M0 başlanmadı · M1 tanıştım · M2 uyguladım · M3 tekrar ettim · M4 farklı bağlamda uyguladım</p>
    <div class="grid">${lessonsById.filter(([, lesson]) => lesson.scenario).map(([id, lesson]) =>
      `<a class="card" href="#/ders/${id}"><span class="badge">M${masteryLevel(lesson, id)}</span>
      <h3>${id} · ${inline(lesson.title)}</h3></a>`).join("")}</div>
    <div class="section-title"><h2>Aralıklı tekrar</h2></div>
    <div class="practice-list">${pendingReviews.map(({ id, lesson, step, due }) => `<article class="card">
      <h3><a href="#/ders/${id}/sinama">${id} · ${inline(lesson.title)}</a></h3>
      <p>${inline(lesson.review)}</p>
      <p>${reviewDays[step]}. gün · ${date.format(due)}${due <= Date.now() ? " · Tekrar zamanı" : ""}</p>
      <button class="button" type="button" data-reviewed="${id}">Tekrar ettim</button></article>`).join("") || "<p>Bir dersi tamamladığında tekrar planı burada görünür.</p>"}</div>
    <div class="section-title"><h2>Hata defterim</h2></div>
    ${notes.map(([id, lesson]) => `<article class="card"><h3><a href="#/ders/${id}">${id} · ${inline(lesson.title)}</a></h3>
      <p class="project-text">${escapeHTML(state.notes[id])}</p></article>`).join("") || "<p>Ders sayfasındaki Hata defterim alanından ilk notunu ekle.</p>"}
    <div class="section-title"><h2>Kodlarım</h2></div>
    <div class="practice-list">${savedCode.map(item => `<div class="card practice-item">
      <a href="#/ders/${item.id}/egzersiz-${item.key}">${item.id} · ${inline(item.title)}</a>
      <button class="button" type="button" data-export="${item.key}">.py indir</button></div>`).join("") || "<p>Editörde değiştirdiğin kodlar burada görünür.</p>"}</div>`;
  main.querySelectorAll("[data-reviewed]").forEach(button => button.addEventListener("click", () => {
    const id = button.dataset.reviewed;
    const review = state.reviews[id];
    save("reviews", id, { ...review, step: review.step + 1 });
    dashboard();
    main.querySelector(`[data-reviewed="${id}"]`)?.focus();
  }));
  main.querySelectorAll("[data-export]").forEach(button => button.addEventListener("click", () => {
    const item = savedCode.find(activity => activity.key === button.dataset.export);
    download(`torch-camp-${item.key}.py`, checkedScript(state.code[item.key], item.tests));
  }));
}

function datasetLibrary(id) {
  if (!id) {
    main.innerHTML = head("Laboratuvar", "Veri kütüphanesi", "Küçük sentetik veri setlerini incele ve CSV olarak indir.") + `
      <div class="grid">${datasets.map(dataset => `<a class="card" href="#/veri/${dataset.id}">
        <h3>${escapeHTML(dataset.title)}</h3><p>${escapeHTML(dataset.shape)}</p>
        <p>${escapeHTML(dataset.usage)}</p></a>`).join("")}</div>
      <div class="links"><a href="./datasets/generate.py" download>Üretim kodu · Python</a></div>`;
    return;
  }
  const dataset = datasets.find(item => item.id === id);
  if (!dataset) return missing();
  const file = `./datasets/${dataset.id}.csv`;
  main.innerHTML = `<article class="article"><a href="#/veri">← Veri kütüphanesi</a>
    ${head("Sentetik veri", escapeHTML(dataset.title), escapeHTML(dataset.shape))}
    ${prose(dataset.usage)}<h2>Veri bölmesi</h2>${prose(dataset.split)}
    <div class="actions"><a class="button primary" href="${file}" download>CSV indir</a>
    <a class="button" href="./datasets/generate.py" download>Üretim kodu</a>
    <a href="#/ders/${dataset.lesson}/proje">İlgili ders →</a></div>
    <h2>İlk satırlar</h2><div id="dataset-sample" class="table-wrap" role="status">Örnek yükleniyor…</div></article>`;
  const preview = main.querySelector("#dataset-sample");
  fetch(file).then(response => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.text();
  }).then(csv => {
    const [columns, ...rows] = csv.trim().split("\n").slice(0, 9).map(row => row.split(","));
    preview.innerHTML = `<table><thead><tr>${columns.map(value => `<th scope="col">${escapeHTML(value)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(row => `<tr>${row.map(value => `<td>${escapeHTML(value)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }).catch(() => { preview.textContent = "Örnek yüklenemedi. CSV bağlantısıyla tekrar deneyebilirsin."; });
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
  const [,path,id,detail] = location.hash.split("/");
  const nav = {mufredat:"curriculum", ders:"curriculum", lab:"labs", projeler:"projects", kaynaklar:"sources", yontem:"method", egzersizler:"practice", api:"api", ilerleme:"dashboard", veri:"datasets"}[path] || "home";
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
    case "egzersizler": practiceBank(); break;
    case "api": apiLibrary(id, detail); break;
    case "ilerleme": dashboard(); break;
    case "veri": datasetLibrary(id); break;
    case "projeler": projectPage(id); break;
    case "kaynaklar":
      if (id === "acik-dersler") academicLibrary();
      else if (id === "arastirma" && detail) researchPage(detail);
      else if (!id || id === "arastirma") sourceLibrary(id);
      else sourceGuide(id);
      break;
    case "yontem": method(); break;
    default: missing();
  }
  progress();
  document.title = `${main.querySelector("h1")?.innerText?.replace(/\s+/g," ") || "Türkçe PyTorch"} · Torch Learning Camp`;
}

function search() {
  const term = normalize(query.value.trim());
  if (!curriculum || !term) { results.innerHTML = ""; return; }
  const items = sources.map((source,i)=>[source.name,`#/kaynaklar/${i+1}`,source.topic])
    .concat(datasets.map(item => [item.title, `#/veri/${item.id}`, item.usage]))
    .concat(apiEntries().map(item => [item.name, `#/api/${item.id}/${item.index}`, item.contract]))
    .concat(translatedSections.map(([title, url]) => [`${title} · Türkçe`, url, "PyTorch Tutorials"]))
    .concat(research.map(entry => [entry.heading, researchRoute(entry), entry.title]))
    .concat(curriculum.units.flatMap(unit=>[
    [`Ünite ${unit.id} · ${unit.title}`, `#/ders/${unit.id}.1`],
    [unit.project, `#/projeler/${unit.id}`],
    ...unit.lessons.map(({id,title})=>[`${id} · ${lessons[id]?.title || title}`, `#/ders/${id}`, title])
  ]));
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
function focusRoute() {
  if (location.hash === "#main") return;
  const [, path, , target] = location.hash.split("/");
  const section = path === "ders" && target ? document.getElementById(target) : null;
  if (section && main.contains(section)) {
    section.focus({ preventScroll: true });
    section.scrollIntoView();
  } else {
    window.scrollTo(0,0);
    main.focus();
  }
}
addEventListener("hashchange", () => { render(); focusRoute(); });

try {
  [curriculum,lessons,sources,research,projects,datasets,walkthroughs,academic] = await Promise.all([
    json("../data/curriculum.json"),json("../data/lessons.json"),json("../data/sources.json"),json("../data/research.json"),
    json("../data/projects.json"),json("../data/datasets.json"),json("../data/walkthroughs.json"),
    json("../data/sessions.json"),restore(),
  ]);
  render();
  focusRoute();
} catch (error) {
  console.error(error);
  main.innerHTML = "<h1>İçerik yüklenemedi</h1><p>Sayfayı bir HTTP sunucusu veya GitHub Pages üzerinden açıp yeniden yükle.</p>";
}
