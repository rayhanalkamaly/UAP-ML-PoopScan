const $ = id => document.getElementById(id);
let data = null, view = 'mobilenetv3', request = 0;
const history_ = [];

function render() {
  const v = data.views[view];
  $('photo').src = data.image;
  $('heat').src = v.heatmap;
  for (const id of ['heat', 'divider', 'wipe', 'caption', 'result']) $(id).hidden = false;
  $('intro').hidden = true;
  $('viewer').className = 'viewer done';
  $('label').textContent = v.label;
  $('label').style.setProperty('--c', `var(--${v.key})`);
  $('spectrum').replaceChildren(...v.probs.map(p => {
    const i = document.createElement('i');
    i.style.cssText = `width:${p.value * 100}%;background:var(--${p.key})`;
    return i;
  }));
  $('legend').replaceChildren(...v.probs.flatMap(p => {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = p.label;
    dt.style.setProperty('--dot', `var(--${p.key})`);
    dd.textContent = (p.value * 100).toFixed(1) + '%';
    return [dt, dd];
  }));
  const m = data.views.mobilenetv3, r = data.views.resnet50;
  $('agree').textContent = data.agree
    ? `Kedua model sepakat: ${m.label}.`
    : `Model tidak sepakat. MobileNetV3: ${m.label}, ResNet50: ${r.label}. Coba foto ulang.`;
  $('advice').textContent = v.advice;
  document.querySelectorAll('#seg button').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === view));
}

function renderHistory() {
  $('history').hidden = !history_.length;
  $('strip').replaceChildren(...history_.map(d => {
    const b = document.createElement('button'), v = d.views.mobilenetv3;
    b.style.backgroundImage = `url(${d.image})`;
    b.style.setProperty('--c', `var(--${v.key})`);
    b.setAttribute('aria-label', `Lihat lagi hasil: ${v.label}`);
    b.onclick = () => { request++; data = d; $('error').textContent = ''; $('empty').hidden = true; $('viewer').hidden = false; render(); };
    return b;
  }));
}

async function scan(file) {
  if (!file) return;
  const id = ++request;
  const url = URL.createObjectURL(file);
  $('error').textContent = '';
  for (const e of ['empty', 'heat', 'divider', 'wipe', 'caption', 'result']) $(e).hidden = true;
  $('intro').hidden = false;
  $('photo').src = url;
  $('viewer').hidden = false;
  $('viewer').className = 'viewer busy';
  const form = new FormData();
  form.append('image', file);
  try {
    const res = await fetch('/predict', { method: 'POST', body: form });
    const d = await res.json();
    if (id !== request) return;
    if (!res.ok) throw new Error(d.error);
    data = d;
    history_.unshift(d);
    history_.splice(12);
    render();
    renderHistory();
  } catch (e) {
    if (id !== request) return;
    $('viewer').hidden = true;
    $('empty').hidden = false;
    $('error').textContent = e instanceof TypeError ? 'Server tidak merespons. Pastikan app.py masih berjalan.' : e.message;
  } finally {
    URL.revokeObjectURL(url);
  }
}

for (const id of ['file', 'file2', 'camera'])
  $(id).onchange = e => { scan(e.target.files[0]); e.target.value = ''; };
const stage = $('stage');
stage.ondragover = e => { e.preventDefault(); stage.classList.add('over'); };
stage.ondragleave = () => stage.classList.remove('over');
stage.ondrop = e => { e.preventDefault(); stage.classList.remove('over'); scan(e.dataTransfer.files[0]); };
$('wipe').oninput = e => $('viewer').style.setProperty('--x', e.target.value + '%');
document.querySelectorAll('#seg button').forEach(b => b.onclick = () => { view = b.dataset.view; render(); });
document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x => x.setAttribute('aria-selected', x === b));
  for (const p of ['scan', 'eval']) $(p).hidden = p !== b.dataset.page;
});
