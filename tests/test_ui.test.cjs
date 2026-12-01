const { test } = require('node:test');
const assert = require('node:assert/strict');

class Element {
  constructor() { this.files = []; this.listeners = {}; this.hidden = true; this.disabled = false; this.textContent = ''; }
  addEventListener(name, handler) { this.listeners[name] = handler; }
  dispatch(name) { return this.listeners[name](); }
}

async function setup(health, stage) {
  const selectors = ['#status', '#room', '#reference', '#mask', '#style', '#seed', '#go', '#error',
    '#original', '#staged', '#download', '#comparison'];
  const elements = Object.fromEntries(selectors.map(selector => [selector, new Element()]));
  elements['#style'].value = 'modern';
  elements['#seed'].value = '0';
  const forms = [];
  const urls = [];
  global.document = { querySelector: selector => elements[selector] };
  global.FormData = class {
    constructor() { this.values = new Map(); forms.push(this); }
    append(key, value) { this.values.set(key, value); }
  };
  global.URL = {
    createObjectURL(value) { const url = `blob:${urls.length}`; urls.push(url); return url; },
    revokeObjectURL(value) { urls.push(`revoked:${value}`); },
  };
  global.fetch = async path => {
    const value = path === '/health' ? health : stage;
    if (value instanceof Error) throw value;
    if (path === '/health') return { json: async () => value };
    return value;
  };
  const file = require.resolve('../app/static/app.js');
  delete require.cache[file];
  require(file);
  await new Promise(resolve => setImmediate(resolve));
  return { elements, forms, urls };
}

test('stages a room with optional inputs and replaces previous previews', async () => {
  const h = await setup({ models_loaded: true }, { ok: true, blob: async () => new Blob(['image']) });
  const e = h.elements;
  assert.equal(e['#status'].textContent, 'AI models loaded and ready');
  await e['#go'].dispatch('click');
  const room = { name: 'room.jpg' };
  const reference = { name: 'reference.jpg' };
  const mask = { name: 'mask.png' };
  e['#room'].files = [room];
  e['#reference'].files = [reference];
  e['#mask'].files = [mask];
  e['#style'].value = 'coastal';
  e['#seed'].value = '12';
  e['#room'].dispatch('change');
  assert.equal(e['#go'].disabled, false);
  await e['#go'].dispatch('click');
  assert.equal(h.forms[0].values.get('reference'), reference);
  assert.equal(h.forms[0].values.get('mask'), mask);
  assert.equal(h.forms[0].values.get('style'), 'coastal');
  assert.equal(h.forms[0].values.get('seed'), '12');
  assert.equal(e['#comparison'].hidden, false);
  assert.equal(e['#download'].href, e['#staged'].src);
  e['#reference'].files = [];
  e['#mask'].files = [];
  await e['#go'].dispatch('click');
  assert.equal(h.forms[1].values.has('reference'), false);
  assert.equal(h.forms[1].values.has('mask'), false);
  assert.ok(h.urls.some(url => url.startsWith('revoked:')));
});

test('reports model setup and request errors', async () => {
  const unavailable = await setup({ models_loaded: false, dependencies_available: false },
    { ok: false, json: async () => ({ detail: 'Models missing' }) });
  assert.match(unavailable.elements['#status'].textContent, /setup required/);
  unavailable.elements['#room'].files = [{}];
  await unavailable.elements['#go'].dispatch('click');
  assert.equal(unavailable.elements['#error'].textContent, 'Models missing');

  const loading = await setup({ models_loaded: false, dependencies_available: true },
    { ok: false, json: async () => ({ detail: { message: 'unknown' } }) });
  assert.match(loading.elements['#status'].textContent, /first request/);
  loading.elements['#room'].files = [{}];
  await loading.elements['#go'].dispatch('click');
  assert.equal(loading.elements['#error'].textContent, 'Staging failed.');

  const offline = await setup(Error('offline'), Error('network error'));
  assert.equal(offline.elements['#status'].textContent, 'Server unavailable.');
  offline.elements['#room'].files = [{}];
  await offline.elements['#go'].dispatch('click');
  assert.equal(offline.elements['#error'].textContent, 'network error');
});
