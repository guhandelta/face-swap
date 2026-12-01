const { test } = require('node:test');
const assert = require('node:assert/strict');

class Element {
  constructor() {
    this.listeners = {};
    this.children = [];
    this.style = {};
    this.classList = { add() {}, remove() {} };
    this.clientWidth = 400;
    this.clientHeight = 200;
    this.files = [];
    this.hidden = false;
    this.disabled = false;
    this.textContent = '';
  }
  addEventListener(name, handler) { this.listeners[name] = handler; }
  dispatch(name, event = {}) { return this.listeners[name]?.(event); }
  replaceChildren() { this.children = []; }
  appendChild(child) { this.children.push(child); }
  append(...children) { this.children.push(...children); }
  click() { this.clicked = true; }
}

function setup() {
  const selectors = ['#error', '#extract', '#status', '#image', '#drop', '#output', '#preview',
    '#boxes', '#kind', '#type', '#text', '#warnings', '#fields', '#download'];
  const elements = Object.fromEntries(selectors.map(selector => [selector, new Element()]));
  const windowListeners = {};
  const urls = [];
  let healthReady = true;
  let healthError = false;
  let extractError = null;
  let output = { document_type: 'invoice', width: 800, height: 400,
    text: 'Total $12.00', warnings: ['Review total'],
    fields: { total: { value: '$12.00', confidence: .9, bbox: [20, 30, 100, 50] } },
    lines: [{ text: 'Total $12.00', confidence: .9, bbox: [20, 30, 100, 50] }] };
  global.document = {
    querySelector: selector => elements[selector],
    createElement: () => new Element(),
  };
  global.window = { addEventListener: (name, handler) => { windowListeners[name] = handler; } };
  global.URL = {
    createObjectURL() { const url = `blob:test-${urls.length}`; urls.push(url); return url; },
    revokeObjectURL(url) { urls.push(`revoked:${url}`); },
  };
  global.fetch = async path => {
    if (path === '/health') {
      if (healthError) throw Error('offline');
      return { json: async () => ({ ready: healthReady }) };
    }
    if (extractError instanceof Error) throw extractError;
    if (extractError) return { ok: false, json: async () => ({ detail: extractError }) };
    return { ok: true, json: async () => output };
  };
  const script = require.resolve('../app/static/app.js');
  delete require.cache[script];
  require(script);
  return {
    elements, windowListeners, urls,
    setHealthReady(value) { healthReady = value; },
    setHealthError(value) { healthError = value; },
    setExtractError(value) { extractError = value; },
    setOutput(value) { output = value; },
  };
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test('upload, extract, inspect evidence, and download JSON', async () => {
  const h = setup();
  const e = h.elements;
  await tick();
  assert.equal(e['#status'].textContent, 'OCR engine ready');
  assert.equal(e['#extract'].disabled, true);
  e['#image'].files = [];
  e['#image'].dispatch('change', { target: e['#image'] });
  e['#download'].dispatch('click');
  h.windowListeners.resize();
  e['#image'].files = [{ type: 'image/png', name: 'invoice.png' }];
  e['#image'].dispatch('change', { target: e['#image'] });
  await tick();
  assert.equal(e['#drop'].textContent, 'invoice.png');
  assert.equal(e['#extract'].disabled, false);
  e['#kind'].value = 'invoice';
  await e['#extract'].dispatch('click');
  assert.equal(e['#type'].textContent, 'Document type: invoice');
  assert.equal(e['#warnings'].children[0].textContent, 'Review total');
  assert.match(e['#fields'].children[1].textContent, /\$12.00/);
  assert.equal(e['#output'].hidden, false);
  assert.equal(e['#boxes'].children.length, 1);
  assert.equal(e['#boxes'].children[0].style.left, '10px');
  assert.match(e['#boxes'].children[0].title, /Total/);
  e['#preview'].clientWidth = 0;
  h.windowListeners.resize();
  e['#preview'].clientWidth = 400;
  h.windowListeners.resize();
  e['#preview'].dispatch('load');
  const originalTimeout = global.setTimeout;
  global.setTimeout = callback => callback();
  try { e['#download'].dispatch('click'); }
  finally { global.setTimeout = originalTimeout; }
  assert.ok(h.urls.some(url => url.startsWith('revoked:')));
});

test('invalid images, drag and drop, unavailable engine, and extraction errors', async () => {
  const h = setup();
  const e = h.elements;
  await tick();
  e['#image'].files = [{ type: 'text/plain', name: 'notes.txt' }];
  e['#image'].dispatch('change', { target: e['#image'] });
  assert.match(e['#error'].textContent, /JPEG/);
  e['#drop'].dispatch('dragover', { preventDefault() {} });
  e['#drop'].dispatch('dragleave');
  e['#drop'].dispatch('drop', { preventDefault() {}, dataTransfer: { files: [{ type: 'image/jpeg', name: 'receipt.jpg' }] } });
  await tick();
  assert.equal(e['#drop'].textContent, 'receipt.jpg');
  h.setHealthReady(false);
  e['#drop'].dispatch('drop', { preventDefault() {}, dataTransfer: { files: [{ type: 'image/webp', name: 'other.webp' }] } });
  await tick();
  assert.match(e['#status'].textContent, /unavailable/);
  h.setHealthError(true);
  e['#drop'].dispatch('drop', { preventDefault() {}, dataTransfer: { files: [{ type: 'image/png', name: 'next.png' }] } });
  await tick();
  assert.equal(e['#status'].textContent, 'Server unavailable.');
  h.setExtractError('Bad document');
  await e['#extract'].dispatch('click');
  assert.equal(e['#error'].textContent, 'Bad document');
  h.setExtractError({ reason: 'unknown' });
  await e['#extract'].dispatch('click');
  assert.equal(e['#error'].textContent, 'Extraction failed.');
  h.setExtractError(Error('network'));
  await e['#extract'].dispatch('click');
  assert.equal(e['#error'].textContent, 'network');
  h.setExtractError(null);
  h.setOutput({ document_type: 'unknown', width: 800, height: 400,
    text: '', warnings: [], fields: {}, lines: [] });
  await e['#extract'].dispatch('click');
  assert.equal(e['#text'].textContent, 'No text detected.');
});
