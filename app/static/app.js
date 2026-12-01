const $ = (selector) => document.querySelector(selector);
let roomUrl = null;
let stagedUrl = null;

async function checkHealth() {
  try {
    const response = await fetch('/health');
    const status = await response.json();
    $('#status').textContent = status.models_loaded ? 'AI models loaded and ready'
      : status.dependencies_available ? 'AI dependencies found. Models will load on the first request.'
      : 'AI setup required. Install requirements-ai.txt and model weights.';
  } catch {
    $('#status').textContent = 'Server unavailable.';
  }
}

function updateButton() {
  $('#go').disabled = !$('#room').files.length;
}

$('#room').addEventListener('change', updateButton);
$('#go').addEventListener('click', async () => {
  const room = $('#room').files[0];
  if (!room) return;
  const body = new FormData();
  body.append('room', room);
  if ($('#reference').files[0]) body.append('reference', $('#reference').files[0]);
  if ($('#mask').files[0]) body.append('mask', $('#mask').files[0]);
  body.append('style', $('#style').value);
  body.append('seed', $('#seed').value);
  $('#error').textContent = '';
  $('#go').disabled = true;
  $('#go').textContent = 'Generating…';
  try {
    const response = await fetch('/api/stage', { method: 'POST', body });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(typeof error.detail === 'string' ? error.detail : 'Staging failed.');
    }
    if (roomUrl) URL.revokeObjectURL(roomUrl);
    if (stagedUrl) URL.revokeObjectURL(stagedUrl);
    roomUrl = URL.createObjectURL(room);
    stagedUrl = URL.createObjectURL(await response.blob());
    $('#original').src = roomUrl;
    $('#staged').src = stagedUrl;
    $('#download').href = stagedUrl;
    $('#comparison').hidden = false;
  } catch (error) {
    $('#error').textContent = error.message;
  } finally {
    $('#go').textContent = 'Stage room';
    updateButton();
  }
});

checkHealth();
