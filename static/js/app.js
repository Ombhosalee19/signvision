/**
 * SignVision — Frontend Application Logic
 * Features: Gesture polling, sentence builder, AI chat, TTS,
 *           keyboard shortcuts, suggestions, theme toggle, export
 */

'use strict';

// ─── SVG Gradient injection for ring fill ────────────────────────────────────
document.querySelector('.conf-ring').insertAdjacentHTML('afterbegin', `
  <defs>
    <linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#a78bfa"/>
      <stop offset="100%" stop-color="#22d3ee"/>
    </linearGradient>
  </defs>
`);

// ─── DOM refs ─────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const videoFeed         = $('videoFeed');
const cameraPlaceholder = $('cameraPlaceholder');
const camOverlayInfo    = $('camOverlayInfo');
const startCamBtn       = $('startCamBtn');
const stopCamBtn        = $('stopCamBtn');
const statusDot         = $('statusDot');
const statusLabel       = $('statusLabel');
const confPct           = $('confPct');
const confRing          = $('confRing');
const holdBar           = $('holdBar');
const detectedBadge     = $('detectedLetterBadge');
const letterMain        = $('letterMain');
const letterGlow        = $('letterGlow');
const sentenceDisplay   = $('sentenceDisplay');
const currentWord       = $('currentWord');
const suggestionsRow    = $('suggestionsRow');
const chatMessages      = $('chatMessages');
const typingIndicator   = $('typingIndicator');
const toastContainer    = $('toastContainer');
const themeToggle       = $('themeToggle');
const themeIcon         = $('themeIcon');
const aslModal          = $('aslModal');
const viewASLBtn        = $('viewASLBtn');
const closeModalBtn     = $('closeModalBtn');

// ─── State ────────────────────────────────────────────────────────────────────
let pollInterval       = null;
let cameraRunning      = false;
let lastLetter         = '';
let suggTimeout        = null;
let lastAIResponse     = '';
let speakingUtterance  = null;
let refBarVisible      = true;

const RING_CIRCUMFERENCE = 2 * Math.PI * 42; // 263.9

// ─── Utility: Toast notifications ────────────────────────────────────────────
function showToast(msg, type = 'info', duration = 2800) {
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = msg;
  toastContainer.appendChild(toast);
  setTimeout(() => { toast.style.opacity = '0'; toast.style.transform = 'translateX(20px)'; toast.style.transition = 'all 0.3s'; setTimeout(() => toast.remove(), 300); }, duration);
}

// ─── Utility: Fetch wrappers ──────────────────────────────────────────────────
async function api(endpoint, method = 'GET', body = null) {
  const opts = { method, headers: { 'Content-Type': 'application/json' } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(endpoint, opts);
  return res.json();
}

// ─── Health check ─────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const data = await api('/health');
    if (data.status === 'ok') {
      statusDot.className = 'status-dot active';
      statusLabel.textContent = data.camera_active ? 'Live' : 'Ready';
      if (!data.model_loaded) showToast('⚠ No model found. Run ml/create_demo_model.py', 'error', 6000);
    }
  } catch {
    statusDot.className = 'status-dot error';
    statusLabel.textContent = 'Offline';
  }
}

// ─── Camera Controls ──────────────────────────────────────────────────────────
startCamBtn.addEventListener('click', async () => {
  try {
    const data = await api('/start_camera', 'POST');
    if (data.status === 'started' || data.status === 'already_running') {
      activateCamera();
    }
  } catch { showToast('Could not start camera', 'error'); }
});

stopCamBtn.addEventListener('click', async () => {
  await api('/stop_camera', 'POST');
  deactivateCamera();
});

function activateCamera() {
  videoFeed.src = '/video_feed';
  videoFeed.classList.remove('hidden');
  cameraPlaceholder.style.display = 'none';
  camOverlayInfo.classList.remove('hidden');
  startCamBtn.disabled = true;
  stopCamBtn.disabled  = false;
  cameraRunning = true;
  statusDot.className = 'status-dot active';
  statusLabel.textContent = 'Live';
  startPolling();
  showToast('🎥 Camera started — show your hand signs!', 'success');
}

function deactivateCamera() {
  videoFeed.src = '';
  videoFeed.classList.add('hidden');
  cameraPlaceholder.style.display = '';
  camOverlayInfo.classList.add('hidden');
  startCamBtn.disabled = false;
  stopCamBtn.disabled  = true;
  cameraRunning = false;
  statusLabel.textContent = 'Stopped';
  statusDot.className = 'status-dot';
  stopPolling();
  resetLetterDisplay();
}

// ─── Gesture polling ──────────────────────────────────────────────────────────
function startPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(pollPrediction, 200);
}

function stopPolling() {
  if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }
}

async function pollPrediction() {
  try {
    const data = await api('/get_prediction');
    updateGestureUI(data);
  } catch { /* silent fail */ }
}

function updateGestureUI({ letter, confidence, hold_pct }) {
  const pct = Math.round(confidence * 100);

  // Confidence ring
  const offset = RING_CIRCUMFERENCE - (RING_CIRCUMFERENCE * confidence);
  confRing.style.strokeDashoffset = offset;
  confPct.textContent = pct + '%';

  // Ring colour based on confidence
  if (confidence > 0.75) confRing.style.stroke = '#34d399';
  else if (confidence > 0.55) confRing.style.stroke = '#fbbf24';
  else confRing.style.stroke = '#a78bfa';

  // Hold bar
  holdBar.style.width = (hold_pct * 100) + '%';

  // Letter display
  if (letter && letter !== lastLetter) {
    lastLetter = letter;
    detectedBadge.textContent = letter;
    letterMain.textContent = letter;
    letterGlow.style.opacity = '1';
    letterMain.classList.add('pop');
    
    // Auto-save: Automatically add confirmed letter to the sentence
    updateSentence('add', letter);
    showToast(`Added: ${letter}`, 'success', 1500);

    setTimeout(() => { letterMain.classList.remove('pop'); letterGlow.style.opacity = '0'; }, 350);
  } else if (!letter) {
    resetLetterDisplay();
  }
}

function resetLetterDisplay() {
  lastLetter = '';
  detectedBadge.textContent = '—';
  letterMain.textContent = '—';
  confPct.textContent = '0%';
  confRing.style.strokeDashoffset = RING_CIRCUMFERENCE;
  holdBar.style.width = '0%';
}

// ─── Sentence Builder ─────────────────────────────────────────────────────────
async function updateSentence(action, letter = '') {
  const data = await api('/update_sentence', 'POST', { action, letter });
  renderSentence(data.sentence, data.word);
  fetchSuggestions(data.word);
}

function renderSentence(sentence, word) {
  currentWord.textContent = word || '_';
  if (!sentence) {
    sentenceDisplay.innerHTML = '<span class="sentence-placeholder">Your sentence will appear here...</span>';
  } else {
    sentenceDisplay.textContent = sentence;
    sentenceDisplay.classList.add('active');
  }
}

async function fetchSuggestions(partial) {
  if (!partial || partial.length < 2) { suggestionsRow.innerHTML = ''; return; }
  clearTimeout(suggTimeout);
  suggTimeout = setTimeout(async () => {
    const data = await api('/suggestions', 'POST', { partial });
    renderSuggestions(data.suggestions || []);
  }, 200);
}

function renderSuggestions(words) {
  suggestionsRow.innerHTML = words.map(w =>
    `<button class="suggestion-chip" data-word="${w}">${w}</button>`
  ).join('');
  suggestionsRow.querySelectorAll('.suggestion-chip').forEach(chip => {
    chip.addEventListener('click', () => applySuggestion(chip.dataset.word));
  });
}

async function applySuggestion(word) {
  // Clear current word then add suggestion as space-completed word
  await api('/update_sentence', 'POST', { action: 'clear' });
  for (const ch of word) await api('/update_sentence', 'POST', { action: 'add', letter: ch });
  await updateSentence('space');
  showToast(`✓ Added: ${word}`);
}

// ─── Add current detected letter ─────────────────────────────────────────────
$('addLetterBtn').addEventListener('click', () => {
  const letter = letterMain.textContent;
  if (letter && letter !== '—' && letter.length === 1) {
    updateSentence('add', letter);
  } else {
    showToast('No letter detected yet', 'error');
  }
});

$('spaceBtn').addEventListener('click', () => updateSentence('space'));
$('backspaceBtn').addEventListener('click', () => updateSentence('backspace'));
$('clearBtn').addEventListener('click', async () => {
  await updateSentence('clear');
  suggestionsRow.innerHTML = '';
  showToast('Sentence cleared');
});

// ─── Autocorrect ──────────────────────────────────────────────────────────────
$('autocorrectBtn').addEventListener('click', async () => {
  const sentence = sentenceDisplay.textContent.replace('Your sentence will appear here...', '').trim();
  if (!sentence) { showToast('Nothing to correct', 'error'); return; }
  const data = await api('/autocorrect', 'POST', { text: sentence });
  renderSentence(data.corrected, '');
  showToast('✦ Autocorrected!', 'success');
});

// ─── Submit to AI ─────────────────────────────────────────────────────────────
$('submitBtn').addEventListener('click', submitToAI);

async function submitToAI() {
  const sentence = sentenceDisplay.textContent.replace('Your sentence will appear here...', '').trim();
  if (!sentence) { showToast('Build a sentence first!', 'error'); return; }

  // Clear welcome
  const welcome = chatMessages.querySelector('.chat-welcome');
  if (welcome) welcome.remove();

  appendBubble('user', sentence);
  typingIndicator.classList.remove('hidden');
  chatMessages.scrollTop = chatMessages.scrollHeight;

  $('submitBtn').disabled = true;

  try {
    const data = await api('/ai_response', 'POST', { message: sentence });
    typingIndicator.classList.add('hidden');

    if (data.response) {
      appendBubble('ai', data.response);
      lastAIResponse = data.response;
    } else if (data.error) {
      appendBubble('ai', `⚠ ${data.error}`);
    }
  } catch (e) {
    typingIndicator.classList.add('hidden');
    appendBubble('ai', '⚠ Connection error. Is the server running?');
  }

  $('submitBtn').disabled = false;
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendBubble(role, text) {
  const wrap = document.createElement('div');
  const label = document.createElement('div');
  const bubble = document.createElement('div');

  label.className = `bubble-label ${role === 'user' ? 'user-lbl' : 'ai-lbl'}`;
  label.textContent = role === 'user' ? '🤟 You (ASL)' : '🤖 SignVision AI';
  bubble.className = `chat-bubble ${role}`;
  bubble.textContent = text;

  wrap.appendChild(label);
  wrap.appendChild(bubble);
  chatMessages.appendChild(wrap);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

// ─── Clear chat ───────────────────────────────────────────────────────────────
$('clearChatBtn').addEventListener('click', async () => {
  await api('/clear_history', 'POST');
  chatMessages.innerHTML = `
    <div class="chat-welcome">
      <div class="welcome-icon"><svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg></div>
      <h3>SignVision AI</h3>
      <p>Sign your message, build your sentence below, then press <strong>Submit &amp; Ask AI</strong>.</p>
    </div>`;
  lastAIResponse = '';
  showToast('Chat cleared');
});

// ─── Text-to-Speech ───────────────────────────────────────────────────────────
$('ttsBtn').addEventListener('click', () => {
  if (!('speechSynthesis' in window)) { showToast('TTS not supported in this browser', 'error'); return; }
  if (!lastAIResponse) { showToast('No AI response to speak yet', 'error'); return; }

  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(lastAIResponse);
  utt.rate = 0.95; utt.pitch = 1;
  utt.onstart  = () => $('ttsBtn').classList.add('speaking');
  utt.onend    = () => $('ttsBtn').classList.remove('speaking');
  utt.onerror  = () => $('ttsBtn').classList.remove('speaking');
  window.speechSynthesis.speak(utt);
  speakingUtterance = utt;
});

// ─── Theme Toggle ─────────────────────────────────────────────────────────────
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeIcon.innerHTML = theme === 'dark'
    ? '<path d="M21 12.79A9 9 0 1111.21 3 7 7 0 0021 12.79z"/>'
    : '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>';
  localStorage.setItem('sv_theme', theme);
}

themeToggle.addEventListener('click', () => {
  const curr = document.documentElement.dataset.theme || 'dark';
  applyTheme(curr === 'dark' ? 'light' : 'dark');
});

// ─── ASL Reference Letters ────────────────────────────────────────────────────
function buildASLBar() {
  const container = $('aslLetters');
  const hints = { A:'fist',B:'flat',C:'curve',D:'index',E:'curl',F:'three',G:'point',H:'two',
    I:'pinky',J:'curve',K:'two-up',L:'L-shape',M:'tuck',N:'tuck2',O:'circle',P:'point-dn',
    Q:'hang',R:'cross',S:'fist2',T:'thumb',U:'two-up',V:'peace',W:'three-up',X:'hook',Y:'hang2',Z:'trace' };
  'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').forEach(ch => {
    const card = document.createElement('div');
    card.className = 'asl-letter-card';
    card.dataset.letter = ch;
    card.innerHTML = `<span class="asl-char">${ch}</span><span class="asl-hint">${hints[ch] || ''}</span>`;
    card.addEventListener('click', () => {
      document.querySelectorAll('.asl-letter-card').forEach(c => c.classList.remove('active'));
      card.classList.add('active');
      // Manually add this letter to sentence
      updateSentence('add', ch);
      showToast(`Added: ${ch}`);
    });
    container.appendChild(card);
  });
}

// ─── Highlight active ASL letter when detected ────────────────────────────────
function highlightASLCard(letter) {
  document.querySelectorAll('.asl-letter-card').forEach(c => c.classList.remove('active'));
  if (letter) {
    const card = document.querySelector(`.asl-letter-card[data-letter="${letter}"]`);
    if (card) card.classList.add('active');
  }
}

// Update polling to also highlight ASL card
const _origPoll = pollPrediction;
async function pollPrediction() {
  try {
    const data = await api('/get_prediction');
    updateGestureUI(data);
    if (data.letter) highlightASLCard(data.letter);
  } catch {}
}

// ─── Toggle reference bar ─────────────────────────────────────────────────────
$('toggleRefBtn').addEventListener('click', () => {
  const bar = $('aslLetters');
  refBarVisible = !refBarVisible;
  bar.style.display = refBarVisible ? '' : 'none';
  $('toggleRefBtn').textContent = refBarVisible ? 'Hide' : 'Show';
});

// ─── Export conversation ──────────────────────────────────────────────────────
$('exportBtn').addEventListener('click', () => {
  const bubbles = chatMessages.querySelectorAll('.chat-bubble');
  if (!bubbles.length) { showToast('No conversation to export', 'error'); return; }

  let text = 'SignVision — AI Conversation Export\n';
  text += '='.repeat(40) + '\n\n';
  chatMessages.querySelectorAll('[class^="bubble-label"]').forEach((lbl, i) => {
    const bubble = chatMessages.querySelectorAll('.chat-bubble')[i];
    if (bubble) text += `[${lbl.textContent}]\n${bubble.textContent}\n\n`;
  });

  const blob = new Blob([text], { type: 'text/plain' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = 'signvision_conversation.txt';
  a.click(); URL.revokeObjectURL(url);
  showToast('💾 Conversation exported!', 'success');
});

// ─── Modal Controls ───────────────────────────────────────────────────────────
if (viewASLBtn && closeModalBtn && aslModal) {
  viewASLBtn.addEventListener('click', () => aslModal.classList.remove('hidden'));
  closeModalBtn.addEventListener('click', () => aslModal.classList.add('hidden'));
  aslModal.addEventListener('click', (e) => {
    if (e.target === aslModal) aslModal.classList.add('hidden');
  });
}

// ─── Keyboard Shortcuts ───────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

  if (e.code === 'Space' && !e.shiftKey) {
    e.preventDefault();
    updateSentence('space');
  } else if (e.code === 'Backspace') {
    e.preventDefault();
    updateSentence('backspace');
  } else if (e.code === 'Enter') {
    e.preventDefault();
    submitToAI();
  } else if (e.code === 'Escape') {
    window.speechSynthesis.cancel();
  } else if (e.key.length === 1 && e.key.match(/[A-Za-z]/)) {
    // Manual letter typing
    updateSentence('add', e.key.toUpperCase());
  }
});

// ─── Camera button controls ───────────────────────────────────────────────────
const cameraControls = document.querySelector('.camera-controls');
if (cameraControls) {
  cameraControls.querySelectorAll('.btn').forEach(btn => btn.setAttribute('id', btn.id || ''));
}

// ─── Initialise ───────────────────────────────────────────────────────────────
(function init() {
  // Apply saved theme
  const savedTheme = localStorage.getItem('sv_theme') || 'dark';
  applyTheme(savedTheme);

  // Build ASL bar
  buildASLBar();

  // Health check
  checkHealth();
  setInterval(checkHealth, 15000);

  // Keyboard hint tooltip
  showToast('⌨ Tip: Spacebar = space, ← = backspace, Enter = submit', 'info', 4000);
})();
