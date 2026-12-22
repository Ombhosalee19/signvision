/**
 * SignVision — Frontend Application Logic (v2 - Professional UI)
 * Features: Gesture polling, sentence builder, AI chat, TTS,
 *           keyboard shortcuts, suggestions, theme toggle, export
 */

'use strict';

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
const holdStatus        = $('holdStatus');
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
const customGesturesSection = $('customGesturesSection');
const customGesturesGrid    = $('customGesturesGrid');

// ─── State ────────────────────────────────────────────────────────────────────
let pollInterval       = null;
let cameraRunning      = false;
let lastLetter         = '';
let suggTimeout        = null;
let lastAIResponse     = '';
let speakingUtterance  = null;
let refBarVisible      = true;
let voiceSearchActive  = false;
let lastImageWord      = '';

const RING_CIRCUMFERENCE = 2 * Math.PI * 42; // 263.9

// ─── Utility: Toast notifications ────────────────────────────────────────────
function showToast(msg, type = 'info', duration = 2800) {
  const colors = {
    info: 'bg-surface-container-high text-on-surface-variant border-primary/20',
    success: 'bg-emerald-900/80 text-emerald-200 border-emerald-500/30',
    error: 'bg-red-900/80 text-red-200 border-red-500/30'
  };
  const toast = document.createElement('div');
  toast.className = `toast px-4 py-3 rounded-xl ghost-border text-xs font-semibold ${colors[type] || colors.info}`;
  toast.textContent = msg;
  toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(20px)';
    toast.style.transition = 'all 0.3s';
    setTimeout(() => toast.remove(), 300);
  }, duration);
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
      statusDot.className = 'w-2 h-2 rounded-full ' + (data.camera_active ? 'bg-emerald-500 animate-pulse' : 'bg-emerald-500');
      statusLabel.textContent = data.camera_active ? 'Live' : 'Ready';
      if (!data.model_loaded) showToast('No model found. Run ml/create_demo_model.py', 'error', 6000);
    }
  } catch {
    statusDot.className = 'w-2 h-2 bg-red-500 rounded-full';
    statusLabel.textContent = 'Offline';
  }
}

// ─── Camera Controls ──────────────────────────────────────────────────────────
startCamBtn.addEventListener('click', async () => {
  try {
    const data = await api('/start_camera', 'POST');
    if (data.status === 'started' || data.status === 'already_running') {
      activateCamera();
    } else if (data.status === 'error') {
      showToast(data.message || 'Could not start camera', 'error');
    }
  } catch (err) { 
    showToast('Could not reach server to start camera', 'error'); 
  }
});

stopCamBtn.addEventListener('click', async () => {
  await api('/stop_camera', 'POST');
  deactivateCamera();
});

function activateCamera() {
  videoFeed.src = '/video_feed';
  videoFeed.classList.remove('hidden');
  cameraPlaceholder.classList.add('hidden');
  camOverlayInfo.classList.remove('hidden');
  camOverlayInfo.classList.add('flex');
  startCamBtn.disabled = true;
  startCamBtn.classList.add('opacity-50', 'pointer-events-none');
  stopCamBtn.disabled = false;
  stopCamBtn.classList.remove('opacity-50');
  cameraRunning = true;
  statusDot.className = 'w-2 h-2 bg-emerald-500 rounded-full animate-pulse';
  statusLabel.textContent = 'Live';
  startPolling();
  showToast('Camera started — show your hand signs!', 'success');
}

function deactivateCamera() {
  videoFeed.src = '';
  videoFeed.classList.add('hidden');
  cameraPlaceholder.classList.remove('hidden');
  camOverlayInfo.classList.add('hidden');
  camOverlayInfo.classList.remove('flex');
  startCamBtn.disabled = false;
  startCamBtn.classList.remove('opacity-50', 'pointer-events-none');
  stopCamBtn.disabled = true;
  stopCamBtn.classList.add('opacity-50');
  cameraRunning = false;
  statusLabel.textContent = 'Stopped';
  statusDot.className = 'w-2 h-2 bg-gray-500 rounded-full';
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
    if (data.letter) highlightASLCard(data.letter);

    // Only add letter to sentence when backend confirms via hold-to-confirm
    if (data.confirmed_letter) {
      updateSentence('add', data.confirmed_letter);
      showToast(`Confirmed: ${data.confirmed_letter}`, 'success', 1500);
    }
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
  else confRing.style.stroke = '#c0c1ff';

  // Hold bar
  holdBar.style.width = (hold_pct * 100) + '%';
  if (holdStatus) {
    if (hold_pct >= 1) holdStatus.textContent = 'Confirmed!';
    else if (hold_pct > 0) holdStatus.textContent = Math.round(hold_pct * 100) + '%';
    else holdStatus.textContent = 'Waiting';
  }

  // Letter display — shows what's currently detected (preview only, NOT added to sentence)
  if (letter) {
    detectedBadge.textContent = letter;
    letterMain.textContent = letter;
    
    // Scale font size dynamically to prevent text overflow
    letterMain.classList.remove('text-7xl', 'text-5xl', 'text-3xl');
    if (letter.length > 2) {
      letterMain.classList.add('text-3xl');
    } else if (letter.length === 2) {
      letterMain.classList.add('text-5xl');
    } else {
      letterMain.classList.add('text-7xl');
    }

    if (letter !== lastLetter) {
      lastLetter = letter;
      if (letterGlow) letterGlow.style.opacity = '1';
      letterMain.style.transform = 'scale(1.1)';
      setTimeout(() => {
        letterMain.style.transform = 'scale(1)';
        if (letterGlow) letterGlow.style.opacity = '0';
      }, 350);
    }
  } else {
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
  if (holdStatus) holdStatus.textContent = 'Waiting';
}

// ─── Sentence Builder ─────────────────────────────────────────────────────────
async function updateSentence(action, letter = '') {
  const data = await api('/update_sentence', 'POST', { action, letter });
  renderSentence(data.sentence, data.word);
  fetchSuggestions(data.word);
  
  if (action === 'add' && letter) {
    speak(letter);
  } else if (action === 'space' && data.words && data.words.length > 0) {
    const completedWord = data.words[data.words.length - 1];
    speak(completedWord);
  }
}

function renderSentence(sentence, word) {
  currentWord.textContent = word || '_';
  if (!sentence) {
    sentenceDisplay.innerHTML = '<span class="text-on-surface-variant/30 text-lg">Your sentence will appear here...</span>';
  } else {
    sentenceDisplay.textContent = sentence;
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
    `<button class="px-4 py-2 bg-surface-container-high rounded-full ghost-border text-xs font-semibold text-on-surface-variant hover:border-primary/40 transition-all" data-word="${w}">${w}</button>`
  ).join('');
  suggestionsRow.querySelectorAll('button').forEach(chip => {
    chip.addEventListener('click', () => applySuggestion(chip.dataset.word));
  });
}

async function applySuggestion(word) {
  await api('/update_sentence', 'POST', { action: 'clear' });
  for (const ch of word) await api('/update_sentence', 'POST', { action: 'add', letter: ch });
  await updateSentence('space');
  showToast(`Added: ${word}`, 'success');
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

$('spaceBtn').addEventListener('click', async () => {
  const data = await api('/update_sentence', 'POST', { action: 'space' });
  renderSentence(data.sentence, data.word);
  fetchSuggestions(data.word);
});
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
  showToast('Autocorrected!', 'success');
});

// ─── Submit to AI ─────────────────────────────────────────────────────────────
$('submitBtn').addEventListener('click', submitToAI);

async function submitToAI() {
  const sentence = sentenceDisplay.textContent.replace('Your sentence will appear here...', '').trim();
  if (!sentence) { showToast('Build a sentence first!', 'error'); return; }

  showToast('Sending message...', 'success', 1800);

  // Clear welcome
  const welcome = $('chatWelcome');
  if (welcome) welcome.remove();

  appendBubble('user', sentence);
  typingIndicator.classList.remove('hidden');
  typingIndicator.classList.add('flex');
  chatMessages.scrollTop = chatMessages.scrollHeight;

  $('submitBtn').disabled = true;
  $('submitBtn').classList.add('opacity-50');

  try {
    const data = await api('/ai_response', 'POST', { message: sentence });
    typingIndicator.classList.add('hidden');
    typingIndicator.classList.remove('flex');

    if (data.response) {
      appendBubble('ai', data.response);
      lastAIResponse = data.response;
      speak(data.response);
    } else if (data.error) {
      appendBubble('ai', `Error: ${data.error}`);
    }
  } catch (e) {
    typingIndicator.classList.add('hidden');
    typingIndicator.classList.remove('flex');
    appendBubble('ai', 'Connection error. Is the server running?');
  }

  $('submitBtn').disabled = false;
  $('submitBtn').classList.remove('opacity-50');
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendBubble(role, text) {
  const wrap = document.createElement('div');
  const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  if (role === 'user') {
    wrap.className = 'flex flex-col items-end gap-2 ml-auto max-w-[85%]';
    wrap.innerHTML = `
      <div class="indigo-gradient p-4 rounded-2xl rounded-br-none shadow-lg shadow-primary/10">
        <p class="text-sm leading-relaxed text-on-primary">${escapeHtml(text)}</p>
      </div>
      <span class="text-[9px] font-bold text-primary/50 uppercase tracking-widest px-1">You (ASL) &bull; ${time}</span>
    `;
  } else {
    wrap.className = 'flex flex-col items-start gap-2 max-w-[85%]';
    wrap.innerHTML = `
      <div class="bg-surface-container-low p-4 rounded-2xl rounded-bl-none ghost-border">
        <p class="text-sm leading-relaxed text-on-surface-variant">${escapeHtml(text)}</p>
      </div>
      <span class="text-[9px] font-bold text-on-surface-variant/30 uppercase tracking-widest px-1">SignVision AI &bull; ${time}</span>
    `;
  }

  chatMessages.appendChild(wrap);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

// ─── Clear chat ───────────────────────────────────────────────────────────────
$('clearChatBtn').addEventListener('click', async () => {
  await api('/clear_history', 'POST');
  chatMessages.innerHTML = `
    <div class="flex flex-col items-start gap-2 max-w-[85%]" id="chatWelcome">
      <div class="bg-surface-container-low p-4 rounded-2xl rounded-bl-none ghost-border">
        <p class="text-sm leading-relaxed text-on-surface-variant">
          Hello! I'm <strong class="text-primary">SignVision AI</strong>. Sign your message, build your sentence, then press <strong>Submit &amp; Ask AI</strong> to chat with me.
        </p>
      </div>
      <span class="text-[9px] font-bold text-on-surface-variant/30 uppercase tracking-widest px-1">SignVision AI</span>
    </div>`;
  lastAIResponse = '';
  showToast('Chat cleared');
});

// ─── Text-to-Speech ───────────────────────────────────────────────────────────
function speak(text) {
  if (!window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1.0;
  utterance.pitch = 1.0;
  window.speechSynthesis.speak(utterance);
}

// ─── Feature 2: Emergency Quick Phrases ───────────────────────────────────────
const QUICK_PHRASES = [
  { emoji: '🆘', text: 'I need help', color: 'red' },
  { emoji: '🏥', text: 'Call a doctor', color: 'red' },
  { emoji: '🔇', text: 'I am Deaf', color: 'blue' },
  { emoji: '✍️', text: 'Please write it down', color: 'blue' },
  { emoji: '📍', text: 'Where is the bathroom?', color: 'gray' },
  { emoji: '🙏', text: 'Thank you', color: 'gray' },
  { emoji: '❌', text: 'No, I do not understand', color: 'orange' },
  { emoji: '✅', text: 'Yes, I understand', color: 'green' },
  { emoji: '📞', text: 'Please call someone for me', color: 'orange' },
  { emoji: '⚠️', text: 'This is an emergency', color: 'red' },
  { emoji: '😷', text: 'I am in pain', color: 'red' },
  { emoji: '🏠', text: 'I want to go home', color: 'gray' },
];

function sendQuickPhrase(phraseText) {
  showToast(`Selected phrase: "${phraseText}"`, 'success', 1800);

  // Also add it to chat as a user message
  const welcome = $('chatWelcome');
  if (welcome) welcome.remove();
  appendBubble('user', `⚡ ${phraseText}`);
  chatMessages.scrollTop = chatMessages.scrollHeight;

  // Close modal
  $('quickPhrasesModal').style.display = 'none';

  // Send to AI for a reply
  api('/ai_response', 'POST', { message: phraseText }).then(data => {
    if (data.response) {
      appendBubble('ai', data.response);
      lastAIResponse = data.response;
      speak(data.response);
    }
  }).catch(() => {});
}

function buildQuickPhrases() {
  const grid = $('quickPhrasesGrid');
  if (!grid) return;
  const colorMap = {
    red: 'border-red-500/40 hover:bg-red-900/20 text-red-300',
    blue: 'border-blue-500/40 hover:bg-blue-900/20 text-blue-300',
    green: 'border-emerald-500/40 hover:bg-emerald-900/20 text-emerald-300',
    orange: 'border-orange-500/40 hover:bg-orange-900/20 text-orange-300',
    gray: 'border-outline-variant/30 hover:bg-surface-container-high text-on-surface-variant',
  };
  grid.innerHTML = QUICK_PHRASES.map(p => `
    <button onclick="sendQuickPhrase('${p.text.replace(/'/g, "&apos;")}')"
      class="flex items-center gap-3 p-3 rounded-xl border bg-surface-container-low transition-all active:scale-95 text-left ${colorMap[p.color]}">
      <span class="text-2xl">${p.emoji}</span>
      <span class="text-sm font-semibold leading-snug">${p.text}</span>
    </button>
  `).join('');
}

// Image search and voice search features removed

// ─── Theme Toggle ─────────────────────────────────────────────────────────────
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  if (theme === 'light') {
    document.documentElement.classList.remove('dark');
  } else {
    document.documentElement.classList.add('dark');
  }
  themeIcon.textContent = theme === 'dark' ? 'dark_mode' : 'light_mode';
  localStorage.setItem('sv_theme', theme);
}

themeToggle.addEventListener('click', () => {
  const curr = document.documentElement.dataset.theme || 'dark';
  applyTheme(curr === 'dark' ? 'light' : 'dark');
});

// ─── ASL Reference Letters & Words ────────────────────────────────────────────
function buildASLBar() {
  const container = $('aslLetters');
  'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').forEach(ch => {
    const btn = document.createElement('button');
    btn.className = 'w-8 h-8 flex items-center justify-center rounded-md bg-surface-container ghost-border text-on-surface-variant/60 text-xs font-bold hover:border-primary/40 hover:text-primary transition-all';
    btn.dataset.letter = ch;
    btn.textContent = ch;
    btn.addEventListener('click', () => {
      // Highlight in letters
      container.querySelectorAll('button').forEach(b => {
        b.classList.remove('bg-surface-container-high', 'border-primary/30', 'text-primary');
      });
      // Clear highlights in words
      const wordsContainer = $('aslWords');
      if (wordsContainer) {
        wordsContainer.querySelectorAll('button').forEach(b => {
          b.classList.remove('bg-surface-container-high', 'border-primary/30', 'text-primary');
        });
      }
      btn.classList.add('bg-surface-container-high', 'border-primary/30', 'text-primary');
      // Add letter
      updateSentence('add', ch);
      showToast(`Added: ${ch}`, 'success', 1200);
    });
    container.appendChild(btn);
  });
}

function buildASLWordsBar() {
  const container = $('aslWords');
  if (!container) return;
  ['OK', 'WAIT', 'NO'].forEach(word => {
    const btn = document.createElement('button');
    btn.className = 'px-3 h-8 flex items-center justify-center rounded-md bg-surface-container ghost-border text-on-surface-variant/60 text-xs font-bold hover:border-primary/40 hover:text-primary transition-all whitespace-nowrap';
    btn.dataset.word = word;
    btn.textContent = word;
    btn.addEventListener('click', async () => {
      // Highlight this word button
      container.querySelectorAll('button').forEach(b => {
        b.classList.remove('bg-surface-container-high', 'border-primary/30', 'text-primary');
      });
      // Clear highlights in letters
      const letterContainer = $('aslLetters');
      if (letterContainer) {
        letterContainer.querySelectorAll('button').forEach(b => {
          b.classList.remove('bg-surface-container-high', 'border-primary/30', 'text-primary');
        });
      }
      btn.classList.add('bg-surface-container-high', 'border-primary/30', 'text-primary');

      // Add the word to the sentence
      const currentWordText = $('currentWord').textContent.trim();
      if (currentWordText !== '_' && currentWordText !== '') {
        await updateSentence('space');
      }
      for (const ch of word) {
        await api('/update_sentence', 'POST', { action: 'add', letter: ch });
      }
      await updateSentence('space');
    });
    container.appendChild(btn);
  });
}

// ─── Highlight active ASL card when detected ─────────────────────────────────
function highlightASLCard(value) {
  // Clear highlights in letters
  const lettersContainer = $('aslLetters');
  lettersContainer.querySelectorAll('button').forEach(b => {
    b.classList.remove('bg-surface-container-high', 'border-primary/30', 'text-primary');
  });
  
  // Clear highlights in words
  const wordsContainer = $('aslWords');
  if (wordsContainer) {
    wordsContainer.querySelectorAll('button').forEach(b => {
      b.classList.remove('bg-surface-container-high', 'border-primary/30', 'text-primary');
    });
  }

  if (!value) return;

  if (value.length === 1) {
    // It's a letter
    const btn = lettersContainer.querySelector(`button[data-letter="${value}"]`);
    if (btn) btn.classList.add('bg-surface-container-high', 'border-primary/30', 'text-primary');
  } else if (wordsContainer) {
    // It's a word
    const btn = wordsContainer.querySelector(`button[data-word="${value}"]`);
    if (btn) btn.classList.add('bg-surface-container-high', 'border-primary/30', 'text-primary');
  }
}

// ─── Toggle reference bar ─────────────────────────────────────────────────────
$('toggleRefBtn').addEventListener('click', () => {
  const barContents = $('refBarContents');
  refBarVisible = !refBarVisible;
  barContents.style.display = refBarVisible ? '' : 'none';
  $('toggleRefBtn').textContent = refBarVisible ? 'Hide' : 'Show';
});

// ─── Export conversation ──────────────────────────────────────────────────────
$('exportBtn').addEventListener('click', () => {
  const bubbles = chatMessages.querySelectorAll('p');
  if (bubbles.length <= 1) { showToast('No conversation to export', 'error'); return; }

  let text = 'SignVision — AI Conversation Export\n';
  text += '='.repeat(40) + '\n\n';
  chatMessages.querySelectorAll('.flex.flex-col').forEach(msg => {
    const label = msg.querySelector('span:last-child');
    const bubble = msg.querySelector('p');
    if (label && bubble) text += `[${label.textContent}]\n${bubble.textContent}\n\n`;
  });

  const blob = new Blob([text], { type: 'text/plain' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = 'signvision_conversation.txt';
  a.click(); URL.revokeObjectURL(url);
  showToast('Conversation exported!', 'success');
});

// ─── Modal Controls ───────────────────────────────────────────────────────────
if (viewASLBtn && closeModalBtn && aslModal) {
  viewASLBtn.addEventListener('click', async () => {
    aslModal.style.display = 'flex';
    
    // Refresh the custom gestures grid dynamically
    if (customGesturesSection && customGesturesGrid) {
      try {
        const data = await api('/custom_gestures_list');
        if (data && data.customs && data.customs.length > 0) {
          customGesturesGrid.innerHTML = '';
          data.customs.forEach(letter => {
            const card = document.createElement('div');
            card.className = 'text-center font-bold border border-outline-variant/20 rounded-xl p-3 bg-surface-container-high hover:border-primary/40 transition-all duration-300';
            
            const title = document.createElement('p');
            title.className = 'text-primary text-base font-extrabold mb-2';
            title.textContent = `Letter ${letter}`;
            
            const img = document.createElement('img');
            img.className = 'w-full aspect-square object-cover rounded-lg border border-outline-variant/10 shadow-md';
            img.src = `/custom_gesture_image/${letter}?t=${Date.now()}`;
            img.alt = `Custom ASL ${letter}`;
            
            card.appendChild(title);
            card.appendChild(img);
            customGesturesGrid.appendChild(card);
          });
          customGesturesSection.style.display = 'block';
        } else {
          customGesturesSection.style.display = 'none';
        }
      } catch (err) {
        console.error('Error fetching custom gestures:', err);
        customGesturesSection.style.display = 'none';
      }
    }
  });
  closeModalBtn.addEventListener('click', () => {
    aslModal.style.display = 'none';
  });
  aslModal.addEventListener('click', (e) => {
    if (e.target === aslModal) {
      aslModal.style.display = 'none';
    }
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

// ─── Initialise ───────────────────────────────────────────────────────────────
(function init() {
  // Apply saved theme
  const savedTheme = localStorage.getItem('sv_theme') || 'dark';
  applyTheme(savedTheme);

  // Build ASL bar
  buildASLBar();
  buildASLWordsBar();

  // Build quick phrases
  buildQuickPhrases();

  // Health check
  checkHealth();
  setInterval(checkHealth, 15000);

  // Keyboard shortcut hints
  showToast('Tip: Spacebar = space, Backspace = delete, Enter = submit', 'info', 4000);
})();
