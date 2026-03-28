# SignVision 🤟
### AI-Powered ASL (American Sign Language) Translator

> Real-time gesture recognition → sentence builder → DeepSeek AI conversation  
> Built with Flask · MediaPipe · KNN · TextBlob · DeepSeek via OpenRouter

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 Live Webcam Feed | MJPEG stream with MediaPipe hand landmark overlay |
| 🤖 KNN Gesture Model | 26-letter ASL alphabet classification |
| ⏱ Hold-to-Confirm | Anti-jitter: hold sign for 1.5s to confirm letter |
| 📊 Confidence Ring | Animated SVG ring shows model confidence live |
| 🔤 Sentence Builder | Build words letter-by-letter with Space/Backspace |
| ✦ Autocorrect | TextBlob NLP correction on assembled sentence |
| 💡 Word Suggestions | Auto-complete chips from partial words |
| 🧠 DeepSeek AI | Contextual AI responses via OpenRouter API |
| 🔊 Text-to-Speech | Web Speech API reads AI responses aloud |
| 🌙 Dark / Light Theme | Glassmorphism UI with localStorage persistence |
| ⌨ Keyboard Shortcuts | Space, Backspace, Enter, A-Z all work natively |
| 📤 Export Chat | Download full conversation as .txt |
| 📖 ASL Reference Bar | A-Z visual hints panel with one-click letter add |

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate demo model (instant, no dataset needed)
```bash
python ml/create_demo_model.py
```

### 3. Download TextBlob corpora (for autocorrect)
```bash
python -m textblob.download_corpora
```

### 4. Set API key (optional, enables real AI)
Edit `.env`:
```
OPENROUTER_API_KEY=your_key_here
```
Get a free key at → https://openrouter.ai

### 5. Run
```bash
python app.py
```
Open → **http://127.0.0.1:5000**

---

## 🎯 Train with Real Data (Production Accuracy)

1. Use the included `python ml/capture_data.py` script to generate a fully custom dataset for your hands!
2. Run:
```bash
python ml/train_model.py
```

> **Note:** For privacy, the custom dataset of 5,000+ hand images is uploaded as a password-protected zip file (`custom_dataset_secure.zip`). To get the password to extract this dataset yourself, please send an email request to: **ombhosale2111@gmail.com**

---

## ⌨ Keyboard Shortcuts

| Key | Action |
|---|---|
| `A-Z` | Manually type letters |
| `Spacebar` | Add space between words |
| `Backspace` | Delete last letter |
| `Enter` | Submit sentence to AI |
| `Escape` | Stop speech playback |

---

## 🗂 Project Structure

```
signvision/
├── app.py                  # Flask backend (all endpoints)
├── requirements.txt
├── .env                    # API key (edit this)
├── ml/
│   ├── asl_model.pkl       # KNN model (generated)
│   ├── create_demo_model.py
│   └── train_model.py      # Real data training
├── templates/
│   └── index.html          # Premium single-page UI
└── static/
    ├── css/style.css       # Glassmorphism dark theme
    └── js/app.js           # Frontend logic
```

---

## 👥 Team

Om Bhosale · Abhinav Surpurkar · Kshitij Gambhir · Nitin Mali

---

## 📄 License

MIT — Free for academic and personal use.
