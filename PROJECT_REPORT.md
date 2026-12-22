# SignVision Project Report

## Task: What problem are you addressing through 5W 1H model?

### What:
We have developed **SignVision**, an AI-powered American Sign Language (ASL) translation system. It detects hand gestures in real-time via a webcam, translates them into text, builds complete sentences, and facilitates two-way communication through an integrated AI chatbot and Text-to-Speech (TTS) engine.

### Why:
Communication between the Deaf/Hard-of-Hearing (DHH) community and the hearing world often faces significant barriers. SignVision addresses this by providing an instant, accessible tool that doesn't require an expensive human interpreter. It helps users communicate their needs, learn ASL faster with real-time feedback, and interact with modern AI models using their native sign language.

### Who:
- **Primary Users:** Deaf and Hard-of-Hearing individuals who use ASL as their primary language.
- **Secondary Users:** ASL students looking for a practice tool, and hearing individuals who want to communicate with DHH friends or colleagues.
- **Developers/Researchers:** Those interested in accessible human-computer interaction (HCI).

### Where:
The system is accessible via a modern web browser on any computer equipped with a webcam. While currently optimized for local desktop environments, its lightweight architecture allows for future deployment to cloud-hosting platforms for global access.

### When:
The application can be used anytime real-time translation is needed—whether for a simple conversation, practicing ASL alphabet fluency, or engaging in complex discussions with an AI assistant.

### How:
1. **Gesture Detection:** The user performs a sign in front of the webcam.
2. **Landmark Extraction:** MediaPipe extracts 21 key hand landmarks in 3D space.
3. **Classification:** A trained K-Nearest Neighbors (KNN) model analyzes the landmark patterns to predict the letter with high confidence.
4. **Sentence Building:** A "Hold-to-Confirm" logic automatically adds verified letters to a sentence buffer.
5. **Refinement:** The system uses TextBlob (Cosine Similarity/NLP) for autocorrect and word suggestions.
6. **Interaction:** The final sentence is sent to a DeepSeek AI via the OpenRouter API for an intelligent response, which is then read aloud using the Web Speech API (TTS).

---

## Data for your project

### Source
- **Primary:** A custom dataset of **5,200+ images** captured directly via the user’s webcam using our `ml/capture_data.py` utility. This ensures the model is perfectly calibrated to the user’s specific environment and hand anatomy.
- **Secondary:** Initial training and architecture testing were guided by the Kaggle ASL Alphabet dataset to establish the landmark normalization baseline.

---

## Type of data
The project primarily uses **Hand Landmark Data**. Rather than processing heavy raw video frames for AI inference, we convert images into a normalized 42-element vector (X, Y coordinates of 21 points). This makes the data lightweight, privacy-conscious, and extremely fast to process even on low-end hardware.

---

## Tools

### Tool name:
Python, Flask, MediaPipe, Scikit-learn, OpenCV, TextBlob, OpenRouter (DeepSeek), HTML5, CSS3, JavaScript (ES6+).

### Accessibility:
SignVision is built entirely on open-source libraries. MediaPipe and Scikit-learn provide professional-grade ML capabilities for free. The project is hosted on GitHub, making the codebase accessible for community contribution.

### Justification for tool:
- **Python:** The industry standard for AI and rapid backend development.
- **MediaPipe:** Chosen for its industry-leading speed in hand tracking, allowing real-time 30FPS processing on standard CPUs.
- **Scikit-learn (KNN):** Used for classification because it is lightweight and provides high accuracy for landmark-based patterns without the overhead of deep neural networks.
- **Flask:** Provides a robust yet simple micro-framework to bridge the Python AI logic with a premium web interface.
- **OpenRouter/DeepSeek:** Enables cutting-edge "LLM" capabilities to turn simple translated signs into meaningful, intelligent conversations.

---

## API
- **Internal API:** Flask routes (`/get_prediction`, `/update_sentence`) manage the communication between the frontend and the AI model.
- **External API:** OpenRouter API is utilized to connect the application to the DeepSeek AI model for generating conversational responses.
- **Web APIs:** Utilizes the Web Speech API for Text-to-Speech and the MediaDevices API for webcam access.

---

## Quick Demo
1. **Launch:** The user runs `python app.py` and opens the local URL.
2. **Sign:** The user signs the letter 'H' and holds it for 1.5 seconds.
3. **Auto-Save:** The "Confidence Ring" fills up, and 'H' is automatically saved to the sentence display.
4. **Autocomplete:** After signing 'H-E-L', the system suggests "HELLO" in a clickable chip.
5. **AI Chat:** The user submits "HELLO", and the SignVision AI responds with a friendly greeting, which is then played back via synthetic voice.

---

## Cost of Tool
- **Development:** $0 (All core libraries are open-source and free).
- **Inference:** Free (Runs locally on the user's hardware).
- **AI Processing:** Uses OpenRouter’s free tier or low-cost tokens for DeepSeek.

---

## Duration
The project was developed and refined over approximately **2 weeks**, covering the pipeline from initial landmark research to the final integration of the secure Git LFS dataset backup.

---

## Cost per user
**$0.** Since the model runs locally and utilizes free-tier APIs, there is no recurring cost for the end user.

---

## Accessibility to the end user

### Webpage:
Users access the full translator through a high-end, glassmorphism-style web interface compatible with Chrome, Edge, and Safari.

### App:
The responsive design allows the web app to function as a "PWA" (Progressive Web App) on tablet devices for portable use.

### Agentic environment:
SignVision operates as an intelligent communication agent. It doesn't just "detect"—it autocorrects, suggests words, remembers conversation history, and uses AI to provide a truly interactive experience rather than a basic static translator.
