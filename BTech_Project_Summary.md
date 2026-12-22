# SignVision: B.Tech Project Summary

This document outlines the core aspects of the SignVision project, formatted specifically to answer common project evaluation and viva questions.

## 1. Why is our project needed? (Problem Statement & Motivation)
Communication between the Deaf/Hard-of-Hearing (DHH) community and the hearing world often faces significant barriers. 
* **The Gap:** Professional human interpreters are expensive and not always available. Most hearing individuals do not know American Sign Language (ASL).
* **The Solution:** SignVision bridges this gap by providing an instant, accessible, and free tool that translates ASL hand gestures into text and spoken words in real-time. 
* **The Innovation:** Unlike basic translation tools, SignVision builds complete sentences, autocorrects spelling mistakes, and features a Generative AI chatbot (DeepSeek), allowing DHH individuals to have intelligent, two-way conversations using their native sign language.

## 2. Tech Stack: Frontend & Backend
Our project uses a modern, lightweight, and highly optimized tech stack.

### Frontend (Client-Side)
* **HTML5 / JavaScript (ES6+):** For asynchronous communication (AJAX/Fetch) with the backend, allowing real-time UI updates without reloading the page.
* **Tailwind CSS:** Used via CDN to create a "Kinetic Monolith" design featuring glassmorphism, responsive layouts, and dark mode themes.
* **Web APIs:** 
  * *MediaDevices API:* To capture the user's webcam feed.
  * *Web Speech API:* To convert the AI's text responses into synthetic spoken audio (Text-to-Speech).

### Backend (Server-Side)
* **Python 3.10+ & Flask:** Flask serves as the micro-framework bridging the Python Machine Learning logic with the web interface via RESTful API routes (`/get_prediction`, `/start_camera`, etc.).
* **OpenCV (cv2):** For capturing, mirroring, and processing the webcam frames, and streaming them as MJPEG to the frontend.
* **MediaPipe:** Google's industry-leading framework for real-time 3D hand tracking (extracting 21 landmarks per hand).
* **Scikit-learn:** For the K-Nearest Neighbors (KNN) classification model.
* **TextBlob:** For Natural Language Processing (NLP) to handle spell checking and autocorrection.
* **OpenRouter / DeepSeek AI:** For handling the Generative AI conversational logic.

## 3. How the Data is Trained (ML Pipeline)
We did not use a generic black-box model. We built a custom Machine Learning pipeline tailored for high-accuracy ASL detection.

1. **Custom Dataset Collection:** We built a script (`capture_data.py`) to capture over 5,200 images of hand gestures (A-Z) directly from the webcam, ensuring the model is calibrated for real-world lighting and angles.
2. **Feature Extraction:** Instead of passing raw, heavy images into a neural network, we use MediaPipe to extract 21 hand landmarks. We mathematically process these points into a **67-element rich feature vector** consisting of:
   * 42 Normalized X/Y coordinates
   * 15 Inter-finger angles
   * 10 Key pairwise distances
3. **Data Augmentation:** To make the model robust against different camera distances and slight variations, we generated synthetic copies of the data by applying Gaussian noise and scaling jitter.
4. **Model Comparison & 5-Fold Cross Validation:** We tested multiple classifiers (KNN, SVM, Random Forest). KNN (K=5) provided the best balance of speed and accuracy (near 100% on the test set).
5. **Real-time Smoothing:** In production, we use a rolling frame buffer (averaging predictions over the last 10 frames) and a "Hold-to-Confirm" logic (requiring the user to hold a sign for 15 frames) to prevent jitter and false positives.

## 4. What we can add in the future (Future Scope)
While SignVision is a fully functional prototype, it has immense potential for future expansion:

* **Dynamic Word Gestures:** Currently, the model detects static alphabet letters (fingerspelling). Future versions can use LSTM (Long Short-Term Memory) Recurrent Neural Networks to track motion over time, allowing the detection of dynamic signs (like "Hello", "Thank you", "Sorry").
* **Mobile Application (PWA/React Native):** Converting the web app into a progressive web app or a native mobile app so users can use their smartphone cameras on the go.
* **Multi-Language Support:** Expanding the NLP and TTS capabilities to support other sign languages (like Indian Sign Language - ISL) and spoken languages (Hindi, Spanish, etc.).
* **Two-Way Video Translation:** Allowing two users on different computers to join a room where User A signs (translated to text/audio for User B) and User B speaks (translated to animated 3D sign language avatars for User A).
* **Cloud Deployment:** Containerizing the app with Docker and deploying it to AWS or Heroku for global accessibility.
