# 🎤 PrepMentor — AI-Powered Mock Interview Coach

A fully working Flask + ML web app for interview preparation.  
Uses **real camera**, **live speech transcription**, and **Claude AI** for instant feedback.

---

## 🧠 ML / AI Stack (all free, no paid APIs except Anthropic free tier)

| Feature                       | Technology                                |
| ----------------------------- | ----------------------------------------- |
| Face detection & eye tracking | **MediaPipe Face Mesh** (Google, free)    |
| Eye contact score             | Iris landmark deviation (MediaPipe)       |
| Head pose / confidence        | Facial geometry (MediaPipe)               |
| Speech-to-text                | **Web Speech API** (browser-native, free) |
| Filler word detection         | NLTK-style regex matching                 |
| Keyword analysis              | Custom NLP scoring                        |
| STAR method detection         | Pattern matching on transcript            |
| AI feedback generation        | **Anthropic Claude API** (free tier)      |

---

## 🚀 Quick Start

```bash
# 1. Setup (first time only)
bash setup.sh

# 2. Set API key
export ANTHROPIC_API_KEY='sk-ant-your-key-here'

# 3. Run
source venv/bin/activate
python app.py

# 4. Open browser
# → http://localhost:5000
```

---

## 📁 Project Structure

```
interview_mentor/
├── app.py              # Flask backend + ML analysis
├── templates/
│   └── index.html      # Full frontend (single file)
├── requirements.txt    # Python dependencies
├── setup.sh            # One-click setup script
└── README.md           # This file
```

---

## 🎯 Features

### Category Selection

- **Soft Skills** — Behavioral STAR-method questions (conflict, leadership, adaptability)
- **Software Engineering** — DS&A, system design, CS fundamentals

### Live Session

- 📷 Real-time camera feed with facial analysis (0.5s intervals)
- 👁 Eye contact score (0–100%) via iris tracking
- 💪 Confidence proxy from face size & position
- 🎤 Live speech transcription (Web Speech API)
- 🔴 Filler words highlighted in transcript in real-time
- 📊 Vocabulary richness gauge (updates live)
- 💡 Live tips based on posture & speech

### AI Feedback (after answering)

- Overall score (0–100) + grade (A–F)
- 3 strengths identified
- 2–3 specific improvements with example phrases
- STAR method coverage check
- Missing keyword detection
- Body language coaching
- Vocabulary stats

---

## 🔑 Getting a Free Anthropic API Key

1. Go to [console.anthropic.com](https://console.anthropic.com)
2. Sign up (free tier available)
3. Create an API key
4. Run: `export ANTHROPIC_API_KEY='sk-ant-...'`

> **Note:** If no API key is set, the app uses rule-based fallback feedback.  
> It still works — just less conversational.

---

## 🌐 Browser Requirements

- **Chrome or Edge** required for Web Speech API
- Allow camera & microphone permissions when prompted
- Works on laptop/desktop (webcam needed)
