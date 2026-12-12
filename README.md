# 🚀 PREPMentor AI – AI-Powered Interview Preparation & Evaluation Platform

> **PREPMentor AI** is an AI-powered interview preparation platform that conducts intelligent mock interviews, analyzes facial expressions, eye contact, confidence, and communication skills using Computer Vision and Generative AI, and provides personalized interview feedback in real time.

---

## 📌 Overview

PREPMentor AI is designed to help students, fresh graduates, and professionals prepare for technical and HR interviews through an interactive AI-powered mock interview experience.

The platform combines **Computer Vision**, **MediaPipe Face Mesh**, **OpenCV**, and **Anthropic Claude AI** to evaluate both verbal and non-verbal communication during an interview.

Unlike traditional interview preparation platforms, PREPMentor AI continuously monitors eye contact, facial movements, confidence level, and user responses to generate detailed performance insights and constructive feedback.

The application aims to improve interview readiness by helping users identify strengths, weaknesses, and areas for improvement in a realistic interview environment.

---

## ✨ Features

- 🤖 AI-powered mock interview sessions
- 💬 Dynamic HR and Technical interview questions
- 👀 Real-time eye contact detection
- 😊 Facial landmark tracking using MediaPipe Face Mesh
- 📷 Live webcam integration
- 📊 Confidence level analysis
- 🧠 AI-generated answer evaluation using Claude AI
- 📈 Performance scoring and feedback
- ⚡ Fast and lightweight Flask backend
- 🎯 User-friendly interface
- 🔍 Real-time facial behavior monitoring
- 📑 Personalized interview improvement suggestions

---

## 🛠 Tech Stack

### Frontend

- HTML5
- CSS3
- JavaScript

### Backend

- Python
- Flask

### Computer Vision

- OpenCV
- MediaPipe Face Mesh

### Artificial Intelligence

- Anthropic Claude AI

### Libraries

- NumPy
- Flask-CORS
- Python-dotenv

---

## 📂 Project Structure

```text
PREPMentor-AI/
│
├── app.py
├── requirements.txt
├── .env
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   ├── js/
│   └── images/
├── README.md
└── venv/
```

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/PREPMentor-AI.git
```

```bash
cd PREPMentor-AI
```

---

### 2️⃣ Create a Virtual Environment

#### Windows

```bash
python -m venv venv
```

Activate it

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Configure Environment Variables

Create a `.env` file in the project root directory.

```env
ANTHROPIC_API_KEY=your_api_key_here
```

---

### 5️⃣ Run the Application

```bash
python app.py
```

The application will be available at:

```
http://127.0.0.1:5000
```

---

## 📷 How It Works

1. User starts a mock interview session.
2. The webcam captures real-time facial movements.
3. MediaPipe Face Mesh detects facial landmarks.
4. Eye contact and confidence are analyzed continuously.
5. The AI interviewer asks HR or technical interview questions.
6. Claude AI evaluates the user's responses.
7. The platform combines verbal and non-verbal analysis.
8. A detailed performance report with suggestions is generated.

---

## 🧠 AI Capabilities

PREPMentor AI analyzes multiple aspects of interview performance, including:

- Eye Contact Analysis
- Facial Expression Monitoring
- Confidence Detection
- Communication Quality Assessment
- Technical Answer Evaluation
- Behavioral Question Evaluation
- Personalized AI Feedback
- Overall Interview Performance Scoring

---

## 📊 Performance Metrics

The platform evaluates users based on the following metrics:

- 👀 Eye Contact Score
- 🎯 Confidence Score
- 💬 Communication Effectiveness
- 🤖 AI Answer Evaluation Score
- 😊 Facial Expression Consistency
- 📈 Overall Performance Score
- ⭐ Interview Readiness Rating
- 📋 Personalized Improvement Suggestions
