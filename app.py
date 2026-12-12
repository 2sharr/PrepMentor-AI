from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import json
import re
import os
import anthropic
from dotenv import load_dotenv
from collections import deque
import time

load_dotenv()

app = Flask(__name__)

# ── MediaPipe Setup ────────────────────────────────────────────────────────
# ── MediaPipe Setup for 0.10.14 ────────────────────────────────────────
import mediapipe as mp
face_mesh = None

try:
    from mediapipe.python.solutions import face_mesh as mp_face_mesh
    
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    print("✅ MediaPipe Face Mesh ready (v0.10.14)!")
except Exception as e:
    print(f"❌ MediaPipe failed: {e}")

# Landmark indices
LEFT_IRIS   = [468, 469, 470, 471, 472]
RIGHT_IRIS  = [473, 474, 475, 476, 477]
NOSE_TIP    = 1
CHIN        = 152
LEFT_CHEEK  = 234
RIGHT_CHEEK = 454
L_EYE_INNER = 133
L_EYE_OUTER = 33
R_EYE_INNER = 362
R_EYE_OUTER = 263

# Smoothing
eye_contact_history = deque(maxlen=15)
confidence_history = deque(maxlen=15)

# ── Question Banks ─────────────────────────────────────────────────────────
QUESTIONS = {
    "soft_skills": [
        # {"q": "Tell me about a time you dealt with a difficult team member. How did you handle it?", "keywords": ["communication", "empathy", "conflict", "resolution", "compromise", "feedback", "listen"], "category": "Conflict Resolution"},
        {"q": "Describe a situation where you had to meet a very tight deadline.", "keywords": ["prioritize", "organize", "deadline", "pressure", "plan", "deliver", "time management"], "category": "Time Management"},
        # {"q": "Give an example of when you showed leadership without a formal title.", "keywords": ["initiative", "lead", "motivate", "guide", "responsibility", "team", "influence"], "category": "Leadership"},
        # {"q": "Tell me about a time you failed. What did you learn from it?", "keywords": ["mistake", "learn", "improve", "reflect", "growth", "adapt", "accountable"], "category": "Self-Awareness"},
        {"q": "Describe a time you had to adapt quickly to a major change.", "keywords": ["adapt", "flexible", "change", "adjust", "learn", "open-minded", "resilient"], "category": "Adaptability"},
        # {"q": "Tell me about a time you went above and beyond what was expected.", "keywords": ["extra mile", "initiative", "proactive", "dedication", "exceed", "commitment"], "category": "Work Ethic"},
    ],
    "software_engineering": [
        {"q": "Explain the difference between a stack and a queue. When would you use each?", "keywords": ["LIFO", "FIFO", "stack", "queue", "push", "pop", "enqueue", "dequeue", "BFS", "DFS"], "category": "Data Structures"},
        {"q": "What is the difference between REST and GraphQL? When would you choose one over the other?", "keywords": ["REST", "GraphQL", "endpoint", "query", "over-fetching", "schema", "flexible"], "category": "APIs"},
        {"q": "Walk me through how you would design a URL shortener like bit.ly.", "keywords": ["hash", "database", "redirect", "collision", "scale", "cache", "unique", "algorithm"], "category": "System Design"},
        {"q": "Explain Big O notation and why it matters in software engineering.", "keywords": ["complexity", "time", "space", "O(n)", "O(log n)", "O(1)", "efficiency", "scale"], "category": "Algorithms"},
        {"q": "What is a deadlock? How do you detect and prevent it?", "keywords": ["mutex", "lock", "thread", "resource", "circular wait", "prevention", "concurrent"], "category": "Concurrency"},
        {"q": "How does garbage collection work and what are its trade-offs?", "keywords": ["memory", "heap", "reference counting", "mark-sweep", "GC", "allocation", "pause time"], "category": "Memory Management"},
    ],
    "dsa": [
        {"q": "Explain how a binary search tree works and when you would use it.", "keywords": ["BST", "node", "left", "right", "search", "insert", "delete", "balanced", "O(log n)"], "category": "Binary Search Tree"},
        {"q": "What is dynamic programming? Explain with an example.", "keywords": ["memoization", "tabulation", "subproblem", "overlapping", "optimal", "recursion", "fibonacci"], "category": "Dynamic Programming"},
        {"q": "How does a hash table work? What are collision resolution strategies?", "keywords": ["hash function", "collision", "chaining", "open addressing", "load factor", "O(1)", "bucket"], "category": "Hash Tables"},
        {"q": "Explain the difference between BFS and DFS and their use cases.", "keywords": ["breadth first", "depth first", "queue", "stack", "visited", "graph", "tree", "shortest path"], "category": "Graph Traversal"},
        {"q": "What is a heap and how is it used in algorithms?", "keywords": ["min heap", "max heap", "priority queue", "heapify", "O(log n)", "extract", "insert"], "category": "Heaps"},
        {"q": "Explain merge sort and quick sort. What are their time and space complexities?", "keywords": ["divide and conquer", "O(n log n)", "pivot", "partition", "merge", "in-place", "stable"], "category": "Sorting Algorithms"},
    ],
    "ai_ml": [
        {"q": "Explain the difference between supervised and unsupervised learning with examples.", "keywords": ["labeled", "unlabeled", "classification", "regression", "clustering", "training data", "features"], "category": "ML Fundamentals"},
        {"q": "What is overfitting and how do you prevent it?", "keywords": ["overfitting", "underfitting", "regularization", "dropout", "cross-validation", "bias variance", "training loss"], "category": "Model Evaluation"},
        {"q": "Explain how a neural network learns during training.", "keywords": ["backpropagation", "gradient descent", "loss function", "weights", "activation", "epochs", "learning rate"], "category": "Neural Networks"},
        {"q": "What is the difference between precision and recall? When do you optimise for each?", "keywords": ["precision", "recall", "F1 score", "false positive", "false negative", "confusion matrix", "threshold"], "category": "Metrics"},
        {"q": "Explain transformer architecture and why it revolutionised NLP.", "keywords": ["attention", "self-attention", "encoder", "decoder", "BERT", "GPT", "tokens", "embeddings"], "category": "Transformers & NLP"},
        {"q": "How would you handle a heavily imbalanced dataset?", "keywords": ["SMOTE", "oversampling", "undersampling", "class weight", "imbalanced", "minority class", "augmentation"], "category": "Data Handling"},
    ],
    "devops": [
        {"q": "What is CI/CD and why is it important in modern software development?", "keywords": ["continuous integration", "continuous delivery", "pipeline", "automate", "deploy", "test", "build"], "category": "CI/CD"},
        {"q": "Explain the difference between containers and virtual machines.", "keywords": ["Docker", "container", "VM", "hypervisor", "image", "kernel", "isolation", "lightweight"], "category": "Containerisation"},
        {"q": "What is Kubernetes and what problems does it solve?", "keywords": ["orchestration", "pod", "cluster", "deployment", "scaling", "service", "node", "helm"], "category": "Kubernetes"},
        {"q": "How would you design a monitoring and alerting strategy for a production system?", "keywords": ["metrics", "logs", "traces", "Prometheus", "Grafana", "alerting", "SLA", "observability"], "category": "Monitoring & Observability"},
        {"q": "Explain infrastructure as code and why it matters.", "keywords": ["Terraform", "Ansible", "idempotent", "version control", "provision", "automate", "reproducible"], "category": "Infrastructure as Code"},
        {"q": "What is blue-green deployment and how does it reduce downtime?", "keywords": ["blue green", "zero downtime", "rollback", "traffic switch", "canary", "release strategy"], "category": "Deployment Strategies"},
    ],
    "business_analytics": [
        {"q": "How would you approach analysing a sudden 20% drop in user engagement?", "keywords": ["root cause", "segmentation", "cohort", "funnel", "hypothesis", "A/B test", "metrics", "dashboard"], "category": "Problem Solving"},
        {"q": "Explain the difference between a KPI and a metric. Give examples.", "keywords": ["KPI", "metric", "key performance indicator", "actionable", "lagging", "leading", "goal aligned"], "category": "KPIs & Metrics"},
        {"q": "How do you communicate data insights to a non-technical stakeholder?", "keywords": ["visualisation", "storytelling", "executive summary", "simplify", "chart", "context", "recommendation"], "category": "Data Storytelling"},
        {"q": "What is A/B testing and when would you use it?", "keywords": ["A/B test", "control", "variant", "statistical significance", "p-value", "conversion rate", "hypothesis"], "category": "A/B Testing"},
        {"q": "How would you build a dashboard to track product health?", "keywords": ["DAU", "retention", "churn", "revenue", "NPS", "funnel", "dashboard", "real time"], "category": "Product Analytics"},
        {"q": "Explain the concept of customer lifetime value and how you would calculate it.", "keywords": ["CLV", "LTV", "retention rate", "average order value", "churn", "revenue per user", "cohort"], "category": "Customer Analytics"},
    ],
    "corporate_communication": [
        {"q": "How would you deliver constructive feedback to a colleague whose work is below standard?", "keywords": ["specific", "behaviour", "impact", "sandwich method", "empathy", "improvement", "follow up"], "category": "Giving Feedback"},
        {"q": "Walk me through how you would present a business proposal to senior leadership.", "keywords": ["executive summary", "ROI", "risk", "recommendation", "data driven", "concise", "stakeholder"], "category": "Executive Presentations"},
        {"q": "Describe a situation where you had to negotiate to reach a win-win outcome.", "keywords": ["negotiate", "compromise", "mutual benefit", "listen", "position", "interest", "BATNA"], "category": "Negotiation"},
        {"q": "How do you manage up — working effectively with your manager or senior stakeholders?", "keywords": ["proactive", "alignment", "update", "expectation", "escalate", "visibility", "trust"], "category": "Managing Up"},
        {"q": "Describe how you would handle a miscommunication that caused a project delay.", "keywords": ["ownership", "clarify", "document", "retrospective", "transparent", "process improvement", "resolve"], "category": "Crisis Communication"},
        {"q": "How do you tailor your communication style for different audiences?", "keywords": ["audience awareness", "tone", "technical", "non-technical", "adapt", "clarity", "active listening"], "category": "Professional Communication"},
    ],
}

FILLER_WORDS = {
    "um", "uh", "like", "you know", "basically", "literally", "actually",
    "so", "right", "okay", "kind of", "sort of", "i mean", "well",
    "honestly", "totally", "obviously", "clearly", "just", "stuff",
}

POWER_WORDS = {
    "achieved", "delivered", "improved", "built", "designed", "led",
    "implemented", "optimized", "reduced", "increased", "collaborated",
    "developed", "launched", "managed", "resolved", "created", "analyzed",
    "initiated", "streamlined", "negotiated", "presented", "trained",
}

# ── Frame Analysis ──────────────────────────────────────────────────────────
def analyze_frame(frame_b64: str) -> dict:
    if face_mesh is None:
        return {"face_detected": False, "eye_contact": 0, "head_pose": "unavailable", "confidence": 0}

    try:
        raw = frame_b64.split(',')[1] if ',' in frame_b64 else frame_b64
        img_data = base64.b64decode(raw)
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return {"face_detected": False}

        h, w = frame.shape[:2]
        
        # Enhance image
        frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=20)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {"face_detected": False, "eye_contact": 0, "head_pose": "no_face", "confidence": 0}

        lm = results.multi_face_landmarks[0].landmark

        # Head pose
        nose_x = lm[NOSE_TIP].x
        nose_y = lm[NOSE_TIP].y
        chin_y = lm[CHIN].y
        l_x = lm[LEFT_CHEEK].x
        r_x = lm[RIGHT_CHEEK].x
        face_cx = (l_x + r_x) / 2
        horiz = abs(r_x - l_x) + 1e-6
        vert = abs(chin_y - nose_y) + 1e-6

        yaw = (nose_x - face_cx) / horiz
        pitch = (nose_y - (chin_y + nose_y) / 2) / vert

        if abs(yaw) < 0.15 and abs(pitch) < 0.15:
            head_pose = "centered"
        elif abs(yaw) > 0.25:
            head_pose = "turned_away"
        elif pitch > 0.20:
            head_pose = "looking_down"
        else:
            head_pose = "slight_tilt"

        # Iris position
        def iris_ratio(iris_idx, inner, outer):
            try:
                ix = float(np.mean([lm[i].x for i in iris_idx]))
                lo = min(lm[inner].x, lm[outer].x)
                hi = max(lm[inner].x, lm[outer].x)
                return (ix - lo) / (hi - lo + 1e-6)
            except:
                return 0.5

        lr = iris_ratio(LEFT_IRIS, L_EYE_INNER, L_EYE_OUTER)
        rr = iris_ratio(RIGHT_IRIS, R_EYE_INNER, R_EYE_OUTER)
        avg_r = (lr + rr) / 2
        deviation = abs(avg_r - 0.5) ** 1.3

        # Eye contact
        base_eye = (1.0 - deviation * 3.0) * 100
        base_eye = max(0, min(100, int(base_eye)))
        pose_pen = min(35, int(abs(yaw) * 150 + abs(pitch) * 100))
        raw_eye_contact = max(0, min(100, base_eye - pose_pen))
        
        if head_pose == "centered":
            raw_eye_contact = min(100, raw_eye_contact + 20)
        
        eye_contact_history.append(raw_eye_contact)
        eye_contact = int(sum(eye_contact_history) / len(eye_contact_history))

        # Confidence
        face_coverage = min(100, (horiz * w) / (w * 0.35) * 100)
        face_height_score = min(100, (vert * h) / (h * 0.3) * 100)
        pose_factor = 1.2 if head_pose == "centered" else 0.8 if head_pose == "slight_tilt" else 0.5
        raw_confidence = (face_coverage * 0.4 + face_height_score * 0.4 + 20) * pose_factor
        raw_confidence = max(0, min(100, int(raw_confidence)))
        
        confidence_history.append(raw_confidence)
        confidence = int(sum(confidence_history) / len(confidence_history))

        return {
            "face_detected": True,
            "eye_contact": eye_contact,
            "head_pose": head_pose,
            "confidence": confidence,
            "yaw": round(float(yaw), 3),
            "pitch": round(float(pitch), 3),
        }

    except Exception as e:
        return {"face_detected": False, "eye_contact": 0, "confidence": 0}

# ── Text Analysis ────────────────────────────────────────────────────────────
def analyze_transcript(text: str, question_data: dict) -> dict:
    text_lower = text.lower()
    words = re.findall(r'\b\w+\b', text_lower)
    total_words = len(words)

    filler_found = {fw: text_lower.count(fw) for fw in FILLER_WORDS if fw in text_lower}
    filler_rate = round(sum(filler_found.values()) / max(total_words, 1) * 100, 1)

    q_keywords = question_data.get("keywords", [])
    matched_keywords = [kw for kw in q_keywords if kw.lower() in text_lower]
    missing_keywords = [kw for kw in q_keywords if kw.lower() not in text_lower]
    power_used = [pw for pw in POWER_WORDS if pw in text_lower]

    unique_words = len(set(words))
    vocab_richness = round(unique_words / max(total_words, 1) * 100, 1)

    sentences = [s.strip() for s in re.split(r'[.!?]+', text.strip()) if len(s.strip()) > 5]
    avg_sentence_len = round(sum(len(s.split()) for s in sentences) / max(len(sentences), 1), 1)

    star_signals = {
        "situation": any(w in text_lower for w in ["when", "time", "situation", "context", "at work", "project"]),
        "task": any(w in text_lower for w in ["need to", "had to", "responsible", "goal", "challenge", "problem", "task"]),
        "action": any(w in text_lower for w in ["i did", "i decided", "i created", "i built", "i led", "i worked", "i implemented", "i resolved", "i developed"]),
        "result": any(w in text_lower for w in ["result", "outcome", "led to", "achieved", "improved", "reduced", "increased", "because of", "consequently"]),
    }

    return {
        "total_words": total_words,
        "filler_words": filler_found,
        "filler_rate": filler_rate,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "power_words_used": power_used,
        "vocab_richness": vocab_richness,
        "avg_sentence_len": avg_sentence_len,
        "sentence_count": len(sentences),
        "star_method": star_signals,
    }

# ── AI Feedback ──────────────────────────────────────────────────────────────
def generate_ai_feedback(transcript: str, question_data: dict, face_metrics: dict, text_metrics: dict) -> str:
    try:
        client = anthropic.Anthropic()
        prompt = f"""You are a senior interview coach. Be specific and honest.

CATEGORY: {question_data['category']}
QUESTION: {question_data['q']}
ANSWER: {transcript}

METRICS:
- Words: {text_metrics['total_words']}
- Filler rate: {text_metrics['filler_rate']}%
- Keywords matched: {text_metrics['matched_keywords']}
- Missing keywords: {text_metrics['missing_keywords']}
- Power words: {text_metrics['power_words_used']}
- Vocab richness: {text_metrics['vocab_richness']}%
- Eye contact: {face_metrics.get('eye_contact', 0)}%
- Confidence: {face_metrics.get('confidence', 0)}%

Respond ONLY with JSON:
{{
  "overall_score": 0-100,
  "grade": "A/B/C/D/F",
  "summary": "2 sentence summary",
  "strengths": ["s1","s2","s3"],
  "improvements": [
    {{"issue": "problem", "suggestion": "fix", "example": "better phrase"}},
    {{"issue": "problem", "suggestion": "fix", "example": "better phrase"}},
    {{"issue": "problem", "suggestion": "fix", "example": "better phrase"}}
  ],
  "better_phrases": ["p1","p2","p3"],
  "body_language_tip": "tip based on eye contact",
  "star_feedback": "STAR analysis",
  "keyword_tip": "keyword advice"
}}"""
        msg = client.messages.create(
            model="claude-3-sonnet-20241022",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}]
        )
        return msg.content[0].text
    except Exception as e:
        score = min(100, max(20, 60 + len(text_metrics['matched_keywords']) * 5 - text_metrics['filler_rate'] * 2 + len(text_metrics['power_words_used']) * 3))
        return json.dumps({
            "overall_score": int(score),
            "grade": "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D",
            "summary": f"Covered {len(text_metrics['matched_keywords'])} keywords.",
            "strengths": ["Answered the question", "Good effort"],
            "improvements": [{"issue": "Add keywords", "suggestion": "Use domain terms", "example": "Include specific terminology"}],
            "better_phrases": ["Be more specific", "Add examples"],
            "body_language_tip": f"Eye contact: {face_metrics.get('eye_contact', 0)}%",
            "star_feedback": "Use STAR method",
            "keyword_tip": f"Add: {', '.join(text_metrics['missing_keywords'][:3])}"
        })

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/api/debug')
def api_debug():
    return jsonify({
        "mediapipe_loaded": face_mesh is not None,
        "status": "Working!" if face_mesh is not None else "Not loaded",
        "categories": list(QUESTIONS.keys())
    })

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/questions')
def get_questions():
    category = request.args.get('category', 'soft_skills')
    return jsonify(QUESTIONS.get(category, QUESTIONS['soft_skills']))

@app.route('/api/analyze_frame', methods=['POST'])
def api_analyze_frame():
    data = request.get_json(silent=True) or {}
    result = analyze_frame(data.get('frame', ''))
    return jsonify(result)

@app.route('/api/submit_answer', methods=['POST'])
def api_submit_answer():
    data = request.get_json(silent=True) or {}
    transcript = data.get('transcript', '').strip()
    question_data = data.get('question', {})
    face_metrics = data.get('face_metrics', {})

    if not transcript:
        return jsonify({"error": "No transcript provided"}), 400

    text_metrics = analyze_transcript(transcript, question_data)
    raw_feedback = generate_ai_feedback(transcript, question_data, face_metrics, text_metrics)

    try:
        feedback = json.loads(raw_feedback)
    except Exception:
        m = re.search(r'\{.*\}', raw_feedback, re.DOTALL)
        try:
            feedback = json.loads(m.group()) if m else {"error": "Parse failed"}
        except:
            feedback = {"error": "Parse failed"}

    return jsonify({"feedback": feedback, "text_metrics": text_metrics, "face_metrics": face_metrics})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🎤 PrepMentor AI")
    print("="*50)
    
    # Fix for MediaPipe reload issue
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        print("\n✅ Starting server (MediaPipe will load once)...")
    
    app.run(debug=False, host='0.0.0.0', port=5000)  # debug=False is key!