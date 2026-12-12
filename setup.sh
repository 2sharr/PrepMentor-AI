#!/bin/bash
# ════════════════════════════════════════════════════════
#  PrepMentor — Setup & Run Script
#  Run this once: bash setup.sh
# ════════════════════════════════════════════════════════

set -e

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║       PrepMentor — Setup           ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# Check Python
python3 --version || { echo "❌ Python 3 required"; exit 1; }

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies (this may take a minute)..."
pip install --upgrade pip -q
pip install flask flask-cors mediapipe opencv-python numpy anthropic -q

echo ""
echo "✅ Setup complete!"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  🔑 Set your Anthropic API key:"
echo "     export ANTHROPIC_API_KEY='sk-ant-...'"
echo ""
echo "  🚀 Then run:"
echo "     source venv/bin/activate"
echo "     python app.py"
echo ""
echo "  🌐 Open: http://localhost:5000"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
