# test_mp.py
import sys
print("Python:", sys.version)

try:
    import mediapipe as mp
    print("✅ MediaPipe imported")
    print("Version:", mp.__version__)
    print("Attributes:", [a for a in dir(mp) if not a.startswith('_')][:10])
    print("Has 'solutions'?:", hasattr(mp, 'solutions'))
    
    if hasattr(mp, 'solutions'):
        print("✅ solutions exists!")
        print("FaceMesh:", mp.solutions.face_mesh)
    else:
        print("❌ 'solutions' not found - corrupt installation")
        print("Try: pip install --force-reinstall mediapipe")
        
except Exception as e:
    print("❌ Error:", e)