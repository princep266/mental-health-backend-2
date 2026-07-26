import os
import re

file_path = 'server.py'
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Update /predict
predict_old = """        # Save captured image locally without breaking existing execution flow
        try:
            save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'captured_images')
            os.makedirs(save_dir, exist_ok=True)
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            save_path = os.path.join(save_dir, f"upload_{timestamp_str}.jpg")"""

predict_new = """        # Save captured image locally into user-specific folder
        try:
            username = request.form.get('username', 'anonymous')
            save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'user_data', username, 'images')
            os.makedirs(save_dir, exist_ok=True)
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            save_path = os.path.join(save_dir, f"upload_{timestamp_str}.jpg")"""

text = text.replace(predict_old, predict_new)

# 2. Update /analyze_emotion
analyze_old = """        # Save captured image locally without breaking existing execution flow
        try:
            save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'captured_images')
            os.makedirs(save_dir, exist_ok=True)
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            save_path = os.path.join(save_dir, f"capture_{timestamp_str}.jpg")"""

analyze_new = """        # Save captured image locally into user-specific folder
        try:
            username = data.get('username', 'anonymous')
            save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'user_data', username, 'images')
            os.makedirs(save_dir, exist_ok=True)
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            save_path = os.path.join(save_dir, f"capture_{timestamp_str}.jpg")"""

text = text.replace(analyze_old, analyze_new)

# 3. Add /upload_voice
voice_endpoint = """
@app.route('/upload_voice', methods=['POST'])
def upload_voice():
    \"\"\"Upload voice assignment recording for a specific user\"\"\"
    try:
        username = request.form.get('username', 'anonymous')
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided"}), 400
        
        audio_file = request.files['audio']
        question_id = request.form.get('question_id', 'unknown')
        
        # Create user-specific directory
        base_dir = os.path.dirname(os.path.abspath(__file__))
        user_dir = os.path.join(base_dir, 'user_data', username, 'voice')
        os.makedirs(user_dir, exist_ok=True)
        
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"q{question_id}_{timestamp_str}.webm"
        save_path = os.path.join(user_dir, filename)
        
        audio_file.save(save_path)
        print(f"🎤 Saved voice recording for {username} at: {save_path}")
        
        return jsonify({
            "success": True,
            "message": "Voice saved successfully",
            "path": f"user_data/{username}/voice/{filename}"
        })
    except Exception as e:
        print(f"❌ Error saving voice: {e}")
        return jsonify({"error": str(e)}), 500
"""

if "def upload_voice():" not in text:
    text = text.replace("if __name__ == '__main__':", voice_endpoint + "\nif __name__ == '__main__':")

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(text)

print("Python backend updated successfully")
