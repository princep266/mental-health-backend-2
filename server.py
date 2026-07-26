import os
import io
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()
from PIL import Image
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from keras.models import model_from_json
import cv2
from datetime import datetime
import google.generativeai as genai
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Import chart generation module
from chart_generator import (
    generate_assessment_charts, 
    create_combined_chart, 
    test_chart_generation,
    get_severity_level
)

app = Flask(__name__)
CORS(app)

def load_model():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, "emotiondetector.json")
    weights_path = os.path.join(script_dir, "emotiondetector.h5")
    
    try:
        with open(json_path, 'r') as json_file:
            loaded_model_json = json_file.read()
        
        model = model_from_json(loaded_model_json)
        model.load_weights(weights_path)
        print("✅ Model loaded successfully")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

# Load the model
model = load_model()

# Configure APIs
YOUTUBE_API_KEY = os.getenv('YOUTUBE_API_KEY', 'AIzaSyAEgrobMUH4TVna5gn9XHwD7zjdDvV-dcA')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', 'AIzaSyBXQ6rnhISLkwsPU94ohX2XnZMeizEHWFk')

# Initialize Gemini AI
try:
    genai.configure(api_key=GEMINI_API_KEY)
    # Use the latest Gemini model name
    gemini_model = genai.GenerativeModel('gemini-1.5-flash')
    print("✅ Gemini AI initialized successfully")
except Exception as e:
    print(f"⚠️ Gemini AI initialization failed: {e}")
    gemini_model = None

# Initialize YouTube API
try:
    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
    print("✅ YouTube API initialized successfully")
except Exception as e:
    print(f"⚠️ YouTube API initialization failed: {e}")
    youtube = None

# Global variables for data storage
MOOD_LOGS = []  # {timestamp, mood, emotion}
STRESS_LOGS = []  # {timestamp, stress, anxiety}
SLEEP_LOGS = []  # {timestamp, sleep_hours, exercise_mins, diet_quality}
COMMUNITY_POSTS = []  # {id, user, text, timestamp}
ASSESSMENTS = []  # {id, type, answers, score, severity, timestamp}
GOALS = []  # {id, title, description, category, targetValue, currentValue, progress, frequency, timestamp}

# Chart generation functions are now imported from chart_generator.py

@app.route('/health', methods=['GET'])
def health():
    """Basic health check endpoint"""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/mood', methods=['GET', 'POST'])
def mood():
    if request.method == 'POST':
        data = request.get_json()
        entry = {
            'timestamp': datetime.now().isoformat(),
            'mood': data.get('mood'),
            'emotion': data.get('emotion')
        }
        MOOD_LOGS.append(entry)
        print("/mood POST ->", entry)
        return jsonify(entry), 201
    print("/mood GET ->", len(MOOD_LOGS), "entries")
    return jsonify(MOOD_LOGS)

@app.route('/stress', methods=['GET', 'POST'])
def stress():
    if request.method == 'POST':
        data = request.get_json()
        entry = {
            'timestamp': datetime.now().isoformat(),
            'stress': data.get('stress'),
            'anxiety': data.get('anxiety')
        }
        STRESS_LOGS.append(entry)
        print("/stress POST ->", entry)
        return jsonify(entry), 201
    print("/stress GET ->", len(STRESS_LOGS), "entries")
    return jsonify(STRESS_LOGS)

@app.route('/sleep', methods=['GET', 'POST'])
def sleep():
    if request.method == 'POST':
        data = request.get_json()
        entry = {
            'timestamp': datetime.now().isoformat(),
            'sleep_hours': data.get('sleep_hours'),
            'exercise_mins': data.get('exercise_mins'),
            'diet_quality': data.get('diet_quality')
        }
        SLEEP_LOGS.append(entry)
        print("/sleep POST ->", entry)
        return jsonify(entry), 201
    print("/sleep GET ->", len(SLEEP_LOGS), "entries")
    return jsonify(SLEEP_LOGS)

@app.route('/community', methods=['GET', 'POST'])
def community():
    if request.method == 'POST':
        data = request.get_json()
        entry = {
            'id': len(COMMUNITY_POSTS) + 1,
            'user': data.get('user', 'Anonymous'),
            'text': data.get('text'),
            'timestamp': datetime.now().isoformat()
        }
        COMMUNITY_POSTS.append(entry)
        print("/community POST ->", entry)
        return jsonify(entry), 201
    print("/community GET ->", len(COMMUNITY_POSTS), "entries")
    return jsonify(COMMUNITY_POSTS)

@app.route('/analytics', methods=['GET'])
def analytics():
    # Calculate analytics from stored data
    analytics_data = {
        'mood_trend': len(MOOD_LOGS),
        'stress_trend': len(STRESS_LOGS),
        'sleep_trend': len(SLEEP_LOGS),
        'community_posts': len(COMMUNITY_POSTS),
        'total_assessments': len(ASSESSMENTS)
    }
    print("/analytics GET ->", analytics_data)
    return jsonify(analytics_data)

@app.route('/assessments', methods=['GET', 'POST'])
def assessments():
    if request.method == 'POST':
        data = request.get_json()
        entry = {
            'id': len(ASSESSMENTS) + 1,
            'type': data.get('type'),
            'answers': data.get('answers'),
            'emotionNote': data.get('emotionNote'),
            'selectedEmotion': data.get('selectedEmotion'),
            'results': data.get('results'),
            'timestamp': datetime.now().isoformat()
        }
        ASSESSMENTS.append(entry)
        print("/assessments POST ->", entry)
        return jsonify(entry), 201
    print("/assessments GET ->", len(ASSESSMENTS), "entries")
    return jsonify(ASSESSMENTS)

@app.route('/goals', methods=['GET', 'POST', 'PUT', 'DELETE'])
def goals():
    """Wellness goals endpoint"""
    if request.method == 'POST':
        data = request.get_json()
        entry = {
            'id': data.get('id', len(GOALS) + 1),
            'title': data.get('title'),
            'description': data.get('description', ''),
            'category': data.get('category', 'wellness'),
            'targetValue': data.get('targetValue', 0),
            'currentValue': data.get('currentValue', 0),
            'progress': data.get('progress', 0),
            'frequency': data.get('frequency', 'daily'),
            'completed': data.get('completed', False),
            'createdAt': data.get('createdAt', datetime.now().isoformat()),
            'timestamp': datetime.now().isoformat()
        }
        GOALS.append(entry)
        print("/goals POST ->", entry)
        return jsonify(entry), 201
    
    elif request.method == 'PUT':
        # Update goal
        data = request.get_json()
        goal_id = data.get('id')
        
        for i, goal in enumerate(GOALS):
            if goal['id'] == goal_id:
                # Update goal fields
                GOALS[i].update({
                    'title': data.get('title', goal['title']),
                    'description': data.get('description', goal['description']),
                    'currentValue': data.get('currentValue', goal['currentValue']),
                    'progress': data.get('progress', goal['progress']),
                    'completed': data.get('completed', goal['completed']),
                    'completedAt': data.get('completedAt', goal.get('completedAt')),
                    'timestamp': datetime.now().isoformat()
                })
                print(f"/goals PUT -> Updated goal {goal_id}")
                return jsonify(GOALS[i]), 200
        
        return jsonify({'error': 'Goal not found'}), 404
    
    elif request.method == 'DELETE':
        data = request.get_json()
        goal_id = data.get('id')
        
        for i, goal in enumerate(GOALS):
            if goal['id'] == goal_id:
                GOALS.pop(i)
                print(f"/goals DELETE -> Deleted goal {goal_id}")
                return jsonify({'success': True}), 200
        
        return jsonify({'error': 'Goal not found'}), 404
    
    # GET request
    print("/goals GET ->", len(GOALS), "entries")
    return jsonify(GOALS)

@app.route('/goals/<int:goal_id>', methods=['PUT', 'DELETE'])
def goal_by_id(goal_id):
    """Update or delete a specific goal"""
    if request.method == 'PUT':
        data = request.get_json()
        
        for i, goal in enumerate(GOALS):
            if goal['id'] == goal_id:
                # Update goal fields
                GOALS[i].update({
                    'title': data.get('title', goal['title']),
                    'description': data.get('description', goal['description']),
                    'currentValue': data.get('currentValue', goal['currentValue']),
                    'progress': data.get('progress', goal['progress']),
                    'completed': data.get('completed', goal['completed']),
                    'completedAt': data.get('completedAt', goal.get('completedAt')),
                    'timestamp': datetime.now().isoformat()
                })
                print(f"/goals/{goal_id} PUT -> Updated goal")
                return jsonify(GOALS[i]), 200
        
        return jsonify({'error': 'Goal not found'}), 404
    
    elif request.method == 'DELETE':
        for i, goal in enumerate(GOALS):
            if goal['id'] == goal_id:
                GOALS.pop(i)
                print(f"/goals/{goal_id} DELETE -> Deleted goal")
                return jsonify({'success': True}), 200
        
        return jsonify({'error': 'Goal not found'}), 404

@app.route('/charts', methods=['GET', 'POST'])
def generate_charts():
    """Generate and return assessment charts as base64 images"""
    print(f"📊 /charts endpoint called - Method: {request.method}")
    if request.method == 'POST':
        payload = request.get_json(silent=True) or {}
        print(f"📦 Received payload: {payload}")
        
        # Get scores from request or calculate from latest assessments
        depression_score = payload.get('depression_score', 0)
        anxiety_score = payload.get('anxiety_score', 0)
        stress_score = payload.get('stress_score', 0)
        
        try:
            print(f"🎯 Generating charts for: Depression={depression_score}, Anxiety={anxiety_score}, Stress={stress_score}")
            
            # Generate charts using the imported function
            result = generate_assessment_charts(depression_score, anxiety_score, stress_score)
            
            # Check if chart generation was successful
            if not result.get('success'):
                raise Exception(result.get('error', 'Chart generation failed'))
            
            charts = result.get('charts', {})
            
            # Calculate severity levels (DASS-21)
            # Convert raw scores (0-21) to DASS-42 equivalent (0-42) for severity
            depression_converted = depression_score * 2
            anxiety_converted = anxiety_score * 2
            stress_converted = stress_score * 2
            
            severity_levels = {
                'depression': get_severity_level(depression_converted, 42, 'Depression (DASS-21)'),
                'anxiety': get_severity_level(anxiety_converted, 42, 'Anxiety (DASS-21)'),
                'stress': get_severity_level(stress_converted, 42, 'Stress (DASS-21)')
            }
            
            print(f"✅ Charts generated successfully!")
            print(f"   - Depression chart: {len(charts.get('depression', ''))} bytes")
            print(f"   - Anxiety chart: {len(charts.get('anxiety', ''))} bytes")
            print(f"   - Stress chart: {len(charts.get('stress', ''))} bytes")
            print(f"   - Severity levels: {severity_levels}")
            
            return jsonify({
                'success': True,
                'charts': charts,
                'severity_levels': severity_levels,
                'scores': {
                    'depression': depression_score,
                    'anxiety': anxiety_score,
                    'stress': stress_score
                }
            })
        except Exception as e:
            print(f"❌ Error generating charts: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({
                'success': False,
                'error': str(e),
                'message': 'Chart generation failed. Please try again.'
            }), 500
    
    else:  # GET request - return sample charts (DASS-21)
        try:
            # Sample raw scores (0-21 range)
            charts = generate_assessment_charts(7.5, 6, 10)
            severity_levels = {
                'depression': get_severity_level(15, 42, 'Depression (DASS-21)'),  # 7.5 * 2 = 15
                'anxiety': get_severity_level(12, 42, 'Anxiety (DASS-21)'),  # 6 * 2 = 12
                'stress': get_severity_level(20, 42, 'Stress (DASS-21)')  # 10 * 2 = 20
            }
            
            return jsonify({
                'success': True,
                'charts': charts,
                'severity_levels': severity_levels
            })
        except Exception as e:
            print(f"❌ Error generating sample charts: {str(e)}")
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500

@app.route('/charts/combined', methods=['GET', 'POST'])
def generate_combined_chart():
    """Generate and return a combined chart with all assessments"""
    print(f"📊 /charts/combined endpoint called - Method: {request.method}")
    if request.method == 'POST':
        payload = request.get_json(silent=True) or {}
        print(f"📦 Received payload: {payload}")
        
        depression_score = payload.get('depression_score', 0)
        anxiety_score = payload.get('anxiety_score', 0)
        stress_score = payload.get('stress_score', 0)
        
        try:
            print(f"🎯 Generating combined chart for: Depression={depression_score}, Anxiety={anxiety_score}, Stress={stress_score}")
            combined_chart = create_combined_chart(depression_score, anxiety_score, stress_score)
            
            print("✅ Combined chart generated successfully")
            return jsonify({
                'success': True,
                'combined_chart': combined_chart,
                'scores': {
                    'depression': depression_score,
                    'anxiety': anxiety_score,
                    'stress': stress_score
                }
            })
        except Exception as e:
            print(f"❌ Error generating combined chart: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({
                'success': False,
                'error': str(e),
                'message': 'Combined chart generation failed. Please try again.'
            }), 500
    
    else:  # GET request - return sample combined chart (DASS-21)
        try:
            # Sample raw scores (0-21 range)
            combined_chart = create_combined_chart(7.5, 6, 10)
            
            return jsonify({
                'success': True,
                'combined_chart': combined_chart
            })
        except Exception as e:
            print(f"❌ Error generating sample combined chart: {str(e)}")
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500

@app.route('/status', methods=['GET'])
def status():
    """Environment diagnostics endpoint"""
    return jsonify({
        "python_version": os.sys.version,
        "working_directory": os.getcwd(),
        "model_loaded": model is not None,
        "data_counts": {
            "mood_logs": len(MOOD_LOGS),
            "stress_logs": len(STRESS_LOGS),
            "sleep_logs": len(SLEEP_LOGS),
            "community_posts": len(COMMUNITY_POSTS),
            "assessments": len(ASSESSMENTS),
            "goals": len(GOALS)
        },
        "timestamp": datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_emotion():
    """Predict emotion from uploaded image"""
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    try:
        # Read and process the image
        image = Image.open(file.stream)
        image = image.convert('L')  # Convert to grayscale
        image = image.resize((48, 48))
        
        # Convert to numpy array
        img_array = np.array(image)
        img_array = img_array.reshape(1, 48, 48, 1)  # Add channel dimension for grayscale
        img_array = img_array.astype('float32') / 255.0
        
        # Make prediction
        predictions = model.predict(img_array)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        # Map class index to emotion labels
        LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        
        return jsonify({
            "prediction": LABELS[class_idx],
            "confidence": confidence,
            "all_emotions": {LABELS[i]: float(predictions[0][i]) for i in range(len(LABELS))}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/analyze_emotion', methods=['POST'])
def analyze_emotion():
    """Analyze emotion from base64 image data (for camera)"""
    try:
        print("📷 Received emotion analysis request")
        
        data = request.get_json()
        if not data or 'image' not in data:
            print("❌ No image data provided")
            return jsonify({"error": "No image data provided"}), 400
        
        # Extract base64 image data
        image_data = data['image']
        if image_data.startswith('data:image'):
            # Remove data URL prefix
            image_data = image_data.split(',')[1]
        
        print("🔄 Decoding image...")
        # Decode base64 image
        import base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        print(f"📐 Original image size: {image.size}, mode: {image.mode}")
        
        # Convert to grayscale and resize (model expects grayscale)
        image = image.convert('L')  # Convert to grayscale
        image = image.resize((48, 48))
        
        print(f"✅ Processed image size: {image.size}, mode: {image.mode}")
        
        # Convert to numpy array
        img_array = np.array(image)
        img_array = img_array.reshape(1, 48, 48, 1)  # Add channel dimension for grayscale
        img_array = img_array.astype('float32') / 255.0
        
        print(f"🔢 Array shape: {img_array.shape}, dtype: {img_array.dtype}")
        
        # Make prediction
        if model is None:
            print("❌ Model not loaded")
            return jsonify({"error": "Model not loaded"}), 500
        
        print("🧠 Making prediction...")
        predictions = model.predict(img_array, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        # Map class index to emotion labels
        LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        detected_emotion = LABELS[class_idx]
        
        print(f"✅ Detected emotion: {detected_emotion} ({confidence*100:.1f}% confidence)")
        
        return jsonify({
            "emotion": detected_emotion,
            "confidence": confidence,
            "emotions": {LABELS[i]: float(predictions[0][i]) for i in range(len(LABELS))}
        })
    except Exception as e:
        print(f"❌ Error in analyze_emotion: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {str(e)}"}), 500


@app.route('/youtube_recommendations', methods=['POST'])
def youtube_recommendations():
    """Get YouTube video recommendations based on mood"""
    try:
        data = request.get_json()
        mood = data.get('mood', '😐')
        
        # Map mood to search queries
        mood_queries = {
            '😃': ['happy uplifting music', 'positive motivation videos', 'feel good songs'],
            '🙂': ['relaxing music', 'calm meditation', 'peaceful sounds'],
            '😐': ['stress relief music', 'mindfulness meditation', 'calming nature sounds'],
            '😟': ['anxiety relief', 'calming music for anxiety', 'deep breathing exercises'],
            '😢': ['depression help', 'uplifting music', 'motivational speeches', 'self-care videos']
        }
        
        query = mood_queries.get(mood, ['relaxing music', 'meditation'])[0]
        
        if youtube is None:
            # Return mock data if YouTube API is not configured
            return jsonify({
                'recommendations': [
                    {
                        'title': 'Relaxing Music for Stress Relief',
                        'channel': 'Peaceful Melodies',
                        'url': 'https://www.youtube.com/watch?v=lP26UCnoH9s',
                        'thumbnail': 'https://i.ytimg.com/vi/lP26UCnoH9s/mqdefault.jpg'
                    },
                    {
                        'title': 'Guided Meditation for Anxiety',
                        'channel': 'Mindful Living',
                        'url': 'https://www.youtube.com/watch?v=ZToicYcHIOU',
                        'thumbnail': 'https://i.ytimg.com/vi/ZToicYcHIOU/mqdefault.jpg'
                    },
                    {
                        'title': 'Calming Nature Sounds - Forest',
                        'channel': 'Nature Sounds',
                        'url': 'https://www.youtube.com/watch?v=eKFTSSKCzWA',
                        'thumbnail': 'https://i.ytimg.com/vi/eKFTSSKCzWA/mqdefault.jpg'
                    }
                ]
            })
        
        # Search YouTube
        search_response = youtube.search().list(
            q=query,
            part='snippet',
            maxResults=5,
            type='video',
            videoCategoryId='10',  # Music category
            relevanceLanguage='en'
        ).execute()
        
        recommendations = []
        for item in search_response.get('items', []):
            video_id = item['id']['videoId']
            snippet = item['snippet']
            recommendations.append({
                'title': snippet['title'],
                'channel': snippet['channelTitle'],
                'url': f'https://www.youtube.com/watch?v={video_id}',
                'thumbnail': snippet['thumbnails']['medium']['url']
            })
        
        return jsonify({'recommendations': recommendations})
        
    except HttpError as e:
        print(f"YouTube API error: {e}")
        # Return mock data on error
        return jsonify({
            'recommendations': [
                {
                    'title': 'Relaxing Music for Your Mood',
                    'channel': 'MindCare Music',
                    'url': 'https://www.youtube.com',
                    'thumbnail': 'https://via.placeholder.com/120x90?text=Music'
                }
            ]
        })
    except Exception as e:
        print(f"Error getting recommendations: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/chat', methods=['POST'])
def chat():
    """AI chatbot endpoint using Gemini API"""
    try:
        data = request.get_json()
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        print(f"💬 Chat request: {user_message[:50]}...")
        
        if gemini_model is None:
            print("⚠️ Using fallback responses (Gemini not available)")
            # Enhanced fallback with more varied responses
            import random
            
            message_lower = user_message.lower()
            
            # Check for greetings
            if any(word in message_lower for word in ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening']):
                responses = [
                    "Hello! I'm here to support you. How are you feeling today? 💙",
                    "Hi there! Thanks for reaching out. What's on your mind? 🌟",
                    "Hey! I'm glad you're here. How can I help you today? 😊"
                ]
                return jsonify({'response': random.choice(responses)})
            
            # Check for "feeling low"
            if any(word in message_lower for word in ['low', 'down', 'sad', 'depressed', 'unhappy', 'lonely', 'empty']):
                responses = [
                    "I'm sorry you're feeling down. It's completely okay to not be okay sometimes. These feelings are temporary. Have you tried journaling your thoughts? Writing can help process emotions. I'm here for you. 💜",
                    "I hear you, and your feelings are valid. When you're feeling low, sometimes small steps help - like taking a short walk, listening to calming music, or reaching out to someone you trust. You're not alone in this. 💙",
                    "Thank you for sharing how you're feeling. Depression and sadness can be really tough. Consider trying our breathing exercises or mood tracking to help you understand your patterns better. If these feelings persist, please talk to a mental health professional. 🌟"
                ]
                return jsonify({'response': random.choice(responses)})
            
            # Check for anxiety/worry
            if any(word in message_lower for word in ['anxious', 'anxiety', 'worried', 'nervous', 'panic', 'fear', 'scared']):
                responses = [
                    "I understand you're feeling anxious. Try the 4-7-8 breathing technique: breathe in for 4 counts, hold for 7, exhale for 8. This activates your body's relaxation response. You've got this! 💙",
                    "Anxiety can feel overwhelming, but remember - you're stronger than you think. Try grounding yourself: name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste. This brings you back to the present moment. 🌟",
                    "I hear your worry. When anxiety strikes, remember to breathe deeply and remind yourself that this feeling will pass. Our app has several calming exercises that might help. You're doing great by reaching out! 💜"
                ]
                return jsonify({'response': random.choice(responses)})
            
            # Check for stress
            if any(word in message_lower for word in ['stress', 'stressed', 'overwhelmed', 'pressure', 'busy', 'exhausted']):
                responses = [
                    "Stress can be really tough. Remember to take breaks - even 5 minutes can help. Try our breathing exercises, go for a short walk, or do something you enjoy. You're doing great by acknowledging how you feel! 🌟",
                    "I hear you - feeling overwhelmed is exhausting. Break things down into smaller steps, and remember it's okay to ask for help. Have you tried our wellness exercises? They're designed specifically for stress relief. 💙",
                    "Being stressed is a sign you care, but don't forget to care for yourself too. Take a moment to breathe, stretch, or step outside. Small acts of self-care can make a big difference. You've got this! 💜"
                ]
                return jsonify({'response': random.choice(responses)})
            
            # Check for positive emotions
            if any(word in message_lower for word in ['happy', 'great', 'good', 'wonderful', 'excited', 'amazing', 'fantastic', 'better']):
                responses = [
                    "That's wonderful! I'm so glad you're feeling good. Keep up the positive energy and maybe share your joy with someone today! 😊",
                    "I love hearing this! It's great that you're in a good place. Remember this feeling - it can help you during tougher times. Keep shining! ✨",
                    "That's amazing! Celebrate these positive moments. Consider writing about what's making you feel good in your journal - it's a great way to remember the good times! 🌟"
                ]
                return jsonify({'response': random.choice(responses)})
            
            # Check for motivation/help requests
            if any(word in message_lower for word in ['help', 'motivation', 'motivate', 'encourage', 'support', 'advice']):
                responses = [
                    "I'm here to support you! Start with small, achievable goals today. Try one of our wellness exercises, log your mood, or write in your journal. Every small step counts! 💙",
                    "You've already taken a big step by reaching out! Remember: progress isn't always linear. Be kind to yourself, celebrate small wins, and keep moving forward. You're stronger than you know! 🌟",
                    "I believe in you! Try setting one small goal for today - maybe a 5-minute breathing exercise or a short walk. Our app has lots of tools to support your journey. You've got this! 💜"
                ]
                return jsonify({'response': random.choice(responses)})
            
            # Default varied responses
            default_responses = [
                "Thank you for sharing with me. Your feelings are valid, and I'm here to listen. Have you tried our breathing exercises or mood tracking? They might help you feel better. 💙",
                "I appreciate you opening up. Remember that it's okay to have difficult feelings. Our app has wellness exercises and journaling features that many find helpful. What would you like to explore? 🌟",
                "I'm here for you. Sometimes just talking about how we feel can help. Consider trying our coping tools or connecting with the community feature. You're not alone in this journey. 💜",
                "Thanks for reaching out. Your mental health matters. Have you explored our different features? We have mood tracking, breathing exercises, and wellness activities designed to support you. 💙"
            ]
            
            return jsonify({'response': random.choice(default_responses)})
        
        # Create a mental health-focused prompt
        system_prompt = """You are a compassionate and empathetic mental health support AI assistant for MindCare, 
        a mental wellness application. Your role is to:
        - Listen actively and validate users' feelings
        - Provide emotional support and encouragement
        - Suggest evidence-based coping strategies
        - Recommend app features (breathing exercises, mood tracking, journaling)
        - Encourage professional help when needed
        - Be warm, understanding, and non-judgmental
        - Keep responses concise (2-4 sentences)
        - Use emojis sparingly to show warmth
        - Vary your responses - don't repeat the same advice
        
        Important: You are NOT a replacement for professional therapy. Always encourage users 
        to seek professional help for serious mental health concerns."""
        
        full_prompt = f"{system_prompt}\n\nUser: {user_message}\n\nAssistant:"
        
        # Generate response using Gemini
        print("🤖 Generating Gemini response...")
        response = gemini_model.generate_content(full_prompt)
        ai_response = response.text
        print(f"✅ Gemini response generated: {ai_response[:50]}...")
        
        return jsonify({'response': ai_response})
        
    except Exception as e:
        print(f"❌ Chat error: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # Return a helpful error response
        return jsonify({
            'response': "I'm here to listen and support you. While I'm having a technical issue right now, please know that your feelings matter. Consider trying our breathing exercises or journaling feature. If you're in crisis, please reach out to a mental health professional. 💙"
        }), 200



@app.route('/upload_voice', methods=['POST'])
def upload_voice():
    """Upload voice assignment recording for a specific user"""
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

if __name__ == '__main__':
    print("=" * 60)
    print("🧠 Mental Health Assessment - Backend Server")
    print("=" * 60)
    
    # Test chart generation before starting server
    if test_chart_generation():
        port = int(os.environ.get("PORT", 5000))
        print(f"🚀 Starting Flask server on port {port}...")
        print("🌐 Server will be available at: http://localhost:5000")
        print("📊 Chart generation: ✅ Working")
        print("=" * 60)
        print("Available endpoints:")
        print(" - GET /health : basic health and model info")
        print(" - GET /status : environment diagnostics")
        print(" - POST /predict : form-data file=... -> emotion prediction")
        print(" - GET /charts : generate individual charts")
        print(" - POST /charts : generate charts with custom scores")
        print(" - GET /charts/combined : generate combined chart")
        print(" - POST /charts/combined : generate combined chart with custom scores")
        print("=" * 60)
        app.run(host='0.0.0.0', port=port, debug=False)
    else:
        print("❌ Chart generation test failed. Please check dependencies.")
        print("💡 Make sure matplotlib is installed: pip install matplotlib")
