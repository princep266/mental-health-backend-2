"""
Test script for emotion analysis API
"""
import requests
import base64
from PIL import Image
import io

def test_analyze_emotion():
    """Test the /analyze_emotion endpoint"""
    
    # Create a simple test image (48x48 grayscale)
    test_image = Image.new('L', (48, 48), color=128)
    
    # Convert to base64
    buffer = io.BytesIO()
    test_image.save(buffer, format='PNG')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    image_data = f"data:image/png;base64,{image_base64}"
    
    # Send request to backend
    url = "http://localhost:5000/analyze_emotion"
    payload = {"image": image_data}
    
    print("🧪 Testing emotion analysis API...")
    print(f"📤 Sending request to: {url}")
    
    try:
        response = requests.post(url, json=payload, timeout=10)
        
        print(f"📥 Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Success!")
            print(f"   Detected emotion: {result.get('emotion')}")
            print(f"   Confidence: {result.get('confidence', 0)*100:.1f}%")
            print(f"   All emotions: {result.get('emotions')}")
        else:
            print(f"❌ Error: {response.status_code}")
            print(f"   Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Connection Error: Backend server is not running!")
        print("   Please start the server with: python server.py")
    except requests.exceptions.Timeout:
        print("❌ Timeout Error: Server took too long to respond")
    except Exception as e:
        print(f"❌ Error: {type(e).__name__}: {str(e)}")

if __name__ == "__main__":
    test_analyze_emotion()

