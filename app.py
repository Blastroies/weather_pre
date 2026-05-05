# app.py
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

app = Flask(__name__)
CORS(app)

# File paths
DATA_PATH = r"C:\Users\Admin\weather_website\weather_classification_data.csv"
MODEL_PATH = r"C:\Users\Admin\weather_model.pkl"

def train_model():
    """Train the model on the dataset"""
    try:
        # Load data
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded {len(df)} samples from {DATA_PATH}")
        
        # Prepare features and target
        features = ['barometric_pressure', 'temperature', 'humidity']
        X = df[features]
        y = df['weather']
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y_encoded)
        
        # Save model and preprocessing objects
        model_objects = {
            'model': model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'features': features
        }
        joblib.dump(model_objects, MODEL_PATH)
        
        print(f"✅ Model trained and saved to {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"❌ Training error: {e}")
        return False

def load_model():
    """Load the trained model"""
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Training new model...")
        train_model()
    
    model_objects = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully")
    return model_objects

@app.route('/')
def index():
    """Serve the main webpage"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict weather from input parameters"""
    try:
        # Get data from request
        data = request.json
        pressure = float(data['pressure'])
        temperature = float(data['temperature'])
        humidity = float(data['humidity'])
        
        # Load model
        model_objects = load_model()
        model = model_objects['model']
        scaler = model_objects['scaler']
        label_encoder = model_objects['label_encoder']
        
        # Prepare input
        input_data = scaler.transform([[pressure, temperature, humidity]])
        
        # Make prediction
        prediction_encoded = model.predict(input_data)[0]
        prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Get probabilities
        probabilities = model.predict_proba(input_data)[0]
        
        # Prepare response
        weather_probs = {}
        for i, weather_type in enumerate(label_encoder.classes_):
            weather_probs[weather_type] = float(probabilities[i])
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': float(max(probabilities)),
            'probabilities': weather_probs
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/api/weather-history', methods=['GET'])
def get_history():
    """Get weather data history"""
    try:
        df = pd.read_csv(DATA_PATH)
        history = df.to_dict('records')
        return jsonify({'success': True, 'data': history})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Create templates folder if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Train initial model
    print("="*50)
    print("🌤️ Weather Prediction System")
    print("="*50)
    print("Training initial model...")
    train_model()
    print("\n🚀 Starting web server...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("="*50)
    
    # Run the app
    app.run(debug=True, host='127.0.0.1', port=5000)