from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import io

app = Flask(__name__)

# Load the trained models
def load_models():
    try:
        with open('models/logistic_regression_model.pkl', 'rb') as f:
            lr_model = pickle.load(f)
        with open('models/random_forest_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return lr_model, rf_model, scaler
    except FileNotFoundError:
        return None, None, None

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/single_player', methods=['POST'])
def single_player():
    if request.method == 'POST':
        # Get form data
        name = request.form['name']
        goals = float(request.form['goals'])
        matches = float(request.form['matches'])
        assists = float(request.form['assists'])
        pass_accuracy = float(request.form['pass_accuracy'])
        tackles = float(request.form['tackles'])
        saves = float(request.form['saves'])
        
        # Load models
        lr_model, rf_model, scaler = load_models()
        
        if lr_model is None or rf_model is None or scaler is None:
            return jsonify({'error': 'Models not found. Please train the models first.'})
        
        # Prepare data for prediction
        features = np.array([[goals, matches, assists, pass_accuracy, tackles, saves]])
        features_scaled = scaler.transform(features)
        
        # Make predictions
        lr_prob = lr_model.predict_proba(features_scaled)[0][1]  # Probability of class 1
        rf_prob = rf_model.predict_proba(features_scaled)[0][1]  # Probability of class 1
        
        # Debug: Print raw probabilities
        print(f"Debug - Raw LR probability: {lr_prob}")
        print(f"Debug - Raw RF probability: {rf_prob}")
        
        # Calculate average probability
        avg_prob = (lr_prob + rf_prob) / 2
        
        # Determine selection - average of both models >= 0.45
        selected = avg_prob >= 0.45
        
        # Prepare result
        result = {
            'name': name,
            'logistic_regression_probability': round(lr_prob, 4),  # More decimal places
            'random_forest_probability': round(rf_prob, 4),  # More decimal places
            'average_probability': round(avg_prob, 4),  # More decimal places
            'selected': selected
        }
        
        return render_template('result.html', result=result, is_single=True)

@app.route('/multiple_players', methods=['POST'])
def multiple_players():
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'})
        
        # Load models
        lr_model, rf_model, scaler = load_models()
        
        if lr_model is None or rf_model is None or scaler is None:
            return jsonify({'error': 'Models not found. Please train the models first.'})
        
        # Read CSV file
        try:
            # Try different encodings to handle various file formats
            encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']
            df = None
            
            for encoding in encodings:
                try:
                    file.seek(0)  # Reset file pointer
                    df = pd.read_csv(file, encoding=encoding)
                    print(f"Successfully read CSV with encoding: {encoding}")
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                return jsonify({'error': 'Could not read CSV file. Please ensure the file is properly formatted.'})
            
            required_columns = ['Name', 'Goals', 'Matches', 'Assists', 'Pass Accuracy', 'Tackles', 'Saves']
            
            # Check if all required columns are present
            if not all(col in df.columns for col in required_columns):
                return jsonify({'error': 'CSV file does not have the required columns'})
            
            # Prepare data for prediction
            features = df[['Goals', 'Matches', 'Assists', 'Pass Accuracy', 'Tackles', 'Saves']].values
            features_scaled = scaler.transform(features)
            
            # Make predictions
            lr_probs = lr_model.predict_proba(features_scaled)[:, 1]  # Probability of class 1
            rf_probs = rf_model.predict_proba(features_scaled)[:, 1]  # Probability of class 1
            
            # Calculate average probability
            avg_probs = (lr_probs + rf_probs) / 2
            
            # Determine selection - average of both models >= 0.45
            selected = avg_probs >= 0.45
            
            # Prepare results
            results = []
            for i in range(len(df)):
                results.append({
                    'name': df['Name'].iloc[i],
                    'logistic_regression_probability': round(lr_probs[i], 4),  # More decimal places
                    'random_forest_probability': round(rf_probs[i], 4),  # More decimal places
                    'average_probability': round(avg_probs[i], 4),  # More decimal places
                    'selected': selected[i]
                })
            
            # Sort results by average probability in descending order
            results = sorted(results, key=lambda x: x['average_probability'], reverse=True)
            
            return render_template('result.html', results=results, is_single=False)
            
        except Exception as e:
            return jsonify({'error': f'Error processing CSV file: {str(e)}'})

@app.route('/download_template')
def download_template():
    # Create a sample CSV template
    template_data = {
        'Name': ['Player1', 'Player2'],
        'Goals': [10, 5],
        'Matches': [20, 15],
        'Assists': [5, 3],
        'Pass Accuracy': [85, 75],
        'Tackles': [12, 8],
        'Saves': [2, 0]
    }
    
    df = pd.DataFrame(template_data)
    
    # Create a string buffer
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    
    return send_file(
        io.BytesIO(buffer.getvalue().encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name='player_template.csv'
    )

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    app.run(debug=True)
