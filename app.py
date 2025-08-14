#!/usr/bin/env python3
"""
Flask application for SenseBehavior - Human Behavior Classification Dashboard
"""

from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import backend modules
from backend.data_processor import DataProcessor, DataValidator
from backend.ml_model import BehaviorClassifier, ModelManager
from backend.analytics import DataVisualizer, StatisticalAnalyzer

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize backend components
data_processor = DataProcessor()
data_validator = DataValidator()
model_manager = ModelManager()
visualizer = DataVisualizer()
analyzer = StatisticalAnalyzer()

# Global variables to store current data
current_data = None
current_predictions = None

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload"""
    global current_data, current_predictions
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read the uploaded file
        if file.filename.endswith('.csv'):
            data = pd.read_csv(file)
        elif file.filename.endswith('.xlsx'):
            data = pd.read_excel(file)
        else:
            return jsonify({'error': 'Unsupported file format. Please upload CSV or Excel file.'}), 400
        
        # Validate data
        validation_result = data_validator.validate_data(data)
        if not validation_result['is_valid']:
            return jsonify({'error': f"Data validation failed: {validation_result['errors']}"}), 400
        
        # Process data
        processed_data = data_processor.process_data(data)
        current_data = processed_data
        
        # Make predictions
        if model_manager.is_model_available():
            predictions, probabilities = model_manager.predict(processed_data)
            current_predictions = {
                'predictions': predictions.tolist(),
                'probabilities': probabilities.tolist()
            }
        else:
            # Demo predictions
            current_predictions = {
                'predictions': ['walking'] * len(processed_data),
                'probabilities': [[0.25, 0.25, 0.25, 0.25]] * len(processed_data)
            }
        
        return jsonify({
            'success': True,
            'message': f'File uploaded successfully. Processed {len(processed_data)} records.',
            'data_preview': data.head().to_dict('records'),
            'predictions': current_predictions
        })
        
    except Exception as e:
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions on current data"""
    global current_data, current_predictions
    
    if current_data is None:
        return jsonify({'error': 'No data available. Please upload a file first.'}), 400
    
    try:
        if model_manager.is_model_available():
            predictions, probabilities = model_manager.predict(current_data)
            current_predictions = {
                'predictions': predictions.tolist(),
                'probabilities': probabilities.tolist()
            }
        else:
            # Demo predictions
            current_predictions = {
                'predictions': ['walking'] * len(current_data),
                'probabilities': [[0.25, 0.25, 0.25, 0.25]] * len(current_data)
            }
        
        return jsonify({
            'success': True,
            'predictions': current_predictions
        })
        
    except Exception as e:
        return jsonify({'error': f'Error making predictions: {str(e)}'}), 500

@app.route('/analytics')
def get_analytics():
    """Get analytics data"""
    global current_data, current_predictions
    
    if current_data is None or current_predictions is None:
        return jsonify({'error': 'No data available for analytics'}), 400
    
    try:
        # Generate analytics
        analytics_data = analyzer.analyze_data(current_data, current_predictions['predictions'])
        
        return jsonify({
            'success': True,
            'analytics': analytics_data
        })
        
    except Exception as e:
        return jsonify({'error': f'Error generating analytics: {str(e)}'}), 500

@app.route('/visualizations')
def get_visualizations():
    """Get visualization data"""
    global current_data, current_predictions
    
    if current_data is None or current_predictions is None:
        return jsonify({'error': 'No data available for visualizations'}), 400
    
    try:
        # Generate visualizations
        viz_data = visualizer.generate_visualizations(current_data, current_predictions['predictions'])
        
        return jsonify({
            'success': True,
            'visualizations': viz_data
        })
        
    except Exception as e:
        return jsonify({'error': f'Error generating visualizations: {str(e)}'}), 500

@app.route('/download_results')
def download_results():
    """Download results as CSV"""
    global current_data, current_predictions
    
    if current_data is None or current_predictions is None:
        return jsonify({'error': 'No results available for download'}), 400
    
    try:
        # Create results dataframe
        results_df = current_data.copy()
        results_df['predicted_behavior'] = current_predictions['predictions']
        
        # Add probabilities
        for i, behavior in enumerate(['walking', 'sitting', 'driving', 'standing']):
            results_df[f'prob_{behavior}'] = [prob[i] for prob in current_predictions['probabilities']]
        
        # Save to temporary file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'behavior_predictions_{timestamp}.csv'
        results_df.to_csv(filename, index=False)
        
        return send_file(filename, as_attachment=True, download_name=filename)
        
    except Exception as e:
        return jsonify({'error': f'Error downloading results: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_available': model_manager.is_model_available()
    })

@app.route('/sample_data')
def get_sample_data():
    """Get sample data for testing"""
    try:
        # Create sample sensor data
        np.random.seed(42)
        n_samples = 100
        
        # Generate sample accelerometer and gyroscope data
        data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=n_samples, freq='1S'),
            'accel_x': np.random.normal(0, 1, n_samples),
            'accel_y': np.random.normal(0, 1, n_samples),
            'accel_z': np.random.normal(9.8, 0.5, n_samples),
            'gyro_x': np.random.normal(0, 0.1, n_samples),
            'gyro_y': np.random.normal(0, 0.1, n_samples),
            'gyro_z': np.random.normal(0, 0.1, n_samples),
            'magneto_x': np.random.normal(0, 10, n_samples),
            'magneto_y': np.random.normal(0, 10, n_samples),
            'magneto_z': np.random.normal(0, 10, n_samples)
        }
        
        sample_df = pd.DataFrame(data)
        
        # Save sample data
        sample_df.to_csv('sample_sensor_data.csv', index=False)
        
        return jsonify({
            'success': True,
            'message': 'Sample data generated successfully',
            'filename': 'sample_sensor_data.csv',
            'preview': sample_df.head().to_dict('records')
        })
        
    except Exception as e:
        return jsonify({'error': f'Error generating sample data: {str(e)}'}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Create a simple HTML template
    html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SenseBehavior - Behavior Classification Dashboard</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            color: #333;
        }
        .upload-section {
            border: 2px dashed #667eea;
            border-radius: 10px;
            padding: 30px;
            text-align: center;
            margin: 20px 0;
            background: #f8f9ff;
        }
        .btn {
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            margin: 10px;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        .results {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9ff;
            border-radius: 10px;
        }
        .status {
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }
        .success { background: #d4edda; color: #155724; }
        .error { background: #f8d7da; color: #721c24; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 SenseBehavior Dashboard</h1>
            <p>Human Behavior Classification using Machine Learning</p>
        </div>
        
        <div class="upload-section">
            <h3>Upload Sensor Data</h3>
            <p>Upload your CSV or Excel file containing sensor data</p>
            <input type="file" id="fileInput" accept=".csv,.xlsx" style="margin: 10px;">
            <br>
            <button class="btn" onclick="uploadFile()">Upload & Analyze</button>
            <button class="btn" onclick="generateSample()">Generate Sample Data</button>
        </div>
        
        <div id="status"></div>
        <div id="results" class="results" style="display: none;">
            <h3>Analysis Results</h3>
            <div id="resultsContent"></div>
            <button class="btn" onclick="downloadResults()">Download Results</button>
        </div>
    </div>

    <script>
        function uploadFile() {
            const fileInput = document.getElementById('fileInput');
            const file = fileInput.files[0];
            
            if (!file) {
                showStatus('Please select a file first', 'error');
                return;
            }
            
            const formData = new FormData();
            formData.append('file', file);
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    showStatus(data.message, 'success');
                    showResults(data);
                } else {
                    showStatus(data.error, 'error');
                }
            })
            .catch(error => {
                showStatus('Error uploading file: ' + error, 'error');
            });
        }
        
        function generateSample() {
            fetch('/sample_data')
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    showStatus('Sample data generated: ' + data.filename, 'success');
                } else {
                    showStatus(data.error, 'error');
                }
            })
            .catch(error => {
                showStatus('Error generating sample data: ' + error, 'error');
            });
        }
        
        function downloadResults() {
            window.location.href = '/download_results';
        }
        
        function showStatus(message, type) {
            const statusDiv = document.getElementById('status');
            statusDiv.innerHTML = `<div class="status ${type}">${message}</div>`;
        }
        
        function showResults(data) {
            const resultsDiv = document.getElementById('results');
            const contentDiv = document.getElementById('resultsContent');
            
            let content = '<h4>Data Preview:</h4>';
            content += '<table border="1" style="width: 100%; border-collapse: collapse;">';
            
            if (data.data_preview && data.data_preview.length > 0) {
                const headers = Object.keys(data.data_preview[0]);
                content += '<tr>' + headers.map(h => `<th>${h}</th>`).join('') + '</tr>';
                
                data.data_preview.forEach(row => {
                    content += '<tr>' + headers.map(h => `<td>${row[h]}</td>`).join('') + '</tr>';
                });
            }
            
            content += '</table>';
            
            if (data.predictions) {
                content += '<h4>Predictions:</h4>';
                content += '<p>Behavior predictions generated successfully!</p>';
            }
            
            contentDiv.innerHTML = content;
            resultsDiv.style.display = 'block';
        }
    </script>
</body>
</html>
    """
    
    # Write the HTML template
    with open('templates/index.html', 'w') as f:
        f.write(html_template)
    
    print("🚀 Flask application created successfully!")
    print("📁 Created templates/index.html")
    print("🌐 The application will be available at: http://localhost:7860")
    print("📊 You can now run: python run.py")
