from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import numpy as np
from werkzeug.utils import secure_filename
from model.waste_detection_ann import WasteDetectionANN
import json
import base64
from io import BytesIO
from PIL import Image

class WasteDetectionAPI:
    def __init__(self, model_path=None):
        """
        Initialize the Flask API for waste detection.

        Args:
            model_path (str): Path to saved model file (optional)
        """
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for all routes

        # Configure upload folder
        self.app.config['UPLOAD_FOLDER'] = 'uploads'
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

        # Create upload folder if it doesn't exist
        os.makedirs(self.app.config['UPLOAD_FOLDER'], exist_ok=True)

        # Initialize the ANN model
        self.model = WasteDetectionANN()

        # Load trained model if path provided
        if model_path and os.path.exists(model_path):
            self.model.load_model(model_path)
            print(f"Loaded trained model from {model_path}")
        else:
            print("Using untrained model. Please train the model first.")

        self._setup_routes()

    def _setup_routes(self):
        """Set up API routes."""

        @self.app.route('/health', methods=['GET'])
        def health_check():
            """Health check endpoint."""
            return jsonify({
                'status': 'healthy',
                'message': 'Waste Detection API is running'
            })

        @self.app.route('/predict', methods=['POST'])
        def predict():
            """
            Predict waste level from uploaded image.
            Accepts image file or base64 encoded image.
            """
            try:
                # Check if image file is provided
                if 'image' in request.files:
                    image_file = request.files['image']
                    if image_file.filename == '':
                        return jsonify({'error': 'No image file selected'}), 400

                    # Save uploaded file
                    filename = secure_filename(image_file.filename)
                    file_path = os.path.join(self.app.config['UPLOAD_FOLDER'], filename)
                    image_file.save(file_path)

                    # Make prediction
                    result = self.model.predict(file_path)

                    # Clean up uploaded file
                    os.remove(file_path)

                    return jsonify(result)

                # Check if base64 image is provided
                elif 'image_base64' in request.json:
                    image_data = request.json['image_base64']

                    # Decode base64 image
                    try:
                        image = Image.open(BytesIO(base64.b64decode(image_data)))
                        # Convert to RGB if necessary
                        if image.mode != 'RGB':
                            image = image.convert('RGB')

                        # Save temporarily
                        temp_path = os.path.join(self.app.config['UPLOAD_FOLDER'], 'temp_image.jpg')
                        image.save(temp_path)

                        # Make prediction
                        result = self.model.predict(temp_path)

                        # Clean up temp file
                        os.remove(temp_path)

                        return jsonify(result)

                    except Exception as e:
                        return jsonify({'error': f'Invalid base64 image: {str(e)}'}), 400

                else:
                    return jsonify({'error': 'No image provided. Use "image" file upload or "image_base64"'}), 400

            except Exception as e:
                return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

        @self.app.route('/predict_url', methods=['POST'])
        def predict_from_url():
            """
            Predict waste level from image URL.
            """
            try:
                data = request.get_json()
                if not data or 'image_url' not in data:
                    return jsonify({'error': 'image_url is required'}), 400

                image_url = data['image_url']

                # Download and process image from URL
                import urllib.request

                temp_path = os.path.join(self.app.config['UPLOAD_FOLDER'], 'url_image.jpg')
                urllib.request.urlretrieve(image_url, temp_path)

                # Make prediction
                result = self.model.predict(temp_path)

                # Clean up temp file
                os.remove(temp_path)

                return jsonify(result)

            except Exception as e:
                return jsonify({'error': f'Prediction from URL failed: {str(e)}'}), 500

        @self.app.route('/model_info', methods=['GET'])
        def model_info():
            """Get information about the current model."""
            return jsonify({
                'input_shape': self.model.input_shape,
                'num_classes': self.model.num_classes,
                'model_summary': str(self.model.model.summary())
            })

    def run(self, host='0.0.0.0', port=5000, debug=False):
        """
        Run the Flask API server.

        Args:
            host (str): Host to bind to
            port (int): Port to bind to
            debug (bool): Enable debug mode
        """
        print(f"Starting Waste Detection API server on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)

# For development/testing
if __name__ == '__main__':
    # You can set the model path here if you have a trained model
    MODEL_PATH = None  # Set to path of your trained model

    api = WasteDetectionAPI(model_path=MODEL_PATH)
    api.run(debug=True)
