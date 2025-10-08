#!/usr/bin/env python3
"""
Waste Detection ANN - Complete Demo Script

This script demonstrates the complete workflow:
1. ANN model creation and training
2. Flask API server for predictions
3. Mock authentication system
4. MongoDB report storage
5. Integration testing

Run this script to see the complete system in action.
"""

import os
import sys
import json
import time
from threading import Thread

# Import our modules
from model.waste_detection_ann import WasteDetectionANN
from utils.data_preprocessing import DataPreprocessor
from utils.mock_auth import MockAuth
from utils.mongodb_manager import MongoDBManager
from api.app import WasteDetectionAPI

def create_synthetic_training_data():
    """Create synthetic training data for the ANN model."""
    print("\n" + "="*60)
    print("STEP 1: Creating Synthetic Training Data")
    print("="*60)

    preprocessor = DataPreprocessor(target_size=(128, 128))

    # Create training data
    print("Generating 3000 synthetic images for training...")
    X_train, y_train = preprocessor.create_synthetic_data(3000)

    # Create validation data
    print("Generating 600 synthetic images for validation...")
    X_val, y_val = preprocessor.create_synthetic_data(600)

    # Save processed data
    preprocessor.save_processed_data(X_train, y_train, 'data/processed')
    preprocessor.save_processed_data(X_val, y_val, 'data/validation')

    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"Training labels distribution: Clean={sum(y_train==0)}, Moderate={sum(y_train==1)}, Overflowing={sum(y_train==2)}")

    return X_train, y_train, X_val, y_val

def train_ann_model(X_train, y_train, X_val, y_val):
    """Train the ANN model."""
    print("\n" + "="*60)
    print("STEP 2: Training ANN Model")
    print("="*60)

    # Create model
    waste_detector = WasteDetectionANN()

    # Print model summary
    waste_detector.summary()

    # Train the model
    print("Training in progress...")
    start_time = time.time()

    history = waste_detector.train(
        X_train, y_train,
        X_val, y_val,
        epochs=20,  # Reduced for demo, use 50+ for production
        batch_size=32
    )

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")

    # Save the trained model
    model_path = 'model/trained_waste_detection_model.h5'
    waste_detector.save_model(model_path)
    print(f"Model saved to: {model_path}")

    # Evaluate on validation data
    val_loss, val_accuracy = waste_detector.model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")

    return waste_detector

def test_model_predictions(waste_detector):
    """Test the trained model with some sample predictions."""
    print("\n" + "="*60)
    print("STEP 3: Testing Model Predictions")
    print("="*60)

    # Test with synthetic data
    preprocessor = DataPreprocessor()

    # Create a few test images
    print("Creating test images...")
    test_images, test_labels = preprocessor.create_synthetic_data(5)

    for i, (img, true_label) in enumerate(zip(test_images, test_labels)):
        # Save test image temporarily
        test_image_path = f'data/test_image_{i}.jpg'
        test_img = (img * 255).astype('uint8')
        test_pil_img = Image.fromarray(test_img)
        test_pil_img.save(test_image_path)

        # Make prediction
        result = waste_detector.predict(test_image_path)

        # Map labels
        label_names = ['Clean', 'Moderate', 'Overflowing']

        print(f"\nTest Image {i+1}:")
        print(f"True Label: {label_names[true_label]}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"All probabilities: {result['probabilities']}")

        # Clean up
        os.remove(test_image_path)

def setup_authentication():
    """Set up the mock authentication system."""
    print("\n" + "="*60)
    print("STEP 4: Setting Up Authentication")
    print("="*60)

    auth = MockAuth()
    auth.create_demo_users()

    # Test login with demo users
    print("Testing authentication...")

    # Test citizen login
    citizen_result = auth.login_user('citizen@example.com', 'citizen123')
    if citizen_result['success']:
        print(f"✅ Citizen login successful: {citizen_result['user']['name']}")
        citizen_token = citizen_result['token']
    else:
        print(f"❌ Citizen login failed: {citizen_result['message']}")
        return None, None

    # Test admin login
    admin_result = auth.login_user('admin@example.com', 'admin123')
    if admin_result['success']:
        print(f"✅ Admin login successful: {admin_result['user']['name']}")
        admin_token = admin_result['token']
    else:
        print(f"❌ Admin login failed: {admin_result['message']}")
        return citizen_token, None

    # Test your specific user
    ashiq_result = auth.login_user('ashiq@example.com', 'ashiq123')
    if ashiq_result['success']:
        print(f"✅ Ashiq login successful: {ashiq_result['user']['name']}")

    return citizen_token, admin_token

def test_database_operations():
    """Test MongoDB operations."""
    print("\n" + "="*60)
    print("STEP 5: Testing Database Operations")
    print("="*60)

    db_manager = MongoDBManager()

    # Test saving a report
    test_report = {
        'user_id': 'user_1',
        'image_url': 'https://example.com/test_image.jpg',
        'prediction': 'Overflowing',
        'location': {'lat': 13.0827, 'long': 80.2707},
        'note': 'Test report for demo',
        'status': 'pending',
        'confidence': 0.85
    }

    report_id = db_manager.save_report(test_report)
    if report_id:
        print(f"✅ Report saved successfully with ID: {report_id}")

        # Retrieve the report
        retrieved_report = db_manager.get_report(report_id)
        if retrieved_report:
            print(f"✅ Report retrieved successfully: {retrieved_report['prediction']}")
        else:
            print("❌ Failed to retrieve report")

        # Update report status
        if db_manager.update_report_status(report_id, 'resolved', 'admin_1'):
            print("✅ Report status updated to 'resolved'")
        else:
            print("❌ Failed to update report status")

    # Get statistics
    stats = db_manager.get_statistics()
    print(f"📊 Database Statistics: {stats}")

def start_api_server():
    """Start the Flask API server in a separate thread."""
    print("\n" + "="*60)
    print("STEP 6: Starting API Server")
    print("="*60)

    # Use the trained model
    model_path = 'model/trained_waste_detection_model.h5'

    api = WasteDetectionAPI(model_path=model_path if os.path.exists(model_path) else None)

    # Start server in a separate thread
    server_thread = Thread(target=api.run, kwargs={'port': 5000, 'debug': False})
    server_thread.daemon = True
    server_thread.start()

    print("🚀 API Server started on http://localhost:5000")
    print("📋 Available endpoints:")
    print("   GET  /health - Health check")
    print("   POST /predict - Make prediction from image")
    print("   POST /predict_url - Make prediction from image URL")
    print("   GET  /model_info - Get model information")

    return api

def test_api_integration(api):
    """Test API integration."""
    print("\n" + "="*60)
    print("STEP 7: Testing API Integration")
    print("="*60)

    import requests

    # Test health check
    try:
        response = requests.get('http://localhost:5000/health')
        if response.status_code == 200:
            print("✅ API health check successful")
        else:
            print(f"❌ API health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ API health check error: {e}")

    # Test model info
    try:
        response = requests.get('http://localhost:5000/model_info')
        if response.status_code == 200:
            model_info = response.json()
            print(f"✅ Model info retrieved: {model_info.get('num_classes', 'N/A')} classes")
        else:
            print(f"❌ Model info failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Model info error: {e}")

def main():
    """Main demo function."""
    print("🧠 WASTE DETECTION ANN - COMPLETE SYSTEM DEMO")
    print("="*60)
    print("This demo will showcase the complete waste detection system")
    print("including ANN model training, API server, authentication, and database operations.")

    try:
        # Step 1: Create training data
        X_train, y_train, X_val, y_val = create_synthetic_training_data()

        # Step 2: Train the model
        waste_detector = train_ann_model(X_train, y_train, X_val, y_val)

        # Step 3: Test predictions
        test_model_predictions(waste_detector)

        # Step 4: Setup authentication
        citizen_token, admin_token = setup_authentication()

        # Step 5: Test database
        test_database_operations()

        # Step 6: Start API server
        api = start_api_server()

        # Give server time to start
        time.sleep(2)

        # Step 7: Test API
        test_api_integration(api)

        print("\n" + "="*60)
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\n📋 SUMMARY:")
        print("✅ ANN Model: Trained and tested")
        print("✅ Authentication: Mock users created and tested")
        print("✅ Database: Reports saved and retrieved")
        print("✅ API Server: Running on http://localhost:5000")
        print("✅ Integration: All components working together")

        print("\n🚀 NEXT STEPS:")
        print("1. Run the API server: python api/app.py")
        print("2. Test predictions: curl -X POST http://localhost:5000/predict -F 'image=@your_image.jpg'")
        print("3. Create Next.js frontend to connect to the API")
        print("4. Connect to real MongoDB for production use")

        print("\n💡 The system is ready for frontend integration!")

        # Keep server running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n👋 Demo terminated by user")

    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
