# 🧠 Smart Waste Detection ANN System

A complete Artificial Neural Network (ANN) system for detecting waste levels in images, designed for the Smart Waste Detection and Management System.

## 📁 Project Structure

```
ann_garbage_ai/
├── model/
│   └── waste_detection_ann.py          # ANN model architecture
├── utils/
│   ├── data_preprocessing.py          # Image preprocessing utilities
│   ├── mock_auth.py                   # Mock authentication system
│   └── mongodb_manager.py             # MongoDB database operations
├── api/
│   └── app.py                         # Flask API server
├── data/                              # Data storage directory
├── model/                             # Model storage directory
├── requirements.txt                   # Python dependencies
├── demo.py                           # Complete system demo
└── README.md                         # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Complete Demo

```bash
python demo.py
```

The demo will:
- Create synthetic training data
- Train the ANN model
- Test predictions
- Set up authentication
- Test database operations
- Start the API server

### 3. Start API Server Only

```bash
python api/app.py
```

API will be available at `http://localhost:5000`

## 🧠 ANN Model Architecture

### Model Specifications
- **Input**: 128×128×3 images (flattened to 49,152 neurons)
- **Hidden Layer 1**: 512 neurons (ReLU activation)
- **Hidden Layer 2**: 128 neurons (ReLU activation)
- **Output Layer**: 3 neurons (Softmax activation)
- **Classes**: Clean, Moderate, Overflowing

### Training Parameters
- **Optimizer**: Adam (learning_rate=0.001)
- **Loss Function**: Categorical Crossentropy
- **Batch Size**: 32
- **Epochs**: 50+ (20 for demo)

## 🔌 API Endpoints

### Health Check
```http
GET /health
```

### Make Prediction (File Upload)
```http
POST /predict
Content-Type: multipart/form-data

image: [image file]
```

### Make Prediction (Base64)
```http
POST /predict
Content-Type: application/json

{
  "image_base64": "base64_encoded_image_data"
}
```

### Make Prediction (URL)
```http
POST /predict_url
Content-Type: application/json

{
  "image_url": "https://example.com/image.jpg"
}
```

### Model Information
```http
GET /model_info
```

## 🔐 Authentication System

### Demo Users Created

| Email | Password | Role | Description |
|-------|----------|------|-------------|
| `citizen@example.com` | `citizen123` | citizen | Demo citizen user |
| `admin@example.com` | `admin123` | admin | Demo admin user |
| `ashiq@example.com` | `ashiq123` | citizen | Your specific user |

### Usage Example

```python
from utils.mock_auth import MockAuth

auth = MockAuth()

# Login
result = auth.login_user('citizen@example.com', 'citizen123')
if result['success']:
    token = result['token']
    user = result['user']

# Verify token
verify_result = auth.verify_token(token)
```

## 💾 Database Schema

### Report Document Structure

```json
{
  "_id": "report_id",
  "user_id": "user_who_reported",
  "image_url": "https://cdn.example.com/image.jpg",
  "prediction": "Overflowing",
  "location": {
    "lat": 13.0827,
    "long": 80.2707
  },
  "note": "Garbage overflowing in front of bus stop",
  "status": "pending",
  "confidence": 0.85,
  "created_at": "2025-01-08T10:30:00Z",
  "updated_at": "2025-01-08T10:30:00Z"
}
```

### Usage Example

```python
from utils.mongodb_manager import MongoDBManager

db = MongoDBManager()

# Save report
report_id = db.save_report({
    'user_id': 'user_1',
    'image_url': 'https://example.com/image.jpg',
    'prediction': 'Overflowing',
    'location': {'lat': 13.0827, 'long': 80.2707}
})

# Get all reports
reports = db.get_all_reports()

# Update status
db.update_report_status(report_id, 'resolved')
```

## 🛠️ Development

### Adding New Features

1. **Custom Model Architecture**
   - Modify `model/waste_detection_ann.py`
   - Update input shape and layer sizes as needed

2. **Data Preprocessing**
   - Add new preprocessing functions in `utils/data_preprocessing.py`
   - Update image augmentation techniques

3. **API Endpoints**
   - Add new routes in `api/app.py`
   - Include proper error handling

### Testing

```bash
# Run tests
python -m pytest

# Check code style
python -m flake8
python -m black --check .
```

## 🚀 Production Deployment

### 1. Train with Real Data
- Collect real waste images for each class
- Use `utils/data_preprocessing.py` to process images
- Train model with `model/waste_detection_ann.py`

### 2. Use Real MongoDB
- Set `MONGODB_URI` environment variable
- Update connection string in `utils/mongodb_manager.py`

### 3. Production API Server
```bash
# Install gunicorn for production
pip install gunicorn

# Run with gunicorn
gunicorn --bind 0.0.0.0:8000 api.app:api.app
```

## 📊 System Workflow

1. **User uploads image** → Next.js frontend
2. **Image sent to Flask API** → `POST /predict`
3. **ANN model processes image** → `model/waste_detection_ann.py`
4. **Prediction returned** → API response
5. **Report saved to MongoDB** → `utils/mongodb_manager.py`
6. **Admin dashboard displays** → Map visualization

## 🔧 Configuration

### Environment Variables

```bash
# MongoDB connection (optional)
MONGODB_URI=mongodb://localhost:27017/waste_detection_db

# JWT secret key (optional)
JWT_SECRET_KEY=waste_detection_secret_key_2024
```

### Model Configuration

```python
# In model/waste_detection_ann.py
model = WasteDetectionANN(
    input_shape=(128, 128, 3),  # Image dimensions
    num_classes=3              # Number of classes
)
```

## 🎯 Next Steps

1. ✅ **Complete ANN model** - DONE
2. 🔄 **Frontend Development** - Next phase
3. 🔄 **Real dataset collection** - For production
4. 🔄 **Model optimization** - Improve accuracy
5. 🔄 **Real authentication** - Replace mock auth
6. 🔄 **Production deployment** - Docker, cloud hosting

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is for educational/demonstration purposes.

---

**🎉 ANN Model System Complete! Ready for frontend integration.**
