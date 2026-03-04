

## 🚀 Quick Start

### Using Docker (Recommended)
```bash
# 1. Clone the repository
git clone https://github.com/sabsoo99/sports-commentary-ai.git
cd sports-commentary-ai

# 2. Download model files (see above) and extract

# 3. Start with Docker Compose
docker-compose up -d

# 4. Access the application
# Backend API: http://localhost:8000/docs
# Frontend: http://localhost:8080 (after running Flutter)
```

### Local Development
```bash
# Backend
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements_final.txt
uvicorn app.main:app --reload

# Frontend (in another terminal)
cd frontend
flutter run -d chrome
```

## 📁 Project Structure
```
sports-commentary-ai/
├── backend/
│   ├── app/
│   │   ├── api/                 # API endpoints
│   │   ├── core/                 # Core modules
│   │   │   ├── detection/        # YOLOv8 object detection
│   │   │   ├── tracking/         # ByteTrack tracking
│   │   │   ├── action_recognition/ # LSTM action recognition
│   │   │   └── nlp/              # T5 commentary generation
│   │   └── models/               # Database models
│   ├── data/                      # Uploads and temp files
│   └── requirements.txt
├── frontend/                      # Flutter web frontend
├── docker-compose.yml              # Docker composition
├── Dockerfile                      # Docker build file
└── README.md                       # This file
```

## 📄 License
MIT

## 👩‍💻 Author
Sabrina
