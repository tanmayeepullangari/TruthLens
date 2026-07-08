# TruthLens - Smart Fake Review Detection System

TruthLens is a multi-modal fake review detection system that identifies misleading or fraudulent reviews using NLP, OCR, Machine Learning, and Explainable AI (XAI).

## Features
- **Multi-Modal Input:** Accepts text directly or extracts text from images via OCR.
- **Explainable AI (XAI):** Highlights suspicious words and provides top contributing factors to give context to its predictions.
- **Confidence Risk Scoring:** Returns Low, Medium, or High Risk, instead of just a binary result.
- **Similarity Scanning:** Prevents duplicate spam by checking historical records via TF-IDF cosine similarity.
- **Admin Dashboard:** Review and manage historical scan metrics.

## Setup Instructions

### Prerequisites
1. **Python 3.9+**
2. **Tesseract OCR**: Required for image text extraction.
   - *Windows*: Download and install from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki).
   - *Mac*: `brew install tesseract`
   - *Linux*: `sudo apt-get install tesseract-ocr`

### Installation
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download NLTK data:
   The application will automatically attempt to download required NLTK datasets (`punkt`, `stopwords`) on first run.

3. Initial Model Training:
   Before running the app, train the initial ML models using our synthetic dataset:
   ```bash
   python model/train_model.py
   ```

4. Run the Application:
   ```bash
   python app.py
   ```

5. Access the Web App:
   Open your browser to `http://localhost:5000`

### Optional Configurations
- If Tesseract is not added to your system PATH (especially on Windows), you may need to update `utils/ocr.py` to point directly to the executable (e.g., `pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'`).
