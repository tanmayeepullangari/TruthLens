from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import pickle
import numpy as np
from werkzeug.utils import secure_filename

from utils.preprocess import preprocess_text
from utils.ocr import extract_text_from_image
from utils.explain import explain_prediction
from utils.similarity import check_similarity
from utils.logger import init_db, log_prediction, get_all_logs, delete_log, get_stats
from utils.sentiment import check_rating_mismatch

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

init_db()


MODEL_PATH = os.path.join('model', 'model.pkl')
VEC_PATH = os.path.join('model', 'vectorizer.pkl')

clf = None
vec = None

def load_models():
    global clf, vec
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        with open(MODEL_PATH, 'rb') as f:
            clf = pickle.load(f)
        with open(VEC_PATH, 'rb') as f:
            vec = pickle.load(f)
            
load_models()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    if not clf or not vec:
        load_models()
        if not clf or not vec:
            return render_template('result.html', error="Model not trained. Please run 'python model/train_model.py'.")

    text_input = request.form.get('text', '').strip()
    image_file = request.files.get('image')
    rating_input = request.form.get('rating', '')
    
    extracted_text = ""
    
    if image_file and allowed_file(image_file.filename):
        filename = secure_filename(image_file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image_file.save(filepath)
        extracted_text = extract_text_from_image(filepath)
        try:
            os.remove(filepath)
        except:
            pass
            
    combined_text = text_input
    if extracted_text:
        combined_text = combined_text + " " + extracted_text if combined_text else extracted_text
        
    combined_text = combined_text.strip()
    
    if not combined_text:
        return render_template('result.html', error="No valid text or image provided.")
        
    processed = preprocess_text(combined_text)
    if not processed:
        return render_template('result.html', error="Text could not be processed (e.g., only contained stop words or punctuation).", original_text=combined_text)
        
    vectorized_text = vec.transform([processed])
    
    pred_label = clf.predict(vectorized_text)[0] # 1 or 0
    probabilities = clf.predict_proba(vectorized_text)[0]
    
    prediction_text = "Genuine" if pred_label == 1 else "Fake"
    confidence = float(np.max(probabilities)) * 100
    
   
    risk_level = "Low Risk"
    if prediction_text == "Fake":
        if confidence > 80:
            risk_level = "High Risk"
        elif confidence >= 60:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"
    

    explanation = explain_prediction(processed, vec, clf, pred_label, top_n=5)
    
    is_similar, max_sim = check_similarity(vectorized_text, vec)
    
    
    is_mismatch, mismatch_reason = check_rating_mismatch(combined_text, rating_input)
    if is_mismatch:
        risk_level = "High Risk" 

    
   
    log_prediction(combined_text, prediction_text, confidence, risk_level, max_sim)
    
    return render_template('result.html',
                           original_text=combined_text,
                           prediction=prediction_text,
                           confidence=round(confidence, 2),
                           risk_level=risk_level,
                           explanation=explanation,
                           is_similar=is_similar,
                           max_sim=round(max_sim * 100, 2),
                           is_mismatch=is_mismatch,
                           mismatch_reason=mismatch_reason)

@app.route('/admin')
def admin():
    stats = get_stats()
    logs = get_all_logs()
    return render_template('admin.html', stats=stats, logs=logs)

@app.route('/admin/delete/<int:log_id>', methods=['POST'])
def delete_log_route(log_id):
    delete_log(log_id)
    return redirect(url_for('admin'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
