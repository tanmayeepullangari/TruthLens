import pandas as pd
import numpy as np
import pickle
import os
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sys


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocess import preprocess_text


MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
VEC_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')

def create_large_synthetic_dataset(num_samples=2000):
    genuine_openers = [
        "I bought this a few weeks ago.", "Overall a solid purchase.",
        "The product arrived on time.", "I've been using this for a while.",
        "Honestly, I am pleasantly surprised.", "It's exactly as described.",
        "Decent quality for the price.", "My family loves this."
    ]
    genuine_bodies = [
        "The build quality is good but the battery drains a bit fast.",
        "It fits perfectly and looks nice.",
        "It gets the job done without any hassle.",
        "The customer service was helpful when I had an issue.",
        "There are a few minor flaws, but nothing major.",
        "Works really well, I use it every single day."
    ]
    genuine_closers = [
        "I would buy it again.", "Highly recommended.",
        "Four stars because of the shipping delay.", "Overall, very satisfied.",
        "Good value for money.", "Will check out their other products."
    ]

    fake_openers = [
        "BEST PRODUCT EVER IN THE WORLD!!", "OMG I CANNOT BELIEVE THIS WORKS FAST!!",
        "THIS IS A TOTAL SCAM SCAM SCAM!!", "DO NOT BUY THEY STEAL YOUR MONEY!!",
        "EASY MONEY FROM HOME CLICK THIS LINK!!", "PERFECT PERFECT PERFECT LOVE IT!!"
    ]
    fake_bodies = [
        "I instantly made $5000 using this trick click here.",
        "It fixed all my problems in 2 seconds wow.",
        "Absolute garbage terrible thief worst worst worst.",
        "AMAZING AMAZING BUY 100 MORE NOW NOW NOW.",
        "100% GUARANTEE BEST SELLER IN THE UNIVERSE.",
        "never received worst customer service angry do not buy."
    ]
    fake_closers = [
        "10/10 MUST BUY!!", "AVOID AT ALL COSTS SCAM!!",
        "CLICK HERE NOW FREE MONEY!!", "TRUST ME IT IS THE BEST EVER!!",
        "ABSOLUTELY PERFECT FANTASTIC FREE."
    ]

    data = []
    
    for _ in range(num_samples // 2):
        text = f"{random.choice(genuine_openers)} {random.choice(genuine_bodies)} {random.choice(genuine_closers)}"
        data.append({"text": text, "label": 1})
        
    for _ in range(num_samples // 2):
        text = f"{random.choice(fake_openers)} {random.choice(fake_bodies)} {random.choice(fake_closers)}"

        if random.random() > 0.5:
            text += " " + " ".join([random.choice(["BUY NOW", "SCAM", "FREE", "AMAZING", "CLICK LINK", "!!!", "TERRIBLE"]) for _ in range(3)])
        data.append({"text": text, "label": 0})
        

    random.shuffle(data)
    
    df = pd.DataFrame(data)
    
    print("Preprocessing text... (this may take a moment)")
    df['processed_text'] = df['text'].apply(preprocess_text)
    return df

def train():
    print("Generating large synthetic dataset (2000 samples)...")
    df = create_large_synthetic_dataset(num_samples=2000)
    
    print("Vectorizing Text with TF-IDF...")
   
    vectorizer = TfidfVectorizer(max_features=5000, max_df=0.9, min_df=2)
    X = vectorizer.fit_transform(df['processed_text'])
    y = df['label']
    
    print("Training Random Forest model...")
   
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X, y)
    
  
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"Model Training Accuracy: {acc * 100:.2f}%")
    
    print("Saving models...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(clf, f)
        
    with open(VEC_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print(f"Model saved to {MODEL_PATH}")
    print(f"Vectorizer saved to {VEC_PATH}")
    print("Training complete and models are ready to use!")

if __name__ == '__main__':
    train()
