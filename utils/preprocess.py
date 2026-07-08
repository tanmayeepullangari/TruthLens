import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure necessary NLTK data is downloaded
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Preprocess text for NLP ML pipeline:
    1. Lowercase text
    2. Remove punctuation
    3. Tokenize words
    4. Remove stopwords
    5. Lemmatize words
    6. Join back to string
    """
    if not text:
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 3. Tokenize
    try:
        tokens = word_tokenize(text)
    except LookupError:
        nltk.download('punkt', quiet=True)
        tokens = word_tokenize(text)
        
    # 4. Remove Stopwords
    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))
        
    filtered_tokens = [word for word in tokens if word not in stop_words]
    
    # 5. Lemmatize
    try:
        lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    except LookupError:
        nltk.download('wordnet', quiet=True)
        lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    
    # 6. Join back to string
    return " ".join(lemmatized_tokens)
