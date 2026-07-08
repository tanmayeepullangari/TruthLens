from sklearn.metrics.pairwise import cosine_similarity
from utils.logger import get_recent_reviews

def check_similarity(text_vector, vectorizer, threshold=0.85):
    """
    Fake Pattern Detection:
    Checks if the current review is highly similar to past reviews in the database.
    
    Returns:
    (is_similar: bool, max_similarity: float)
    """
    recent_texts = get_recent_reviews(limit=50) 
    if not recent_texts:
        return False, 0.0
        
    past_vectors = vectorizer.transform(recent_texts)
    
   
    similarities = cosine_similarity(text_vector, past_vectors)[0]
   
    max_sim = float(max(similarities)) if len(similarities) > 0 else 0.0
    
    return max_sim >= threshold, max_sim
