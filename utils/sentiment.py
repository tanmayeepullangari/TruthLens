from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    """
    Returns sentiment scores for the text and a general sentiment label.
    Scores contain 'neg', 'neu', 'pos', and 'compound'.
    Compound score is between -1 (most negative) and +1 (most positive).
    """
    scores = analyzer.polarity_scores(text)
    
    if scores['compound'] >= 0.05:
        sentiment_label = "Positive"
    elif scores['compound'] <= -0.05:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"
        
    return scores, sentiment_label

def check_rating_mismatch(text, rating):
    """
    Checks if a given star rating (1-5) mismatched the text sentiment.
    Returns (True/False, reason_string)
    """
    if not rating:
        return False, ""
        
    try:
        rating = int(rating)
    except ValueError:
        return False, ""
        
    scores, sentiment_label = analyze_sentiment(text)
    
    # 5 Stars but Highly Negative text
    if rating >= 4 and sentiment_label == "Negative" and scores['compound'] < -0.2:
        return True, f"Mismatch Detected: Review gave {rating} stars but text sentiment is highly Negative."
        
    # 1 Star but Highly Positive text
    if rating <= 2 and sentiment_label == "Positive" and scores['compound'] > 0.2:
        return True, f"Mismatch Detected: Review gave {rating} stars but text sentiment is highly Positive."
        
    return False, ""
