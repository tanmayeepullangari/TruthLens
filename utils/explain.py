def explain_prediction(text, vectorizer, clf, prediction, top_n=5):
    """
    Explainable AI (XAI) Module: 
    Explains the prediction by highlighting the top highest weighted words 
    in the TF-IDF representation that contributed to the classification.
    """
    if not text:
        return []

    # Vectorize input text
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    
    # Get non-zero elements (words that exist in the text)
    nonzero_indices = vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return []
        
    word_weights = []

    # Logistic Regression has 'coef_' property
    if hasattr(clf, 'coef_'):
        coef = clf.coef_[0]
        for idx in nonzero_indices:
            weight = vec[0, idx]
            importance = coef[idx] * weight
            word_weights.append((feature_names[idx], importance))
            
        # Assuming binary: 1 is usually Genuine, 0 is Fake.
        # If the class is 1 (Genuine), sort by highest positive.
        # If class is 0 (Fake), sort by most negative.
        if prediction == 1:
            # Positive importance
            word_weights.sort(key=lambda x: x[1], reverse=True)
            return [{'word': w[0], 'importance': w[1], 'type': 'positive'} for w in word_weights[:top_n]]
        else:
            # Negative importance
            word_weights.sort(key=lambda x: x[1])
            return [{'word': w[0], 'importance': abs(w[1]), 'type': 'negative'} for w in word_weights[:top_n]]

    # For other models like Naive Bayes, fallback to top TF-IDF words
    else:
        for idx in nonzero_indices:
            weight = vec[0, idx]
            word_weights.append((feature_names[idx], weight))
        
        word_weights.sort(key=lambda x: x[1], reverse=True)
        return [{'word': w[0], 'importance': w[1], 'type': 'neutral'} for w in word_weights[:top_n]]
