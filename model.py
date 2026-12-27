# model.py
# This file handles all machine learning tasks:
# - Loading and preprocessing data
# - Training the model
# - Making predictions with confidence scores

import re
import string
import pickle
import os
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')
ACCURACY_PATH = os.path.join(BASE_DIR, 'accuracy.txt')
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, 'data.csv')

# Configure NLTK data paths so this works locally and on read-only serverless hosts
LOCAL_NLTK_DIR = os.path.join(BASE_DIR, 'nltk_data')
TMP_NLTK_DIR = os.path.join(tempfile.gettempdir(), 'nltk_data')
for _nltk_dir in (LOCAL_NLTK_DIR, TMP_NLTK_DIR):
    if _nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, _nltk_dir)


def _ensure_nltk_data():
    """Download required NLTK corpora only if they are not already available."""
    resources = [
        ('corpora/stopwords', 'stopwords'),
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('corpora/wordnet', 'wordnet'),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            os.makedirs(TMP_NLTK_DIR, exist_ok=True)
            nltk.download(package_name, download_dir=TMP_NLTK_DIR, quiet=True)


_ensure_nltk_data()

lemmatizer = WordNetLemmatizer()

# ── 1. Preserve negation words during stopword filtering ──────────────────────
#    The standard NLTK stopword list includes "not", "no", "nor", "never".
#    We discard them here so they survive the stopword removal step.
stop_words = set(stopwords.words('english'))
NEGATION_WORDS = {"not", "no", "nor", "never", "neither", "nobody",
                  "nothing", "nowhere", "hardly", "barely", "scarcely"}
stop_words -= NEGATION_WORDS          # <-- critical: keep negation words alive


# ── 2. Antonym lookup table ────────────────────────────────────────────────────
#    Maps common adjectives/adverbs to their semantic opposites.
#    Extend this dict to cover your dataset's vocabulary.
#    Keys should be lemmatized (base) forms so they match after lemmatization.
ANTONYM_MAP = {
    # positive → negative antonyms
    "good":        "bad",
    "great":       "terrible",
    "nice":        "unpleasant",
    "happy":       "sad",
    "better":      "worse",
    "best":        "worst",
    "wonderful":   "awful",
    "amazing":     "terrible",
    "love":        "hate",
    "like":        "dislike",
    "excellent":   "poor",
    "easy":        "difficult",
    "fast":        "slow",
    "safe":        "dangerous",
    "honest":      "dishonest",
    "smart":       "stupid",
    "clean":       "dirty",
    "cheap":       "expensive",
    "friendly":    "unfriendly",
    "helpful":     "unhelpful",
    "effective":   "ineffective",
    "reliable":    "unreliable",
    "enjoyable":   "unenjoyable",
    # negative → positive antonyms (double negation: "not bad" → "good")
    "bad":         "good",
    "terrible":    "great",
    "awful":       "wonderful",
    "ugly":        "beautiful",
    "slow":        "fast",
    "difficult":   "easy",
    "wrong":       "right",
    "poor":        "excellent",
    "boring":      "interesting",
    "painful":     "pleasant",
}

# How many words after a negation trigger to flip (the "negation scope")
NEGATION_SCOPE = 3


# ── 3. Contraction expansion ──────────────────────────────────────────────────
#    Expand contractions FIRST so "isn't", "won't", "can't" become
#    "is not", "will not", "cannot" — making negation detection reliable.
CONTRACTIONS = {
    r"\bwon't\b":    "will not",
    r"\bcan't\b":    "cannot",
    r"\bcannot\b":   "can not",
    r"\bdon't\b":    "do not",
    r"\bdoesn't\b":  "does not",
    r"\bdidn't\b":   "did not",
    r"\bisn't\b":    "is not",
    r"\baren't\b":   "are not",
    r"\bwasn't\b":   "was not",
    r"\bweren't\b":  "were not",
    r"\bhadn't\b":   "had not",
    r"\bhasn't\b":   "has not",
    r"\bhaven't\b":  "have not",
    r"\bwouldn't\b": "would not",
    r"\bcouldn't\b": "could not",
    r"\bshouldn't\b":"should not",
    r"\bmustn't\b":  "must not",
    r"\bneedn't\b":  "need not",
    r"\bdaren't\b":  "dare not",
    r"\bn't\b":      " not",       # catch-all for remaining n't patterns
}

def expand_contractions(text: str) -> str:
    """Expand contractions so negation words are explicit tokens."""
    for pattern, replacement in CONTRACTIONS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ── 4. Token-level negation scope handler ─────────────────────────────────────
#    After tokenization, scans for negation triggers and flips the antonym
#    of the next NEGATION_SCOPE content words. The negation trigger itself
#    is consumed (dropped) because its semantic signal is now baked into
#    the flipped token — keeping the feature space clean for TF-IDF.
def apply_negation_scope(tokens: list[str]) -> list[str]:
    """
    Walk through tokens. When a negation word is found:
      - Start a countdown (scope window).
      - For each subsequent content word within the window:
          * If it has a known antonym → replace with antonym.
          * Otherwise → prefix with 'not_' to create a new negated feature.
      - Reset scope at sentence boundaries (. , ; ! ?)
    """
    result = []
    scope_remaining = 0

    for token in tokens:
        # Sentence boundary resets negation scope
        if token in {'.', ',', ';', '!', '?'}:
            scope_remaining = 0
            continue                    # punctuation not needed by TF-IDF

        if token in NEGATION_WORDS:
            scope_remaining = NEGATION_SCOPE   # open the negation window
            # Do NOT append the negation word itself — its meaning is
            # transferred to the next token(s) via flip or not_ prefix.
            continue

        if scope_remaining > 0:
            lemma = lemmatizer.lemmatize(token)   # lemmatize before lookup
            if lemma in ANTONYM_MAP:
                result.append(ANTONYM_MAP[lemma]) # semantic flip: not good → bad
            else:
                result.append(f"not_{token}")     # structural prefix: not_tasty
            scope_remaining -= 1
        else:
            result.append(token)

    return result


# ── 5. Main preprocessing pipeline ───────────────────────────────────────────
#
#  ORDER MATTERS — here is why each step is placed where it is:
#
#  Step 1  Lowercase          — normalise case before any pattern matching
#  Step 2  Expand contractions— make "isn't" → "is not" BEFORE removing punct
#  Step 3  Strip URLs/numbers — noise removal; safe before negation work
#  Step 4  Reduce elongation  — "sooooo" → "so" before tokenisation
#  Step 5  Tokenise           — split into words (preserves punct for scope reset)
#  Step 6  Negation scope     — operate on TOKEN LIST, before stopword removal
#                               so negation words are still present as triggers
#  Step 7  Stopword removal   — remove stopwords AFTER negation is handled
#  Step 8  Lemmatize          — base forms improve TF-IDF feature matching
#
def preprocess_text(text: str) -> str:
    # Step 1 — Lowercase
    text = text.lower()

    # Step 2 — Expand contractions (must happen before punctuation removal)
    text = expand_contractions(text)

    # Step 3 — Remove URLs and numbers
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)

    # Step 4 — Reduce character elongation ("greaaaat" → "great")
    text = re.sub(r'(.)\1{2,}', r'\1', text)

    # Step 5 — Tokenise (keep punctuation tokens; used as scope-reset markers)
    tokens = word_tokenize(text)

    # Step 6 — Apply negation scope (BEFORE stopword removal)
    #           Negation words must still be present in the token list here.
    tokens = apply_negation_scope(tokens)

    # Step 7 & 8 — Remove stopwords + lemmatize remaining tokens
    cleaned = []
    for word in tokens:
        if word.startswith("not_"):
            # Preserve not_ prefixed tokens unchanged — they are new features
            cleaned.append(word)
        elif word not in stop_words and word not in string.punctuation:
            cleaned.append(lemmatizer.lemmatize(word))

    return " ".join(cleaned)# ─────────────────────────────────────────────
# STEP 2: LOAD DATA
# ─────────────────────────────────────────────

def load_data(filepath=DEFAULT_DATA_PATH):
    """
    Load the CSV dataset and apply preprocessing to each text entry.
    Returns features (X) and labels (y).
    """
    import pandas as pd
    df = pd.read_csv(filepath)

    # Apply preprocessing to every row in the 'text' column
    df['clean_text'] = df['text'].apply(preprocess_text)

    X = df['clean_text']   # Features: the cleaned text
    y = df['sentiment']         # Target: hate_speech / spam / normal

    return X, y


# ─────────────────────────────────────────────
# STEP 3: TRAIN THE MODEL
# ─────────────────────────────────────────────

def train_model(data_path=DEFAULT_DATA_PATH):
    """
    Train a Logistic Regression model using TF-IDF features.
    Saves the trained model and vectorizer to disk as .pkl files.
    Returns accuracy on the test set.
    """
    print("[INFO] Loading data...")
    X, y = load_data(data_path)

    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # TF-IDF Vectorizer: converts text into numerical feature vectors
    # - ngram_range=(1,2): considers single words AND word pairs (bigrams)
    # - max_features=5000: only keep top 5000 most useful terms
    print("[INFO] Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)

    # Fit on training data and transform it
    X_train_vec = vectorizer.fit_transform(X_train)

    # Only transform test data (don't fit again — prevents data leakage)
    X_test_vec = vectorizer.transform(X_test)

    # Logistic Regression classifier
    # - max_iter=1000: allow enough iterations to converge
    # - C=1.0: regularization strength (default)
    print("[INFO] Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train_vec, y_train)

    # Evaluate accuracy on test set
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    # Save accuracy to file
    with open(ACCURACY_PATH, 'w') as f:
        f.write(str(round(accuracy * 100, 2)))
    print(f"[INFO] Model Accuracy: {accuracy * 100:.2f}%")
    print("\n[INFO] Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save model and vectorizer to disk so Flask app can load them
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)

    print("[INFO] Model and vectorizer saved to disk.")
    return round(accuracy * 100, 2)


# ─────────────────────────────────────────────
# STEP 4: LOAD SAVED MODEL
# ─────────────────────────────────────────────

def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("[INFO] No saved model found. Training now...")
        accuracy = train_model()
    else:
        # Load accuracy from file
        if os.path.exists(ACCURACY_PATH):
            with open(ACCURACY_PATH, 'r') as f:
                accuracy = float(f.read())
        else:
            accuracy = None
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)

    return model, vectorizer

# ─────────────────────────────────────────────
# STEP 5: PREDICT FUNCTION
# ─────────────────────────────────────────────

def predict(text, model=None, vectorizer=None):
    """
    Predict the category of a given social media post.
    Returns:
      - label: 'hate_speech', 'spam', or 'normal'
      - confidence: percentage confidence score (0–100)
      - all_probs: dictionary with confidence for all classes
    """
    # Load model if not provided
    if model is None or vectorizer is None:
        model, vectorizer = load_model()

    # Preprocess the input text the same way as training data
    clean = preprocess_text(text)

    # Convert text to TF-IDF vector
    vec = vectorizer.transform([clean])

    # Get class prediction
    label = model.predict(vec)[0]

    # Get probability scores for each class
    probs = model.predict_proba(vec)[0]
    # Always get feature names and TF-IDF scores (needed for fallback)
    feature_names = vectorizer.get_feature_names_out()
    scores = vec.toarray()[0]

    # Step 1: Try to find sentiment keywords in the cleaned text
    SENTIMENT_WORDS = {
        'positive': ['love', 'happy', 'amazing', 'great', 'best', 'awesome'],
        'negative': ['hate', 'bad', 'worst', 'terrible', 'awful', 'useless']
    }
    words = clean.split()
    important_words = [
        w for w in words
        if w in SENTIMENT_WORDS['positive'] or w in SENTIMENT_WORDS['negative']
    ]

    # Step 2: Fallback — use top TF-IDF words if no sentiment words found
    if not important_words:
        top_indices = scores.argsort()[-3:][::-1]
        important_words = [feature_names[i] for i in top_indices if scores[i] > 0]

    # Step 3: Filter out short/common words and keep top 3
    IGNORE_WORDS = {
        'i', 'you', 'this', 'that', 'is', 'are', 'was', 'were',
        'people', 'person', 'thing', 'it', 'and', 'the'
    }
    important_words = [w for w in important_words if w not in IGNORE_WORDS and len(w) > 3]
    important_words = important_words[:3]

    class_names = model.classes_

    # Build a dictionary: {class_name: confidence_percentage}
    all_probs = {
        cls: round(prob * 100, 2)
        for cls, prob in zip(class_names, probs)
    }

    # Confidence for the predicted label
    confidence = all_probs[label]
    
    return label, confidence, all_probs, important_words


# ─────────────────────────────────────────────
# QUICK TEST (run model.py directly to train)
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=== Training Smart Social Media Detection Model ===\n")
    acc = train_model()
    print(f"\n✅ Training complete! Accuracy: {acc:.2f}%")

    # Quick test predictions
    test_texts = [
        "You are disgusting and I hate everything about you",
        "Click here to claim your free prize now!!!",
        "Had a wonderful time at the park today with family"
    ]

    print("\n=== Sample Predictions ===")
    model, vectorizer = load_model()
    for t in test_texts:
        label, conf, all_probs, keywords = predict(t, model, vectorizer)
        print(f"\nText: {t}")
        print(f"→ Prediction: {label.upper()} ({conf}% confidence)")
        print(f"  All scores: {all_probs}")

