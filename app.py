# app.py
# This is the main Flask web application file.
# It handles:
#   - Rendering the homepage (GET /)
#   - Processing form submission (POST /)
#   - Calling the ML model to get predictions
#   - Returning results to the HTML template

from flask import Flask, render_template, request
from model import predict, load_model

# Initialize the Flask application
app = Flask(__name__)

# Load the model ONCE when the app starts (efficient — no reloading per request)
print("[INFO] Loading model into Flask app...")
model, vectorizer = load_model()
print("[INFO] Model ready!")


@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Main route for the web app.
    GET  → Show the empty form
    POST → Process the submitted text, run prediction, show result
    """
    result = None       # Will hold prediction label
    confidence = None   # Will hold confidence percentage
    all_probs = None    # Will hold all class probabilities
    user_text = ''   
       # Will echo back the user's input
    keywords = None    # Will hold important keywords

    if request.method == 'POST':
        # Get the text typed by the user from the HTML form
        user_text = request.form.get('post_text', '').strip()

        if user_text:
            # Call the predict function from model.py
            result, confidence, all_probs, keywords = predict(user_text, model, vectorizer)
    # Render the template and pass all variables to it
    return render_template(
    'index.html',
    result=result,
    confidence=confidence,
    all_probs=all_probs,
    user_text=user_text,
    keywords=keywords
)

# Run the Flask development server
if __name__ == '__main__':
    # debug=True auto-reloads when you save changes (great for development)
    app.run(debug=True, port=5000)
