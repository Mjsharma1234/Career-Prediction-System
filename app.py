import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
from flask import Flask, request, jsonify, render_template
from fuzzywuzzy import process

app = Flask(__name__)



# Sample data - replace with your actual data
data = pd.DataFrame({
    'Skill1': ['Python', 'Java', 'C++', 'JavaScript', 'SQL'],
    'Skill2': ['Machine Learning', 'Software Development', 'AI Research', 'Web Development', 'Data Analysis'],
    'Education': ['Masters', 'Bachelors', 'PhD', 'Bachelors', 'Masters'],
    'Career': ['Data Scientist', 'Software Engineer', 'AI Researcher', 'Web Developer', 'Data Analyst']
})

# Train and save model (run once)
def train_and_save_model():
    # Encode categorical data
    label_encoders = {}
    for col in ['Skill1', 'Skill2', 'Education']:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

    career_encoder = LabelEncoder()
    data['Career'] = career_encoder.fit_transform(data['Career'])

    # Train model
    X = data[['Skill1', 'Skill2', 'Education']]
    y = data['Career']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    with open('career_model.pkl', 'wb') as f:
        pickle.dump({
            'model': model,
            'career_encoder': career_encoder,
            'label_encoders': label_encoders
        }, f)

# Load model
def load_model():
    with open('career_model.pkl', 'rb') as f:
        return pickle.load(f)

# Homepage
@app.route('/')
def home():
    return render_template('index.html')  # You'll need to create this template

# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    try:
        model_data = load_model()
        label_encoders = model_data['label_encoders']

        # Get form data
        skill1 = request.form.get('skill1', '').strip()
        skill2 = request.form.get('skill2', '').strip()
        education = request.form.get('education', '').strip()

        # Fuzzy matching
        def find_closest(input_val, encoder_name):
            choices = label_encoders[encoder_name].classes_
            match, score = process.extractOne(input_val, choices)
            return match if score > 70 else None

        skill1_match = find_closest(skill1, 'Skill1')
        skill2_match = find_closest(skill2, 'Skill2')
        education_match = find_closest(education, 'Education')

        if None in [skill1_match, skill2_match, education_match]:
            return jsonify({
                'error': 'Invalid input',
                'valid_options': {
                    'Skill1': list(label_encoders['Skill1'].classes_),
                    'Skill2': list(label_encoders['Skill2'].classes_),
                    'Education': list(label_encoders['Education'].classes_)
                }
            }), 400

        # Prepare features
        features = [
            label_encoders['Skill1'].transform([skill1_match])[0],
            label_encoders['Skill2'].transform([skill2_match])[0],
            label_encoders['Education'].transform([education_match])[0]
        ]

        # Predict
        prediction = model_data['model'].predict([features])[0]
        career = model_data['career_encoder'].inverse_transform([prediction])[0]

        return jsonify({
            'prediction': career,
            'matched_inputs': {
                'Skill1': skill1_match,
                'Skill2': skill2_match,
                'Education': education_match
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Train model on first run (comment out after first run)
    train_and_save_model()

    # Run Flask app
    app.run(debug=True)
