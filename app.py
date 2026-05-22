import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

model = joblib.load('Loan_approval_pipeline.pkl')

app = Flask(__name__)

@app.route('/')   #To run application
def home():
    return "<h1>Welcome to the Loan Approval Prediction using Flask API!</h1>"

@app.route('/predict', methods=['POST'])  #To predict the output
def predict():
    data = request.get_json()  # Get the input data as JSON
    feature = np.array([[ data['no_of_dependents'],
                          data['education'],
                          data['self_employed'],
                          data['income_annum'],
                          data['loan_amount'],
                          data['loan_term'],
                          data['cibil_score'],
                          data['residential_assets_value'],
                          data['commercial_assets_value'],
                          data['luxury_assets_value'] ,
                          data['bank_asset_value'],
                           ]])  # Extract features from the input data
    
    prediction = model.predict(feature)  # Make a prediction using the loaded model
    probability = model.predict_proba(feature)  # Get the probability of approval
    result = 'Loan Approved' 
    
    if prediction[0] == 0 :
        result = 'Loan Rejected'  # Determine the result based on the prediction

    confidence = round(np.max(probability) * 100,2)  # Calculate confidence percentage
    return jsonify({'preidction': result, 'confidence': confidence})  # Return the result and confidence as JSON

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)  # Run the Flask application in debug mode