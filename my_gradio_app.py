import gradio as gr
import joblib
import numpy as np
import pandas as pd

model = joblib.load('Loan_approval_pipeline.pkl')

def predict(no_of_dependents, education, self_employed, income_annum, loan_amount, loan_term, cibil_score, residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value):
    data=np.array([[no_of_dependents, education, self_employed, income_annum, loan_amount, loan_term, cibil_score, residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value]])
    prediction = model.predict(data)  # Make a prediction using the loaded model
    probability = model.predict_proba(data)  # Get the probability of approval
    confidence = round(np.max(probability) * 100,2)  # Calculate confidence percentage
    
    if prediction[0] == 1 :
        return f'Loan Approved and confidence :{confidence}%'  # Determine the result based on the prediction
    else:
        return f'Loan Rejected and confidence :{confidence}%'  # Determine the result based on the prediction
    
    

    

interface = gr.Interface(
    fn= predict,
    inputs=[gr.Number(label='no of dependents'),
            gr.Number(label='education'),
            gr.Number(label='self-employed'),
            gr.Number(label='income_annum'),
            gr.Number(label='loan_amount'),
            gr.Number(label='loan_term'),
            gr.Number(label='cibil_score'),
            gr.Number(label='residential_assets_value'),
            gr.Number(label='commercial_assets_value'),
            gr.Number(label='luxury_assets_value'),
            gr.Number(label='bank_asset_value')],
    outputs= [gr.Textbox(label='Predicted Loan staus')],
    title='Loan Approval Prediction using Gradio'
    
) 

interface.launch()