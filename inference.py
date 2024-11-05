"""
Script that receives an .xlsx file, removes all the columns except the one with
text, apply to that database the inference pipeline:
    - where the BERT model is called to do the embeddings
    - the embeddings are fed to the pre-trained MLPClassifier that assign PIC
After that a new csv is created with the original text, the assigned PIC and the
condifidence score of the prediction. Then .csv is saved as a .xlsx file in the
output folder.
"""

import pandas as pd
import os
import io
import numpy as np
import argparse
import joblib
import ipywidgets as widgets

from tqdm import tqdm
from google.colab import files, output
from IPython.display import HTML, display
from train import apply_representation
from aggregator import clean_string, adjust_pics

def simulate_new_df(df, fraction) -> pd.DataFrame:
    return df.sample(frac=fraction, random_state=1).reset_index(drop=True)

def handle_upload(file_content):
    with io.BytesIO(file_content['content']) as f:
        # Load content as a DataFrame for demonstration (assuming CSV file)
        UPLOADED_DF_GLOBAL = pd.read_excel(f)
        GLOBAL_XSLX = pd.ExcelFile(f)

# Function to create a download button
def create_download_button(file_path, button_text="Download Excel File"):
    return HTML(f'''
        <a href="/content/{file_path}" download="{file_path}">
            <button style="
                background-color: #4CAF50; /* Green background */
                border: none; /* Remove borders */
                color: white; /* White text */
                padding: 15px 32px; /* Some padding */
                text-align: center; /* Centered text */
                text-decoration: none; /* Remove underline */
                display: inline-block; /* Make the button inline-block */
                font-size: 16px; /* Increase font size */
                margin: 4px 2px; /* Some space around */
                cursor: pointer; /* Pointer/hand icon on hover */
                border-radius: 8px; /* Rounded corners */
            ">{button_text}</button>
        </a>
    ''')

def apply_BERT_embedding(text_in_row) -> list:
    #print(type(text_in_row))
    return apply_representation(text=text_in_row, text_representation='bert')

def encode_features(df) -> pd.DataFrame:
    print('df shape is--->', df.shape)
    rows_list = []
    list_index = []
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        text = row['Text']
        list_embeddings = apply_BERT_embedding(text)
        rows_list.append(list_embeddings)
        list_index.append(index)
    
    embedding_size = len(rows_list[0])
    list_columns = [f"embedding_{i}" for i in range(embedding_size)]
    df = pd.DataFrame(rows_list, columns=list_columns, index=list_index)
    return df

if __name__=="__main__":

    UPLOADED_DF_GLOBAL = None
    GLOBAL_XSLX = None
    model_path = "/content/drive/MyDrive/RESULTS/MLP4/MLP4_model.joblib"
    encoder_path = "/content/drive/MyDrive/RESULTS/MLP4/MLP4_encoder.joblib"

    # Custom HTML and CSS for the upload button
    upload_button_html = """
            <div style="display: flex; flex-direction: column; align-items: center; margin-top: 20px;">
                <label for="file-input" style="
                    background-color: #4CAF50;
                    color: white;
                    padding: 10px 20px;
                    border: none;
                    border-radius: 5px;
                    cursor: pointer;
                    font-size: 16px;">
                    Upload File
                </label>
                <input type="file" id="file-input" style="display: none;">
            </div>

            <script>
                document.getElementById('file-input').addEventListener('change', function(event) {
                    let file = event.target.files[0];
                    google.colab.kernel.invokeFunction('upload_file', [file], {});
                });
            </script>"""

    uploaded = files.upload()
    # Register the custom callback for JavaScript event handling
    output.register_callback('upload_file', handle_upload)
    # Display the custom HTML button
    display(HTML(upload_button_html))

    sheet_names = GLOBAL_XSLX.sheet_names


    output_df = UPLOADED_DF_GLOBAL[['Text']]
    loaded_model = joblib.load(model_path)
    loaded_encoder = joblib.load(encoder_path)
    embedded_df = output_df.copy(deep=True)

    print('-----------------CONTROLLO DEI DATI DI INGRESSO------------------------------')
    embedded_df.dropna(inplace=True)
    if 'Text' not in list(embedded_df.columns):
        print(f"ERRORE il file non contiene 'Text' come colonna, le colonne sono-->{list(embedded_df.columns)} ")
    elif len(sheet_names)!=1 or 'RFP' not in sheet_names:
        print("ERRORE il file excel caricato deve essere composto in uno dei seguenti modi:\n - un foglio Excel unico \n - più fogli, con quello da processare chiamato 'RFP' ")
    else:
        print('-----------------INFERENZA IN CORSO------------------------------')
        embedded_df = encode_features(embedded_df)
        y_pred = loaded_model.predict(embedded_df)
        y_pred_prob = loaded_model.predict_proba(embedded_df).max(axis=1)
        y_pred_PICs = loaded_encoder.inverse_transform(y_pred)

        output_df['PIC'] = [str(pred[0]) for pred in y_pred_PICs]
        output_df['Confidence'] = y_pred_prob

        output_file_name = 'processed_file.xlsx'
        output_df.to_excel(output_file_name, index=False)
        create_download_button(output_file_name)

        


    


