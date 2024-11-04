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
import numpy as np
import argparse
import joblib

from tqdm import tqdm
from train import apply_representation

def simulate_new_df(df, fraction) -> pd.DataFrame:
    return df.sample(frac=fraction, random_state=1).reset_index(drop=True)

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

    parser = argparse.ArgumentParser(description="script that performs the inference pipeline from a new xlsx file")
    #MANDATORY ARGUMENTS:
    parser.add_argument("--input_file_path", type=str, help="path of the .xlsx file to make inference")
    parser.add_argument("--model_path", type=str, help="path of the best performing pre-trained model to use")
    parser.add_argument("--encoder_path", type=str, help="path of the tokenizer related to the model experiment")
   
    args = parser.parse_args()
    input_file_path = args.input_file_path
    model_path = args.model_path
    encoder_path = args.encoder_path
    if input_file_path.endswith('.xlsx'):
        input_df = pd.read_excel(input_file_path) 
    elif input_file_path.endswith('csv'):
        input_df = pd.read_csv(input_file_path)
    output_df = input_df[['Text']]
    loaded_model = joblib.load(model_path)
    loaded_encoder = joblib.load(encoder_path)
    
    #WE ARE DOING SIMULATE_NEW_DF JUST BECAUSE WE ARE USING UNIFIED_DATASET
    #output_df = simulate_new_df(output_df, 0.15)

    embedded_df = output_df.copy(deep=True)

    print('-----------------TEXT EMBEDDING OPERATION------------------------------')
    embedded_df = encode_features(embedded_df)

    print('---------------------INFERENCE PHASE-----------------------------------')
    y_pred = loaded_model.predict(embedded_df)
    y_pred_prob = loaded_model.predict_proba(embedded_df).max(axis=1)
    y_pred_PICs = loaded_encoder.inverse_transform(y_pred)

    output_df['PIC'] = [str(pred[0]) for pred in y_pred_PICs]
    output_df['Confidence'] = y_pred_prob

    #MOMENTARILTY SAVING IT AS A XLSX
    output_path = os.path.join(os.getcwd(), 'output_example_val.xlsx')
    output_df.to_excel(output_path, index=False)


    


