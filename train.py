"""
Script that creates the function to store and save the different embeddings
"""

import pandas as pd
import os
import numpy as np
import json
import argparse
import torch

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.neural_network import MLPClassifier
from transformers import AutoTokenizer, AutoModel


def apply_representation(text, text_representation) -> list:
    empty_list = []
    if text_representation=="bert":
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        model = AutoModel.from_pretrained('bert-base-uncased')
        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
            return outputs.last_hidden_state.mean(dim=1).squeeze().numpy().tolist()

    else:
        return empty_list
    
def generate_and_save_representation(df, output_path) -> None:
    with open(output_path, 'w') as jsonl_file:
        for index, row in tqdm(df.iterrows(), total=df.shape[0]):
            output_dict = {}
            output_dict[row['code']] = apply_representation(row['Text'], text_representation)
            jsonl_file.write(json.dumps(output_dict) + '\n')

def retrieve_embedding(jsonl_file, code_id_row) -> list:
        list_embedding = []
        for line in jsonl_file:
            dict_content = json.loads(line.strip())
            code_id = list(dict_content.keys())[0]
            if code_id_row == code_id:
                list_embedding = list(dict_content.values())[0]
                break
        
        return list_embedding

def encode_features(representation_input_path, df) -> pd.DataFrame:
    rows_list = []
    list_index = []
    with open(representation_input_path, 'r') as jsonl_file:
        jsonl_data = list(jsonl_file)
        for index, row in tqdm(df.iterrows(), total=df.shape[0]):
            code_id = row['code']
            list_embeddings = retrieve_embedding(jsonl_data, code_id)
            rows_list.append(list_embeddings)
            list_index.append(index)
    
    embedding_size = len(rows_list[0])
    print(embedding_size)
    list_columns = [f"embedding_{i}" for i in range(embedding_size)]
    df = pd.DataFrame(rows_list, columns=list_columns, index=list_index)
    return df
    
def clean_df_for_split(df) -> pd.DataFrame:
    value_counts = df['PIC'].value_counts()
    dict_pic_to_remove = {row: value for row, value in value_counts.items() if value <2}
    if dict_pic_to_remove:
        print(f'right now we have {df.shape[0]} lines, we remove the items with PIC assigned less than 1 time...')
        df = df[~df['PIC'].isin(dict_pic_to_remove)]
        print(f' the final number of lines is -->{df.shape[0]}')
    return df


    

if __name__=="__main__":

    parser = argparse.ArgumentParser(description="script that performs the train pipeline")
    parser.add_argument("--input_dataset", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/training.csv",
                    help="path of the training dataset that is further divided into train and validation")
    parser.add_argument("--representation_input_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/bert_embeddings.jsonl",
                    help="path to the text representation used to pre-process text")
    parser.add_argument("--text_representation", type=str, default="bert", choices=['bert','tfidf'],
                    help="type of text_representation to be used")

    args = parser.parse_args()
    input_dataset_path = args.input_dataset
    representation_input_path = args.representation_input_path
    text_representation = args.text_representation
    encoder = OneHotEncoder(sparse_output=False)
    classifier = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500, random_state=42)

    df = pd.read_csv(input_dataset_path)
    df = clean_df_for_split(df)
    X = df[['Text', 'code']]
    y = df[['PIC']]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size = 0.1, stratify=y, random_state=42)

    X_train_encoded = encode_features(representation_input_path, X_train)
    y_train_encoded = encoder.fit_transform(y_train.reshape(-1,1))
    classifier.fit(X_train_encoded, y_train_encoded)

    # TODO set the training and create the parser for the parameters

    # TODO create the metrics, the validation step, log everything to wandb

    

    
    


    