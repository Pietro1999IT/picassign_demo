"""
Script that creates the function to store and save the different embeddings
"""

import pandas as pd
import os
import numpy as np
import json
import tqdm
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


def get_bert_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

def apply_embedding_save(output_json_path, df, embedding_type):
    output_dict = {}
    #if embedding_type=='bert':



    

if __name__=="__main__":

    model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    #we execute it from inside picassign_demo
    current_wd = os.getcwd()
    csv_path = os.path.join(current_wd, "training.csv")
    output_json_path = os.path.join(current_wd, "bert_embeddings.json")
    
    tqdm.pandas()
    output_dict = {}
    df = pd.read_csv(csv_path)
    
    with open(output_json_path, 'w') as output_file_json:
        for index, row in tqdm(df.iterrows(), total=df.shape[0]):
            print('we are inside the dataframe! row ', row)
            output_dict[row['code']] = get_bert_embedding(row['Text']).tolist()
            print('an embedding for row ', index)
            print(output_dict[row['code']])
        
        json.dump(output_dict, output_file_json)

    