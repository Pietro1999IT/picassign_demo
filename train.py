"""
Script aiming at perform the training task
"""

import pandas as pd
import os
import json
import tqdm
import torch
from transformers import AutoTokenizer, AutoModel


model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def get_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    

if __name__=="main":
    #we execute it from inside picassign_demo
    csv_path = "training.csv"
    output_json_path = "bert_embeddings.json"
    output_dict = {}
    df = pd.read_csv(csv_path)
    
    with open(output_json_path, 'w') as output_file_json:
        for index, row in tqdm(df.iterrows(), total=df.shape[0]):
            output_dict[row['code']] = get_embedding(row['Text'])
        
        json.dump(output_dict, output_file_json)

    