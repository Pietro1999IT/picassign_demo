"""
Script that creates the function to store and save the different embeddings
"""

import pandas as pd
import os
import numpy as np
import json
from tqdm import tqdm
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


def apply_representation(text, text_representation):
    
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


    

if __name__=="__main__":

    parser = argparse.ArgumentParser(description="script that performs the train pipeline")
    parser.add_argument("--input_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/training.csv",
                    help="path of the input file processed by train.py")
    parser.add_argument("--output_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/tfidf_representation.jsonl",
                    help="path to the output file processed by the train.py")
    parser.add_argument("--text_representation", type=str, default="bert", choices=['bert','tfidf'],
                    help="type of text_representation to be used")

    args = parser.parse_args()
    input_path = args.input_path
    output_path = args.output_path
    text_representation = args.text_representation
  
    df = pd.read_csv(input_path)
    
    with open(output_path, 'w') as jsonl_file:
        for index, row in tqdm(df.iterrows(), total=df.shape[0]):
            output_dict = {}
            output_dict[row['code']] = apply_representation(row['Text'], text_representation)
            jsonl_file.write(json.dumps(output_dict) + '\n')
    
    


    