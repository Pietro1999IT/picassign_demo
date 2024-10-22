"""
This is a simple script that split the results of ber_embeddings.jsonl
to do the train and the validation embeddings.
"""

import json
import pandas as pd
from tqdm import tqdm


embedding_path = "/home/pmontresori/Desktop/picassign_demo/DATA/bert_embeddings.jsonl"
output_training_embedding_path = "/home/pmontresori/Desktop/picassign_demo/DATA/train_embeddings.jsonl"
output_validation_embedding_path = "/home/pmontresori/Desktop/picassign_demo/DATA/val_embeddings.jsonl"
training_csv_path = "/home/pmontresori/Desktop/picassign_demo/DATA/training.csv"
validating_csv_path = "/home/pmontresori/Desktop/picassign_demo/DATA/validating.csv"

def extract_list_codes(df) -> list:
    list_codes = []
    for index, row in df.iterrows():
        list_codes.append(row['code'])
    
    return list_codes

def extract_jsonl_length(jsonl_file_path):
    counter = 0
    with open(jsonl_file_path, 'r') as jsonl_file:
        for line in jsonl_file:
            counter += 1

    return counter

train_csv = pd.read_csv(training_csv_path)
list_train_codes = extract_list_codes(train_csv)
val_csv = pd.read_csv(validating_csv_path)
list_val_codes = extract_list_codes(val_csv)
with open(embedding_path, 'r') as full_json, open(output_training_embedding_path, 'w') as training_jsonl, open(output_validation_embedding_path, 'w') as validating_jsonl:
    for line in tqdm(full_json, total=extract_jsonl_length(embedding_path)):
        json_content = json.loads(line.strip())
        if list(json_content.keys())[0] in list_train_codes:
            #print(f"{list(json_content.keys())[0]} has been added to the train!")
            training_jsonl.write(json.dumps(json_content) + '\n')
        elif list(json_content.keys())[0] in list_val_codes:
            #print(f"{list(json_content.keys())[0]} has been added to the val!")
            validating_jsonl.write(json.dumps(json_content) + '\n')

print('len of the train list codes --->', len(list_train_codes))
print('len of the val list codes --->', len(list_val_codes))

        