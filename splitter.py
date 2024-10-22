"""
This script aims at receiving the unified_dataset.csv that is coming out from 
aggregator.py and split it into two csv after removing the PICs that are assigned
only once (a limit of scikit-learn split function):
    - a training_csv that contains 90% of the rows that is used in the model
      learning process (train and validation partitions).
    - a testing_csv that contains 10% of the rows and it is used for evaluating
      the performances with respect to the human ground truth annotations.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

def extract_number(code):
    return int(code.split('_')[1])

def split_csv(unified_dataset_path, output_train_path, output_test_path):
    df = drop_low_value_labels(unified_dataset_path)
    train_data, test_data = train_test_split(df, test_size=0.1, stratify=df['PIC'], random_state=42)
    #sort both train_data and test_data based on the 'code' column
    train_data = train_data.sort_values(by='code', key= lambda x: x.apply(extract_number)).reset_index(drop=True)
    test_data = test_data.sort_values(by='code', key= lambda x: x.apply(extract_number)).reset_index(drop=True)
    train_data.to_csv(output_train_path, index=False)
    test_data.to_csv(output_test_path, index=False)
    print(f'the train size is->{train_data.shape[0]} || the test size is ->{test_data.shape[0]}')

def drop_low_value_labels(csv_path):
    df = pd.read_csv(csv_path)
    value_counts = df['PIC'].value_counts()
    dict_pic_to_remove = {row: value for row, value in value_counts.items() if value <3}
    print(f'right now we have {df.shape[0]} lines, we remove the items with PIC assigned less than 1 time...')
    df = df[~df['PIC'].isin(dict_pic_to_remove)]
    print(f' the final number of lines is -->{df.shape[0]}')
    #df.drop('doc_name', axis=1, inplace=True)
    return df

if __name__=="__main__":
    unified_dataset_path = "/home/pmontresori/Desktop/picassign_demo/DATA/training.csv"
    output_train_path = "/home/pmontresori/Desktop/picassign_demo/DATA/new_training.csv"
    output_test_path = "/home/pmontresori/Desktop/picassign_demo/DATA/validating.csv"
    split_csv(unified_dataset_path, output_train_path, output_test_path)
    print('the testing.csv and training.csv file have been saved!')

