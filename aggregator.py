"""
This script aims at receiving as input parameter a path to a folder, then it iterates through the .xlsx
files, converts them into csv and merge them together. It basically creates one uniform dataset from a 
lot of excel files, and do preprocessing steps.
"""

import pandas as pd
import os
import argparse
import numpy as np
from tqdm import tqdm


def aggregate_xlsx(folder_path, output_path, dict_keys, output_xlsx_path):
    counter_int_tot_rows = 0
    list_dataframes = []
    correct_columns_list = ['Text', 'Type', 'PIC']
    for file in os.listdir(folder_path):
        if file.endswith(".xlsx"):
            file_path = os.path.join(folder_path, file)
            df = pd.read_excel(file_path, sheet_name="RFP")
            #print(f"the file name is-->{file} with shape as {df.shape}")
            counter_int_tot_rows += df.shape[0]
            df_filtered = filter_columns_df(df, correct_columns_list)
            if len(list(df_filtered.columns))!=3:
                print("ERROR! INCORRECT NUMBER OF ROWS! THE NUMBER SHOULD BE 3 AND IT IS ", df_filtered.shape[0])
                break
            else:
                df_filtered.insert(loc=0, column='doc_name', value=file)
                list_dataframes.append(df_filtered)
    
    aggregated_df = pd.concat([df.reset_index(drop=True) for df in list_dataframes])
    aggregated_df.drop_duplicates(inplace=True) 
    initial_n_rows = aggregated_df.shape[0]
    print(f'the starting aggregated file has {initial_n_rows} rows')
    check_over_rows(n_rows_before=counter_int_tot_rows, n_rows_after=initial_n_rows, name_task='xlx aggregation')
    output_df = clean_df(aggregated_df, dict_keys)
    print(f'saving the aggregated file in {output_path}....')
    output_df.to_csv(output_path, encoding='utf-8', index=False)
    print(f'the output file has {output_df.shape[0]} rows')
    print('file saved!')
    print('saving the file in the .xlsx format....')
    output_df.to_excel(output_xlsx_path, index=False)
    print('file saved!')
    return output_df

def clean_string(string_pic):
    if string_pic!="":
        return string_pic.upper().strip().replace('_','-').replace("SERVICE (MANTAINALIBILTY, LOGISTIC SUPPORT)", "ISR")
    else:
        print('there is an error! an empty string has been passed to the clean_string function!!!')

def check_over_rows(n_rows_before, n_rows_after, name_task):
    if n_rows_after!=n_rows_before:
        print(f'error in the creation during the {name_task} task!')
        print(f'before there were a total of {n_rows_before} and after aggregation {n_rows_after} rows')

def filter_columns_df(dataframe, correct_columns_list):
    filtered_df = dataframe[[col for col in list(dataframe.columns) if col in correct_columns_list]]
    return filtered_df

def clean_df(df, dict_keys):
    starting_rows = len(df)
    print("start to remove the rowns where there are null values...")
    df.replace(['-', 'N/A', '', 'Tbd', 'tbd', 'TBD', '0', 0], np.nan, inplace=True)
    df_cleaned = df.dropna()
    diff_row = starting_rows - df_cleaned.shape[0]
    print(f'we have removed {diff_row} rows!')
    #remove the rows where the type is not a requirement
    print('start to remove the rows where the type is not a requirement...')
    list_requirement_syn = ['requirement', 'Requirement', 'REQUIREMENT', 'REQ', 'req']
    df_output = df_cleaned[df_cleaned['Type'].isin(list_requirement_syn)]
    diff_row_2 = df_cleaned.shape[0] - df_output.shape[0]
    print(f'we have removed {diff_row_2} rows!')
    #clean the PIC strings
    df_output.loc[:, 'PIC'] = df_output['PIC'].apply(lambda x: clean_string(x))
    #remove an empty column that has been formed with the merge
    #df_output = df_output.drop(columns=['Unnamed: 0'])
    #uniform the PICs name
    df_output['PIC'] = df_output['PIC'].apply(lambda pic: adjust_pics(dict_keys, pic))
    #uniform_pics(dict_keys, df_output)
    #remove the rows that, even after the uniform_pics() step are not uniform 
    #check_over_PICs(df_output,dict_keys )
    return df_output

def extract_keys(excel_file_path) -> dict:
    output_dict = {}
    df = pd.read_excel(excel_file_path)
    for index, row in df.iterrows():
        list_alternatives = []
        if isinstance(row['PIC NEW'], str) :
            list_alternatives.append(clean_string(row['PIC NEW']))
        if isinstance(row['EQUIVALENT DESIGNATIONS'], str):
            for syn in row['EQUIVALENT DESIGNATIONS'].split(','):
                syn_cleaned = clean_string(syn)
                list_alternatives.append(syn_cleaned)
        if isinstance(row['PIC OLD'], str):
            processed_key_old = clean_string(row['PIC OLD'])
            output_dict[processed_key_old] = list_alternatives
        else:
            print(f"in index {index} there is a wrong PIC OLD that is: {row['PIC OLD']}")

    return output_dict

def find_key(dict, value) -> str:
    output_str = ""
    for key, list_values in dict.items():
        for token in list_values:
            #token = token.upper().replace('_','-').strip()
            if token==value:
                output_str = key
    
    return output_str
                
def adjust_pics(dict_keys, old_pic):
    if old_pic in dict_keys:
        return old_pic
    else:
        #print(f'old pic-->{old_pic} not in dict_keys!!')
        bool_found = False
        for value_list in dict_keys.values():
            for value in value_list:
                if value == old_pic:
                    bool_found = True
        if bool_found == False:
            print(f"the new pic correspondent to--->{old_pic} is not found inside dict_keys() values")
            return old_pic
        else:
            #print('value is found inside dict_keys()')
            corr_key = find_key(dict_keys, old_pic)
            if corr_key!="":
                #print(f"old pic-->{old_pic} will be substituted by-->{corr_key}")
                return corr_key
            else:
                print(f'ERROR!!!!! the key correspondent to the value {old_pic} has not been found')


def uniform_pics(dict_keys, df):
    nrows = df.shape[0]
    counter = 1
    for index, row in tqdm(df.iterrows(), total=nrows):
        old_pic = row['PIC']
        if old_pic in dict_keys:
            continue
        else:
            for value in dict_keys.values():
                for token in value:
                    if token == old_pic:
                        corr_key = find_key(dict_keys, token)
                        if corr_key!="":
                            df.at[index, 'PIC'] = corr_key
                            #print(f"{counter} th value changed!! the old value->{old_pic} || the new value->{corr_key} ")
                            counter += 1
        #else:
            #print(f"old pic----> {row['PIC']} is in keys-->`{dict_keys.keys()}")

def check_over_PICs(df, dict_keys):
    #print('df.columns are--->', list(df.columns))
    for index, row in df.iterrows():
        if row['PIC'] not in dict_keys.keys():
            print(f"ERROR! the PIC {row['PIC']} it is not correct! ")
            df.drop(index)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Merge and preprocess Excel files inside the folder")
    parser.add_argument("--folder_path", type=str, default="/home/pmontresori/Desktop/ALSTOM/DATASET_FOLDER",
                        help="path of the folder where the different excels are stored")
    parser.add_argument("--output_path", type=str, default="/home/pmontresori/Desktop/ALSTOM/unified_dataset.csv",
                        help="path of the output csv file containing all the ones in folder_path")
    parser.add_argument("--PIC_keys_path", type=str, default="/home/pmontresori/Desktop/ALSTOM/legenda_PIC_new.xlsx",
                        help=".xlsx document containing the different denominations for each PIC" )
    parser.add_argument("--output_xlsx_path", type=str, default="/home/pmontresori/Desktop/ALSTOM/unified_dataset.xlsx",
                        help="path of the output csv file containing all the ones in folder_path")

    #------------------------ DATASET MERGING AND CLEANING ------------------------
    args = parser.parse_args()
    folder_path = args.folder_path
    output_path = args.output_path
    output_xlsx_path = args.output_xlsx_path
    PIC_keys_path = args.PIC_keys_path

    dict_keys = extract_keys(PIC_keys_path)
    unified_csv = aggregate_xlsx(folder_path=folder_path, output_path=output_path, dict_keys=dict_keys, output_xlsx_path=output_xlsx_path)



    










