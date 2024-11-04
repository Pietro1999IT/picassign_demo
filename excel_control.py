""""
This script aims at importing the excel that wants to be used for inference phase
and legenda_pic.csv cleans it by:
    - uniforming PICs
    - removing empty rows or rows where there is no requirement
    - notify the PICs that are not in the legenda_pic.csv and removes them
This script will be used for the retraining phase, when the new data needs to be
added to the model, and also to pre-process the labels for the demo.
"""

import argparse
import pandas as pd
import numpy as np

from aggregator import clean_string, adjust_pics, check_over_PICs, extract_keys

def clean_df(df, dict_keys):
    columns_to_keep = ['PIC', 'Text']
    df = df[columns_to_keep]
    print('the df columns remained are--->', list(df.columns))
    starting_rows = len(df)
    print("start to remove the rowns where there are null values...")
    df.replace(['-', 'N/A', 'NA', '', 'Tbd', 'tbd', 'TBD', '0', 0], np.nan, inplace=True)
    df_output = df.dropna().reset_index(drop=True)
    diff_row = starting_rows - df_output.shape[0]
    print(f'we have removed {diff_row} rows!')
    #remove the rows where the type is not a requirement
    print('start to remove the rows where the type is not a requirement...')
    #list_requirement_syn = ['requirement', 'Requirement', 'REQUIREMENT', 'REQ', 'req']
    #df_output = df_cleaned[df_cleaned['Type'].isin(list_requirement_syn)]
    #diff_row_2 = df_cleaned.shape[0] - df_output.shape[0]
    #print(f'we have removed {diff_row_2} rows!')
    #clean the PIC strings
    print('the df columns are--->', list(df_output.columns))
    df_output.loc[:, 'PIC'] = df_output['PIC'].apply(lambda x: clean_string(x))
    #uniform the PICs name
    df_output['PIC'] = df_output['PIC'].apply(lambda pic: adjust_pics(dict_keys, pic))
    #remove the rows that, even after the uniform_pics() step are not uniform 
    check_over_PICs(df_output,dict_keys)
    return df_output


if __name__=="__main__":

    parser = argparse.ArgumentParser(description="script that cleans the Excel that is fed to the inference.py")
    parser.add_argument("--input_excel_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/DATASET_FOLDER/AXD1003047383_D_FNM DMU_EN_CbC CONSOLIDATO_20180208_draft - Copia.xlsx",
                    help="input path of the excel file that is used in inference.py")
    parser.add_argument("--database_pics_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/legenda_PIC_done.xlsx",
                    help="path of the database excel that is used to uniform the pics")
    parser.add_argument("--output_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/file_ready_for_demo.xlsx",
                    help="path to the xlsx file that has been cleaned ready for inference step")
    
    args = parser.parse_args()
    input_excel_path = args.input_excel_path
    database_pics_path = args.database_pics_path
    output_excel_path = args.output_path

    df = pd.read_excel(input_excel_path, sheet_name="RFP")

    #TODO FOR NOW IT JUST PRE-PROCESS, AFTER YOU NEED TO ADD THE NOTIFICATION PART
    dict_keys = extract_keys(database_pics_path)
    output_df = clean_df(df, dict_keys)
    print('the number of columns of output_df is-->', len(list(output_df.columns)))
    #output_df.to_excel(output_excel_path)
    