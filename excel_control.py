""""
This script aims at importing the excel that wants to be used for inference phase
and legenda_pic.csv cleans it by:
    - uniforming PICs
    - removing empty rows or rows where there is no requirement
    - notify the PICs that are not in the legenda_pic.csv and removes them
"""

import argparse
import pandas as pd


if __name__=="__main__":

    parser = argparse.ArgumentParser(description="script that cleans the Excel that is fed to the inference.py")
    parser.add_argument("--input_excel_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/DATASET_FOLDER/AXD1003047383_D_FNM DMU_EN_CbC CONSOLIDATO_20180208_draft - Copia.xlsx",
                    help="input path of the excel file that is used in inference.py")
    parser.add_argument("database_pics_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/legenda_PIC_new.xlsx",
                    help="path of the database excel that is used to uniform the pics")
    
    args = parser.parse_args()
    input_excel_path = args.input_excel_path
    database_pics_path = args.database_pics_path

    df = pd.read_excel(input_excel_path)
    