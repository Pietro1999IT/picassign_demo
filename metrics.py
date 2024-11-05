"""
This script takes as input the gt excel and the excel with the prediction coming
from our model, it computes a graphics with the two distribution of pics and 
does report and confusion matrix
"""

import argparse
import pandas as pd
import os
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def plot_pie_chart(data_dict, name):
    folder_path = "/home/pmontresori/Desktop/alstom_viz/"
    plt.figure(figsize=(20,13))
    labels = list(data_dict.keys())
    sizes = list(data_dict.values())

    # Function to display both percentage and count
    def func(pct, allvals):
        absolute = int(pct/100.*sum(allvals)) 
        return f"{pct:.1f}%\n({absolute:d})"

    # Create the pie chart
    fig, ax = plt.subplots()
    fig, ax = plt.subplots(figsize=(20,13))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct=lambda pct: func(pct, sizes), startangle=90
    )
    for text in autotexts:
        text.set_color('white')
        text.set_fontsize(10)
    
    ax.axis('equal')  
    
    #plt.title(f"distribution of {type} values")

    # Display the plot
    path = os.path.join(folder_path, name)
    plt.savefig(path)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="script aiming at evaluating the output excel provided by the model")
    parser.add_argument("--model_output_excel_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/output_example_val.xlsx",
                help="path of the excel coming out from the model inference process")
    parser.add_argument("--gt_excel_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/translated_file_ready_for_demo.xlsx",
                help="path of the excel file containing the ground truth that is used to evaluate the model")
    
    args = parser.parse_args()
    excel_pred_path = args.model_output_excel_path
    excel_gt_path = args.gt_excel_path

    df_gt = pd.read_excel(excel_gt_path, sheet_name="RFP")
    print('df_gt has shape--->', df_gt.shape)
    df_gt.replace(['-', 'N/A', 'NA', '', 'Tbd', 'tbd', 'None', None, 'TBD', '0', 0], 'unknown', inplace=True)
    df_pred = pd.read_excel(excel_pred_path)
    print('df_pred has shape--->',df_pred.shape)
    df_pred.replace(['-', 'N/A', 'NA', '', 'Tbd', 'tbd', 'None', None, 'TBD', '0', 0], 'unknown', inplace=True)
    gt_list = df_gt[['PIC']]

    pred_list = df_pred[['PIC']]

    accuracy = accuracy_score(gt_list, pred_list)
    print(f"Accuracy: {accuracy:.2f}")

    class_report = classification_report(gt_list, pred_list)
    print("Classification Report:\n", class_report)

    #save images of the pie charts with the distribution of the labels
    gt_value_counts = df_gt['PIC'].value_counts().to_dict()
    plot_pie_chart(gt_value_counts, 'gt_labels_inference_doc.png')
    pred_value_counts = df_pred['PIC'].value_counts().to_dict()
    plot_pie_chart(pred_value_counts, 'pred_labels_inference_doc.png')

    
    