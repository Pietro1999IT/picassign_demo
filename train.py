"""
Script that receives as inputs the training, and val dataset and performs the training
pipeline, with partial_train of a number of epochs and validation steps inside 
the loop to assess the learning of the model. As output the model result is saved
"""

import pandas as pd
import ast
import os
import numpy as np
import json
import argparse
import torch
import pickle
import joblib
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, ConfusionMatrixDisplay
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
            output_dict[row['code']] = apply_representation(row['Text'], 'bert')
            jsonl_file.write(json.dumps(output_dict) + '\n')

def retrieve_embedding(jsonl_file, code_id_row) -> list:
        list_embedding = []
        for line in jsonl_file:
            dict_content = json.loads(line.strip())
            code_id = list(dict_content.keys())[0]
            if code_id_row == code_id:
                list_embedding = list(dict_content.values())[0]
                break
        if len(list_embedding) != 768:
            print(f'ERROR!!! the embedding corresponding to id row-->{code_id_row} does not contains 768 numbers but {len(list_embedding)}')
        if all(int(x)==0 for x in list_embedding):
            print(f'ERROR!!! the embedding list contains all zero')
        return list_embedding

def normalize_embeddings(list_embedding) -> list:
    embeddings_array = np.array(list_embedding)
    min_values = np.min(embeddings_array, axis=0)
    max_values = np.max(embeddings_array, axis=0)
    normalized_embeddings = (embeddings_array -min_values)/(max_values-min_values)
    return normalized_embeddings.tolist()

def encode_features(representation_input_path, df, do_normalize) -> pd.DataFrame:
    rows_list = []
    list_index = []
    with open(representation_input_path, 'r') as jsonl_file:
        for index, row in tqdm(df.iterrows(), total=df.shape[0]):
            code_id = row['code']
            list_embeddings = retrieve_embedding(jsonl_file, code_id)
            rows_list.append(list_embeddings)
            list_index.append(index)
    
    embedding_size = len(rows_list[0])
    print(f'each text requirement is converted into -> {embedding_size} numbers')
    list_columns = [f"embedding_{i}" for i in range(embedding_size)]
    df = pd.DataFrame(rows_list, columns=list_columns, index=list_index)
    return df
    
def clean_df_for_split(df, value_counts) -> pd.DataFrame:
    dict_pic_to_remove = {row: value for row, value in value_counts.items() if value <2}
    if dict_pic_to_remove:
        print(f'right now we have {df.shape[0]} lines, we remove the items with PIC assigned less than 1 time...')
        df = df[~df['PIC'].isin(dict_pic_to_remove)]
        print(f' the final number of lines is -->{df.shape[0]}')
    return df

def perform_train_val_step(X_train_encoded, y_train_encoded, X_val_encoded, y_val_encoded, batch_size, classifier) -> None:
    for epoch in tqdm(range(n_epochs), total=n_epochs):
       indices = np.random.permutation(X_train_encoded.index)
       X_train_shuffled = X_train_encoded.iloc[indices].reset_index(drop=True)
       y_train_shuffled = y_train_encoded[indices]
       for i in range(0, len(X_train_encoded), batch_size):    #TRAINING STEP
           X_batch = X_train_shuffled[i:i + batch_size]
           y_batch = y_train_shuffled[i:i + batch_size]
           classifier.partial_fit(X_batch, y_batch, classes=np.unique(y_train_encoded, axis=0))

       if (epoch + 1) % epochs_per_val == 0:    #VALIDATION STEP
           val_pred = classifier.predict(X_val_encoded)
           val_prob = classifier.predict_proba(X_val_encoded)
           val_pred_str = encoder.inverse_transform(val_pred)
           val_pred_str = [str(list(pred)[0]) for pred in list(val_pred_str)]
           f1 = f1_score(y_val, val_pred_str, average='weighted')
           loss = log_loss(y_val_encoded, val_prob)
           print(f" Validation result - epoch{epoch}:")
           print(f" log loss-->{loss:.4f}, f1_score-->{f1:.2f}")



if __name__=="__main__":

    parser = argparse.ArgumentParser(description="script that performs the train pipeline")
    #MANDATORY ARGUMENTS:
    parser.add_argument("name_experiment", type=str, help="mandatory name of the project to plot on wandb")
    #OPTIONAL/DEFAULT ARGUMENTS:
    parser.add_argument("--train_dataset", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/training.csv",
                    help="path of the training dataset")
    parser.add_argument("--val_dataset", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/validating.csv",
                    help="path of the validation dataset")    
    parser.add_argument("--text_representation_train_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/train_embeddings.jsonl",
                    help="path of text_representation to be used for training (es BERT embeddings or tf-idf)")
    parser.add_argument("--text_representation_val_path", type=str, default="/home/pmontresori/Desktop/picassign_demo/DATA/val_embeddings.jsonl",
                    help="path of text_representation to be used for validation (es BERT embeddings or tf-idf)")
    parser.add_argument("--n_epochs", type=int, default=10,
                    help="number of epochs used to train over the full dataset")
    parser.add_argument("--activation_function", type=str, default="relu", choices= ["logistic", "tanh", "relu"],
                    help="activation function used by the classifier")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["lbfgs", "sgd", "adam"],
                    help="the optimizer for weight optimization")
    parser.add_argument("--encoding_handling", type=str, default="ignore", choices=["error", "ignore", "warn"],
                    help="how to handling unknown categories when i do inverse_transform")
    parser.add_argument("--lr", type=float, default=0.001,
                    help="initial learning rate of the classifier")
    parser.add_argument("--batch_size", type=int, default=400,
                    help="batch size used to train the model if we work with epochs and partial_fit")
    parser.add_argument("--n_epochs_per_val", type=int, default=3,
                    help="number to determine after how many epochs we do a validation step")
    parser.add_argument("--partial_fit", action="store_true", default=False,
                    help="if the classifier should be run in partial_fit mode (with epochs and batches)")
    parser.add_argument("--do_normalize", action="store_true", default=False,
                    help="if normalize or not the embeddings before feeding them to the classifier")
    parser.add_argument("--hidden_layers_size", type=str, default= "(768, 768, 768)",
                    help="our MLP uses n layers with a given dimension given by this parameter that is converted later into a tuple")
    parser.add_argument("--n_iter", type=int, default=400,
                    help="number of iterations done by the model when uses .fit()")
    parser.add_argument('--alpha', type=float, default=0.0001,
                    help="Strenght of the L2 regularization term, that is divided by the sample size when added to the loss")
    parser.add_argument('--beta_1', type=float, default=0.85,
                    help="exponential decay rate for estimates of first moment vector in adam")
    parser.add_argument('--beta_2', type=float, default=0.95,
                    help="exponential decay rate for estimates of second moment vector in adam")
    parser.add_argument('--epsilon', type=float, default=1e-8,
                    help="value for numerical stability in adam")

    
    args = parser.parse_args()
    name_exp = args.name_experiment
    train_dataset_path = args.train_dataset
    val_dataset_path = args.val_dataset
    representation_train_path = args.text_representation_train_path
    representation_val_path = args.text_representation_val_path
    encoding_handling = args.encoding_handling
    activation_function = args.activation_function
    optimizer = args.optimizer
    n_epochs = args.n_epochs
    lr = args.lr
    do_normalize = args.do_normalize
    hidden_layers_size = ast.literal_eval(args.hidden_layers_size)
    batch_size = args.batch_size
    epochs_per_val = args.n_epochs_per_val
    is_partial_fit = args.partial_fit
    n_iter = args.n_iter
    do_normalize = args.do_normalize
    alpha = args.alpha
    beta_1 = args.beta_1
    beta_2 = args.beta_2
    epsilon = args.epsilon


    df_train = pd.read_csv(train_dataset_path)
    X_train = df_train[['Text', 'code']]
    y_train = df_train[['PIC']]
    df_val = pd.read_csv(val_dataset_path)
    X_val = df_val[['Text', 'code']]
    y_val = df_val[['PIC']]

    unknowns_categories = set(y_val) - set(y_train)
    if bool(unknowns_categories):
        print('ERROR! there are unknown labels in the val set that cannot be encoded: \n', unknowns_categories)

    encoder = OneHotEncoder(sparse_output=False, handle_unknown=encoding_handling)
    scaler = MinMaxScaler()
    print('----------starting encoding the Text of the training requirements----------')
    X_train_encoded = encode_features(representation_train_path, X_train, do_normalize)
    y_train_encoded = encoder.fit_transform(y_train.values.reshape(-1,1))
    X_val_encoded = encode_features(representation_val_path, X_val, do_normalize)
    y_val_encoded = encoder.transform(y_val.values.reshape(-1,1))
    n_features = int(X_train_encoded.shape[1])
    
    if do_normalize:
        X_train_encoded = scaler.fit_transform(X_train_encoded)
        y_train_encoded = scaler.fit_transform(y_train_encoded)

    classifier = MLPClassifier(hidden_layer_sizes=hidden_layers_size, 
                               max_iter=n_iter, 
                               random_state=42, 
                               alpha=alpha,
                               verbose=False, 
                               beta_1=beta_1,
                               beta_2=beta_2,
                               epsilon=epsilon,
                               activation=activation_function,
                               learning_rate_init=lr)
    
    print('----------starting the training process----------')
    if is_partial_fit:
        perform_train_val_step(X_train_encoded=X_train_encoded,
                               y_train_encoded=y_val_encoded,
                               X_val_encoded=X_val_encoded,
                               y_val_encoded=y_val_encoded,
                               batch_size=batch_size,
                               classifier=classifier)        
    else:
        classifier.fit(X_train_encoded, y_train_encoded)
        loss_values = classifier.loss_curve_   
    
    print('----------starting the evaluation process----------')
    probs = classifier.predict_proba(X_val_encoded)
    print("y probs coming out from X_val are:")
    print(probs)
    y_pred_encoded = classifier.predict(X_val_encoded)
    print("y pred encoded are:\n")
    print(y_pred_encoded)
    count_without_one = (y_pred_encoded.sum(axis=1) == 0).sum()
    print('the items that has been detected as None are--->',count_without_one)
    #to do accuracy, we convert back the labels into the original str format 
    y_pred = encoder.inverse_transform(y_pred_encoded)
    y_pred = [str(list(pred)[0]) for pred in list(y_pred)]

    #compute scores
    accuracy = accuracy_score(y_val, y_pred)
    print(f"Accuracy: {accuracy:.2f}")
    class_report = classification_report(y_val, y_pred)
    print("Classification Report:\n", class_report)
    unique_y_val = np.unique(y_val)
    conf_matrix = confusion_matrix(y_val, y_pred, labels=unique_y_val)

    # create a folder for the given experiment 
    new_folder_path = os.path.join(os.getcwd(), f"RESULTS/{name_exp}")
    if not os.path.exists(new_folder_path):
        os.makedirs(new_folder_path)
        print(f"created folder path {new_folder_path}")
    else:
        print(f"ERROR! folder path {new_folder_path} already exists")

    #save inside the folder of images the plot of the loss curve and the confusion metric
    plt.figure(figsize=(16,8))
    plt.plot(loss_values)
    plt.title(f"loss_values for experiment {name_exp}")
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.grid()
    plt.savefig(os.path.join(new_folder_path, f"{name_exp}_losscurve.png"))
    plt.figure(figsize=(30,30))
    display_labels = np.unique(y_val)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=display_labels)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.xticks(rotation=90, fontsize=7)
    plt.savefig(os.path.join(new_folder_path, f"{name_exp}_confmatrix.png"))
    print("Plots saved!")
    
    #save the classification report to a txt file and store it inside the folder
    report_txt_path = os.path.join(new_folder_path, f"{name_exp}_report.txt")
    with open(report_txt_path, 'w') as f:
        f.write(class_report)
    print("Classification report saved!")

    #save the model
    saved_classifier_path = os.path.join(new_folder_path, f"{name_exp}_model.pkl")
    #joblib.dump(classifier, saved_classifier_path)
    with open(saved_classifier_path, 'wb') as model_file:
        pickle.dump(classifier, model_file)
    print("Model saved!")

    #save the tokenizer
    saved_encoder_path = os.path.join(new_folder_path, f"{name_exp}_encoder.pkl")
    with open(saved_encoder_path, 'wb') as encoder_file:
        pickle.dump(encoder, encoder_file)
    #joblib.dump(encoder, saved_encoder_path)
    print("Tokenizer saved!")

    

    
    


    