# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import random
import math
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,EarlyStoppingCallback
import torch
from pathlib import Path
import time

from utils import l2_norm,sigmoid,cross_entropy,average_MD

import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_cpus = os.cpu_count()
# ray.init(num_cpus=num_cpus, num_gpus=1)

path = os.getcwd()+'/'

os.chdir(path)
os.listdir(path)


# loss for optimisation process, designed to be minimised
def compute_loss(predictions, y_hard_target, y_soft_target,input_info):
    # f1_micro_score
    f1_micro_score = f1_score(y_true=y_hard_target, y_pred=np.argmax(predictions, axis=1), average='micro')
    negative_f1_micro_score = - f1_micro_score
    # cross_entropy_score
    cross_entropy_score = sigmoid(cross_entropy(targets=y_soft_target, predictions=predictions))
    # average_MD_score
    average_MD_score = average_MD(targets=y_soft_target, predictions=predictions)
    # combine all kind of evaluation score by weights
    weighted_loss = input_info["alpha"] * negative_f1_micro_score + input_info["beta"] * cross_entropy_score + input_info["gamma"] * average_MD_score
    return {"negative_f1_micro": negative_f1_micro_score, "f1_micro": f1_micro_score, "cross_entropy": cross_entropy_score, "average_MD": average_MD_score, "weighted_loss": weighted_loss }

# 4.1 Train the ensemble member
# Use the specified Transformer model (such as BERT) to train the input
# training data and save the trained model

class Customdataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

# Metrics function
def compute_metrics_with_extra_label(y_soft_label, input_info):
    def compute_metrics(eval_pred):
        probs, y_hard_label = eval_pred.predictions, eval_pred.label_ids
        # preds = np.argmax(probs, axis=1)
        opt_loss = compute_loss(probs, y_hard_label, y_soft_label, input_info)
        return opt_loss
    return compute_metrics

def train_transformer(X_train, y_train, 
                      X_dev, y_hard_dev, y_soft_dev, 
                      X_test, y_hard_test, y_soft_test, 
                      input_info,
                      model_name='bert-base-uncased',member_num=0):
    dataset = input_info['dataset']
    run = input_info['run']
    if dataset=='ConvAbuse':
        y_train = [1 if y < 0 else 0 for y in y_train]
    
    # Switch models
    # if member_num % 3 == 0:
    #     model_name = model_name
    # else:
    #     if '/' in model_name:
    #         model_name = 'distilbert/distilbert-base-multilingual-cased'
    #     else:
    #         model_name = 'distilbert-base-uncased'

    # Tokenizer and model initialisation
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(set(y_hard_dev)))

    # Tokenise the data
    train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=350, return_tensors="pt")
    train_labels = torch.tensor(y_train)
    dev_encodings = tokenizer(X_dev, truncation=True, padding=True, max_length=350, return_tensors="pt")
    dev_labels = torch.tensor(y_hard_dev) #only train on hard labels for now

    # dataset preparation
    train_dataset = Customdataset(train_encodings, train_labels)
    dev_dataset = Customdataset(dev_encodings, dev_labels)

    # Training arguments

    training_args = TrainingArguments(
        output_dir=path+f"train_logs/{dataset}/checkpoints_{member_num}",
        per_device_train_batch_size=16,       # Adjust depending on your GPU memory
        per_device_eval_batch_size=32,        # Larger is okay for eval
        num_train_epochs=20,                   # Often enough for binary tasks
        learning_rate=2e-5, # hyperparam
        warmup_steps=500,
        weight_decay=0.01 * random.uniform(0.5, 1.5),  # Vary regularization
        logging_dir=path+f"train_logs/{dataset}/logs_{member_num}",
        logging_steps=50,                     # Log every 50 steps
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=input_info['eval_metric'],
        # the evaluation score is designed to be minimized
        # greater_is_better = False,
        greater_is_better=True,  
        save_total_limit=1,
        # report_to=[]
        report_to=[],
        seed=member_num,  # Critical for diversity
        dataloader_pin_memory=False,  # Adds slight randomness
        dataloader_drop_last=True,      # Avoid perfect batching
        dataloader_shuffle=True
    )

    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=3,  # Increased from 2
        early_stopping_threshold=0.01  # Minimum improvement required
    )
    
    # Trainer initialisation
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        compute_metrics = compute_metrics_with_extra_label(y_soft_dev, input_info),
        callbacks = [early_stopping]
    )


    # Training
    start = time.time()
    trainer.train()
    train_dur = time.time() - start

    if '/' in model_name:
        model_name = model_name.split('/')[1]

    # Save the model
    model_path = path+f"trained_models/{dataset}/{run}_{dataset}_{model_name}_{member_num}"
    Path(model_path).mkdir(parents=True, exist_ok=True)
    trainer.save_model(model_path)

    # Evaluation
    test_encodings = tokenizer(X_test,truncation=True, padding=True, max_length=350, return_tensors="pt")
    metrics = evaluate_model(model_path,test_encodings,y_hard_test, y_soft_test, input_info)
    metrics['train_dur'] = train_dur
    
    
    # Save model training statistics
    Path(path+f"train_logs/reports/").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([metrics])
    df.to_csv(path+f'train_logs/reports/{run}_{dataset}_{model_name}_{member_num}.csv', index=False)
    print(df)

    df = pd.DataFrame(trainer.state.log_history)
    df.to_csv(path+f'train_logs/reports/log_{run}_{dataset}_{model_name}_{member_num}.csv', index=False)

    print(f"Finish training model {member_num} of {input_info['n_member']}, evaluated based on {input_info['eval_metric']}")
    del model
    del trainer
    pass

# 1. split data by dataset name
def split_data_by_dataset(input_path=path+'data/',output_path=path+'data/annotators/',split='train'):
    df = pd.read_csv(input_path+'annotators.csv')
    for current_dataset in ['ArMIS','MD-Agreement','ConvAbuse', 'HS-Brexit']:
        new_df = df.loc[(df['dataset']==current_dataset) & (df['split']==split)]
        new_df.to_csv(output_path+f'{current_dataset}_{split}_candidates.csv',index=False)
    pass

# 2. get data according to dataset name
def get_data(dataset, split):
    df = pd.read_csv(path+f'data/{dataset}_{split}.csv')
    X = df.text.tolist()
    y_hard = df.hard_label.tolist()
    y_soft = list(zip(df.soft_label_0.tolist(), df.soft_label_1.tolist()))
    return X,y_hard,y_soft

# 3. an algorithm to randomly select weak candidates from all candidates, the data in new_df are from multiple annotators
def select_candidates(input_path=path+'data/annotators/',
    current_dataset='MD-Agreement',split='train'):
    df = pd.read_csv(input_path+f'{current_dataset}_{split}_candidates.csv')
    new_df = df.groupby('id').sample(n=1)
    # print(new_df,accuracy_score(new_df.hard_label,new_df.annotator_label))
    return new_df.text.to_list(), new_df.annotator_label.to_list()

# 4. train n ensemble members (weak predictors)
def train_n_members(input_info):
    # get the dev data for development
    X_dev,y_hard_dev,y_soft_dev = get_data(input_info['dataset'], input_info['split'])
    # and test data for evaluation
    X_test, y_hard_test, y_soft_test = get_data(input_info['dataset'], 'test')
    for i in range(input_info['n_member']):
        print("Training ensemble members: run_",input_info['run'], " num_",i," of ",input_info['n_member'])
        # get random train data (or dev data) for an ensemble member
        X_train,y_train = select_candidates(current_dataset=input_info['dataset'],split='train')
        # train the ensemble member
        train_transformer(X_train, y_train, 
                          X_dev, y_hard_dev, y_soft_dev,
                          X_test, y_hard_test, y_soft_test, 
                          input_info,
                          model_name=input_info['transformer_name'],member_num=str(i))
    pass

# 5. load all pre-trained member models and get their predictions for X
def get_results_from_all_member_models(X,input_info,evaluation=False):
    member_hard_results = []
    member_soft_results = []
    # split = input_info['split']
    dataset = input_info['dataset']
    run = input_info['run']
    n_member = input_info['n_member']
    transformer_name = input_info['transformer_name']

    model_name = transformer_name.split('/')[1] if '/' in transformer_name else transformer_name

    for i in range(n_member):
        model_path = f"{path}trained_models/{dataset}/{run}_{dataset}_{model_name}_{i}"
        # model_path = f"trained_models/{dataset}/{run}_{dataset}_{model_name}_{i}"
        print("Try to retrieve model from : ", model_path)
        tokenizer = AutoTokenizer.from_pretrained(transformer_name) # tokenizer is not stored locally, will have to load from online version
        model = AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True)
        test_encodings = tokenizer(X,truncation=True, padding=True, max_length=350, return_tensors="pt")

        with torch.no_grad():
            test_outputs = model(**test_encodings)

        if evaluation == True:
            _,y_hard_test, y_soft_test= get_data(input_info["dataset"], input_info['split'])
            metrics = evaluate_model(model_path,test_encodings,y_hard_test, y_soft_test, input_info)
            
            # Save model training statistics
            Path(path+f"train_logs/reports/").mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame([metrics])
            df.to_csv(path+f'train_logs/reports/{run}_{dataset}_{model_name}_{i}.csv', index=False)
            return -1,-1
        # compute soft-aggregated label
        probs = torch.nn.functional.softmax(test_outputs.logits, dim=-1).numpy()
        member_soft_results.append(probs)
        # compute hard-aggregated label
        preds = np.argmax(probs, axis=1)
        member_hard_results.append(preds)

        
    return member_hard_results,member_soft_results


def evaluate_model(model_path, test_encodings, y_hard_test, y_soft_test, input_info):
    model = AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True)
    with torch.no_grad():
        test_outputs = model(**test_encodings)
    # compute soft-aggregated label
    probs = torch.nn.functional.softmax(test_outputs.logits, dim=-1).numpy()
    metrics = compute_loss(probs, y_hard_test, y_soft_test,input_info)
    return metrics

# helper method to store predictor results
def saveList(myList,filename):
    # the filename has the 'npy' extension 
    np.save(filename+'.npy',myList)
    print("Saved successfully!")

# helper method to load predictor results
def loadList(filename):
    # the filename has the 'npy' extension 
    tempNumpyArray=np.load(filename+'.npy')
    return tempNumpyArray.tolist()


def save_memeber_results(member_hard_results,member_soft_results,dataset_name,split,output_path='predictions/BERT-hard/'):
    hard_fname = output_path + f'{dataset_name}_{split}_hard_results'
    soft_fname = output_path + f'{dataset_name}_{split}_soft_results'
    print(hard_fname)
    saveList(member_hard_results,hard_fname)
    print(soft_fname)
    saveList(member_soft_results,soft_fname)
    pass

def load_member_results(dataset_name,split,input_path='predictions/BERT-hard/'):
    hard_fname = input_path + f'{dataset_name}_{split}_hard_results'
    soft_fname = input_path + f'{dataset_name}_{split}_soft_results'
    print(hard_fname)
    member_hard_results = loadList(hard_fname)
    print(soft_fname)
    member_soft_results = loadList(soft_fname)
    return member_hard_results,member_soft_results


def main():
    for dataset in ['ArMIS','ConvAbuse','MD-Agreement','HS-Brexit']:
        model_name = 'aubmindlab/bert-base-arabertv2' if dataset == 'ArMIS' else 'bert-base-uncased'
        input_info = {
            # available dataset: ['ArMIS','ConvAbuse','MD-Agreement','HS-Brexit']
            'dataset':dataset,
            'n_member':10,
            # ArMIS dataset contains Arabic, which is not supported by bert-base-uncased, so it should use bert-base-arabertv2 instead
            'transformer_name':model_name,
            'split':'dev',
            # 'split':'test',
            # available eval_metric: ["f1_micro", "cross_entropy", "average_MD"]
            'eval_metric':'f1_micro',
            # for the initial test, alpha, beta, gamma should be all 1. the regularisation term mu is usually a value in [0.0001, 0.001,0.001, 0.1,1]
            'alpha': 1,
            'beta': 1,
            'gamma': 1,
            'mu': 1,
            'run':2,
            'random_shuffle':1
        }
        # train_n_members(input_info)
        X_test,_,_ = get_data(input_info["dataset"], input_info['split'])
        member_hard_results,member_soft_results = get_results_from_all_member_models(X_test,input_info,evaluation=False)
        save_memeber_results(member_hard_results,member_soft_results,input_info["dataset"], input_info['split'])
    pass

if __name__ == '__main__':
    main()
    # dataset_name = 'ArMIS'
    # split = 'dev'
    # member_hard_results,member_soft_results = load_member_results(dataset_name,split)
    # print(member_hard_results,member_soft_results)

    