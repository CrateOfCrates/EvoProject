from math import nan
import os
import sys
import ctypes
# Automatically preload the virtualenv NCCL library before PyTorch initializes
def _preload_nccl():
    venv_nccl = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2")
    if os.path.exists(venv_nccl):
        ctypes.CDLL(venv_nccl, mode=ctypes.RTLD_GLOBAL)
_preload_nccl()


import argparse
import time
import pandas as pd
import numpy as np
from difference_calc import preform_linearCKA, preform_cosinediff, preform_unwhitened_dist
from get_pos import getpostp53
from pathlib import Path
from sklearn.metrics import roc_auc_score, RocCurveDisplay
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from classify import sys_to_inex, silent_or_missense
import torch.nn.functional as F

def gen_linearCKA(desti):
    #iterate to generate the datasets for all
    folder = Path(desti)
    linearCKA_data = {}
    progress = 0   

    #debug pre run
    for item in folder.iterdir():
        if item.is_file():  # Skip subfolders
            #skip those with wildtype in the name
            if("wildtype" in item.name): 
                continue
            else:
                modified = item.name
                modified_parts = modified.split("_")
                #make corresponding wildtye
                wildtype_file = f"{desti}/{modified_parts[0]}_wildtype_{modified_parts[2]}.npy"
                modified = desti + "/" + modified
                progress += 1
                #print(f"{item.name} RUNS with PROGRESS {progress}/{total_files}")

    total_files_SNV = progress
    progress = 0
    
    start_time = time.perf_counter()
    for item in folder.iterdir():
        if item.is_file():  # Skip subfolders
            #skip those with wildtype in the name
            if("wildtype" in item.name): 
                continue
            else:
                modified = item.name
                modified_parts = modified.split("_")
                #make corresponding wildtye
                wildtype_file = f"{desti}/{modified_parts[0]}_wildtype_{modified_parts[2]}.npy"
                modified = desti + "/" + modified

                #linearCKA func
                value = preform_linearCKA(modified, wildtype_file)

                #value = preform_unwhitened_dist(modified, wildtype_file)


                progress += 1
                print(f"CKA Progress: {progress}/{total_files_SNV}")

                if(not value == -1):
                    linearCKA_data[modified] = value

    #validation for data
    for key in linearCKA_data:
        if(linearCKA_data[key] > 1 or linearCKA_data[key] < 0):
            raise Exception("Invalid value inside linearCKA data")
    
    end_time = time.perf_counter()
    print(f"time taken for LinearCKA is {end_time - start_time} secs. Generated {progress} values")
    return linearCKA_data

def gen_mave(locations, original, replace, mave_value, desti, target_layer, linearCKA_data):
    MAVE_data = {}
    MAVE_data_raw = {}
    start_time = time.perf_counter()
    missing = 0
    missing_list = []

    for i in range(len(locations)):

        if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
            continue

        filename = f"{desti}/L{target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"
        
        is_benign = 0

        #make sure the file is in the filename
        if(not filename in linearCKA_data):
            print(f"FILENAME NOT FOUND??? Filename: {filename}")
            missing += 1
            missing_list.append(filename)
            continue
        linearCKA_result = linearCKA_data[filename]

        #if MAVE score is greater than 0 for FUNK data, means perdicted pathogenic
        if(mave_value[i] > 0):
            is_benign = 0
        else:
            is_benign = 1

        MAVE_data[filename] = is_benign
        MAVE_data_raw[filename] = mave_value[i]

    end_time = time.perf_counter()
    print(f"TIME TAKEN FOR MAVE DATA DICT GENERATION: {end_time - start_time}")
    print(f"TOTAL MISSING FROM MAVE vs LINEARCKA data: {missing}")
    return MAVE_data, MAVE_data_raw

def main():

    parser = argparse.ArgumentParser(description="generate linearCKA based on embeddings")
    parser.add_argument("desti", type=str, help="place where all the extracted files are")
    parser.add_argument("file_name", type=str, help="CSV file name")
    parser.add_argument("location_name", type=str, help="name for csv column for ID")
    parser.add_argument("original_mark_name", type=str, help="name for csv column for original nucleotide")
    parser.add_argument("replacement_mark_name", type=str, help="name for csv column for replacemenent nucleotide")
    parser.add_argument("score_name", type=str, help="name for csv column for score from Mave")    
    parser.add_argument("--target_layer", type=int, default=27, help="The layer to be extracted")
    args = parser.parse_args()

    linearCKA_data = {}
    MAVE_data = {}

    #loop it through all CSV files again to get MAVE perdiction. Prep for MAVE done first
    df = pd.read_csv(f"{args.file_name}")
    locations = df[args.location_name]
    original = df[args.original_mark_name]
    replace = df[args.replacement_mark_name]

    mave_value = df[args.score_name]

    comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
    original = original.map(lambda x: comp_dict.get(str(x), x))
    replace = replace.map(lambda x: comp_dict.get(str(x), x))

    #debug

    # for i in range(len(locations)):
    #     if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
    #         continue
    #     filename = f"L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"

    #     for item in folder.iterdir():
    #         if item.is_file():
    #             if("wildtype" in item.name): 
    #                 continue
    #             modified = item.name

    #             if(modified == filename):
    #                 print("WAEA")
                

    linearCKA_data = gen_linearCKA(args.desti)
    #generate data for MAVE:
    MAVE_data, MAVE_data_raw = gen_mave(locations, original, replace, mave_value, args.desti, args.target_layer, linearCKA_data)

    #generate the lists for cmp, with validation that it's in both (again)
    start_time = time.perf_counter()

    comp_data_true = []
    comp_data_perdict = []
    comp_data_intron_true = []
    comp_data_intron_perd = []
    comp_data_exon_true = []
    comp_data_exon_perd = []

    comp_data_silent_true = []
    comp_data_silent_perd = []
    comp_data_miss_non_true = []
    comp_data_miss_non_perd = []

    data_raw = []
    data_intron_raw = []
    data_exon_raw = []
    data_silent_raw = []
    data_miss_non_raw = []

    for key in linearCKA_data:
        if key in MAVE_data:
            #this means it exists in MAVE data
            comp_data_true.append(MAVE_data[key])
            data_raw.append(MAVE_data_raw[key])
            comp_data_perdict.append(linearCKA_data[key])
            type = sys_to_inex(key)
            if(type == "exon"):
                comp_data_exon_true.append(MAVE_data[key])
                data_exon_raw.append(MAVE_data_raw[key])
                comp_data_exon_perd.append(linearCKA_data[key])
                #exon should do for silent
                if(silent_or_missense(key) == "Silent (synonymous)"):
                    comp_data_silent_true.append(MAVE_data[key])
                    data_silent_raw.append(MAVE_data_raw[key])
                    comp_data_silent_perd.append(linearCKA_data[key])
                else:
                    #missense or nonsense
                    comp_data_miss_non_true.append(MAVE_data[key])
                    data_miss_non_raw.append(MAVE_data_raw[key])
                    comp_data_miss_non_perd.append(linearCKA_data[key])
            elif(type == "intron"):
                comp_data_intron_true.append(MAVE_data[key])
                data_intron_raw.append(MAVE_data_raw[key])
                comp_data_intron_perd.append(linearCKA_data[key])

    roc_score = roc_auc_score(comp_data_true, comp_data_perdict)
    intron_roc_score = roc_auc_score(comp_data_intron_true, comp_data_intron_perd)
    exon_roc_score = roc_auc_score(comp_data_exon_true, comp_data_exon_perd)

    slient_roc_score = roc_auc_score(comp_data_silent_true, comp_data_silent_perd)
    miss_non_roc_score = roc_auc_score(comp_data_miss_non_true, comp_data_miss_non_perd)

    corr_all, p_value_all = spearmanr(data_raw, comp_data_perdict)
    corr_intron, p_value_intron = spearmanr(data_intron_raw, comp_data_intron_perd)
    corr_exon, p_value_exon = spearmanr(data_exon_raw, comp_data_exon_perd)
    corr_silent, p_value_silent = spearmanr(data_silent_raw, comp_data_silent_perd)
    corr_miss_non, p_value_miss_non = spearmanr(data_miss_non_raw, comp_data_miss_non_perd)

    end_time = time.perf_counter()

    print(f"NUMBER OF DATA COMPARED {len(comp_data_true)} which should equal {len(comp_data_perdict)}")
    print(f"THE AUROC SCORE IN GENERAL IS {roc_score} WITH TIME {end_time - start_time}")
    print(f"AUROC score for introns only is {intron_roc_score} with {len(comp_data_intron_true)} introns.")
    print(f"AUROC score for exons only is {exon_roc_score} with {len(comp_data_exon_true)} exons.")
    print(f"AUROC score for slient only is {slient_roc_score} with {len(comp_data_silent_true)} introns.")
    print(f"AUROC score for missense_nonsense only is {miss_non_roc_score} with {len(comp_data_miss_non_true)} exons.")

    print(f"Spearman Correlation of ALL: {corr_all} with p-value of {p_value_all}")
    print(f"Spearman Correlation of INTRONS: {corr_intron} with p-value of {p_value_intron}")
    print(f"Spearman Correlation of EXONS: {corr_exon} with p-value of {p_value_exon}")
    print(f"Spearman Correlation of SLIENT: {corr_silent} with p-value of {p_value_silent}")
    print(f"Spearman Correlation of MISSENSE/NONSENSE: {corr_miss_non} with p-value of {p_value_miss_non}")

    # fig, ax = plt.subplots(figsize=(6, 6))
    # RocCurveDisplay.from_predictions(comp_data_true, comp_data_perdict, name="Class", ax=ax)
    # plt.title("General AUROC Curve")
    # plt.show()

    # fig, ax = plt.subplots(figsize=(6, 6))
    # RocCurveDisplay.from_predictions(comp_data_intron_true, comp_data_intron_perd, name="Class", ax=ax)
    # plt.title("Intron AUROC Curve")
    # plt.show()

    # fig, ax = plt.subplots(figsize=(6, 6))
    # RocCurveDisplay.from_predictions(comp_data_exon_true, comp_data_exon_perd, name="Class", ax=ax)
    # plt.title("Exon AUROC Curve")
    # plt.show()





print("start")
if __name__ == "__main__":
    main()