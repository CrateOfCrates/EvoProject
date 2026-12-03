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
from difference_calc import preform_linearCKA
from get_pos import getpostp53
from pathlib import Path
from sklearn.metrics import roc_auc_score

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

    folder = Path(args.desti)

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
                
    #iterate to generate the datasets for all
    progress = 0   
    total_files = len(list(folder.iterdir()))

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
                wildtype_file = f"{args.desti}/{modified_parts[0]}_wildtype_{modified_parts[2]}.npy"
                modified = args.desti + "/" + modified
                progress += 1
                print(f"{item.name} RUNS with PROGRESS {progress}/{total_files}")

    total_files = progress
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
                wildtype_file = f"{args.desti}/{modified_parts[0]}_wildtype_{modified_parts[2]}.npy"
                modified = args.desti + "/" + modified

                value = preform_linearCKA(modified, wildtype_file)
                progress += 1
                print(f"{item.name} with diff of {value} Progress: {progress}/{total_files}")

                if(not value == -1):
                    linearCKA_data[modified] = value

    #validation for data
    for key in linearCKA_data:
        if(linearCKA_data[key] > 1 or linearCKA_data[key] < 0):
            raise Exception("Invalid value inside linearCKA data")
    end_time = time.perf_counter()
    print(f"time taken for LinearCKA is {end_time - start_time} secs")
        
    #this iterates through the perdicted results by MAVE
    start_time = time.perf_counter()
    missing = 0
    missing_list = []

    for i in range(len(locations)):

        if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
            continue

        filename = f"diff2/L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"
        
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
        print(f"MAVE SCAN WITH PROGRESS {i}/{len(locations)}")

    end_time = time.perf_counter()
    print(f"TIME TAKEN FOR MAVE DATA DICT GENERATION: {end_time - start_time}")
    print(f"TOTAL MISSING FROM MAVE vs LINEARCKA data: {missing}")

    #generate the lists for cmp
    start_time = time.perf_counter()
    comp_data_true = []
    comp_data_perdict = []
    for key in linearCKA_data:
        if key in MAVE_data:
            comp_data_true.append(MAVE_data[key])
            comp_data_perdict.append(linearCKA_data[key])

    roc_score = roc_auc_score(comp_data_true, comp_data_perdict)
    end_time = time.perf_counter()

    print(f"NUMBER OF DATA COMPARED {len(comp_data_true)} which should equal {len(comp_data_perdict)}")
    print(f"THE AUROC SCORE IS {roc_score} WITH TIME {end_time - start_time}")



print("start")
if __name__ == "__main__":
    main()