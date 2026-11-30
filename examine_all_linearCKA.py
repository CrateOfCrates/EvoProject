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
import torch
import numpy as np
import pandas as pd
from Bio.Seq import Seq
from evo2 import Evo2
from difference_calc import preform_linearCKA
from get_pos import getpostp53
from pathlib import Path


def perdiction_check(args, locations, original, replace, mave_value, linearCKA_data, arbitrary_benchmark):
    ##PERDICTION TEST!!!
    correct = 0
    wrong = 0    
    for i in range(len(locations)):

        if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
            continue

        filename = f"diff2/L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"
        
        mave_status = ""
        cka_status = ""

        #make sure the file is in the filename
        if(not filename in linearCKA_data):
            #print(f"FILENAME NOT FOUND??? Filename: {filename}")
            continue

        linearCKA_result = linearCKA_data[filename]

        #if MAVE score is greater than 0 for FUNK data, means perdicted pathogenic
        if(mave_value[i] > 0):
            mave_status = "Pathogenic"
        else:
            mave_status = "Benign"


        #perdiction
        if(linearCKA_result > arbitrary_benchmark):
            cka_status = "Benign"
        else:
            cka_status = "Pathogenic"

        #check right verses wrong
        if(cka_status == mave_status):
            correct += 1
        else:
            wrong += 1
    
    print(f"arbitrary benchmark of {arbitrary_benchmark} results in {correct} correct and {wrong} incorrect")
    return (correct / (correct+wrong))

def main():

    parser = argparse.ArgumentParser(description="generate linearCKA based on embeddings")
    parser.add_argument("desti", type=str, help="place where all the extracted files are")
    parser.add_argument("file_name", type=str, help="CSV file name")
    parser.add_argument("location_name", type=str, help="name for csv column for ID")
    parser.add_argument("original_mark_name", type=str, help="name for csv column for original nucleotide")
    parser.add_argument("replacement_mark_name", type=str, help="name for csv column for replacemenent nucleotide")
    parser.add_argument("score_name", type=str, help="name for csv column for score from Mave")    
    parser.add_argument("--target_layer", type=int, default=17, help="The layer to be extracted")
    args = parser.parse_args()

    folder = Path(args.desti)

    linearCKA_data = {}

    #loop it through all CSV files again to get MAVE perdiction. Prep for MAVE done first
    df = pd.read_csv(f"{args.file_name}")
    locations = df[args.location_name]
    original = df[args.original_mark_name]
    replace = df[args.replacement_mark_name]

    mave_value = df[args.score_name]

    comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
    original = original.map(lambda x: comp_dict.get(str(x), x))
    replace = replace.map(lambda x: comp_dict.get(str(x), x))

    bt = 0.0
    bc = 0.0

    pt = 0.0
    pc = 0.0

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
    start_time = time.perf_counter()
    for item in folder.iterdir():
        if item.is_file():  # Skip subfolders
            #skip those with wildtype in the name
            if("wildtype" in item.name): 
                continue
            modified = item.name
            modified_parts = modified.split("_")
            #make corresponding wildtye
            wildtype_file = f"{args.desti}/{modified_parts[0]}_wildtype_{modified_parts[2]}.npy"
            modified = args.desti + "/" + modified


            value = preform_linearCKA(modified, wildtype_file)
            print(f"{item.name} with diff of {value}")

            linearCKA_data[modified] = value

    #time
    end_time = time.perf_counter()
    print(f"TIME TAKEN FOR LINEARCKA: {end_time - start_time}")

    #print out dict contents
    for key in linearCKA_data:
        print(f"KEY OF {key} has VALUE of {linearCKA_data[key]}")
        for i in range(len(locations)):
            if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
                continue
            filename = f"L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"
            if(filename == key):
                print("MATCH FOUND")


    start_time = time.perf_counter()

    missing = 0
    missing_list = []

    for i in range(len(locations)):

        if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
            continue

        filename = f"diff2/L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"
        
        status = ""

        #make sure the file is in the filename
        if(not filename in linearCKA_data):
            print(f"FILENAME NOT FOUND??? Filename: {filename}")
            missing += 1
            missing_list.append(filename)
            continue
        linearCKA_result = linearCKA_data[filename]

        #if MAVE score is greater than 0 for FUNK data, means perdicted pathogenic
        if(mave_value[i] > 0):
            status = "Perdicted Pathogenic"
            pt += linearCKA_result
            pc += 1
        else:
            status = "Perdicted Benign"
            bt += linearCKA_result
            bc += 1
        
        print(f"{status} of Mave has LinearCKA value of {linearCKA_result}")

    p_bt = 0.0
    p_bc = 0.0
    p_pt = 0.0
    p_pc = 0.0

    end_time = time.perf_counter()
    print(f"TIME TAKEN FOR COMPS: {end_time - start_time}")
    
    print(f"Avg benign = {bt/bc}")
    print(f"Avg pathogenic = {pt/pc}")
    print(f"TOTAL MISSING IS: {missing}")

    #perdiction test it

    best_trial_mark = 0.5
    best_trial_acc = 0.0

    mark = 0.8

    start_time = time.perf_counter()
    while(mark < 1.0):
        acc = perdiction_check(args, locations, original, replace, mave_value, linearCKA_data, mark)
        if(acc > best_trial_acc):
            best_trial_mark = mark
            best_trial_acc = acc
        mark += 0.0001
    
    end_time = time.perf_counter()
    print(f"TIME TAKEN FOR PERDICTION: {end_time - start_time}")
    print(f"Best trial is {best_trial_mark} with acc of {best_trial_acc}")

    

print("start")
if __name__ == "__main__":
    main()