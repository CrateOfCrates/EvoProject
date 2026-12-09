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
from get_pos import getpostp53, convertbackfromtp53
from visualize_diff import gen_diff_visualize
from examine_all_linearCKA import gen_linearCKA, gen_mave
from pathlib import Path
from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt
from classify import sys_to_inex, silent_or_missense

def gen_AUROC_graph(args):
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

    #generate data for CKA
    linearCKA_data = gen_linearCKA(args.desti)
    #generate data for MAVE:
    MAVE_data, _ = gen_mave(locations, original, replace, mave_value, args.desti, args.target_layer, linearCKA_data)

    #generate the lists for cmp, with validation that it's in both (again)
    start_time = time.perf_counter()
    comp_data_true = []
    comp_data_perdict = []
    for key in linearCKA_data:
        if key in MAVE_data:
            comp_data_true.append(MAVE_data[key])
            comp_data_perdict.append(linearCKA_data[key])

    fig, ax = plt.subplots(figsize=(6, 6))

    RocCurveDisplay.from_predictions(comp_data_true, comp_data_perdict, name="Class", ax=ax)
    plt.show()

def look_through(args):

    intron = 0
    exon = 0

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

    #generate data for CKA
    linearCKA_data = gen_linearCKA(args.desti)
    #generate data for MAVE:
    MAVE_data, _ = gen_mave(locations, original, replace, mave_value, args.desti, args.target_layer, linearCKA_data)

    folder = Path(args.desti)  
    for item in folder.iterdir():
        if item.is_file():  # Skip subfolders
            #skip those with wildtype in the name
            if("wildtype" in item.name): 
                continue    
            #now visualize

            #get title
            info = item.name.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")

            cut_site1 = info[2]
            
            comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
            chromosome = "NC_000017.11"
            title = f"{chromosome}:{str(convertbackfromtp53(int(cut_site1)))}:{comp_dict[info[3]]}:{comp_dict[info[5]]} "

            title += f"({item.name}) "

            #gen_diff_visualize(f"{args.desti}/{item.name}")

            type = sys_to_inex(item.name)

            title += f": {type}, "

            keyfind = f"{args.desti}/{item.name}"

            if(MAVE_data[keyfind] == 1):
                title += "benign"
            elif(MAVE_data[keyfind] == 0):
                title += "pathogenic"
            else:
                title += "?????"

            title += silent_or_missense(item.name)

            ##title += f", LinearCKA: {linearCKA_data[keyfind]}"
            
            print(title)

            if(type == "exon"):
                exon += 1
            else:
                intron += 1

    print(f"EXONS: {exon} and INTRONS: {intron}")

def search_for(args):

    folder = Path(args.desti)  
    for item in folder.iterdir():
        if item.is_file():  # Skip subfolders
            #skip those with wildtype in the name
            if("wildtype" in item.name): 
                continue    
            #now visualize
            path = f"{args.desti}/{item.name}"
            info = path.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")
            cut_site1 = info[2]
            
            comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
            chromosome = "NC_000017.11"
            title = f"{chromosome}:{str(convertbackfromtp53(int(cut_site1)))}:{comp_dict[info[3]]}:{comp_dict[info[5]]}"

            #print if sites match
            print(title)
            
            if(not title == args.search_target): continue

            print("MATCH")

            gen_diff_visualize(path)

def tempscan(args):
    folder = Path(args.desti)  
    for item in folder.iterdir():
        if item.is_file():  # Skip subfolders
            #skip those with wildtype in the name
            if("wildtype" in item.name): 
                continue    
            
            path = f"{args.desti}/{item.name}"
            info = path.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")
            cut_site1 = info[2]
            comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
            chromosome = "NC_000017.11"
            title = f"{chromosome}:{str(convertbackfromtp53(int(cut_site1)))}:{comp_dict[info[3]]}:{comp_dict[info[5]]} "

            print(f"{title} with {silent_or_missense(item.name)}")


def main():
    parser = argparse.ArgumentParser(description="visualize")
    parser.add_argument("desti", type=str, help="place where all the extracted files are")
    parser.add_argument("file_name", type=str, help="CSV file name")
    parser.add_argument("location_name", type=str, help="name for csv column for ID")
    parser.add_argument("original_mark_name", type=str, help="name for csv column for original nucleotide")
    parser.add_argument("replacement_mark_name", type=str, help="name for csv column for replacemenent nucleotide")
    parser.add_argument("score_name", type=str, help="name for csv column for score from Mave")  
    parser.add_argument("--search_target", type=str, default="", help="The target to be serached for to visualize. give in SPDI")  
    parser.add_argument("--target_layer", type=int, default=27, help="The layer to be extracted")
    args = parser.parse_args()

    look_through(args)

    #gen_AUROC_graph()



if __name__ == "__main__":
    main()