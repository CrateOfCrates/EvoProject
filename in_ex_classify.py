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
from pathlib import Path
from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt
from get_pos import convertbackfromtp53
import re

def load_ucsc_regions(filepath):
    regions = []
    range_re = re.compile(r"range=([^:]+):(\d+)-(\d+)")
    current_range = None

    with open(filepath) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                m = range_re.search(line)
                if m:
                    current_range = (int(m.group(2)), int(m.group(3)))
                else:
                    current_range = None

            
            elif current_range is not None:
                #uuper = exon
                region_type = "exon" if line[0].isupper() else "intron"
                regions.append((current_range[0], current_range[1], region_type))
                current_range = None
    return regions

def sys_to_inex(filename, filepath_for_check="bettertp53.fasta"):
    info = filename.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")
    cut_site1 = info[2]


    comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
    chromosome = "NC_000017.11"
    title = f"{chromosome}:{str(convertbackfromtp53(int(cut_site1)))}:{comp_dict[info[3]]}:{comp_dict[info[5]]}"
    #print(title)
    

    variant_spdi = int(convertbackfromtp53(int(cut_site1)))
    original = comp_dict[info[3]]
    replace = comp_dict[info[5]]

    regions = load_ucsc_regions(filepath_for_check)

    #print(regions)

    new_pos = variant_spdi+1
    original = original.upper()
    replace = replace.upper()

    BASES = ["A", "T", "G", "C"]
    if original not in BASES or replace not in BASES or original == replace:
        return "invalid bases"

    for startnuc, endnuc, type in regions:
        #print(f"{startnuc} <= {new_pos} <= {endnuc}")
        if(startnuc<=new_pos<=endnuc):
            #print(f"Found: {type}")
            if(type == "intron"):
                return "intron"
            elif(type == "exon"):
                return "exon"
    
    return "invalid or not found"

def main():
    parser = argparse.ArgumentParser(description="check if intron or exon")
    parser.add_argument("filename", type=str, help="filename")
    args = parser.parse_args()

    print(sys_to_inex(args.filename))

if __name__ == "__main__":
    main()