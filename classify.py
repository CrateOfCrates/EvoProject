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
from Bio.Seq import Seq

def load_ucsc_regions(filepath):
    regions = []
    range_re = re.compile(r"range=([^:]+):(\d+)-(\d+)")
    current_range = None
    seq_chunks = []

    with open(filepath) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if current_range is not None and seq_chunks:
                    seq = "".join(seq_chunks)
                    region_type = "exon" if seq[0].isupper() else "intron"
                    regions.append((current_range[0], current_range[1], region_type, seq.upper()))
                #add
                m = range_re.search(line)
                if m:
                    #is the line
                    current_range = (int(m.group(2)), int(m.group(3)))

                else:
                    current_range = None
                #clear
                seq_chunks = []
            
            elif current_range is not None:
                #uuper = exon
                seq_chunks.append(line)

    if current_range is not None and seq_chunks:
        seq = "".join(seq_chunks)
        region_type = "exon" if seq[0].isupper() else "intron"
        regions.append((current_range[0], current_range[1], region_type, seq))
    return regions

def sys_to_inex(filename, filepath_for_check="data/bettertp53.fasta"):
    info = filename.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")
    cut_site1 = info[2]
    variant_spdi = int(convertbackfromtp53(int(cut_site1)))

    regions = load_ucsc_regions(filepath_for_check)

    new_pos = variant_spdi+1

    for startnuc, endnuc, type, _ in regions:
        #print(f"{startnuc} <= {new_pos} <= {endnuc}")
        if(startnuc<=new_pos<=endnuc):
            #print(f"Found: {type}")
            if(type == "intron"):
                return "intron"
            elif(type == "exon"):
                return "exon"
    
    return "invalid or not found"

def classify_single_codon(normal: str, variant: str):
    normal_aa = (str)(Seq(normal).translate())
    variant_aa = (str)(Seq(variant_aa).translate())

    if(normal_aa == variant_aa):
        return "Silent"
    elif(variant_aa == "*"):
        return "Nonsense"
    else:
        return "Missense"

def silent_or_missense(filename: str, filepath_for_check="data/bettertp53.fasta"):
    info = filename.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")

    variant_spdi = int(convertbackfromtp53(int(info[2])))

    regions = load_ucsc_regions(filepath_for_check)
    new_pos = variant_spdi+1


    #make exon string
    exon_string = ""
    variant_idx = None

    for startnuc, endnuc, type, seq in regions:
        if(type == "exon"):
            if startnuc <= new_pos <= endnuc:
                variant_idx = len(exon_string) + (endnuc - new_pos)
            exon_string += seq

    if(variant_idx == None):
        return "intron or no valid codon"

    cds_start = exon_string.index("ATGGAGGAGCCGCAG")
    cds_len = 1182
    cds_idx = variant_idx - cds_start


    if 0 <= cds_idx < cds_len:
        codon_start = (cds_idx // 3) * 3
        pos_in_codon = cds_idx % 3

        ref_codon = exon_string[cds_start + codon_start : cds_start + codon_start + 3]
        mut_base = info[5]  # Complement SPDI alt base to match minus strand
        mut_codon = ref_codon[:pos_in_codon] + mut_base + ref_codon[pos_in_codon + 1:]

        ref_aa = Seq(ref_codon).translate()
        alt_aa = Seq(mut_codon).translate()

        if alt_aa == "*" and ref_aa != "*":
            return "Nonsense (premature stop)"
        elif ref_aa == alt_aa:
            return "Silent (synonymous)"
        else:
            return "Missense (non-synonymous)"

    else:
        return ("invalid spot??")
    
    

    #

def main():
    parser = argparse.ArgumentParser(description="check if intron or exon")
    parser.add_argument("filename", type=str, help="filename")
    args = parser.parse_args()

    print(silent_or_missense(args.filename))

if __name__ == "__main__":
    main()