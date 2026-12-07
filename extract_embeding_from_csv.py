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
from get_pos import getpostp53
from extract_embeding import get_embeddings, create_attached
from pathlib import Path

def flipcut(seq_embeddings, seq_opp_embeddings, cut_site):
    if(not seq_embeddings.shape == seq_opp_embeddings.shape):
        raise Exception("Embeddings martix for sense and antisense are not the same shape.")
    total_size = seq_embeddings.shape[0] - 1

    print(f"Shape of matrix:{seq_embeddings.shape}")

    #flip antisense, cut down, and attach
    seq_opp_embeddings = np.flip(seq_opp_embeddings, axis=0)
    seq_opp_embeddings = seq_opp_embeddings[:cut_site, :]
    seq_embeddings = seq_embeddings[cut_site:, :]

    combined = np.vstack((seq_opp_embeddings, seq_embeddings))
    print(f"Combined matrix size before target deletion: {combined.shape}")

    combined = np.delete(combined, cut_site, axis=0)
    print(f"Combined matrix size after target deletion: {combined.shape}")

    new_total_size = combined.shape[0]-1
    if(not new_total_size == total_size-1):
        raise Exception(f"Cutting went wrong, size did not decrease by 1. New total size is {new_total_size} and old total size is {total_size}")
    
    return combined

def main():

    parser = argparse.ArgumentParser(description="extract_from_csv")

    #default start for TP53 is 7687490, based on file
    #Wildtype is based on the COMPLIMENT strand, SPDI is based on the FORWARD strand
    parser.add_argument("file_name", type=str, help="CSV file name")
    parser.add_argument("location_name", type=str, help="name for csv column for ID")
    parser.add_argument("original_mark_name", type=str, help="name for csv column for original nucleotide")
    parser.add_argument("replacement_mark_name", type=str, help="name for csv column for replacemenent nucleotide")
    parser.add_argument("wild_type", type=str, help="wild type file name")
    parser.add_argument("desti", type=str, help="desitrnatrion")
    parser.add_argument("--target_layer", type=int, default=27, help="The layer to be extracted")
    args = parser.parse_args()

    df = pd.read_csv(f"{args.file_name}")
    
    locations = df[args.location_name]
    original = df[args.original_mark_name]
    replace = df[args.replacement_mark_name]

    #since original and replace are on opposite sequence compared to wildtype, need to flip them
    comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
    original = original.map(lambda x: comp_dict.get(str(x), x))
    replace = replace.map(lambda x: comp_dict.get(str(x), x))

    with open(str(args.wild_type).strip().rstrip(','), "r", encoding="utf-8") as file:
        wild_str = file.read().replace("\n", "")

    # Verify CUDA visibility inside WSL
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load Evo2
    try: 
        evo2_model = Evo2('evo2_7b', local_path='model/evo2_7b_base/evo2_7b.pt')
    except:
        raise Exception("Evo2 model loading process failed. Check local path.")

    #get layer
    layer_name = 'blocks.'+(str)(args.target_layer)+'.mlp'

    #extract for wildtype
    print("Extracting wildtype form")
    antisense_seq_temp = Seq(wild_str)
    wild_str_opposite = antisense_seq_temp.reverse_complement()
    wildtype = get_embeddings(wild_str, evo2_model, device, layer_name)
    wildtype_opp = get_embeddings(wild_str_opposite, evo2_model, device, layer_name)
    print("Finished wildtype extraction")

    #PRIMARY LOOP
    snv_count = 0
    total_time = 0

    for i in range(len(locations)):
        
        start_time = time.perf_counter()
        if(not(len(str(original[i])) == 1 and len(str(replace[i])) == 1)):
            end_time = time.perf_counter()
            print("NOT A SNV, skipping.")
            total_time += (end_time - start_time)
            print(f"Loop completed in {end_time - start_time} seconds. Progress of {i+1}/{len(locations)} processed with {snv_count} SNVs so far. Total time elapsed of {total_time} seconds")
            continue
        
        folder_path = Path(args.desti)
        already_exists = False
        #skip if embedding already exists
        for item in folder_path.iterdir():
            if(f"L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy" == item.name):
                already_exists = True

                #try to load the file and if that fails, means doesn't exist
                try:
                    filepath1 = f"{args.desti}/L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy"
                    filepath2 = f"{args.desti}/L{args.target_layer}_wildtype_{getpostp53(locations[i])}.npy"
                    X = np.load(str(filepath1))
                    Y = np.load(str(filepath2))
                except EOFError:
                    print(f"Corrupted file? Filepath of {filepath1} or {filepath2}")
                    already_exists = False
                except ValueError:
                    print(f"ValueError Corrupt file? Filepath of {filepath1} or {filepath2}")
                    already_exists = False

        if(already_exists):
            end_time = time.perf_counter()
            print("This embedding already exists!")
            total_time += (end_time - start_time)
            snv_count += 1
            print(f"Loop completed in {end_time - start_time} seconds. Progress of {i+1}/{len(locations)} processed with {snv_count} SNVs so far. Total time elapsed of {total_time} seconds")
            continue

        print(f"{getpostp53(locations[i])} where {original[i]} becomes {replace[i]}, SNV")
        #validate
        loc_nucloetide = wild_str[getpostp53(locations[i])]
        if(not loc_nucloetide == original[i]):
            raise Exception(f"Wildtype result does not match what the variant says should be there at {getpostp53(locations[i])}. Wild type returns {loc_nucloetide} but indicates it should be {original[i]}")
        #generate the wildtype form 
        combined_wildtype = flipcut(wildtype, wildtype_opp, getpostp53(locations[i]))
        print("Wildtype form generated")

        #create the opposite sequence
        sequence = wild_str[:getpostp53(locations[i])] + replace[i] + wild_str[getpostp53(locations[i]) + 1 :]
        antisense_seq_temp = Seq(sequence)
        sequence_opposite = antisense_seq_temp.reverse_complement()
        #generaete the modified form
        combined_modify = create_attached(sequence, sequence_opposite, evo2_model, device, layer_name, getpostp53(locations[i]))
        print("Modified form generated")

        targetWT = os.path.join(str(args.desti).strip().rstrip(','), f"L{args.target_layer}_wildtype_{getpostp53(locations[i])}.npy")
        targetM = os.path.join(str(args.desti).strip().rstrip(','), f"L{args.target_layer}_cut_{getpostp53(locations[i])}_{original[i]}-to-{replace[i]}.npy")
        
        end_time = time.perf_counter()

        #save the values
        try:
            np.save(targetWT, combined_wildtype)
            np.save(targetM, combined_modify)
        except Exception as e:
            print(f"Invalid or nonexistant desitiantion, not saving anything. Error Message: {str(e)}")
        finally:
            total_time += (end_time - start_time)
            snv_count += 1
            print(f"Loop completed in {end_time - start_time} seconds. Progress of {i+1}/{len(locations)} processed with {snv_count} SNVs so far. Total time elapsed of {total_time} seconds")
            #validate existance check
            folder = Path(args.desti)
            check_count = 0
            for item in folder.iterdir():
                if item.is_file():  # Skip subfolders
                    #skip those with wildtype in the name
                    if("wildtype" in item.name): 
                        continue
                    check_count += 1
            
            print(f"Checking the file shows a count of {check_count} which should equall processed SNVS, being {snv_count}")



    print(f"Finished processed {snv_count} SNVs, taking a total time of {total_time} seconds.")


print("start")
if __name__ == "__main__":
    main()