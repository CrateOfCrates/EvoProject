import numpy as np
import argparse
import matplotlib.pyplot as plt
from get_pos import convertbackfromtp53


def gen_diff_visualize(path, bounds=50):
    #const chromosome
    chromosome = "NC_000017.11"

    comp1 = path
    info = comp1.translate(str.maketrans({'.': ' ', '_': ' ', '-': " "})).split(" ")
    cut_site1 = info[2]

    comp2 = f"{info[0]}_wildtype_{info[2]}.npy"

    matrix_to_plot1 = np.load(comp1)
    matrix_to_plot2 = np.load(comp2)
    
    diff_matrix = matrix_to_plot1-matrix_to_plot2

    #diff_matrix = diff_matrix[int(cut_site1)-args.bounds:int(cut_site1)+args.bounds, :]

    # matrix_min = diff_matrix.min()
    # matrix_max = diff_matrix.max()
    # diff_matrix = (diff_matrix - matrix_min) / (matrix_max - matrix_min)

    plt.figure(figsize=(15, 9))
    plt.imshow(diff_matrix, aspect='auto', cmap='RdBu_r', vmin=-0.25, vmax=0.25)

    comp_dict = {"A": "T", "T": "A", "C": "G", "G": "C"}
    title = f"Variant {chromosome}:{str(convertbackfromtp53(int(cut_site1)))}:{comp_dict[info[3]]}:{comp_dict[info[5]]}"

    plt.title(title)
    print(title)

    plt.ylim(int(cut_site1)-bounds, int(cut_site1)+bounds)
    plt.ylabel(f"Nucleotides(Tokens)")
    plt.xlim(0, 2000)
    plt.xlabel(f"Embeddings")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="get embedding comps")

    parser.add_argument("comp1", type=str, help="path to file 1")
    parser.add_argument("--bounds", type=int, default=50, help="boundaries for visulatizaton")

    args = parser.parse_args()

    gen_diff_visualize(args.comp1, bounds=args.bounds)
    
if __name__ == "__main__":
    main()