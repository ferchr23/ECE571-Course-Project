import pandas as pd
import numpy as np
import os
import glob
from preprocess import load_preprocessed_data
from solutions import problem1_1, problem1_2, problem2_cross_city, problem2_same_city, problem2_sequence_variant, problem2_best_prediction_plots, problem3_1_PCA, problem3_1_KPCA, problem3_1_AutoEn, problem3_1_VarAutoEn, problem3_2_PCA, problem3_2_KPCA, problem3_2_AutoEn, problem3_2_VarAutoEn, problem3_reconstruction_curve, problem3_tsne, problem4_1, problem4_2, problem5_1, problem5_2

SEEDS = [42, 789, 256]

def load_data(data_folder:str) -> dict:
    """Finds all .xlsx files in the data folder and loads required sheets from the first one as a dictionary of DataFrames.

    Returns:
        dict: A dictionary of DataFrames, each corresponding to a specific sheet in the first .xlsx file found.
    Args:
        data_folder (str): The path to the folder containing the .xlsx files.
    """
    data_files = glob.glob(os.path.join(data_folder, "*.xlsx"))
    if not data_files:
        raise FileNotFoundError(f"No .xlsx files found in {data_folder}")
    if len(data_files) > 1:
        raise RuntimeError(f"Multiple .xlsx files found in {data_folder}: {data_files}")
    data_file = data_files[0]
    amhst_data = pd.read_excel(data_file, sheet_name="Amhst 5hr-daily '18-'20")
    davis3_data = pd.read_excel(data_file, sheet_name="Davis 5hr-daily '14-'16")
    davis6_data = pd.read_excel(data_file, sheet_name="Davis 5hr-daily '11-'16")
    huron3_data = pd.read_excel(data_file, sheet_name="Huron 5hr-daily '14-'16")
    huron6_data = pd.read_excel(data_file, sheet_name="Huron 5hr-daily '11-'16")
    sntbarb3_data = pd.read_excel(data_file, sheet_name="Snt.Barb 5hr-daily '14-'16")
    sntbarb6_data = pd.read_excel(data_file, sheet_name="Snt.Barb 5hr-daily '11-'16")
    lajolla3_data = pd.read_excel(data_file, sheet_name="LaJolla 5hr-daily '14-'16")
    lajolla6_data = pd.read_excel(data_file, sheet_name="LaJolla 5hr-daily '11-'16")
    data = {
        "amhst": amhst_data,
        "davis3": davis3_data,
        "davis6": davis6_data,
        "huron3": huron3_data,
        "huron6": huron6_data,
        "sntbarb3": sntbarb3_data,
        "sntbarb6": sntbarb6_data,
        "lajolla3": lajolla3_data,
        "lajolla6": lajolla6_data,
    }
    return data

# ----------- Load Preprocessed Data -----------
data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)),"data")
preprocessed_data = load_preprocessed_data(data_folder)

for seed in SEEDS:
    # ----------- Problem 1: Supervised Classification -------------

    problem1_1(preprocessed_data, seed=seed)
    problem1_2(preprocessed_data, seed=seed)

    # ------------- Problem 2: Supervised Regression ---------------

    problem2_same_city(preprocessed_data, seed=seed)
    problem2_cross_city(preprocessed_data, seed=seed)
    problem2_sequence_variant(preprocessed_data, seed=seed)

    # Prediction vs. truth for the best model of each setting (same-city MLPR, cross-city MLPR, sequence GRU): results/Problem2_Best
    problem2_best_prediction_plots(preprocessed_data, seed=seed)

    # -------------- Problem 3: Dimension Reduction ----------------
    # Choose d: held-out reconstruction MSE vs d for PCA/KPCA/AE/VAE, with the knee marked (results/Problem3_Curves)
    problem3_reconstruction_curve(preprocessed_data, seed=seed)

    # The spec asks for d = 2 / 5 / 10. Each function saves into its own d{d} folder, so runs don't overwrite each other.
    D_VALUES = [2, 5, 10]
    problem3_functions = [
        problem3_1_PCA, problem3_1_KPCA, problem3_1_AutoEn, problem3_1_VarAutoEn,   # reduced features -> Problem 1 classifiers
        problem3_2_PCA, problem3_2_KPCA, problem3_2_AutoEn, problem3_2_VarAutoEn,   # reduced features -> Problem 2 regressors
    ]
    for d in D_VALUES:
        for problem3_function in problem3_functions:
            problem3_function(preprocessed_data, d=d, seed=seed)

    # 2-D t-SNE maps of raw vs reduced test features, colored by class (results/Problem3_TSNE)
    problem3_tsne(preprocessed_data, d=5, seed=seed)

    # ----------- Problem 4: Semi-supervised Learning --------------
    problem4_1(preprocessed_data, seed=seed)
    problem4_2(preprocessed_data, seed=seed)

    # --------------- Problem 5: Transfer Learning -----------------
    problem5_1(preprocessed_data, seed=seed)
    problem5_2(preprocessed_data, seed=seed)