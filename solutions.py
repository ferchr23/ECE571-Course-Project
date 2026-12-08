import numpy as np
import pandas as pd
import torch
import json
import os
import matplotlib
matplotlib.use("Agg")
from time import perf_counter
import matplotlib.pyplot as plt
from torch import nn
from models import train_and_predict_nb, train_and_predict_knn, train_and_predict_rf, train_and_predict_mlpc, train_and_predict_linreg, train_and_predict_mlpr, train_linreg, train_mlpr, predict_model, train_and_predict_sequence_reg, RecurrentRegressionModel, TransformerRegressorModel, AutoEncoder, train_autoencoder, VariationalAutoEncoder, self_training_knn, self_training_mlp, self_training_nb, self_training_rf, co_train, label_spreading_train_predict, mlpc_with_early_stop, tl_recalibrate, tl_pred_as_feat, MLPClassifierNet, fit_tlclassifier, predict_classifier, fine_tune
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, root_mean_squared_error, mean_absolute_error, ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA, KernelPCA

SKY_CLASSES = ["Clear", "Partly-Cloudy", "Cloudy"]
POWER_CLASSES = np.array(["Low", "Medium", "High"])

def _fit_and_scale(x_tr):
    # One-hot encoded feaures and periodic encoded features do not need scaling, already constained to set ranges
    no_scaler = [c for c in x_tr.columns if c.startswith("Cloud_") or c.endswith(("_sin","_cos"))]

    to_scale = [c for c in x_tr.columns if c not in no_scaler]
    # Reorder columns, so those scaled are first, set to return pandas df
    scaler = ColumnTransformer([("num", StandardScaler(), to_scale)], remainder="passthrough", verbose_feature_names_out=False)
    scaler.set_output(transform="pandas")
    X_tr = scaler.fit_transform(x_tr)
    return X_tr, scaler

def _save_confusion_matrix(y, y_hat, classes, out_dir, problem, city, model, seed):
    """Plot a confusion matrix and save it as a PNG. Returns the PNG path together with the class
    labels and the matrix of counts (rows = true class, columns = predicted class, in label order),
    so the counts are stored in the result JSON and can be summed across cities and seeds later."""
    os.makedirs(out_dir, exist_ok=True)
    file_name = f"{problem}_{city}_{model}_seed({seed}).png".replace(" ", "-")
    path = os.path.join(out_dir,file_name)

    labels = [str(c) for c in classes]
    counts = confusion_matrix(np.asarray(y).astype(str), np.asarray(y_hat).astype(str), labels=labels)
    confmat = ConfusionMatrixDisplay(counts, display_labels=labels)
    confmat.plot(cmap="Blues", colorbar=False)
    confmat.ax_.set_title(f"Problem {problem}: {model} - {city} (seed {seed})")
    confmat.figure_.tight_layout()
    confmat.figure_.savefig(path, dpi=150)
    plt.close(confmat.figure_)

    return {"plot": path, "labels": labels, "counts": counts.tolist()}

def _save_prediction_plot(y, y_hat, out_dir, problem, city, model, seed, n_rows=100):
    """Plot prediction-vs-truth figure for regression, returning its path.
    Left panel: the first n_rows test samples in time order.
    Right panel: every test sample as predicted vs true, y = x is ideal."""
    os.makedirs(out_dir, exist_ok=True)
    file_name = f"{problem}_{city}_{model}_prediction_seed({seed}).png".replace(" ", "-")
    path = os.path.join(out_dir, file_name)
    y, y_hat = np.asarray(y, dtype=float), np.asarray(y_hat, dtype=float)
    rmse = root_mean_squared_error(y, y_hat)

    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})

    n = min(n_rows, len(y))
    ax_t.plot(np.arange(n), y[:n], label="True", color="black", linewidth=1.5)
    ax_t.plot(np.arange(n), y_hat[:n], label="Predicted", color="tab:orange", linewidth=1.2, linestyle="--")
    ax_t.set_xlabel("Test sample (time order, 30-min steps within the 10:00-14:30 window)")
    ax_t.set_ylabel("Output Power (kW)")
    ax_t.set_title(f"First {n} test samples")
    ax_t.legend()

    lo, hi = min(y.min(), y_hat.min()), max(y.max(), y_hat.max())
    ax_s.scatter(y, y_hat, s=4, alpha=0.3, color="tab:blue")
    ax_s.plot([lo, hi], [lo, hi], color="black", linewidth=1, label="y = x")
    ax_s.set_xlabel("True Output Power (kW)")
    ax_s.set_ylabel("Predicted Output Power (kW)")
    ax_s.set_title(f"All test samples (RMSE {rmse:.2f} kW)")
    ax_s.legend()

    fig.suptitle(f"Problem {problem}: {model} - {city} (seed {seed})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

def _save_json(data, out_dir, problem, seed, city=None):
    # city is optional: functions that save one file per city pass it so the file names stay unique
    os.makedirs(out_dir, exist_ok=True)
    name = f"{problem}_{city}" if city is not None else problem
    json_path = f"{name}_seed{seed}_results.json".replace(" ", "-")
    path = os.path.join(out_dir, json_path)

    json_str = json.dumps(data, indent=4, default=lambda o: o.tolist())
    with open(path, "w") as f:
        f.write(json_str)

def _problem1_1_preprocess(df):
    # Create Clear-Sky Index labels
    df["Clear-Sky Index"] = df["GHI"] / df["Clearsky GHI"]
    df["Sky Condition"] = pd.cut(df["Clear-Sky Index"], bins=[-float("inf"), 0.4, 0.85, float("inf")], labels=["Cloudy", "Partly-Cloudy", "Clear"], right=False)

    train_df = df.iloc[:int(len(df)*0.75)]
    Y_tr = train_df['Sky Condition'].to_numpy()
    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label
    train_features = train_df.drop(columns=['Year', 'GHI', 'Clearsky GHI', 'Sky Condition', "Clear-Sky Index"])
    test_df = df.iloc[int(len(df)*0.75):]
    test_features = test_df.drop(columns=['Year', 'GHI', 'Clearsky GHI', 'Sky Condition', "Clear-Sky Index"])
    Y_te = test_df['Sky Condition'].to_numpy()

    X_tr, scaler = _fit_and_scale(train_features)
    X_te = scaler.transform(test_features)
    
    return X_tr, Y_tr, X_te, Y_te

def _problem1_2_preprocess(df):
    train_df = df.iloc[:int(len(df)*0.75)]

    # Split the training data into terciles, 3 equally sized populations, based on output power
    train_power = train_df['Output Power'].to_numpy()
    power_tercile_boundaries = np.quantile(train_power, [1/3, 2/3])
    # Use the boundaries to label each sample as 0 (low), 1 (medium), or 2 (high)
    Y_tr = POWER_CLASSES[np.digitize(train_power, power_tercile_boundaries)]

    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label, encoding existing features
    train_features = train_df.drop(columns=['Year','Output Power'])

    # Use the same boundaries to generate test labels
    test_df = df.iloc[int(len(df)*0.75):]
    test_power = test_df['Output Power'].to_numpy()
    Y_te = POWER_CLASSES[np.digitize(test_power, power_tercile_boundaries)]
    test_features = test_df.drop(columns=['Year', 'Output Power'])

    X_tr, scaler = _fit_and_scale(train_features)
    X_te = scaler.transform(test_features)

    return X_tr, Y_tr, X_te, Y_te

def _problem2_1_preprocess(df):
    train_df = df.iloc[:int(len(df)*0.80)]
    train_labels = train_df['Output Power'].to_numpy()
    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label, encoding existing features
    train_features = train_df.drop(columns=['Year','Output Power'])

    test_df = df.iloc[int(len(df)*0.80):]
    Y_te = test_df['Output Power'].to_numpy()
    test_features = test_df.drop(columns=['Year', 'Output Power'])

    X_tr, scaler = _fit_and_scale(train_features)
    X_te = scaler.transform(test_features)

    y_scaler = StandardScaler()
    Y_tr = y_scaler.fit_transform(train_labels.reshape(-1, 1)).ravel()

    return X_tr, Y_tr, X_te, Y_te, y_scaler

def _problem2_2_preprocess(train_df):
    train_labels = train_df['Output Power'].to_numpy()
    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label, encoding existing features
    train_features = train_df.drop(columns=['Year','Output Power'])

    X_tr, x_scaler = _fit_and_scale(train_features)
    
    # Normalize labels by maximum Output Power. This is an "oracle-scale" change. Otherwise residuals are dominated by scale differences between cities, likely a result of the size of their solar grid installation. I should report the effect of this change, saving output both with and without the normalization.
    train_labels = train_labels / np.max(train_labels)
    
    y_scaler = StandardScaler()
    Y_tr = y_scaler.fit_transform(train_labels.reshape(-1, 1)).ravel()
    return X_tr, Y_tr, x_scaler, y_scaler

# Almost identical to 2_1 preprocess, but keeps Output Power as a feature
def _problem2_3_preprocess(df):
    train_df = df.iloc[:int(len(df)*0.80)]
    train_labels = train_df['Output Power'].to_numpy()
    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label, encoding existing features
    train_features = train_df.drop(columns=['Year'])

    test_df = df.iloc[int(len(df)*0.80):]
    Y_te = test_df['Output Power'].to_numpy()
    test_features = test_df.drop(columns=['Year'])

    X_tr, scaler = _fit_and_scale(train_features)
    X_tr = X_tr.to_numpy(dtype=np.float32)
    X_te = scaler.transform(test_features).to_numpy(dtype=np.float32)
    y_scaler = StandardScaler()
    Y_tr = y_scaler.fit_transform(train_labels.reshape(-1, 1)).ravel()
    return X_tr, Y_tr, X_te, Y_te, y_scaler
    
# ----------- Problem 1: Supervised Classification -------------
# Sky-condition class: Multi-class (3) - classify from Clear-Sky Index k = GHI / Clearsky GHI
#   Clear: 0.85<=k<=1.0, Partly-Cloudy: 0.4<=k<0.85, Cloudy: k<0.4
#   Must exclude GHI and Clearsky GHI as features, as they define the label
# Generation-regime class: Multi-class (3) - classify Output Power into Low / Medium / High for each city

# Balanced accuracy - mean of per-class recall. Prefer over raw accuracy
# Make a confusion matrix, per-class metrics, find sky/regime classes that are the hardest to classify

# Use Naive Bayes, KNN, and randomForest of decision trees, and use MLP as deep learning option

def problem1_1(preprocessed_data:dict, seed:int):
    # Sky condition classification - Clear-Sky Index (k) = GHI / Clearsky GHI
    # Same-city classification: chronological 75/25 split in each city
    save_dir = f"results/Problem1_1"
    city_results = []
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city].copy()

        X_tr, Y_tr, X_te, Y_te = _problem1_1_preprocess(df)

        # Drop cloud encoding features for Naive Bayes, as creating guassian distributions for categorical features is not appropriate. Keep for other models 
        # Naive Bayes
        nb_predictions = train_and_predict_nb(X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1), Y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1))

        classes = SKY_CLASSES

        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "1.1", city, "NaiveBayes", seed),
            "class report": classification_report(Y_te, nb_predictions, output_dict=True)            
        }

        print("\n\nProcessing City: ", city)

        # KNN
        knn_predictions = train_and_predict_knn(X_tr, Y_tr, X_te)

        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "1.1", city, "KNN", seed),
            "class report": classification_report(Y_te, knn_predictions, output_dict=True)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(X_tr, Y_tr, X_te, seed=seed)

        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "1.1", city, "RandomForest", seed),
            "class report": classification_report(Y_te, rf_predictions, output_dict=True)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(X_tr, Y_tr, X_te, seed=seed)

        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "1.1", city, "MLPClassifier", seed),
            "class report": classification_report(Y_te, mlpc_predictions, output_dict=True)
        }

        city_data = {
            "city": city,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        city_results.append(city_data)

    data = {
        "problem": "1",
        "part": "Sky-condition Classifier",
        "results": city_results
    }
    _save_json(data, save_dir, "1.1", seed)

def problem1_2(preprocessed_data:dict, seed:int):
    # Generation regime classification - Labeling Output Power as low / medium / high
    # Same-city classification: chronological 75/25 split in each city
    save_dir = f"results/Problem1_2"
    city_results = []
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        

        X_tr, Y_tr, X_te, Y_te = _problem1_2_preprocess(df)

        # Drop cloud encoding features for Naive Bayes, as creating guassian distributions for categorical features is not appropriate. Keep for other models 
        # Naive Bayes
        nb_predictions = train_and_predict_nb(X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1), Y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1))

        classes = POWER_CLASSES
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "1.2", city, "NaiveBayes", seed),
            "class report": classification_report(Y_te, nb_predictions, output_dict=True)            
        }

        print("\n\nProcessing City: ", city)

        # KNN
        knn_predictions = train_and_predict_knn(X_tr, Y_tr, X_te)

        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "1.2", city, "KNN", seed),
            "class report": classification_report(Y_te, knn_predictions, output_dict=True)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(X_tr, Y_tr, X_te, seed=seed)

        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "1.2", city, "RandomForest", seed),
            "class report": classification_report(Y_te, rf_predictions, output_dict=True)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(X_tr, Y_tr, X_te, seed=seed)

        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "1.2", city, "MLPClassifier", seed),
            "class report": classification_report(Y_te, mlpc_predictions, output_dict=True)            
        }

        city_data = {
            "city": city,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        city_results.append(city_data)
        
    data = {
        "problem": "1.2",
        "part": "Output Power Classifier",
        "results": city_results
    }
    _save_json(data, save_dir, "1.2", seed)

# ------------- Problem 2: Supervised Regression ---------------
# Predict Output Power from all 21 input features
# 3 different setups: 
#   1. Same-city: chronological 80/20 split in one city
#   2. Cross-city (zero-shot): train on one city, test on another with no finetuning. Normalize per city
#   3. Sequence variant: feed the last K=12 steps, predict the next Output Power (short-term forecast)

# Root-mean-square-error (RMSE) or Mean-absolute-error (MAE) for each method and setup
# Give every regression number as mean +/- std over >= 3 random seeds. Always report RMSE with nRMSE for cross-city result comparisons
# Learning-curve, or prediction-vs-truth plot

# Vector shaped data, don't use CNN or recurrent. Use Multilayer Perceptron (MLP) for deep learning solution. Use linear regression as a baseline

# Sequence variant: Use Vanilla RNN and compare to LSTM and GRU variants, use transformer for deep learning.

def problem2_same_city(preprocessed_data:dict, seed:int):
    save_dir = f"results/Problem2_1"
    city_results = []
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_1_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # Linear Regression
        scaled_linreg_predictions = train_and_predict_linreg(X_tr, Y_tr, X_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()
        print("\n\nProcessing City: ", city)

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions),
            "prediction plot": _save_prediction_plot(Y_te, linreg_predictions, save_dir, "2.1", city, "LinearRegression", seed)
        }

        # MLP Regressor
        scaled_mlpr_predictions = train_and_predict_mlpr(X_tr, Y_tr, X_te, seed=seed)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions),
            "prediction plot": _save_prediction_plot(Y_te, mlpr_predictions, save_dir, "2.1", city, "MLPRegressor", seed)
        }
        city_data = {
            "city": city,
            "results": [linreg_results, mlp_results]
        }
        city_results.append(city_data)

    data = {
        "problem": "2.1",
        "part": "Same-city Regression",
        "results": city_results
    }
    _save_json(data, save_dir, "2.1", seed)
        
def problem2_cross_city(preprocessed_data:dict, seed:int):
    """Train on complete Davis (6yr) dataset, test on Huron, Santa Barbara, and La Jolla."""
    sixyr_datasets = ['huron6','sntbarb6','lajolla6']
    save_dir = f"results/Problem2_2"
    city_results = []
    
    train_df = preprocessed_data['davis6']

    X_tr, Y_tr, x_scaler, y_scaler = _problem2_2_preprocess(train_df)

    # Different setup here compared to other problems. Model is trained once on a single city and then tested three times. Split this up for efficiency
    linreg_model = train_linreg(X_tr, Y_tr)
    mlpr_model = train_mlpr(X_tr, Y_tr, seed=seed)

    for city in sixyr_datasets:
        test_df = preprocessed_data[city]
        Y_te = test_df['Output Power'].to_numpy()
        test_features = test_df.drop(columns=['Year', 'Output Power'])
        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        X_te = x_scaler.transform(test_features)

        # Linear Regression
        scaled_linreg_predictions = predict_model(linreg_model, X_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()

        # Undo normalization using test city max power - this is the part that requires Oracle knowledge
        linreg_predictions = linreg_predictions * np.max(Y_te)
        print(f"\n\nProcessing davis6 to {city}")

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions),
            "prediction plot": _save_prediction_plot(Y_te, linreg_predictions, save_dir, "2.2", f"davis6-to-{city}", "LinearRegression", seed)
        }

        # MLP Regressor
        scaled_mlpr_predictions = predict_model(mlpr_model, X_te)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()
        # Undo normalization using test city max power - this part kinda requires Oracle knowledge
        mlpr_predictions = mlpr_predictions * np.max(Y_te)

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions),
            "prediction plot": _save_prediction_plot(Y_te, mlpr_predictions, save_dir, "2.2", f"davis6-to-{city}", "MLPRegressor", seed)
        }

        city_data = {
            "training city": "davis6",
            "target city": city,
            "results": [linreg_results, mlp_results]
        }
        city_results.append(city_data)

    data = {
        "problem": "2.2",
        "part": "Cross-city Regression",
        "results": city_results
    }
    _save_json(data, save_dir, "2.2", seed)

def problem2_sequence_variant(preprocessed_data:dict, seed:int):
    # Use Vanilla RNN and compare to LSTM and GRU variants, use transformer for deep learning
    # "build sliding windows of the last K=12 steps to predict the next step(s)"
    save_dir = f"results/Problem2_3"
    city_results = []
    for city in preprocessed_data.keys():
        df = preprocessed_data[city]

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_3_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # Size of windows
        K = 12
                
        # Train windows: rows i..i+K-1 -> target at row i+K
        X_train = np.ascontiguousarray(sliding_window_view(X_tr, K, axis=0).transpose(0, 2, 1)[:-1])
        y_train = Y_tr[K:]

        # Test windows: prepend the last K train rows as context, so every test row gets a prediction
        te_ctx = np.concatenate([X_tr[-K:], X_te])
        X_test = np.ascontiguousarray(sliding_window_view(te_ctx, K, axis=0).transpose(0, 2, 1)[:-1])
        # X_test has len(test_df) windows; window j predicts test row j, so test_labels needs no slicing

        F = X_tr.shape[1]

        # Make a list of all sequential models, but wait to build them so the seed can be set each time
        builders = {
            "RNN":          lambda: RecurrentRegressionModel(F, rnn_type="rnn"),
            "LSTM":         lambda: RecurrentRegressionModel(F, rnn_type="lstm"),
            "GRU":          lambda: RecurrentRegressionModel(F, rnn_type="gru"),
            "Transformer":  lambda: TransformerRegressorModel(F, seq_len=K),
        }

        model_results = []
        # Iterate through all the regression models
        print(f"\n\n{city}")
        for name, build in builders.items():
            torch.manual_seed(seed)
            model = build()
            scaled_pred = train_and_predict_sequence_reg(model, X_train, y_train, X_test, seed=seed)
            prediction = y_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()          # back to real Output Power units
            rmse = root_mean_squared_error(Y_te, prediction)
            # print(f"\n{name}")
            # print(f"RMSE:\t{rmse}")
            # print(f"NRMSE:\t{rmse / mean_test_label}")
            # print(f"MAE:\t{mean_absolute_error(Y_te, prediction)}")

            results = {
                "model": name,
                "rmse": rmse,
                "normalized rmse": rmse / mean_test_label,
                "mean absolute error": mean_absolute_error(Y_te, prediction),
                "prediction plot": _save_prediction_plot(Y_te, prediction, save_dir, "2.3", city, name, seed)
            }
            model_results.append(results)

        # Outside the model loop, so each city is added once (it was previously added once per model)
        city_data = {
            "city": city,
            "results": model_results
        }
        city_results.append(city_data)

    data = {
        "problem": "2.3",
        "part": "Sequence Variant Regression",
        "results": city_results
    }
    _save_json(data, save_dir, "2.3", seed)

def problem2_best_prediction_plots(preprocessed_data:dict, seed:int, city:str="davis6", target_city:str="huron6", n_rows:int=100):
    """One prediction-vs-truth figure comparing the best model of each Problem 2 setting:
         Same-city  - MLP Regressor trained and tested on `city` (80/20 chronological split)
         Cross-city - MLP Regressor trained on all of Davis6, tested on `target_city`
         Sequence   - GRU on K=12 windows, trained and tested on `city` (same test rows as same-city)
    Each model is trained exactly as in problem2_same_city / problem2_cross_city / problem2_sequence_variant.
    Top row: the first n_rows test samples in time order; bottom row: every test sample, predicted vs. true.
    Saves results/Problem2_Best/2_best_<city>_seed<seed>_results.json with the metrics and plot path."""
    save_dir = "results/Problem2_Best"
    os.makedirs(save_dir, exist_ok=True)
    panels = []   # (title, true values, predictions)

    # Same-city: MLP Regressor
    X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_1_preprocess(preprocessed_data[city])
    pred = y_scaler.inverse_transform(train_and_predict_mlpr(X_tr, Y_tr, X_te, seed=seed).reshape(-1, 1)).ravel()
    panels.append((f"Same-city: MLP Regressor\n{city}", Y_te, pred))

    # Cross-city: MLP Regressor trained on Davis6, Output Power rescaled by the target city's maximum
    X_tr, Y_tr, x_scaler, y_scaler = _problem2_2_preprocess(preprocessed_data["davis6"])
    mlpr_model = train_mlpr(X_tr, Y_tr, seed=seed)
    test_df = preprocessed_data[target_city]
    Y_te_cross = test_df["Output Power"].to_numpy()
    X_te = x_scaler.transform(test_df.drop(columns=["Year", "Output Power"]))
    pred = y_scaler.inverse_transform(predict_model(mlpr_model, X_te).reshape(-1, 1)).ravel() * np.max(Y_te_cross)
    panels.append((f"Cross-city: MLP Regressor\ndavis6 to {target_city}", Y_te_cross, pred))

    # Sequence: GRU on sliding windows of the last K steps
    K = 12
    X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_3_preprocess(preprocessed_data[city])
    X_train = np.ascontiguousarray(sliding_window_view(X_tr, K, axis=0).transpose(0, 2, 1)[:-1])
    y_train = Y_tr[K:]
    te_ctx = np.concatenate([X_tr[-K:], X_te])
    X_test = np.ascontiguousarray(sliding_window_view(te_ctx, K, axis=0).transpose(0, 2, 1)[:-1])
    torch.manual_seed(seed)
    model = RecurrentRegressionModel(X_tr.shape[1], rnn_type="gru")
    scaled_pred = train_and_predict_sequence_reg(model, X_train, y_train, X_test, seed=seed)
    pred = y_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()
    panels.append((f"Sequence: GRU (K={K})\n{city}", Y_te, pred))

    fig, axes = plt.subplots(2, len(panels), figsize=(5.0 * len(panels), 7.6), gridspec_kw={"height_ratios": [1, 1.15]})
    results = []
    for col, (title, y, y_hat) in enumerate(panels):
        y, y_hat = np.asarray(y, dtype=float), np.asarray(y_hat, dtype=float)
        rmse = root_mean_squared_error(y, y_hat)
        metrics = {"rmse": rmse, "normalized rmse": rmse / np.mean(y), "mean absolute error": mean_absolute_error(y, y_hat)}
        results.append({"setting": title.split(":")[0], "model": title.split(": ")[1].split("\n")[0],
                        "test city": title.split("\n")[1], **metrics})

        ax_t, ax_s = axes[0, col], axes[1, col]
        n = min(n_rows, len(y))
        ax_t.plot(np.arange(n), y[:n], label="True", color="black", linewidth=1.4)
        ax_t.plot(np.arange(n), y_hat[:n], label="Predicted", color="tab:orange", linewidth=1.1, linestyle="--")
        ax_t.set_title(title, fontsize=10)
        ax_t.set_xlabel(f"First {n} test samples (time order)")
        ax_t.set_ylabel("Output Power (kW)")

        lo, hi = min(y.min(), y_hat.min()), max(y.max(), y_hat.max())
        ax_s.scatter(y, y_hat, s=3, alpha=0.25, color="tab:blue")
        ax_s.plot([lo, hi], [lo, hi], color="black", linewidth=1, label="y = x")
        ax_s.set_xlim(lo, hi); ax_s.set_ylim(lo, hi); ax_s.set_aspect("equal")
        ax_s.set_xlabel("True Output Power (kW)")
        ax_s.set_ylabel("Predicted Output Power (kW)")
        ax_s.set_title(f"RMSE {rmse:.2f} kW, nRMSE {metrics['normalized rmse']:.3f}", fontsize=10)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    axes[1, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Problem 2: prediction vs. truth for the best model of each setting (seed {seed})")
    fig.tight_layout()
    plot_path = os.path.join(save_dir, f"2_best_{city}_prediction_seed({seed}).png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    _save_json({"problem": "2", "part": "Best model per setting, prediction vs. truth", "plot": plot_path,
                "results": results}, save_dir, "2_best", seed, city=city)
    return plot_path

# -------------- Problem 3: Dimension Reduction ----------------
# Reduce feature vector to d = 2, 5, and 10 components, then use as inputs to Problem 1 and Problem 2 models
# Choose d based on explained-variance curve / reconstruction error curve
# Compare results with and without dimension reduction

# Show reconstruction error for variational autoencoder (VAE) / autoencoder (AE), as well as explained-variance for PCA/KPCA
#   Reconstruction MSE - mean squared error between original features (x) and reconstruction (x-hat), lower preserves more info
#       Plot reconstruction MSE against the number of components, picking a number d at the elbow of the curve
#   Explained-variance ratio - fraction of variance captured by first d components (1 is lossless), show the cumulative curve
# Report classification balanced accuracy, and regression RMSE / MAE, comparing to the results without dimension reduction
# Visualize with 2-d t-SNE or UMAP scatter colored by class labels or Output-Power bins
#   Do nearest neighbors in the embedding space to visualize class separability and structure. Also just inspect scatter for separated structure

# Use PCA and/or Kernel PCA to reduce the dimensionality, then use Autoencoder and VAE as the deep learning options

def problem3_1_PCA(preprocessed_data:dict, d, seed:int):
    # For Problem 1_1
    save_dir = f"results/Problem3_1/PCA/d{d}/Sky-Condition"
    city_results = []
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city].copy()

        X_tr, Y_tr, X_te, Y_te = _problem1_1_preprocess(df)

        # --------------------- PCA Here ----------------
        dimension_reduction = PCA(n_components=d)
        Z_tr = dimension_reduction.fit_transform(X_tr)
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from PCA: ", reconstruction_mse)
        print("Explained Variance Ratio PCA: ", dimension_reduction.explained_variance_ratio_)


        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = SKY_CLASSES
        print("\n\nProcessing City: ", city)
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.1", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)
        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.1", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)
        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.1", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)
        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.1", city, "MLPClassifier", seed)            
        }
        city_data = {
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": dimension_reduction.explained_variance_ratio_,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        city_results.append(city_data)
    data = {
        "problem": "3.1.1",
        "part": "Dimension Reduciton PCA",
        "d": d,
        "results": city_results
    }
    _save_json(data, save_dir, "3.1.1", seed)

    
    # For Problem 1_2
    save_dir = f"results/Problem3_1/PCA/d{d}/Output-Power"
    city_results = []
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        

        X_tr, Y_tr, X_te, Y_te = _problem1_2_preprocess(df)

        # --------------------- PCA Here ----------------
        dimension_reduction = PCA(n_components=d)
        Z_tr = dimension_reduction.fit_transform(X_tr)
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from PCA: ", reconstruction_mse)

        print("Explained Variance Ratio PCA: ", dimension_reduction.explained_variance_ratio_)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = POWER_CLASSES
        print("\n\nProcessing City: ", city)

        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.2", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)

        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.2", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)

        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.2", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)

        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.2", city, "MLPClassifier", seed)            
        }

        city_data = {
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": dimension_reduction.explained_variance_ratio_,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        city_results.append(city_data)

    data = {
        "problem": "3.1.2",
        "part": "Dimension Reduciton PCA",
        "d": d,
        "results": city_results
    }
    _save_json(data, save_dir, "3.1.2", seed)

# Now use Kernel PCA, Yay!
def problem3_1_KPCA(preprocessed_data:dict, d, seed:int):
    # For Problem 1_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city].copy()

        save_dir = f"results/Problem3_1/KPCA/d{d}/Sky-Condition/{city}"

        X_tr, Y_tr, X_te, Y_te = _problem1_1_preprocess(df)

        # -------------- KPCA Here -------------------
        # Use rbf kernel, usually the best default option, simulates projecting up to an infinite dimension space
        # gamma is taken as default, 1/f for f number of features
        dimension_reduction = KernelPCA(n_components=d, kernel="rbf", gamma=None, fit_inverse_transform=True, eigen_solver="randomized", random_state=seed)
        
        # KPCA creates a n x n kernel matrix when fitting, so with the larger data sets that will take up multiple GB of memory
        # I ran out of memory. So we use a random sample of the training data, at maximum 3000 samples
        rng = np.random.default_rng(seed=seed)
        fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
        dimension_reduction.fit(X_tr.iloc[fit_idx])

        # Now transform all training samples and test samples!
        Z_tr = dimension_reduction.transform(X_tr) 
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from KPCA: ", reconstruction_mse)

        # Explained variance stand in for KPCA 
        kernel_matrix = rbf_kernel(X_tr.iloc[fit_idx], gamma=dimension_reduction.gamma_)
        n = len(fit_idx)
        total_kernel_variance = n - kernel_matrix.sum() / n          # trace of the centered kernel matrix
        exp_var = dimension_reduction.eigenvalues_ / total_kernel_variance
        cum_exp_var = np.cumsum(exp_var)                  # the cumulative curve; stays below 1
        print("Explained Variance in Kernel's Feature Space: ", exp_var)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = SKY_CLASSES
        print("\n\nProcessing City: ", city)
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.1", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)
        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.1", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)
        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.1", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)
        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.1", city, "MLPClassifier", seed)            
        }

        data = {
            "problem": "3.1.1",
            "part": "Dimension Reduciton KPCA",
            "city": city,
            "d": d,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": exp_var,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        _save_json(data, save_dir, "3.1.1", seed, city=city)


    # For Problem 1_2
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_1/KPCA/d{d}/Output-Power/{city}"

        X_tr, Y_tr, X_te, Y_te = _problem1_2_preprocess(df)

        # -------------- KPCA Here -------------------
        # Use rbf kernel, usually the best default option, simulates projecting up to an infinite dimension space
        # gamma is taken as default, 1/f for f number of features
        dimension_reduction = KernelPCA(n_components=d, kernel="rbf", gamma=None, fit_inverse_transform=True, eigen_solver="randomized", random_state=seed)
        
        # KPCA creates a n x n kernel matrix when fitting, so with the larger data sets that will take up multiple GB of memory
        # I ran out of memory. So we use a random sample of the training data, at maximum 3000 samples
        rng = np.random.default_rng(seed=seed)
        fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
        dimension_reduction.fit(X_tr.iloc[fit_idx])

        # Now transform all training samples and test samples!
        Z_tr = dimension_reduction.transform(X_tr) 
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from KPCA: ", reconstruction_mse)

        # Explained variance stand in for KPCA 
        kernel_matrix = rbf_kernel(X_tr.iloc[fit_idx], gamma=dimension_reduction.gamma_)
        n = len(fit_idx)
        total_kernel_variance = n - kernel_matrix.sum() / n          # trace of the centered kernel matrix
        exp_var = dimension_reduction.eigenvalues_ / total_kernel_variance
        cum_exp_var = np.cumsum(exp_var)                  # the cumulative curve; stays below 1
        print("Explained Variance in Kernel's Feature Space: ", exp_var)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = POWER_CLASSES
        print("\n\nProcessing City: ", city)
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.2", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)
        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.2", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)
        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.2", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)
        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.2", city, "MLPClassifier", seed)            
        }

        data = {
            "problem": "3.1.2",
            "part": "Dimension Reduciton KPCA",
            "city": city,
            "d": d,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": exp_var,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        _save_json(data, save_dir, "3.1.2", seed, city=city)

def problem3_1_AutoEn(preprocessed_data:dict, d, seed:int):
    # For Problem 1_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city].copy()
        save_dir = f"results/Problem3_1/Autoencoder/d{d}/Sky-Condition/{city}"

        X_tr, Y_tr, X_te, Y_te = _problem1_1_preprocess(df)

        # -------------- Autoencoder Here -------------------
        # Create and train autoencoder for chosen dimension transformation
        torch.manual_seed(seed)
        auto_encoder = train_autoencoder(AutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = auto_encoder.encode(t_tr).numpy()
            Z_te = auto_encoder.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(auto_encoder(t_te), t_te).item()

        print("Reconstruction Error from AutoEncoder: ", reconstruction_mse)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = SKY_CLASSES
        print("\n\nProcessing City: ", city)
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.1", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)
        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.1", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)
        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.1", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)
        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.1", city, "MLPClassifier", seed)            
        }

        data = {
            "problem": "3.1.1",
            "part": "Dimension Reduciton Autoencoder",
            "city": city,
            "d": d,
            "Reconstruction MSE": reconstruction_mse,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        _save_json(data, save_dir, "3.1.1", seed, city=city)


    # For Problem 1_2
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_1/Autoencoder/d{d}/Output-Power/{city}"

        X_tr, Y_tr, X_te, Y_te = _problem1_2_preprocess(df)

        # -------------- Autoencoder Here -------------------
        # Create and train autoencoder for chosen dimension transformation
        torch.manual_seed(seed)
        auto_encoder = train_autoencoder(AutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = auto_encoder.encode(t_tr).numpy()
            Z_te = auto_encoder.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(auto_encoder(t_te), t_te).item()

        print("Reconstruction Error from AutoEncoder: ", reconstruction_mse)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = POWER_CLASSES
        print("\n\nProcessing City: ", city)
        # print("Naive Bayes Balanced Accuracy: ",balanced_accuracy_score(Y_te, nb_predictions))
        # print("Naive Bayes Confusion Matrix:\n",confusion_matrix(Y_te, nb_predictions, labels=classes))

        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.2", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)

        # print("KNN Balanced Accuracy: ",balanced_accuracy_score(Y_te, knn_predictions))
        # print("KNN Confusion Matrix:\n",confusion_matrix(Y_te, knn_predictions, labels=classes))

        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.2", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)

        # print("Random Forest Balanced Accuracy: ",balanced_accuracy_score(Y_te, rf_predictions))
        # print("Random Forest Confusion Matrix:\n",confusion_matrix(Y_te, rf_predictions, labels=classes))

        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.2", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)

        # print("MLP Balanced Accuracy: ",balanced_accuracy_score(Y_te, mlpc_predictions))
        # print("MLP Confusion Matrix:\n",confusion_matrix(Y_te, mlpc_predictions, labels=classes))

        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.2", city, "MLPClassifier", seed)            
        }

        data = {
            "problem": "3.1.2",
            "part": "Dimension Reduciton Autoencoder",
            "city": city,
            "d": d,
            "Reconstruction MSE": reconstruction_mse,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        _save_json(data, save_dir, "3.1.2", seed, city=city)

def problem3_1_VarAutoEn(preprocessed_data:dict, d, seed:int):
    # For Problem 1_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city].copy()
        save_dir = f"results/Problem3_1/VAE/d{d}/Sky-Condition/{city}"

        X_tr, Y_tr, X_te, Y_te = _problem1_1_preprocess(df)

        # -------------- Variational Autoencoder Here -------------------
        # Create and train VAE for chosen dimension transformation
        # Using default value of beta
        torch.manual_seed(seed)
        vae = train_autoencoder(VariationalAutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = vae.encode(t_tr).numpy()
            Z_te = vae.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(vae.decode(vae.encode(t_te)), t_te).item()

        print("Reconstruction Error from VAE: ", reconstruction_mse)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = SKY_CLASSES
        print("\n\nProcessing City: ", city)
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.1", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)
        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.1", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)
        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.1", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)
        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.1", city, "MLPClassifier", seed)            
        }

        data = {
            "problem": "3.1.1",
            "part": "Dimension Reduciton Variational Autoencoder",
            "city": city,
            "d": d,
            "Reconstruction MSE": reconstruction_mse,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        _save_json(data, save_dir, "3.1.1", seed, city=city)


    # For Problem 1_2
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_1/VAE/d{d}/Output-Power/{city}"

        X_tr, Y_tr, X_te, Y_te = _problem1_2_preprocess(df)

        # -------------- Autoencoder Here -------------------
        # Create and train autoencoder for chosen dimension transformation
        torch.manual_seed(seed)
        vae = train_autoencoder(VariationalAutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = vae.encode(t_tr).numpy()
            Z_te = vae.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(vae.decode(vae.encode(t_te)), t_te).item()

        print("Reconstruction Error from VAE: ", reconstruction_mse)

        # No columns to drop!
        nb_predictions = train_and_predict_nb(Z_tr, Y_tr, Z_te)

        classes = POWER_CLASSES
        print("\n\nProcessing City: ", city)
        nb_results = {
            "model": "Naive Bayes",
            "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "3.1.2", city, "NaiveBayes", seed)            
        }

        # KNN
        knn_predictions = train_and_predict_knn(Z_tr, Y_tr, Z_te)
        knn_results = {
            "model": "KNN",
            "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "3.1.2", city, "KNN", seed)            
        }

        # Random Forest
        rf_predictions = train_and_predict_rf(Z_tr, Y_tr, Z_te, seed=seed)
        rf_results = {
            "model": "Random Forest",
            "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "3.1.2", city, "RandomForest", seed)            
        }

        # MLP Classifier
        mlpc_predictions = train_and_predict_mlpc(Z_tr, Y_tr, Z_te, seed=seed)
        mlp_results = {
            "model": "Multi Layer Perceptron",
            "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
            "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "3.1.2", city, "MLPClassifier", seed)            
        }

        data = {
            "problem": "3.1.2",
            "part": "Dimension Reduciton VAE",
            "city": city,
            "d": d,
            "Reconstruction MSE": reconstruction_mse,
            "results": [nb_results, knn_results, rf_results, mlp_results]
        }
        _save_json(data, save_dir, "3.1.2", seed, city=city)

def problem3_2_PCA(preprocessed_data:dict, d, seed:int):
    # For Problem 2_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/PCA/d{d}/Same-City/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_1_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # --------------------- PCA Here ----------------
        dimension_reduction = PCA(n_components=d)
        Z_tr = dimension_reduction.fit_transform(X_tr)
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from PCA: ", reconstruction_mse)
        print("Explained Variance Ratio PCA: ", dimension_reduction.explained_variance_ratio_)
        # --------------------- PCA End ------------------

        # Linear Regression
        scaled_linreg_predictions = train_and_predict_linreg(Z_tr, Y_tr, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()
        print("\n\nProcessing City: ", city)

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = train_and_predict_mlpr(Z_tr, Y_tr, Z_te, seed=seed)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.1",
            "part": "Same-city Regression w/ PCA",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": dimension_reduction.explained_variance_ratio_,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.1", seed, city=city)


    # For Problem 2_2
    sixyr_datasets = ['huron6','sntbarb6','lajolla6']
    train_df = preprocessed_data['davis6']

    X_tr, Y_tr, x_scaler, y_scaler = _problem2_2_preprocess(train_df)        

    # --------------------- PCA Here ----------------
    dimension_reduction = PCA(n_components=d)
    Z_tr = dimension_reduction.fit_transform(X_tr)
    # --------------------- PCA End ------------------

    # Different setup here compared to other problems. Model is trained once on a single city and then tested three times. Split this up for efficiency
    linreg_model = train_linreg(Z_tr, Y_tr)
    mlpr_model = train_mlpr(Z_tr, Y_tr, seed=seed)

    for city in sixyr_datasets:
        test_df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/PCA/d{d}/Cross-City"
        Y_te = test_df['Output Power'].to_numpy()
        test_features = test_df.drop(columns=['Year', 'Output Power'])
        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        X_te = x_scaler.transform(test_features)

        # ---------------- PCA of Test Features -------------
        Z_te = dimension_reduction.transform(X_te)
        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from PCA: ", reconstruction_mse)
        print("Explained Variance Ratio PCA: ", dimension_reduction.explained_variance_ratio_)

        # Linear Regression
        scaled_linreg_predictions = predict_model(linreg_model, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()

        # Undo normalization using test city max power - this is the part that requires Oracle knowledge
        linreg_predictions = linreg_predictions * np.max(Y_te)
        print(f"\n\nProcessing davis6 to {city}")

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = predict_model(mlpr_model, Z_te)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()
        # Undo normalization using test city max power - this part kinda requires Oracle knowledge
        mlpr_predictions = mlpr_predictions * np.max(Y_te)

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.2",
            "part": "Cross-city Regression w/ PCA",
            "training city": "davis6",
            "target city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": dimension_reduction.explained_variance_ratio_,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.2", seed, city=f"davis6-{city}")
    
    # For Problem 2_3
    for city in preprocessed_data.keys():
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/PCA/d{d}/Sequence/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_3_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # Size of windows
        K = 12

        # --------------------- PCA Here ----------------
        dimension_reduction = PCA(n_components=d)
        Z_tr = dimension_reduction.fit_transform(X_tr)
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te - X_hat) **2)
        print("Reconstruction Error from PCA: ", reconstruction_mse)
        print("Explained Variance Ratio PCA: ", dimension_reduction.explained_variance_ratio_)
        # --------------------- PCA End ------------------
                
        # Train windows: rows i..i+K-1 -> target at row i+K
        X_train = np.ascontiguousarray(sliding_window_view(Z_tr, K, axis=0).transpose(0, 2, 1)[:-1])
        y_train = Y_tr[K:]

        # Test windows: prepend the last K train rows as context, so every test row gets a prediction
        te_ctx = np.concatenate([Z_tr[-K:], Z_te])
        X_test = np.ascontiguousarray(sliding_window_view(te_ctx, K, axis=0).transpose(0, 2, 1)[:-1])
        # X_test has len(test_df) windows; window j predicts test row j, so test_labels needs no slicing

        F = Z_tr.shape[1]

        # Make a list of all sequential models, but wait to build them so the seed can be set each time
        builders = {
            "RNN":          lambda: RecurrentRegressionModel(F, rnn_type="rnn"),
            "LSTM":         lambda: RecurrentRegressionModel(F, rnn_type="lstm"),
            "GRU":          lambda: RecurrentRegressionModel(F, rnn_type="gru"),
            "Transformer":  lambda: TransformerRegressorModel(F, seq_len=K),
        }

        model_results = []
        # Iterate through all the regression models
        print(f"\n\n{city}")
        for name, build in builders.items():
            torch.manual_seed(seed)
            model = build()
            scaled_pred = train_and_predict_sequence_reg(model, X_train, y_train, X_test, seed=seed)
            prediction = y_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()          # back to real Output Power units
            rmse = root_mean_squared_error(Y_te, prediction)

            results = {
                "model": name,
                "rmse": rmse,
                "normalized rmse": rmse / mean_test_label,
                "mean absolute error": mean_absolute_error(Y_te, prediction)
            }
            model_results.append(results)

        data = {
            "problem": "3.2.3",
            "part": "Sequence Variant Regression w/ PCA",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": dimension_reduction.explained_variance_ratio_,
            "results": model_results
        }
        _save_json(data, save_dir, "3.2.3", seed, city=city)

def problem3_2_KPCA(preprocessed_data:dict, d, seed:int):
    # For Problem 2_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/KPCA/d{d}/Same-City/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_1_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # -------------- KPCA Here -------------------
        # Use rbf kernel, usually the best default option, simulates projecting up to an infinite dimension space
        # gamma is taken as default, 1/f for f number of features
        dimension_reduction = KernelPCA(n_components=d, kernel="rbf", gamma=None, fit_inverse_transform=True, eigen_solver="randomized", random_state=seed)
        
        # KPCA creates a n x n kernel matrix when fitting, so with the larger data sets that will take up multiple GB of memory
        # I ran out of memory. So we use a random sample of the training data, at maximum 3000 samples
        rng = np.random.default_rng(seed=seed)
        fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
        dimension_reduction.fit(X_tr.iloc[fit_idx])

        # Now transform all training samples and test samples!
        Z_tr = dimension_reduction.transform(X_tr) 
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from KPCA: ", reconstruction_mse)

        # Explained variance stand in for KPCA 
        kernel_matrix = rbf_kernel(X_tr.iloc[fit_idx], gamma=dimension_reduction.gamma_)
        n = len(fit_idx)
        total_kernel_variance = n - kernel_matrix.sum() / n          # trace of the centered kernel matrix
        exp_var = dimension_reduction.eigenvalues_ / total_kernel_variance
        cum_exp_var = np.cumsum(exp_var)                  # the cumulative curve; stays below 1
        print("Explained Variance in Kernel's Feature Space: ", exp_var)
        # --------------------- KPCA End ------------------

        # Linear Regression
        scaled_linreg_predictions = train_and_predict_linreg(Z_tr, Y_tr, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()
        print("\n\nProcessing City: ", city)

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = train_and_predict_mlpr(Z_tr, Y_tr, Z_te, seed=seed)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.1",
            "part": "Same-city Regression w/ KPCA",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": exp_var,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.1", seed, city=city)


    # For Problem 2_2
    sixyr_datasets = ['huron6','sntbarb6','lajolla6']
    train_df = preprocessed_data['davis6']

    X_tr, Y_tr, x_scaler, y_scaler = _problem2_2_preprocess(train_df)        

    # -------------- KPCA Here -------------------
    # Use rbf kernel, usually the best default option, simulates projecting up to an infinite dimension space
    # gamma is taken as default, 1/f for f number of features
    dimension_reduction = KernelPCA(n_components=d, kernel="rbf", gamma=None, fit_inverse_transform=True, eigen_solver="randomized", random_state=seed)
    
    # KPCA creates a n x n kernel matrix when fitting, so with the larger data sets that will take up multiple GB of memory
    # I ran out of memory. So we use a random sample of the training data, at maximum 3000 samples
    rng = np.random.default_rng(seed=seed)
    fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
    dimension_reduction.fit(X_tr.iloc[fit_idx])

    # Now transform all training samples and test samples!
    Z_tr = dimension_reduction.transform(X_tr) 
    # --------------------- KPCA End ------------------

    # Different setup here compared to other problems. Model is trained once on a single city and then tested three times. Split this up for efficiency
    linreg_model = train_linreg(Z_tr, Y_tr)
    mlpr_model = train_mlpr(Z_tr, Y_tr, seed=seed)

    for city in sixyr_datasets:
        test_df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/KPCA/d{d}/Cross-City"
        Y_te = test_df['Output Power'].to_numpy()
        test_features = test_df.drop(columns=['Year', 'Output Power'])
        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        X_te = x_scaler.transform(test_features)

        # ---------------- KPCA of Test Features -------------
        Z_te = dimension_reduction.transform(X_te)
        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te.to_numpy() - X_hat) **2)
        print("Reconstruction Error from KPCA: ", reconstruction_mse)

        # Explained variance stand in for KPCA 
        kernel_matrix = rbf_kernel(X_tr.iloc[fit_idx], gamma=dimension_reduction.gamma_)
        n = len(fit_idx)
        total_kernel_variance = n - kernel_matrix.sum() / n          # trace of the centered kernel matrix
        exp_var = dimension_reduction.eigenvalues_ / total_kernel_variance
        cum_exp_var = np.cumsum(exp_var)                  # the cumulative curve; stays below 1
        print("Explained Variance in Kernel's Feature Space: ", exp_var)

        # Linear Regression
        scaled_linreg_predictions = predict_model(linreg_model, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()

        # Undo normalization using test city max power - this is the part that requires Oracle knowledge
        linreg_predictions = linreg_predictions * np.max(Y_te)
        print(f"\n\nProcessing davis6 to {city}")

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = predict_model(mlpr_model, Z_te)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()
        # Undo normalization using test city max power - this part kinda requires Oracle knowledge
        mlpr_predictions = mlpr_predictions * np.max(Y_te)

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.2",
            "part": "Cross-city Regression w/ KPCA",
            "training city": "davis6",
            "target city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": exp_var,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.2", seed, city=f"davis6-{city}")
    
    # For Problem 2_3
    for city in preprocessed_data.keys():
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/KPCA/d{d}/Sequence/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_3_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # Size of windows
        K = 12

        # -------------- KPCA Here -------------------
        # Use rbf kernel, usually the best default option, simulates projecting up to an infinite dimension space
        # gamma is taken as default, 1/f for f number of features
        dimension_reduction = KernelPCA(n_components=d, kernel="rbf", gamma=None, fit_inverse_transform=True, eigen_solver="randomized", random_state=seed)
        
        # KPCA creates a n x n kernel matrix when fitting, so with the larger data sets that will take up multiple GB of memory
        # I ran out of memory. So we use a random sample of the training data, at maximum 3000 samples
        rng = np.random.default_rng(seed=seed)
        fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
        dimension_reduction.fit(X_tr[fit_idx])

        # Now transform all training samples and test samples!
        Z_tr = dimension_reduction.transform(X_tr) 
        Z_te = dimension_reduction.transform(X_te)

        X_hat = dimension_reduction.inverse_transform(Z_te)
        reconstruction_mse = np.mean((X_te - X_hat) **2)
        print("Reconstruction Error from KPCA: ", reconstruction_mse)

        # Explained variance stand in for KPCA 
        kernel_matrix = rbf_kernel(X_tr[fit_idx], gamma=dimension_reduction.gamma_)
        n = len(fit_idx)
        total_kernel_variance = n - kernel_matrix.sum() / n          # trace of the centered kernel matrix
        exp_var = dimension_reduction.eigenvalues_ / total_kernel_variance
        cum_exp_var = np.cumsum(exp_var)                  # the cumulative curve; stays below 1
        print("Explained Variance in Kernel's Feature Space: ", exp_var)
        # --------------------- KPCA End ------------------
                
        # Train windows: rows i..i+K-1 -> target at row i+K
        X_train = np.ascontiguousarray(sliding_window_view(Z_tr, K, axis=0).transpose(0, 2, 1)[:-1])
        y_train = Y_tr[K:]

        # Test windows: prepend the last K train rows as context, so every test row gets a prediction
        te_ctx = np.concatenate([Z_tr[-K:], Z_te])
        X_test = np.ascontiguousarray(sliding_window_view(te_ctx, K, axis=0).transpose(0, 2, 1)[:-1])
        # X_test has len(test_df) windows; window j predicts test row j, so test_labels needs no slicing

        F = Z_tr.shape[1]

        # Make a list of all sequential models, but wait to build them so the seed can be set each time
        builders = {
            "RNN":          lambda: RecurrentRegressionModel(F, rnn_type="rnn"),
            "LSTM":         lambda: RecurrentRegressionModel(F, rnn_type="lstm"),
            "GRU":          lambda: RecurrentRegressionModel(F, rnn_type="gru"),
            "Transformer":  lambda: TransformerRegressorModel(F, seq_len=K),
        }

        model_results = []
        # Iterate through all the regression models
        print(f"\n\n{city}")
        for name, build in builders.items():
            torch.manual_seed(seed)
            model = build()
            scaled_pred = train_and_predict_sequence_reg(model, X_train, y_train, X_test, seed=seed)
            prediction = y_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()          # back to real Output Power units
            rmse = root_mean_squared_error(Y_te, prediction)

            results = {
                "model": name,
                "rmse": rmse,
                "normalized rmse": rmse / mean_test_label,
                "mean absolute error": mean_absolute_error(Y_te, prediction)
            }
            model_results.append(results)

        data = {
            "problem": "3.2.3",
            "part": "Sequence Variant Regression w/ KPCA",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "Explained Variance Ratio": exp_var,
            "results": model_results
        }
        _save_json(data, save_dir, "3.2.3", seed, city=city)

def problem3_2_AutoEn(preprocessed_data:dict, d, seed:int):
    # For Problem 2_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/AE/d{d}/Same-City/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_1_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # -------------- Autoencoder Here -------------------
        # Create and train autoencoder for chosen dimension transformation
        torch.manual_seed(seed)
        auto_encoder = train_autoencoder(AutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = auto_encoder.encode(t_tr).numpy()
            Z_te = auto_encoder.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(auto_encoder(t_te), t_te).item()

        print("Reconstruction Error from AutoEncoder: ", reconstruction_mse)
        # --------------------- Autoencoder End ------------------

        # Linear Regression
        scaled_linreg_predictions = train_and_predict_linreg(Z_tr, Y_tr, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()
        print("\n\nProcessing City: ", city)

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = train_and_predict_mlpr(Z_tr, Y_tr, Z_te, seed=seed)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.1",
            "part": "Same-city Regression w/ AE",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.1", seed, city=city)


    # For Problem 2_2
    sixyr_datasets = ['huron6','sntbarb6','lajolla6']
    train_df = preprocessed_data['davis6']

    X_tr, Y_tr, x_scaler, y_scaler = _problem2_2_preprocess(train_df)        

    # -------------- Autoencoder Here -------------------
    # Create and train autoencoder for chosen dimension transformation
    torch.manual_seed(seed)
    auto_encoder = train_autoencoder(AutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
    with torch.no_grad():
        t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
        # Reduce dimension of training features
        Z_tr = auto_encoder.encode(t_tr).numpy()
        
    # --------------------- Autoencoder End ------------------

    # Different setup here compared to other problems. Model is trained once on a single city and then tested three times. Split this up for efficiency
    linreg_model = train_linreg(Z_tr, Y_tr)
    mlpr_model = train_mlpr(Z_tr, Y_tr, seed=seed)

    for city in sixyr_datasets:
        test_df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/AE/d{d}/Cross-City"
        Y_te = test_df['Output Power'].to_numpy()
        test_features = test_df.drop(columns=['Year', 'Output Power'])
        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        X_te = x_scaler.transform(test_features)

        # ---------------- AE of Test Features -------------
        with torch.no_grad():
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of test features
            Z_te = auto_encoder.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(auto_encoder(t_te), t_te).item()
        print("Reconstruction Error from AutoEncoder: ", reconstruction_mse)

        # Linear Regression
        scaled_linreg_predictions = predict_model(linreg_model, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()

        # Undo normalization using test city max power - this is the part that requires Oracle knowledge
        linreg_predictions = linreg_predictions * np.max(Y_te)
        print(f"\n\nProcessing davis6 to {city}")

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = predict_model(mlpr_model, Z_te)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()
        # Undo normalization using test city max power - this part kinda requires Oracle knowledge
        mlpr_predictions = mlpr_predictions * np.max(Y_te)

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.2",
            "part": "Cross-city Regression w/ AE",
            "training city": 'davis6',
            "target city": city,
            "Reconstruction MSE": reconstruction_mse,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.2", seed, city=f"davis6-{city}")
    
    # For Problem 2_3
    for city in preprocessed_data.keys():
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/AE/d{d}/Sequence/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_3_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # Size of windows
        K = 12

        # -------------- Autoencoder Here -------------------
        # Create and train autoencoder for chosen dimension transformation
        torch.manual_seed(seed)
        auto_encoder = train_autoencoder(AutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr, dtype=torch.float32)
            t_te = torch.as_tensor(X_te, dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = auto_encoder.encode(t_tr).numpy()
            Z_te = auto_encoder.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(auto_encoder(t_te), t_te).item()

        print("Reconstruction Error from AutoEncoder: ", reconstruction_mse)
        # --------------------- Autoencoder End ------------------
                
        # Train windows: rows i..i+K-1 -> target at row i+K
        X_train = np.ascontiguousarray(sliding_window_view(Z_tr, K, axis=0).transpose(0, 2, 1)[:-1])
        y_train = Y_tr[K:]

        # Test windows: prepend the last K train rows as context, so every test row gets a prediction
        te_ctx = np.concatenate([Z_tr[-K:], Z_te])
        X_test = np.ascontiguousarray(sliding_window_view(te_ctx, K, axis=0).transpose(0, 2, 1)[:-1])
        # X_test has len(test_df) windows; window j predicts test row j, so test_labels needs no slicing

        F = Z_tr.shape[1]

        # Make a list of all sequential models, but wait to build them so the seed can be set each time
        builders = {
            "RNN":          lambda: RecurrentRegressionModel(F, rnn_type="rnn"),
            "LSTM":         lambda: RecurrentRegressionModel(F, rnn_type="lstm"),
            "GRU":          lambda: RecurrentRegressionModel(F, rnn_type="gru"),
            "Transformer":  lambda: TransformerRegressorModel(F, seq_len=K),
        }

        model_results = []
        # Iterate through all the regression models
        print(f"\n\n{city}")
        for name, build in builders.items():
            torch.manual_seed(seed)
            model = build()
            scaled_pred = train_and_predict_sequence_reg(model, X_train, y_train, X_test, seed=seed)
            prediction = y_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()          # back to real Output Power units
            rmse = root_mean_squared_error(Y_te, prediction)

            results = {
                "model": name,
                "rmse": rmse,
                "normalized rmse": rmse / mean_test_label,
                "mean absolute error": mean_absolute_error(Y_te, prediction)
            }
            model_results.append(results)

        data = {
            "problem": "3.2.3",
            "part": "Sequence Variant Regression w/ AE",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "results": model_results
        }
        _save_json(data, save_dir, "3.2.3", seed, city=city)

def problem3_2_VarAutoEn(preprocessed_data:dict, d, seed:int):
    # For Problem 2_1
    for city in preprocessed_data.keys():
        # load preprocessed data for city, split into train/test sets, removing unapplicable features
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/VAE/d{d}/Same-City/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_1_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # -------------- Variational Autoencoder Here -------------------
        # Create and train VAE for chosen dimension transformation
        # Using default value of beta
        torch.manual_seed(seed)
        vae = train_autoencoder(VariationalAutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = vae.encode(t_tr).numpy()
            Z_te = vae.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(vae.decode(vae.encode(t_te)), t_te).item()

        print("Reconstruction Error from VAE: ", reconstruction_mse)
        # --------------------- VAE End ------------------

        # Linear Regression
        scaled_linreg_predictions = train_and_predict_linreg(Z_tr, Y_tr, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()
        print("\n\nProcessing City: ", city)

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = train_and_predict_mlpr(Z_tr, Y_tr, Z_te, seed=seed)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.1",
            "part": "Same-city Regression w/ VAE",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.1", seed, city=city)


    # For Problem 2_2
    sixyr_datasets = ['huron6','sntbarb6','lajolla6']
    train_df = preprocessed_data['davis6']

    X_tr, Y_tr, x_scaler, y_scaler = _problem2_2_preprocess(train_df)        

    # -------------- Variational Autoencoder Here -------------------
    # Create and train VAE for chosen dimension transformation
    # Using default value of beta
    torch.manual_seed(seed)
    vae = train_autoencoder(VariationalAutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
    with torch.no_grad():
        t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
        # Reduce dimension of training features
        Z_tr = vae.encode(t_tr).numpy()
        
    # --------------------- VAE End ------------------

    # Different setup here compared to other problems. Model is trained once on a single city and then tested three times. Split this up for efficiency
    linreg_model = train_linreg(Z_tr, Y_tr)
    mlpr_model = train_mlpr(Z_tr, Y_tr, seed=seed)

    for city in sixyr_datasets:
        test_df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/VAE/d{d}/Cross-City"
        Y_te = test_df['Output Power'].to_numpy()
        test_features = test_df.drop(columns=['Year', 'Output Power'])
        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        X_te = x_scaler.transform(test_features)

        # ---------------- VAE of Test Features -------------
        with torch.no_grad():
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            # Reduce dimension of test features
            Z_te = vae.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(vae.decode(vae.encode(t_te)), t_te).item()
        print("Reconstruction Error from VAE: ", reconstruction_mse)

        # Linear Regression
        scaled_linreg_predictions = predict_model(linreg_model, Z_te)
        linreg_predictions = y_scaler.inverse_transform(scaled_linreg_predictions.reshape(-1, 1)).ravel()

        # Undo normalization using test city max power - this is the part that requires Oracle knowledge
        linreg_predictions = linreg_predictions * np.max(Y_te)
        print(f"\n\nProcessing davis6 to {city}")

        linreg_results = {
            "model": "Linear Regression",
            "rmse": root_mean_squared_error(Y_te, linreg_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, linreg_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, linreg_predictions)
        }

        # MLP Regressor
        scaled_mlpr_predictions = predict_model(mlpr_model, Z_te)
        mlpr_predictions = y_scaler.inverse_transform(scaled_mlpr_predictions.reshape(-1, 1)).ravel()
        # Undo normalization using test city max power - this part kinda requires Oracle knowledge
        mlpr_predictions = mlpr_predictions * np.max(Y_te)

        mlp_results = {
            "model": "Multi Layer Perceptron Regressor",
            "rmse": root_mean_squared_error(Y_te, mlpr_predictions),
            "normalized rmse": root_mean_squared_error(Y_te, mlpr_predictions) / mean_test_label,
            "mean absolute error": mean_absolute_error(Y_te, mlpr_predictions)
        }

        data = {
            "problem": "3.2.2",
            "part": "Cross-city Regression w/ VAE",
            "training city": 'davis6',
            "target city": city,
            "Reconstruction MSE": reconstruction_mse,
            "results": [linreg_results, mlp_results]
        }
        _save_json(data, save_dir, "3.2.2", seed, city=f"davis6-{city}")
    
    # For Problem 2_3
    for city in preprocessed_data.keys():
        df = preprocessed_data[city]
        save_dir = f"results/Problem3_2/VAE/d{d}/Sequence/{city}"

        X_tr, Y_tr, X_te, Y_te, y_scaler = _problem2_3_preprocess(df)

        # Find mean of observed test values for Normalized RMSE
        mean_test_label = np.mean(Y_te)

        # Size of windows
        K = 12

        # -------------- Variational Autoencoder Here -------------------
        # Create and train VAE for chosen dimension transformation
        # Using default value of beta
        torch.manual_seed(seed)
        vae = train_autoencoder(VariationalAutoEncoder(X_tr.shape[1], d), X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr, dtype=torch.float32)
            t_te = torch.as_tensor(X_te, dtype=torch.float32)
            # Reduce dimension of training and test features
            Z_tr = vae.encode(t_tr).numpy()
            Z_te = vae.encode(t_te).numpy()
            reconstruction_mse = nn.functional.mse_loss(vae.decode(vae.encode(t_te)), t_te).item()

        print("Reconstruction Error from VAE: ", reconstruction_mse)
        # --------------------- VAE End ------------------
                
        # Train windows: rows i..i+K-1 -> target at row i+K
        X_train = np.ascontiguousarray(sliding_window_view(Z_tr, K, axis=0).transpose(0, 2, 1)[:-1])
        y_train = Y_tr[K:]

        # Test windows: prepend the last K train rows as context, so every test row gets a prediction
        te_ctx = np.concatenate([Z_tr[-K:], Z_te])
        X_test = np.ascontiguousarray(sliding_window_view(te_ctx, K, axis=0).transpose(0, 2, 1)[:-1])
        # X_test has len(test_df) windows; window j predicts test row j, so test_labels needs no slicing

        F = Z_tr.shape[1]

        # Make a list of all sequential models, but wait to build them so the seed can be set each time
        builders = {
            "RNN":          lambda: RecurrentRegressionModel(F, rnn_type="rnn"),
            "LSTM":         lambda: RecurrentRegressionModel(F, rnn_type="lstm"),
            "GRU":          lambda: RecurrentRegressionModel(F, rnn_type="gru"),
            "Transformer":  lambda: TransformerRegressorModel(F, seq_len=K),
        }

        model_results = []
        # Iterate through all the regression models
        print(f"\n\n{city}")
        for name, build in builders.items():
            torch.manual_seed(seed)
            model = build()
            scaled_pred = train_and_predict_sequence_reg(model, X_train, y_train, X_test, seed=seed)
            prediction = y_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()          # back to real Output Power units
            rmse = root_mean_squared_error(Y_te, prediction)

            results = {
                "model": name,
                "rmse": rmse,
                "normalized rmse": rmse / mean_test_label,
                "mean absolute error": mean_absolute_error(Y_te, prediction)
            }
            model_results.append(results)

        data = {
            "problem": "3.2.3",
            "part": "Sequence Variant Regression w/ VAE",
            "city": city,
            "Reconstruction MSE": reconstruction_mse,
            "results": model_results
        }
        _save_json(data, save_dir, "3.2.3", seed, city=city)

# ---------- Problem 3 extras: choosing d, and 2-D visualization ----------
REDUCTION_METHODS = ["PCA", "KPCA", "AE", "VAE"]

def _reduce_features(method, X_tr, X_te, d, seed):
    """Fit one dimension-reduction method on the TRAINING features only, then
    return (Z_tr, Z_te, held-out reconstruction MSE on the test features).
    Uses the same settings as the problem3_* functions, so the numbers match them."""
    if method == "PCA":
        reducer = PCA(n_components=d, random_state=seed)
        Z_tr = reducer.fit_transform(X_tr)
        Z_te = reducer.transform(X_te)
        X_hat = reducer.inverse_transform(Z_te)
    elif method == "KPCA":
        # Same 3000-row fitting subsample as problem3_1_KPCA, to keep the kernel matrix in memory
        reducer = KernelPCA(n_components=d, kernel="rbf", fit_inverse_transform=True, eigen_solver="randomized", random_state=seed)
        rng = np.random.default_rng(seed=seed)
        fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
        reducer.fit(X_tr.iloc[fit_idx])
        Z_tr = reducer.transform(X_tr)
        Z_te = reducer.transform(X_te)
        X_hat = reducer.inverse_transform(Z_te)
    elif method in ("AE", "VAE"):
        torch.manual_seed(seed)
        net = AutoEncoder(X_tr.shape[1], d) if method == "AE" else VariationalAutoEncoder(X_tr.shape[1], d)
        net = train_autoencoder(net, X_tr, seed=seed)
        with torch.no_grad():
            t_tr = torch.as_tensor(X_tr.to_numpy(), dtype=torch.float32)
            t_te = torch.as_tensor(X_te.to_numpy(), dtype=torch.float32)
            Z_tr = net.encode(t_tr).numpy()
            Z_te = net.encode(t_te).numpy()
            # For the VAE, decode the mean code (no sampling), as in problem3_1_VarAutoEn
            X_hat = net.decode(net.encode(t_te)).numpy()
    else:
        raise ValueError(f"Unknown reduction method: {method}")
    reconstruction_mse = float(np.mean((X_te.to_numpy() - X_hat) ** 2))
    return Z_tr, Z_te, reconstruction_mse

def _find_knee(ds, errors):
    """Pick the knee of a decreasing curve: the d whose point lies farthest below the straight
    line joining the first and last points (the 'Kneedle' idea). Both axes are rescaled to 0-1 first."""
    x = (np.asarray(ds, dtype=float) - ds[0]) / (ds[-1] - ds[0])
    e = np.asarray(errors, dtype=float)
    y = (e - e.min()) / (e.max() - e.min() + 1e-12)
    # The line joins (0, y[0]) and (1, y[-1]); distance below it is (line - y)
    line = y[0] + (y[-1] - y[0]) * x
    return int(ds[int(np.argmax(line - y))])

def _cumulative_explained_variance(method, X_tr, max_d, seed):
    """Cumulative explained-variance ratio for d = 1..max_d of PCA or KPCA, fitted once on the
    TRAINING features (a component's ratio does not depend on how many components are kept).
    KPCA uses the same 3000-row subsample and kernel-variance definition as the problem3_*_KPCA
    functions: eigenvalues divided by the trace of the centered RBF kernel matrix."""
    if method == "PCA":
        reducer = PCA(n_components=max_d, random_state=seed).fit(X_tr)
        ratios = reducer.explained_variance_ratio_
    elif method == "KPCA":
        reducer = KernelPCA(n_components=max_d, kernel="rbf", eigen_solver="randomized", random_state=seed)
        rng = np.random.default_rng(seed=seed)
        fit_idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
        reducer.fit(X_tr.iloc[fit_idx])
        n = len(fit_idx)
        kernel_matrix = rbf_kernel(X_tr.iloc[fit_idx], gamma=reducer.gamma_)
        total_kernel_variance = n - kernel_matrix.sum() / n          # trace of the centered kernel matrix
        ratios = reducer.eigenvalues_ / total_kernel_variance
    else:
        raise ValueError(f"Explained variance is only defined here for PCA and KPCA, not {method}")
    return np.cumsum(ratios)

def problem3_reconstruction_curve(preprocessed_data:dict, seed:int, cities=("amhst", "davis6"), ds=(1, 2, 3, 5, 8, 12, 15)):
    """Curves vs d used to choose d at the knee, as two plots per feature set and city:
         PCA / KPCA - cumulative explained-variance ratio of the first d components (higher keeps more)
         AE / VAE   - held-out reconstruction MSE on the test features (lower keeps more)
    Runs for both feature sets used in Problem 3.1: the sky-condition features (GHI and Clearsky GHI
    removed) and the output-power features (Output Power removed). AE/VAE retrain once per d, so
    only a few cities are run by default. For the variance curves the knee is found on 1 - ratio."""
    feature_sets = {
        "Sky-Condition": _problem1_1_preprocess,
        "Output-Power": _problem1_2_preprocess,
    }
    variance_methods, mse_methods = ["PCA", "KPCA"], ["AE", "VAE"]

    def plot_curves(ds_, curves, knees, ylabel, title, path, ref_line=None):
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        for method, values in curves.items():
            line, = ax.plot(ds_, values, marker="o", label=f"{method} (knee d={knees[method]})")
            ax.scatter([knees[method]], [values[ds_.index(knees[method])]], s=120,
                       facecolors="none", edgecolors=line.get_color(), linewidths=2)
        if ref_line is not None:
            ax.axhline(ref_line, color="grey", linestyle=":", linewidth=1, label=f"{ref_line:.0%} of variance")
        ax.set_xlabel("Number of components d")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(ds_)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    for task, preprocess in feature_sets.items():
        save_dir = f"results/Problem3_Curves/{task}"
        os.makedirs(save_dir, exist_ok=True)
        task_results = []
        for city in cities:
            X_tr, _, X_te, _ = preprocess(preprocessed_data[city].copy())
            valid_ds = [d for d in ds if d < X_tr.shape[1]]
            evr, mse, knees = {}, {}, {}
            for method in variance_methods:
                cumulative = _cumulative_explained_variance(method, X_tr, max(valid_ds), seed)
                evr[method] = [float(cumulative[d - 1]) for d in valid_ds]
                knees[method] = _find_knee(valid_ds, [1 - v for v in evr[method]])
            for method in mse_methods:
                mse[method] = [_reduce_features(method, X_tr, X_te, d, seed)[2] for d in valid_ds]
                knees[method] = _find_knee(valid_ds, mse[method])
            print(f"{task} {city}: knees " + ", ".join(f"{m} d={k}" for m, k in knees.items()))

            evr_path = os.path.join(save_dir, f"3_explained-variance-vs-d_{task}_{city}_seed({seed}).png")
            plot_curves(valid_ds, evr, knees, "Cumulative explained-variance ratio",
                        f"Problem 3: PCA / KPCA explained variance vs d - {task}, {city} (seed {seed})",
                        evr_path, ref_line=0.9)
            mse_path = os.path.join(save_dir, f"3_recon-vs-d_{task}_{city}_seed({seed}).png")
            plot_curves(valid_ds, mse, knees, "Held-out reconstruction MSE (standardized features)",
                        f"Problem 3: AE / VAE reconstruction error vs d - {task}, {city} (seed {seed})", mse_path)

            task_results.append({
                "city": city,
                "d values": valid_ds,
                "explained variance ratio": evr,
                "reconstruction mse": mse,
                "knee d": knees,
                "explained variance plot": evr_path,
                "reconstruction plot": mse_path,
            })
        _save_json({"problem": "3", "part": f"Explained variance (PCA/KPCA) and reconstruction error (AE/VAE) vs d ({task})",
                    "results": task_results}, save_dir, "3_recon-vs-d", seed, city=task)

def _plot_tsne_grid(embeddings, trust, labels, classes, colors, plot_path, title, n_cols=3):
    """Draw the t-SNE maps on a grid of n_cols columns (2 rows for raw + 4 methods) so the figure
    fits a report page. A spare grid slot, if any, holds the class legend."""
    n = len(embeddings)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.4 * n_rows + 0.7))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, emb) in zip(axes, embeddings.items()):
        for cls, color in zip(classes, colors):
            mask = labels == cls
            ax.scatter(emb[mask, 0], emb[mask, 1], s=3, alpha=0.5, color=color, label=cls)
        ax.set_title(f"{name}\ntrustworthiness {trust[name]:.3f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    handles, names = axes[0].get_legend_handles_labels()
    spare = axes[n:]
    for ax in spare:
        ax.axis("off")
    if len(spare):
        spare[0].legend(handles, names, markerscale=5, loc="center", title="Class", fontsize=10, frameon=False)
    else:
        axes[0].legend(markerscale=4, loc="best", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def problem3_tsne(preprocessed_data:dict, d:int, seed:int, cities=("amhst", "davis6"), n_points=3000, n_neighbors=10):
    """2-D t-SNE maps of the TEST features: raw, and after each d-dimensional reduction.
    Colored by sky condition (Problem 1.1 labels) and by output-power tercile (Problem 1.2 labels).
    Trustworthiness (0-1, higher is better) measures how well each 2-D map keeps the
    nearest neighbors of the original raw feature space."""
    from sklearn.manifold import TSNE, trustworthiness
    tasks = {
        "Sky-Condition": (_problem1_1_preprocess, SKY_CLASSES),
        "Output-Power": (_problem1_2_preprocess, list(POWER_CLASSES)),
    }
    colors = ["tab:orange", "tab:green", "tab:blue"]
    for task, (preprocess, classes) in tasks.items():
        save_dir = f"results/Problem3_TSNE/d{d}/{task}"
        os.makedirs(save_dir, exist_ok=True)
        task_results = []
        for city in cities:
            X_tr, _, X_te, Y_te = preprocess(preprocessed_data[city].copy())
            Y_te = np.asarray(Y_te).astype(str)
            # t-SNE is O(n^2), so use the same random subsample of test rows for every panel
            rng = np.random.default_rng(seed=seed)
            sub = np.sort(rng.choice(len(X_te), size=min(n_points, len(X_te)), replace=False))
            X_sub = X_te.to_numpy()[sub]

            representations = {"Raw features": X_sub}
            for method in REDUCTION_METHODS:
                _, Z_te, _ = _reduce_features(method, X_tr, X_te, d, seed)
                representations[f"{method} (d={d})"] = Z_te[sub]

            embeddings, trust = {}, {}
            for name, Z in representations.items():
                embeddings[name] = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(Z)
                trust[name] = float(trustworthiness(X_sub, embeddings[name], n_neighbors=n_neighbors))
            plot_path = os.path.join(save_dir, f"3_tsne_{task}_{city}_d{d}_seed({seed}).png")
            _plot_tsne_grid(embeddings, trust, Y_te[sub], classes, colors, plot_path,
                            f"Problem 3: t-SNE of test features colored by {task}\n{city}, seed {seed}, {len(sub)} points")
            print(f"t-SNE {task} {city}: " + ", ".join(f"{k}={v:.3f}" for k, v in trust.items()))

            task_results.append({"city": city, "points": int(len(sub)), "trustworthiness": trust, "plot": plot_path})
        _save_json({"problem": "3", "part": f"t-SNE ({task})", "d": d, "n_neighbors": n_neighbors, "results": task_results}, save_dir, "3_tsne", seed, city=task)

# ----------- Problem 4: Semi-supervised Learning --------------
# Pick base task (choosing problem 1)
# Randomly withold labels so only 10%, 30%, and 50% of the data have labels for training
# Test-set remains fully labeled for evaluation

# Plot label-efficiency curve, comparing metric to % labels given
# Compare model to a supervised-only model trained only on the % of data that has labels (ie ignore unlabeled data for supervised baseline)
#   Report gain over supervised-only at each fraction
# Evaluate if at 10% labels, we outperform the supervised-only baseline
# Area under curve (AUC) of label-efficiency curve

# Need a variety of methods, including a deep learning method
# Use Self-training through sklearn, use Co training to split into irradiance-type and time/weather-type features, Label Spreading with a KNN kernel

# Targeting Problem 1 classifications

def problem4_1(preprocessed_data:dict, seed:int):
    # Sky condition classification - Clear-Sky Index (k) = GHI / Clearsky GHI
    # Same-city classification: chronological 75/25 split in each city
    for p in [.1, .3, .5]:
        for city in preprocessed_data.keys():
            # load preprocessed data for city, split into train/test sets, removing unapplicable features
            load = perf_counter()
            df = preprocessed_data[city].copy()
            save_dir = f"results/Problem4_1/{p}/{city}"

            X_tr, Y_tr, X_te, Y_te = _problem1_1_preprocess(df)

            le = LabelEncoder()
            le.fit(SKY_CLASSES)
            Y_tr = le.transform(Y_tr)

            # Split training labels randomly
            rng = np.random.RandomState(seed)
            random_unlabeled_points = rng.rand(X_tr.shape[0]) > p
            Y_tr[random_unlabeled_points] = -1          # Labeled and unlabeled points for semi-supervised learning
            super_x_tr = X_tr[~random_unlabeled_points]
            super_y_tr = Y_tr[~random_unlabeled_points] # Labeled points for wholely supervised learning

            baseline = perf_counter()
            
            # Drop cloud encoding features for Naive Bayes, as creating guassian distributions for categorical features is not appropriate. Keep for other models 
            # Naive Bayes
            nb_predictions = train_and_predict_nb(super_x_tr.filter(cond=~(super_x_tr.columns.str.startswith("Cloud_")), axis=1), super_y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1))
            nb_predictions = le.inverse_transform(nb_predictions)

            classes = SKY_CLASSES

            nb_results = {
                "model": "Naive Bayes",
                "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
                "macro f1": f1_score(Y_te, nb_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "4.1", city, "NaiveBayes", seed)            
            }

            print("\n\nProcessing City: ", city)
            print(f"Loading took: {baseline - load}\n\n")
            nb_time = perf_counter()
            print(f"NB time (base): {nb_time - baseline}")
            # KNN
            knn_predictions = train_and_predict_knn(super_x_tr, super_y_tr, X_te)
            knn_predictions = le.inverse_transform(knn_predictions)

            knn_results = {
                "model": "KNN",
                "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
                "macro f1": f1_score(Y_te, knn_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "4.1", city, "KNN", seed)            
            }

            knn_time = perf_counter()
            print(f"KNN time (base): {knn_time - nb_time}")

            # Random Forest
            rf_predictions = train_and_predict_rf(super_x_tr, super_y_tr, X_te, seed=seed)
            rf_predictions = le.inverse_transform(rf_predictions)

            rf_results = {
                "model": "Random Forest",
                "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
                "macro f1": f1_score(Y_te, rf_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "4.1", city, "RandomForest", seed)            
            }

            rf_time = perf_counter()
            print(f"RF time (base): {rf_time - knn_time}")

            # MLP Classifier
            mlpc_predictions = mlpc_with_early_stop(super_x_tr, super_y_tr, X_te, seed=seed)
            mlpc_predictions = le.inverse_transform(mlpc_predictions)

            mlp_results = {
                "model": "Multi Layer Perceptron",
                "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
                "macro f1": f1_score(Y_te, mlpc_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "4.1", city, "MLPClassifier", seed)            
            }

            selfTrained = perf_counter()
            print(f"MLP time (base): {selfTrained - rf_time}")
            print(f"Baseline took: {selfTrained - baseline}\n\n")

            # ---------------- SelfTrained Semi Models --------------------------
            semi_nb_pred = le.inverse_transform(self_training_nb(X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1), Y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1)))

            self_nb_results = {
                "model": "SelfTrained Naive Bayes",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_nb_pred),
                "macro f1": f1_score(Y_te, semi_nb_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_nb_pred, classes, save_dir, "4.1", city, "ST-NaiveBayes", seed)
            }

            nb_time = perf_counter()
            print(f"NB time (sf): {nb_time - selfTrained}")

            semi_knn_pred = le.inverse_transform(self_training_knn(X_tr, Y_tr, X_te))

            self_knn_results = {
                "model": "SelfTrained KNN",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_knn_pred),
                "macro f1": f1_score(Y_te, semi_knn_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_knn_pred, classes, save_dir, "4.1", city, "ST-KNN", seed)            
            }

            knn_time = perf_counter()
            print(f"KNN time (sf): {knn_time - nb_time}")

            semi_rf_pred = le.inverse_transform(self_training_rf(X_tr, Y_tr, X_te, seed))

            self_rf_results = {
                "model": "SelfTrained Random Forest",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_rf_pred),
                "macro f1": f1_score(Y_te, semi_rf_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_rf_pred, classes, save_dir, "4.1", city, "ST-RandomForest", seed)            
            }

            rf_time = perf_counter()
            print(f"RF time (sf): {rf_time - knn_time}")

            semi_mlp_pred = le.inverse_transform(self_training_mlp(X_tr, Y_tr, X_te, seed))

            self_mlp_results = {
                "model": "SelfTrained Multi Layer Perceptron",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_mlp_pred),
                "macro f1": f1_score(Y_te, semi_mlp_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_mlp_pred, classes, save_dir, "4.1", city, "ST-MLPClassifier", seed)            
            }

            ls_time = perf_counter()
            print(f"MLP time (sf): {ls_time - rf_time}")
            print(f"SelfTrained took: {ls_time - selfTrained}\n\n")

            # ------------------- Label Spreading Semi Models --------------
            super_label_spread_pred, _ = label_spreading_train_predict(super_x_tr, super_y_tr, X_te)
            super_label_spread_pred = le.inverse_transform(super_label_spread_pred)
            # Super only control of label spreading on its own
            super_label_spread_results = {
                "model": "Label Spreading",
                "balanced accuracy": balanced_accuracy_score(Y_te, super_label_spread_pred),
                "macro f1": f1_score(Y_te, super_label_spread_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, super_label_spread_pred, classes, save_dir, "4.1", city, "Label Spreading", seed)
            }


            label_spread_pred, label_spread_pseudo = label_spreading_train_predict(X_tr, Y_tr, X_te)
            label_spread_pred = le.inverse_transform(label_spread_pred)
            # First try label spreading on its own
            label_spread_results = {
                "model": "Label Spreading",
                "balanced accuracy": balanced_accuracy_score(Y_te, label_spread_pred),
                "macro f1": f1_score(Y_te, label_spread_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, label_spread_pred, classes, save_dir, "4.1", city, "Semi Label Spreading", seed)
            }

            ls_stack_time = perf_counter()
            print(f"Label Spreading time: {ls_stack_time - ls_time}\n\n")

            # Now stack label spreading with other classifiers for comparison
            pseudo_y = label_spread_pseudo.copy()
            
            # Apply the real labels where they are known
            labeled = Y_tr != -1
            pseudo_y[labeled] = Y_tr[labeled]

            no_cloud_tr = X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1)
            no_cloud_te = X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1)

            ls_models = {
                "NB":   train_and_predict_nb(no_cloud_tr, pseudo_y, no_cloud_te),
                "KNN":  train_and_predict_knn(X_tr, pseudo_y, X_te),
                "RF":   train_and_predict_rf(X_tr, pseudo_y, X_te, seed=seed),
                "MLP":  mlpc_with_early_stop(X_tr, pseudo_y, X_te, seed=seed)
            }

            ls_stacked_results = []
            for name, pred in ls_models.items():
                pred = le.inverse_transform(pred)
                stacked_result = {
                    "model": f"Label Stacking w/ {name}",
                    "balanced accuracy": balanced_accuracy_score(Y_te, pred),
                    "macro f1": f1_score(Y_te, pred, average="macro"),
                    "confusion matrix": _save_confusion_matrix(Y_te, pred, classes, save_dir, "4.1", city, f"LS-{name}", seed)
                }
                ls_stacked_results.append(stacked_result)

            # ------------ Co-training Semi Models --------------------
            # Make a list of all classifier models, so each can be passed to the co-trainer
            builders = {
                "NB":          lambda: GaussianNB(),
                "KNN":         lambda: KNeighborsClassifier(n_neighbors=7),
                "RF":          lambda: RandomForestClassifier(n_estimators=100, random_state=seed),
                # Applying early stopping to MLP, otherwise training took far too long for each city
                "MLP":         lambda: MLPClassifier(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, early_stopping=True, n_iter_no_change=10, random_state=seed),
            }
            # Split features by type for co-training
            irradiance_features = ["DHI", "DNI", "Clearsky DHI", "Clearsky DNI", "Solar Zenith Angle", "Output Power"]
            weather_features = [c for c in X_tr.columns if c not in irradiance_features]
            # Weather features ends up being: Dew Point, Surface Albedo, Wind Speed, Precipitable Water, Wind Direction,
            # Relative Humidity, Temperature, Pressure, Cloud_*, and Day/Hour sin/cos 
            weather_features_nb = [c for c in weather_features if not c.startswith("Cloud_")]
            co_training_results = []
            for name, build in builders.items():
                start = perf_counter()
                # Drop cloud columns for Naive Bayes
                if name == "NB":
                    predictions, pseudo_labels = co_train(build, X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1), Y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1), irradiance_features, weather_features_nb)
                else:
                    predictions, pseudo_labels = co_train(build, X_tr, Y_tr, X_te, irradiance_features, weather_features)
                predictions = le.inverse_transform(predictions)

                co_resutls = {
                    "model": f"Co-Training w/ {name}",
                    "balanced accuracy": balanced_accuracy_score(Y_te, predictions),
                    "macro f1": f1_score(Y_te, predictions, average="macro"),
                    "confusion matrix": _save_confusion_matrix(Y_te, predictions, classes, save_dir, "4.1", city, f"Co-{name}", seed)
                }
                co_training_results.append(co_resutls)
                end = perf_counter()
                print(f"{name} stacked ls time: {end - start}")

            end = perf_counter()
            print(f"Total stacked ls time: {end - ls_stack_time}\n\n")

            data = {
                "problem": "4.1",
                "part": "Sky-condition Classifier",
                "city": city,
                "p": p,
                "supervised results": [nb_results, knn_results, rf_results, mlp_results, super_label_spread_results],
                "self training results": [self_nb_results, self_knn_results, self_rf_results, self_mlp_results],
                "label spreading": [label_spread_results],
                "label spreading stacked": ls_stacked_results,
                "co training results": co_training_results
            }
            _save_json(data, save_dir, "4.1", seed, city=city)

def problem4_2(preprocessed_data:dict, seed:int):
    # Generation regime classification - Labeling Output Power as low / medium / high
    # Same-city classification: chronological 75/25 split in each city
    for p in [.1, .3, .5]:
        for city in preprocessed_data.keys():
            # load preprocessed data for city, split into train/test sets, removing unapplicable features
            df = preprocessed_data[city].copy()
            save_dir = f"results/Problem4_2/{p}/{city}"

            X_tr, Y_tr, X_te, Y_te = _problem1_2_preprocess(df)

            le = LabelEncoder()
            le.fit(POWER_CLASSES)
            Y_tr = le.transform(Y_tr)

            # Split training labels randomly
            rng = np.random.RandomState(seed)
            random_unlabeled_points = rng.rand(X_tr.shape[0]) > p
            Y_tr[random_unlabeled_points] = -1          # Labeled and unlabeled points for semi-supervised learning
            super_x_tr = X_tr[~random_unlabeled_points]
            super_y_tr = Y_tr[~random_unlabeled_points] # Labeled points for wholely supervised learning

            # Drop cloud encoding features for Naive Bayes, as creating guassian distributions for categorical features is not appropriate. Keep for other models 
            # Naive Bayes
            nb_predictions = train_and_predict_nb(super_x_tr.filter(cond=~(super_x_tr.columns.str.startswith("Cloud_")), axis=1), super_y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1))
            nb_predictions = le.inverse_transform(nb_predictions)

            classes = POWER_CLASSES

            nb_results = {
                "model": "Naive Bayes",
                "balanced accuracy": balanced_accuracy_score(Y_te, nb_predictions),
                "macro f1": f1_score(Y_te, nb_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, nb_predictions, classes, save_dir, "4.2", city, "NaiveBayes", seed)            
            }

            print("\n\nProcessing City: ", city)

            # KNN
            knn_predictions = train_and_predict_knn(super_x_tr, super_y_tr, X_te)
            knn_predictions = le.inverse_transform(knn_predictions)

            knn_results = {
                "model": "KNN",
                "balanced accuracy": balanced_accuracy_score(Y_te, knn_predictions),
                "macro f1": f1_score(Y_te, knn_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, knn_predictions, classes, save_dir, "4.2", city, "KNN", seed)            
            }

            # Random Forest
            rf_predictions = train_and_predict_rf(super_x_tr, super_y_tr, X_te, seed=seed)
            rf_predictions = le.inverse_transform(rf_predictions)

            rf_results = {
                "model": "Random Forest",
                "balanced accuracy": balanced_accuracy_score(Y_te, rf_predictions),
                "macro f1": f1_score(Y_te, rf_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, rf_predictions, classes, save_dir, "4.2", city, "RandomForest", seed)            
            }

            # MLP Classifier
            mlpc_predictions = mlpc_with_early_stop(super_x_tr, super_y_tr, X_te, seed=seed)
            mlpc_predictions = le.inverse_transform(mlpc_predictions)

            mlp_results = {
                "model": "Multi Layer Perceptron",
                "balanced accuracy": balanced_accuracy_score(Y_te, mlpc_predictions),
                "macro f1": f1_score(Y_te, mlpc_predictions, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, mlpc_predictions, classes, save_dir, "4.2", city, "MLPClassifier", seed)            
            }

            # ---------------- SelfTrained Semi Models --------------------------
            semi_nb_pred = le.inverse_transform(self_training_nb(X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1), Y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1)))

            self_nb_results = {
                "model": "SelfTrained Naive Bayes",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_nb_pred),
                "macro f1": f1_score(Y_te, semi_nb_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_nb_pred, classes, save_dir, "4.2", city, "ST-NaiveBayes", seed)
            }

            semi_knn_pred = le.inverse_transform(self_training_knn(X_tr, Y_tr, X_te))

            self_knn_results = {
                "model": "SelfTrained KNN",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_knn_pred),
                "macro f1": f1_score(Y_te, semi_knn_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_knn_pred, classes, save_dir, "4.2", city, "ST-KNN", seed)            
            }

            semi_rf_pred = le.inverse_transform(self_training_rf(X_tr, Y_tr, X_te, seed))

            self_rf_results = {
                "model": "SelfTrained Random Forest",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_rf_pred),
                "macro f1": f1_score(Y_te, semi_rf_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_rf_pred, classes, save_dir, "4.2", city, "ST-RandomForest", seed)            
            }

            semi_mlp_pred = le.inverse_transform(self_training_mlp(X_tr, Y_tr, X_te, seed))

            self_mlp_results = {
                "model": "SelfTrained Multi Layer Perceptron",
                "balanced accuracy": balanced_accuracy_score(Y_te, semi_mlp_pred),
                "macro f1": f1_score(Y_te, semi_mlp_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, semi_mlp_pred, classes, save_dir, "4.2", city, "ST-MLPClassifier", seed)            
            }

            # ------------------- Label Spreading Semi Models --------------
            super_label_spread_pred, _ = label_spreading_train_predict(super_x_tr, super_y_tr, X_te)
            super_label_spread_pred = le.inverse_transform(super_label_spread_pred)
            # Super only control of label spreading on its own
            super_label_spread_results = {
                "model": "Label Spreading",
                "balanced accuracy": balanced_accuracy_score(Y_te, super_label_spread_pred),
                "macro f1": f1_score(Y_te, super_label_spread_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, super_label_spread_pred, classes, save_dir, "4.2", city, "Label Spreading", seed)
            }


            label_spread_pred, label_spread_pseudo = label_spreading_train_predict(X_tr, Y_tr, X_te)
            label_spread_pred = le.inverse_transform(label_spread_pred)
            # First try label spreading on its own
            label_spread_results = {
                "model": "Label Spreading",
                "balanced accuracy": balanced_accuracy_score(Y_te, label_spread_pred),
                "macro f1": f1_score(Y_te, label_spread_pred, average="macro"),
                "confusion matrix": _save_confusion_matrix(Y_te, label_spread_pred, classes, save_dir, "4.2", city, "Semi Label Spreading", seed)
            }

            # Now stack label spreading with other classifiers for comparison
            pseudo_y = label_spread_pseudo.copy()
            
            # Apply the real labels where they are known
            labeled = Y_tr != -1
            pseudo_y[labeled] = Y_tr[labeled]

            no_cloud_tr = X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1)
            no_cloud_te = X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1)

            ls_models = {
                "NB":   train_and_predict_nb(no_cloud_tr, pseudo_y, no_cloud_te),
                "KNN":  train_and_predict_knn(X_tr, pseudo_y, X_te),
                "RF":   train_and_predict_rf(X_tr, pseudo_y, X_te, seed=seed),
                "MLP":  mlpc_with_early_stop(X_tr, pseudo_y, X_te, seed=seed)
            }

            ls_stacked_results = []
            for name, pred in ls_models.items():
                pred = le.inverse_transform(pred)
                stacked_result = {
                    "model": f"Label Stacking w/ {name}",
                    "balanced accuracy": balanced_accuracy_score(Y_te, pred),
                    "macro f1": f1_score(Y_te, pred, average="macro"),
                    "confusion matrix": _save_confusion_matrix(Y_te, pred, classes, save_dir, "4.2", city, f"LS-{name}", seed)
                }
                ls_stacked_results.append(stacked_result)

            # ------------ Co-training Semi Models --------------------
            # Make a list of all classifier models, so each can be passed to the co-trainer
            builders = {
                "NB":          lambda: GaussianNB(),
                "KNN":         lambda: KNeighborsClassifier(n_neighbors=7),
                "RF":          lambda: RandomForestClassifier(n_estimators=100, random_state=seed),
                # Applying early stopping to MLP, otherwise training took far too long for each city
                "MLP":         lambda: MLPClassifier(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, early_stopping=True, n_iter_no_change=10, random_state=seed),
            }
            # Split features by type for co-training
            irradiance_features = ['GHI', 'Clearsky GHI', "DHI", "DNI", "Clearsky DHI", "Clearsky DNI", "Solar Zenith Angle"]
            weather_features = [c for c in X_tr.columns if c not in irradiance_features]
            # Weather features ends up being: Dew Point, Surface Albedo, Wind Speed, Precipitable Water, Wind Direction,
            # Relative Humidity, Temperature, Pressure, Cloud_*, and Day/Hour sin/cos 
            weather_features_nb = [c for c in weather_features if not c.startswith("Cloud_")]
            co_training_results = []
            for name, build in builders.items():
                # Drop cloud columns for Naive Bayes
                if name == "NB":
                    predictions, pseudo_labels = co_train(build, X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1), Y_tr, X_te.filter(cond=~(X_te.columns.str.startswith("Cloud_")), axis=1), irradiance_features, weather_features_nb)
                else:
                    predictions, pseudo_labels = co_train(build, X_tr, Y_tr, X_te, irradiance_features, weather_features)
                predictions = le.inverse_transform(predictions)

                co_resutls = {
                    "model": f"Co-Training w/ {name}",
                    "balanced accuracy": balanced_accuracy_score(Y_te, predictions),
                    "macro f1": f1_score(Y_te, predictions, average="macro"),
                    "confusion matrix": _save_confusion_matrix(Y_te, predictions, classes, save_dir, "4.2", city, f"Co-{name}", seed)
                }
                co_training_results.append(co_resutls)


            data = {
                "problem": "4.2",
                "part": "Output-Power Classifier",
                "city": city,
                "p": p,
                "supervised results": [nb_results, knn_results, rf_results, mlp_results, super_label_spread_results],
                "self training results": [self_nb_results, self_knn_results, self_rf_results, self_mlp_results],
                "label spreading": [label_spread_results],
                "label spreading stacked": ls_stacked_results,
                "co training results": co_training_results
            }
            _save_json(data, save_dir, "4.2", seed, city=city)

# --------------- Problem 5: Transfer Learning -----------------
# Source = Davis6, Target = Amhst3
# Baselines to beat: Zero-shot = source model applied directly to target, Few-shot = model trained only on target
# Target-domain FMSE/accuracy for Zero-shot, Few-shot, and Transfer Learning, in one table

# Zero-shot performance - metric for Target for source trained model, no target fine-tuning
# Few-shot performance - metric for Target after updating on k target samples (ex: k= 10, 50, 100)
# Transfer Gain - gain = metric_target - metric_target_only_baseline (model trained only on target data)

# Going to perform transfer learning through feature extraction (pre-trained layers are frozen, training last few layers)
# as well as through fine-tuning (pre-trained weights are adjusted)

# Base task will again be problem 1 classification
# For problem 1.1
def problem5_1(preprocessed_data:dict, seed:int):
    save_dir = f"results/Problem5_1"
    # -------------------- Source City Preprocess -------------------------
    source_df = preprocessed_data["davis6"].copy()

    # Use the entire Davis dataset for training
    # Create Clear-Sky Index labels
    source_df["Clear-Sky Index"] = source_df["GHI"] / source_df["Clearsky GHI"]
    source_df["Sky Condition"] = pd.cut(source_df["Clear-Sky Index"], bins=[-float("inf"), 0.4, 0.85, float("inf")], labels=["Cloudy", "Partly-Cloudy", "Clear"], right=False)

    Y_tr = source_df['Sky Condition'].to_numpy()
    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label
    train_features = source_df.drop(columns=['Year', 'GHI', 'Clearsky GHI', 'Sky Condition', "Clear-Sky Index"])
    X_tr, scaler = _fit_and_scale(train_features)

    # ---------------------- Target City Preprocess ------------------------
    target_df = preprocessed_data["amhst"].copy()

    # Still set aside chronological last 25% of data as test data
    target_df["Clear-Sky Index"] = target_df["GHI"] / target_df["Clearsky GHI"]
    target_df["Sky Condition"] = pd.cut(target_df["Clear-Sky Index"], bins=[-float("inf"), 0.4, 0.85, float("inf")], labels=["Cloudy", "Partly-Cloudy", "Clear"], right=False)

    train_df = target_df.iloc[:int(len(target_df)*0.75)]
    Yt_tr = train_df['Sky Condition'].to_numpy()
    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label
    train_features = train_df.drop(columns=['Year', 'GHI', 'Clearsky GHI', 'Sky Condition', "Clear-Sky Index"])
    test_df = target_df.iloc[int(len(target_df)*0.75):]
    test_features = test_df.drop(columns=['Year', 'GHI', 'Clearsky GHI', 'Sky Condition', "Clear-Sky Index"])
    Yt_te = test_df['Sky Condition'].to_numpy()

    # Use the same scaler from the Davis dataset to normalize features
    Xt_tr = scaler.transform(train_features)
    Xt_te = scaler.transform(test_features)

    no_cloud_tr = X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1)
    no_cloud_te = Xt_te.filter(cond=~(Xt_te.columns.str.startswith("Cloud_")), axis=1)

    classes = SKY_CLASSES

    # Zero-shot baseline, train on Davis predict Amhst
    zs_models = {
        "NB":   train_and_predict_nb(no_cloud_tr, Y_tr, no_cloud_te),
        "KNN":  train_and_predict_knn(X_tr, Y_tr, Xt_te),
        "RF":   train_and_predict_rf(X_tr, Y_tr, Xt_te, seed=seed),
        "MLP":  train_and_predict_mlpc(X_tr, Y_tr, Xt_te, seed=seed)
    }
    zs_results = []
    for name, pred in zs_models.items():
        baseline_result = {
            "model": f"Zero-Shot {name}",
            "balanced accuracy": balanced_accuracy_score(Yt_te, pred),
            "confusion matrix": _save_confusion_matrix(Yt_te, pred, classes, save_dir, "5.1", "Amhst", f"ZeroShot-{name}", seed)
        }
        zs_results.append(baseline_result)

    # -------------- Transfer Learning -----------------
    # Standardize labels
    le = LabelEncoder().fit(SKY_CLASSES)
    Y_tr_en = le.transform(Y_tr)

    yt_tr_en = le.transform(Yt_tr)

    # source model
    src_model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(X_tr, Y_tr_en)

    # Precompute all probabilities for all training points
    P_src_tr = src_model.predict_proba(Xt_tr)
    P_src_te = src_model.predict_proba(Xt_te)

    tf_results = []

    # Pretrain MLP classifier using source dataset, training it one time for Method 3 (finetuning)
    torch.manual_seed(seed=seed)
    pretrain_model = MLPClassifierNet(X_tr.shape[1], len(classes))
    pretrain_model = fit_tlclassifier(pretrain_model, X_tr.to_numpy(), Y_tr_en, seed=seed, epochs=20, lr=1e-3, batch_size=128)

    # Zero shot baseline using pretrained MLP classifier, different from one above as it is a custom MLP, not one from SKlearn
    torchmlp_zero_shot = predict_classifier(pretrain_model, Xt_te.to_numpy())
    torchmlp_zero_shot = le.inverse_transform(torchmlp_zero_shot)
    torch_zs_result = {
        "model": f"Pytorch MLP ZeroShot",
        "balanced accuracy": balanced_accuracy_score(Yt_te, torchmlp_zero_shot),
        "confusion matrix": _save_confusion_matrix(Yt_te, torchmlp_zero_shot, classes, save_dir, "5.1", "Amhst", f"TorchMLP-ZeroShot", seed)
    }

    # Draw k target samples from Amhst training points
    for k in [10, 50, 100, 500]:
        # Randomly pick small number of training points
        rng = np.random.default_rng(seed=seed)
        # For small k values, the metrics have a large standard deviation, so we will perform the test 5 times and then report mean +/- std
        fewshot_rfmetrics = []
        fewshot_mlpmetrics = []
        or_metrics = []
        pf_metrics = []
        ft_metrics = []
        ft_head_metrics = []
        for _ in range(5):
            idx = rng.choice(len(Xt_tr), size=min(k, len(Xt_tr)), replace=False)
            x_k = Xt_tr.iloc[idx]

            # Other baseline, Few-Shot, training only on k samples
            fewshot_predrf = train_and_predict_rf(x_k, yt_tr_en[idx], Xt_te, seed=seed)
            fewshot_predrf = le.inverse_transform(fewshot_predrf)
            fewshot_rfmetrics.append(balanced_accuracy_score(Yt_te, fewshot_predrf))

            # Also try fewshot with MLPClassifier that we use for finetuning
            fewshot_mlpmodel = MLPClassifierNet(x_k.shape[1], len(classes))
            fewshot_mlpmodel = fit_tlclassifier(fewshot_mlpmodel, x_k.to_numpy(), yt_tr_en[idx], seed=seed, epochs=20, lr=1e-3, batch_size=128)
            fewshot_mlppred = predict_classifier(fewshot_mlpmodel, Xt_te.to_numpy())
            fewshot_mlppred = le.inverse_transform(fewshot_mlppred)
            fewshot_mlpmetrics.append(balanced_accuracy_score(Yt_te, fewshot_mlppred))

            # Method 1 - output recalibration, a logistic regression on the source model log-probabilites
            or_pred = tl_recalibrate(P_src_tr[idx], yt_tr_en[idx], P_src_te)
            or_pred = le.inverse_transform(or_pred)
            or_metrics.append(balanced_accuracy_score(Yt_te, or_pred))

            # Method 2 - use the source model prediction as a feature
            pf_pred = tl_pred_as_feat(x_k, P_src_tr[idx], yt_tr_en[idx], Xt_te, P_src_te, seed)
            pf_pred = le.inverse_transform(pf_pred)
            pf_metrics.append(balanced_accuracy_score(Yt_te, pf_pred))

            # Method 3 - Pretrain an MLP classifier, then fine-tune using the chosen target data
            # Do full fine-tuning
            ft = fine_tune(pretrain_model, x_k.to_numpy(), yt_tr_en[idx], mode="full", seed=seed)
            ft_pred = predict_classifier(ft, Xt_te.to_numpy())

            ft_pred = le.inverse_transform(ft_pred)
            ft_metrics.append(balanced_accuracy_score(Yt_te, ft_pred))

            # Method 3.1 - Finetuning, but freezing the body to only adjust the head
            ft_head = fine_tune(pretrain_model, x_k.to_numpy(), yt_tr_en[idx], mode="head", seed=seed)
            fthead_pred = predict_classifier(ft_head, Xt_te.to_numpy())

            fthead_pred = le.inverse_transform(fthead_pred)
            ft_head_metrics.append(balanced_accuracy_score(Yt_te, fthead_pred))

        # Use the larger of the two few-shot measurements to calculate gain
        results = {
            "k": k,
            "Few-shot Results": {
                "mean balanced accuracy RF": np.mean(fewshot_rfmetrics),
                "std balanced accuracy RF": np.std(fewshot_rfmetrics),
                "mean balanced accuracy MLP": np.mean(fewshot_mlpmetrics),
                "std balanced accuracy MLP": np.std(fewshot_mlpmetrics),
            },
            "Output Recalibrate Results": {
                "mean balanced accuracy": np.mean(or_metrics),
                "std balanced accuracy": np.std(or_metrics),
                "balanced accuracy gain": np.mean(or_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
            "Prediction as Feature Results": {
                "mean balanced accuracy": np.mean(pf_metrics),
                "std balanced accuracy": np.std(pf_metrics),
                "balanced accuracy gain": np.mean(pf_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
            "Full Fine-Tuning Results": {
                "mean balanced accuracy": np.mean(ft_metrics),
                "std balanced accuracy": np.std(ft_metrics),
                "balanced accuracy gain": np.mean(ft_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
            "Head-only Fine-Tuning Results": {
                "mean balanced accuracy": np.mean(ft_head_metrics),
                "std balanced accuracy": np.std(ft_head_metrics),
                "balanced accuracy gain": np.mean(ft_head_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
        }
        tf_results.append(results)


    data = {
        "problem": "5.1",
        "part": "Transfer Learning",
        "zero shot results": zs_results,
        "Pytorch MLP zero shot": torch_zs_result,
        "transfer learning results": tf_results,
    }
    _save_json(data, save_dir, "5.1", seed, city="Amhst")

# For problem 1.2
def problem5_2(preprocessed_data:dict, seed:int):
    save_dir = f"results/Problem5_2"
    source_df = preprocessed_data["davis6"].copy()

    # Split the training data into terciles, 3 equally sized populations, based on output power
    train_power = source_df['Output Power'].to_numpy()
    power_tercile_boundaries = np.quantile(train_power, [1/3, 2/3])
    # Use the boundaries to label each sample as 0 (low), 1 (medium), or 2 (high)
    Y_tr = POWER_CLASSES[np.digitize(train_power, power_tercile_boundaries)]

    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label, encoding existing features
    train_features = source_df.drop(columns=['Year','Output Power'])

    X_tr, scaler = _fit_and_scale(train_features)

    target_df = preprocessed_data["amhst"].copy()
    # Still set aside chronological last 25% of data as test data
    train_df = target_df.iloc[:int(len(target_df)*0.75)]

    # Split the training data into terciles, 3 equally sized populations, based on output power
    train_power = train_df['Output Power'].to_numpy()
    power_tercile_boundaries = np.quantile(train_power, [1/3, 2/3])
    # Use the boundaries to label each sample as 0 (low), 1 (medium), or 2 (high)
    Yt_tr = POWER_CLASSES[np.digitize(train_power, power_tercile_boundaries)]

    # Drop year - should not be used as a training feature for future predictions, drop all features that define the label, encoding existing features
    train_features = train_df.drop(columns=['Year','Output Power'])

    # Use the same boundaries to generate test labels
    test_df = target_df.iloc[int(len(target_df)*0.75):]
    test_power = test_df['Output Power'].to_numpy()
    Yt_te = POWER_CLASSES[np.digitize(test_power, power_tercile_boundaries)]
    test_features = test_df.drop(columns=['Year', 'Output Power'])

    # Use the same scaler from the Davis dataset to normalize features
    Xt_tr = scaler.transform(train_features)
    Xt_te = scaler.transform(test_features)

    no_cloud_tr = X_tr.filter(cond=~(X_tr.columns.str.startswith("Cloud_")), axis=1)
    no_cloud_te = Xt_te.filter(cond=~(Xt_te.columns.str.startswith("Cloud_")), axis=1)

    classes = POWER_CLASSES

    # Zero-shot baseline, train on Davis predict Amhst
    zs_models = {
        "NB":   train_and_predict_nb(no_cloud_tr, Y_tr, no_cloud_te),
        "KNN":  train_and_predict_knn(X_tr, Y_tr, Xt_te),
        "RF":   train_and_predict_rf(X_tr, Y_tr, Xt_te, seed=seed),
        "MLP":  train_and_predict_mlpc(X_tr, Y_tr, Xt_te, seed=seed)
    }
    zs_results = []
    for name, pred in zs_models.items():
        baseline_result = {
            "model": f"ZeroShot {name}",
            "balanced accuracy": balanced_accuracy_score(Yt_te, pred),
            "confusion matrix": _save_confusion_matrix(Yt_te, pred, classes, save_dir, "5.2", "Amhst", f"ZeroShot-{name}", seed)
        }
        zs_results.append(baseline_result)

    # -------------- Transfer Learning -----------------
    # Standardize labels
    le = LabelEncoder().fit(POWER_CLASSES)
    Y_tr_en = le.transform(Y_tr)

    yt_tr_en = le.transform(Yt_tr)

    # source model
    src_model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(X_tr, Y_tr_en)

    # Precompute all probabilities for all training points
    P_src_tr = src_model.predict_proba(Xt_tr)
    P_src_te = src_model.predict_proba(Xt_te)

    tf_results = []

    # Pretrain MLP classifier using source dataset, training it one time for Method 3 (finetuning)
    torch.manual_seed(seed=seed)
    pretrain_model = MLPClassifierNet(X_tr.shape[1], len(classes))
    pretrain_model = fit_tlclassifier(pretrain_model, X_tr.to_numpy(), Y_tr_en, seed=seed, epochs=20, lr=1e-3, batch_size=128)

    # Zero shot baseline using pretrained MLP classifier, different from one above as it is a custom MLP, not one from SKlearn
    torchmlp_zero_shot = predict_classifier(pretrain_model, Xt_te.to_numpy())
    torchmlp_zero_shot = le.inverse_transform(torchmlp_zero_shot)
    torch_zs_result = {
        "model": f"Pytorch MLP ZeroShot",
        "balanced accuracy": balanced_accuracy_score(Yt_te, torchmlp_zero_shot),
        "confusion matrix": _save_confusion_matrix(Yt_te, torchmlp_zero_shot, classes, save_dir, "5.2", "Amhst", f"TorchMLP-ZeroShot", seed)
    }

    # Draw k target samples from Amhst training points
    for k in [10, 50, 100, 500]:
        # Randomly pick small number of training points
        rng = np.random.default_rng(seed=seed)
        # For small k values, the metrics have a large standard deviation, so we will perform the test 5 times and then report mean +/- std
        fewshot_rfmetrics = []
        fewshot_mlpmetrics = []
        or_metrics = []
        pf_metrics = []
        ft_metrics = []
        ft_head_metrics = []
        for _ in range(5):
            idx = rng.choice(len(Xt_tr), size=min(k, len(Xt_tr)), replace=False)
            x_k = Xt_tr.iloc[idx]

            # Other baseline, Few-Shot, training only on k samples
            fewshot_predrf = train_and_predict_rf(x_k, yt_tr_en[idx], Xt_te, seed=seed)
            fewshot_predrf = le.inverse_transform(fewshot_predrf)
            fewshot_rfmetrics.append(balanced_accuracy_score(Yt_te, fewshot_predrf))

            # Also try fewshot with MLPClassifier that we use for finetuning
            fewshot_mlpmodel = MLPClassifierNet(x_k.shape[1], len(classes))
            fewshot_mlpmodel = fit_tlclassifier(fewshot_mlpmodel, x_k.to_numpy(), yt_tr_en[idx], seed=seed, epochs=20, lr=1e-3, batch_size=128)
            fewshot_mlppred = predict_classifier(fewshot_mlpmodel, Xt_te.to_numpy())
            fewshot_mlppred = le.inverse_transform(fewshot_mlppred)
            fewshot_mlpmetrics.append(balanced_accuracy_score(Yt_te, fewshot_mlppred))

            # Method 1 - output recalibration, a logistic regression on the source model log-probabilites
            or_pred = tl_recalibrate(P_src_tr[idx], yt_tr_en[idx], P_src_te)
            or_pred = le.inverse_transform(or_pred)
            or_metrics.append(balanced_accuracy_score(Yt_te, or_pred))

            # Method 2 - use the source model prediction as a feature
            pf_pred = tl_pred_as_feat(x_k, P_src_tr[idx], yt_tr_en[idx], Xt_te, P_src_te, seed)
            pf_pred = le.inverse_transform(pf_pred)
            pf_metrics.append(balanced_accuracy_score(Yt_te, pf_pred))

            # Method 3 - Pretrain an MLP classifier, then fine-tune using the chosen target data
            # Use full fine-tuning
            ft = fine_tune(pretrain_model, x_k.to_numpy(), yt_tr_en[idx], mode="full", seed=seed)
            ft_pred = predict_classifier(ft, Xt_te.to_numpy())

            ft_pred = le.inverse_transform(ft_pred)
            ft_metrics.append(balanced_accuracy_score(Yt_te, ft_pred))

            # Method 3.1 - Finetuning, but freezing the body to only adjust the head
            ft_head = fine_tune(pretrain_model, x_k.to_numpy(), yt_tr_en[idx], mode="head", seed=seed)
            fthead_pred = predict_classifier(ft_head, Xt_te.to_numpy())

            fthead_pred = le.inverse_transform(fthead_pred)
            ft_head_metrics.append(balanced_accuracy_score(Yt_te, fthead_pred))

        results = {
            "k": k,
            "Few-shot Results": {
                "mean balanced accuracy RF": np.mean(fewshot_rfmetrics),
                "std balanced accuracy RF": np.std(fewshot_rfmetrics),
                "mean balanced accuracy MLP": np.mean(fewshot_mlpmetrics),
                "std balanced accuracy MLP": np.std(fewshot_mlpmetrics),
            },
            "Output Recalibrate Results": {
                "mean balanced accuracy": np.mean(or_metrics),
                "std balanced accuracy": np.std(or_metrics),
                "balanced accuracy gain": np.mean(or_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
            "Prediction as Feature Results": {
                "mean balanced accuracy": np.mean(pf_metrics),
                "std balanced accuracy": np.std(pf_metrics),
                "balanced accuracy gain": np.mean(pf_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
            "Full Fine-Tuning Results": {
                "mean balanced accuracy": np.mean(ft_metrics),
                "std balanced accuracy": np.std(ft_metrics),
                "balanced accuracy gain": np.mean(ft_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
            "Head-only Fine-Tuning Results": {
                "mean balanced accuracy": np.mean(ft_head_metrics),
                "std balanced accuracy": np.std(ft_head_metrics),
                "balanced accuracy gain": np.mean(ft_head_metrics) - np.max([np.mean(fewshot_rfmetrics),np.mean(fewshot_mlpmetrics)]),
            },
        }
        tf_results.append(results)

    data = {
        "problem": "5.2",
        "part": "Transfer Learning",
        "zero shot results": zs_results,
        "Pytorch MLP zero shot": torch_zs_result,
        "transfer learning results": tf_results,
    }
    _save_json(data, save_dir, "5.2", seed, city="Amhst")