import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Feature groups used by the heuristic threat profiler to categorize malicious intent
credential_harvesting = ["HasPasswordField", "HasExternalFormSubmit", "HasHiddenFields", "HasSubmitButton"]
financial_impersonation = ["Bank", "Pay", "Crypto"]
script_abuse = ["HasObfuscation", "ObfuscationRatio", "NoOfiFrame", "NoOfPopup"]

# Feature drop lists for dimensionality reduction experiments:
# - non_standard_features: drops 26 redundant DOM features, keeping 20 lexical features + NoOfExternalRef + URLSimilarityIndex (22 features total)
# - non_lexical_features: drops all 28 HTML/DOM and derived reference features, leaving 20 pure URL-string lexical features
# drops all the non lexical features except for NoOfEXternalReferences and URLSimilarityIndex
non_standard_features = ["LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore", "HasFavicon", "Robots", "IsResponsive", "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton", "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto", "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef", "label"]
non_lexical_features = ["LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore", "HasFavicon", "Robots", "IsResponsive", "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton", "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto", "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef", "URLSimilarityIndex", "label"]

# Loads the cleaned CSV dataset, flips binary labels (1 = phishing, 0 = benign), and separates features from the target column
def load_and_prepare_data(file_path:Path):
    if file_path.is_file():
        dataset = pd.read_csv(file_path)
        # inverts the label column because it normally has 0 for phishing and 1 for legitamate so that scikit treats the phishing rows as the positives instead
        dataset["label"] = 1 - dataset["label"]
        # dataset.drop(non_features, inplace = True)
        target_col = dataset["label"]
        dataset = dataset.drop("label", errors = "ignore", axis = 1)
        return dataset, target_col
    else:
        raise FileNotFoundError

# Performs an 80/20 stratified train/test split to preserve class balance across both sets
def split_dataset(dataset, target_col):
    return train_test_split(dataset, target_col, test_size = 0.2, random_state = 42, stratify = target_col)

# Initializes the naive baseline and three candidate classifiers (wrapping Logistic Regression with StandardScaler to prevent data leakage)
def build_models():
    dummy_model = DummyClassifier(strategy = "most_frequent")
    log_reg_pipeline = Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(max_iter = 1000, random_state = 42))])
    rand_forest = RandomForestClassifier(n_estimators = 100, random_state = 42, n_jobs = -1, )
    xgboost = XGBClassifier(n_estimators = 100, random_state = 42, n_jobs = -1, eval_metric = "logloss")
    return {"dummy_model": dummy_model, "logistical_regression": log_reg_pipeline, "random_forest": rand_forest, "xgboost": xgboost}

# Trains a model, evaluates predictions against a custom probability threshold, and prints classification metrics and ROC-AUC
def train_and_evaluate(model:BaseEstimator, X_train, X_test, y_train, y_test, threshold):
    model.fit(X_train, y_train)
    # Extract predicted probabilities for the positive (malicious) class
    confidence_scores = model.predict_proba(X_test)[:, 1]
    confidence_predictions = np.where(confidence_scores >= threshold, 1, 0)
    print(classification_report(y_test, confidence_predictions, digits = 4))
    print(confusion_matrix(y_test, confidence_predictions))
    roc_auc = roc_auc_score(y_test, confidence_scores)
    print(roc_auc)
    return model, roc_auc

# Bundles the trained estimator with its exact feature column list so downstream inference apps can verify schema alignment
def save_artifacts(model:BaseEstimator, columns, folder:Path, model_name, model_types):
    try:
        folder.mkdir(parents = True, exist_ok = True)
        bundled_dict = {"model": model, "columns": columns}
        if (model_types == 'bloated'):
            joblib.dump(bundled_dict, folder / f"{model_name}_bloated.joblib")
        elif (model_types == 'experiment'):
            joblib.dump(bundled_dict, folder / f"{model_name}_experiment.joblib")
        elif (model_types == 'standard'):
            joblib.dump(bundled_dict, folder / f"{model_name}_standard.joblib")
        else:
            print('Invalid model Type')
            return
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e}", file = sys.stderr)


# Computes overall malice confidence and percentage risk breakdowns across three attack categories using DOM indicators
def profile_threat(features: pd.Series, confidence_score: float):
    confidence_pct = round(float(confidence_score) * 100, 2)
    
    # Count active indicators present in each threat category
    cred_hits = (features[credential_harvesting] > 0).sum()
    fin_hits = (features[financial_impersonation] > 0).sum()
    script_hits = (features[script_abuse] > 0).sum()
    
    malice_severity = {
        "Credential Harvesting": round((cred_hits / len(credential_harvesting)) * 100, 2),
        "Financial Impersonation": round((fin_hits / len(financial_impersonation)) * 100, 2),
        "Script/Frame Abuse": round((script_hits / len(script_abuse)) * 100, 2)
    }
    
    return confidence_pct, malice_severity

# Simplified confidence formatter for reduced-feature models where DOM threat profiling columns are excluded
def profile_threat_experiment(features: pd.Series, confidence_score: float):
    confidence_pct = round(float(confidence_score) * 100, 2)
    return confidence_pct

# Runs sample inference on the full 48-feature test set and displays verdicts alongside DOM threat severity breakdowns
def demonstrate_inference(model:BaseEstimator, X_test, y_test, threshold, n_samples = 5):
    x_test_rows = X_test.head(n_samples).reset_index(drop = True)
    y_test_rows = y_test.head(n_samples).reset_index(drop = True)
    confidence = model.predict_proba(x_test_rows)[:,1]
    pred_evaluation = np.where(confidence >= threshold, "MALICIOUS", "BENIGN")
    true_evaluation = np.where(y_test_rows == 1, "MALICIOUS", "BENIGN")
    for index, row in x_test_rows.iterrows():
        confidence_pct, malice_severity = profile_threat(row, confidence[index])   
        print(f"Ground Truth: {true_evaluation[index]} Predicted Verdict: {pred_evaluation[index]}")
        print(f"Malice Confidence: {confidence_pct}%")
        print(f"Possibility of Credential Harvesting: {malice_severity.get('Credential Harvesting')}")
        print(f"Possibility of Financial Impersonation: {malice_severity.get('Financial Impersonation')}")
        print(f"Possibility of Script/Frame Abuse: {malice_severity.get('Script/Frame Abuse')}")

# Runs sample inference on reduced-feature test sets (20-feature lexical and 22-feature standard models)
def demonstrate_inference_experiment(model:BaseEstimator, X_test, y_test, threshold, n_samples = 5):
    x_test_rows = X_test.head(n_samples).reset_index(drop = True)
    y_test_rows = y_test.head(n_samples).reset_index(drop = True)
    confidence = model.predict_proba(x_test_rows)[:,1]
    pred_evaluation = np.where(confidence >= threshold, "MALICIOUS", "BENIGN")
    true_evaluation = np.where(y_test_rows == 1, "MALICIOUS", "BENIGN")
    for index, row in x_test_rows.iterrows():
        confidence_pct = profile_threat_experiment(row, confidence[index])   
        print(f"Ground Truth: {true_evaluation[index]} Predicted Verdict: {pred_evaluation[index]}")
        print(f"Malice Confidence: {confidence_pct}%")

# Displays the top N most influential features for tree-based models (Random Forest and XGBoost)
def show_feature_importance(model:BaseEstimator, columns, top_n = 10):
    if(hasattr(model, "feature_importances_")):
        feature_importances = pd.Series(model.feature_importances_, index = columns).sort_values(ascending = False)
        print(feature_importances.head(top_n))

# Ablation experiment: trains and evaluates all models using only the 20 pure URL-string lexical features
def experiment_with_data(file_path:Path, threshold, out_dir):

    if file_path.is_file():
        dataset = pd.read_csv(file_path)
        # inverts the label column because it normally has 0 for phishing and 1 for legitamate so that scikit treats the phishing rows as the positives instead
        dataset["label"] = 1 - dataset["label"]
        # dataset.drop(non_features, inplace = True)
        target_col = dataset["label"]
        # Remove all 28 HTML/DOM and derived reference columns
        dataset = dataset.drop(non_lexical_features, errors = "ignore", axis = 1)
        X_train, X_test, y_train, y_test = split_dataset(dataset, target_col)
        models = build_models()
        roc_aucs = []
        for key, value in models.items():
            print(key + " is training")
            model, roc_auc = train_and_evaluate(value, X_train, X_test, y_train, y_test, threshold)
            demonstrate_inference_experiment(model, X_test, y_test, threshold, n_samples = 10)
            if (key == "xgboost" or key == "random_forest"):
                show_feature_importance(model, X_train.columns)
            save_artifacts(model, X_train.columns.tolist(), out_dir, key, 'experiment')
            roc_aucs.append(roc_auc)

        print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
    else:
        raise FileNotFoundError

# Standard production pipeline: trains and evaluates all models on the pruned 22-feature hybrid set (20 lexical + NoOfExternalRef + URLSimilarityIndex)
def final_unbloated_data(file_path:Path, threshold, out_dir):
    if file_path.is_file():
        dataset = pd.read_csv(file_path)
        # inverts the label column because it normally has 0 for phishing and 1 for legitamate so that scikit treats the phishing rows as the positives instead
        dataset["label"] = 1 - dataset["label"]
        # dataset.drop(non_features, inplace = True)
        target_col = dataset["label"]
        # Remove the 26 redundant DOM columns while retaining the top two structural predictors
        dataset = dataset.drop(non_standard_features, errors = "ignore", axis = 1)
        X_train, X_test, y_train, y_test = split_dataset(dataset, target_col)
        models = build_models()
        roc_aucs = []
        for key, value in models.items():
            print(key + " is training")
            model, roc_auc = train_and_evaluate(value, X_train, X_test, y_train, y_test, threshold)
            demonstrate_inference_experiment(model, X_test, y_test, threshold, n_samples = 10)
            if (key == "xgboost" or key == "random_forest"):
                show_feature_importance(model, X_train.columns)
            save_artifacts(model, X_train.columns.tolist(), out_dir, key, 'standard')
            roc_aucs.append(roc_auc)

        print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
    else:
        raise FileNotFoundError

# CLI entry point: orchestrates the 48-feature full pipeline, 20-feature lexical ablation, and 22-feature standard pipeline
def main():
    parser = argparse.ArgumentParser(description = "Trains a model with scikit from a dataset containing over 230,000 thousand websites to predict whether or not a website is a pishing or malicious website")
    parser.add_argument('--data', type = Path, help = "Path to the cleaned input CSV file", default = Path("cleaned_data.csv"))
    parser.add_argument('--out-dir', type = Path, default = Path('models/'), help = 'Directory where trained models and evaluation reports will be saved')
    parser.add_argument('--threshold', type = float, default = 0.5, help = "confidence cutoff to categorize url as malicious")

    args = parser.parse_args()

    # Stage 1: Full 48-feature ("bloated") training, evaluation, and threat-profiled inference
    try:
        dataset, target_col = load_and_prepare_data(args.data)
        X_train, X_test, y_train, y_test = split_dataset(dataset, target_col)
        models = build_models()
        roc_aucs = []
        for key, value in models.items():
            print(key + " is training")
            model, roc_auc = train_and_evaluate(value, X_train, X_test, y_train, y_test, args.threshold)
            demonstrate_inference(model, X_test, y_test, args.threshold, n_samples = 10)
            if (key == "xgboost" or key == "random_forest"):
                show_feature_importance(model, X_train.columns)
            save_artifacts(model, X_train.columns.tolist(), args.out_dir, key, 'bloated')
            roc_aucs.append(roc_auc)

        print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e}", file = sys.stderr)
        sys.exit(1)

    # Stage 2: 20-feature pure URL-lexical ablation experiment
    try:
        experiment_with_data(args.data, args.threshold, args.out_dir)
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e}", file = sys.stderr)
        sys.exit(1)

    # Stage 3: 22-feature pruned standard model training and artifact export
    try:
        final_unbloated_data(args.data, args.threshold, args.out_dir)
    except Exception as e:
        print(f"Error {e}", file = sys.stderr)
        sys.exit(1)



if __name__ == "__main__":
    main()