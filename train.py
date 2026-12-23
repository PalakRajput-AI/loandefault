# Trains the loan default model and saves it to best_model.pkl
# Run: python train.py
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Assumption: missing a defaulter is 5 times worse than a false alarm
COST_MISSED = 5
COST_FALSE_ALARM = 1


def load_data():
    """Remove repeated rows and impossible values. Empty values are kept."""
    df = pd.read_csv("credit_risk.csv").drop_duplicates()
    df = df[(df["person_age"] <= 100) & ~(df["person_emp_length"] > 50)]
    # Age is left out on purpose: a loan decision should not depend on it
    return df.drop(columns="person_age")


def total_cost(actual, probability, threshold):
    flagged = probability >= threshold
    missed = ((actual == 1) & ~flagged).sum()
    false_alarms = ((actual == 0) & flagged).sum()
    return int(missed * COST_MISSED + false_alarms * COST_FALSE_ALARM)


def build_models(text_cols, number_cols):
    one_hot = ("text", OneHotEncoder(handle_unknown="ignore"), text_cols)
    fill = SimpleImputer(strategy="median")

    return {
        "Logistic Regression": Pipeline([
            ("prepare", ColumnTransformer([
                one_hot,
                ("numbers", make_pipeline(fill, StandardScaler()), number_cols),
            ])),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "Random Forest": Pipeline([
            ("prepare", ColumnTransformer([one_hot, ("numbers", fill, number_cols)])),
            ("model", RandomForestClassifier(300, random_state=42, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("prepare", ColumnTransformer(
                [("text", OrdinalEncoder(), text_cols)], remainder="passthrough")),
            # Handles empty values by itself
            ("model", HistGradientBoostingClassifier(random_state=42)),
        ]),
    }


def main():
    df = load_data()
    X, y = df.drop(columns="loan_status"), df["loan_status"]
    number_cols = list(X.select_dtypes("number"))
    text_cols = [c for c in X if c not in number_cols]

    # 60% train, 20% validation, 20% test
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)

    print(f"{len(df)} loans, {y.mean():.0%} defaulted, {len(y_test)} in the test set\n")
    print(f"{'Model':<22}{'AUC':>7}{'Cut-off':>9}{'Recall':>8}{'Precision':>11}{'Cost':>7}")

    best = None
    for name, model in build_models(text_cols, number_cols).items():
        model.fit(X_train, y_train)

        # The cut-off and the winner are chosen on validation data only
        val_prob = model.predict_proba(X_val)[:, 1]
        cut_offs = np.arange(0.05, 0.95, 0.01)
        threshold = float(min(cut_offs, key=lambda t: total_cost(y_val, val_prob, t)))
        val_cost = total_cost(y_val, val_prob, threshold)

        # The test set is only used to report results
        prob = model.predict_proba(X_test)[:, 1]
        flagged = prob >= threshold
        print(f"{name:<22}{roc_auc_score(y_test, prob):>7.3f}{threshold:>9.2f}"
              f"{recall_score(y_test, flagged):>8.1%}"
              f"{precision_score(y_test, flagged):>11.1%}"
              f"{total_cost(y_test, prob, threshold):>7}")

        if best is None or val_cost < best["val_cost"]:
            best = {"name": name, "model": model, "threshold": threshold,
                    "val_cost": val_cost, "default_cost": total_cost(y_test, prob, 0.5)}

    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_score(best["model"], X, y, cv=folds, scoring="roc_auc")
    print(f"\nBest model: {best['name']}")
    print(f"Its test cost with the usual 0.50 cut-off: {best['default_cost']}")
    print(f"5-fold ROC-AUC: {scores.mean():.3f} (+/- {scores.std():.3f})")

    # Lowest and highest interest rate seen for each grade, used by the app
    rates = X.groupby("loan_grade")["loan_int_rate"].agg(["min", "max"])
    with open("best_model.pkl", "wb") as f:
        pickle.dump({
            "model": best["model"],
            "threshold": best["threshold"],
            "grade_rates": {g: (float(r["min"]), float(r["max"])) for g, r in rates.iterrows()},
        }, f)
    print("Saved best_model.pkl")


if __name__ == "__main__":
    main()