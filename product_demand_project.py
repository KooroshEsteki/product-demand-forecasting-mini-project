import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import r2_score, mean_squared_error


# 
# STEP 1 + STEP 2: Reading the Dataset
# 

DATA_PATH = "Historical Product Demand.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values per column:")
print(df.isna().sum())


# Drop missing values if any exist
df = df.dropna()

print("\nShape after dropping missing values:")
print(df.shape)


# 
# STEP 3: Feature Selection
# Target variable: Order_Demand
# Use useful features and create date-based features.
# 

target = "Order_Demand"

# Clean Order_Demand column
# Some values may contain commas or parentheses.
# Example: "(100)" becomes -100.
df[target] = df[target].astype(str).str.strip()
df[target] = df[target].str.replace(",", "", regex=False)

negative_mask = df[target].str.startswith("(") & df[target].str.endswith(")")
df[target] = df[target].str.replace("(", "", regex=False)
df[target] = df[target].str.replace(")", "", regex=False)

df[target] = pd.to_numeric(df[target], errors="coerce")
df.loc[negative_mask, target] = -df.loc[negative_mask, target]

# Product demand should be non-negative for this mini project
df = df[df[target] >= 0]

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Drop rows where date conversion failed
df = df.dropna()

# Extract useful date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

# Choose features
# We do not use the raw Date column directly.
features = [
    "Product_Code",
    "Warehouse",
    "Product_Category",
    "Year",
    "Month",
    "DayOfWeek",
    "WeekOfYear"
]

X = df[features]
y = df[target]

print("\nSelected features:")
print(features)

print("\nTarget column:")
print(target)

print("\nFeature matrix shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)


# 
# To make the project run faster
# The dataset is large, and SVR can be slow.
# We use a random sample for training.
# 

sample_size = 30000

if len(df) > sample_size:
    sampled_df = df.sample(n=sample_size, random_state=42)
    X = sampled_df[features]
    y = sampled_df[target]
    print(f"\nUsing a sample of {sample_size} rows for faster training.")
else:
    print("\nUsing the full dataset.")


# 
# STEP 4: Preprocessing
# Scaling numeric features
# Encoding categorical features
# Dealing with NaN values
# 

numeric_features = [
    "Year",
    "Month",
    "DayOfWeek",
    "WeekOfYear"
]

categorical_features = [
    "Product_Code",
    "Warehouse",
    "Product_Category"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


#
# STEP 5: Splitting the Data
# 80% training set
# 10% validation set
# 10% test set
# 

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)

print("\nTraining set:")
print(X_train.shape, y_train.shape)

print("\nValidation set:")
print(X_val.shape, y_val.shape)

print("\nTest set:")
print(X_test.shape, y_test.shape)


# 
# Helper function for model evaluation
# 

def evaluate_regression_model(model_name, model, X_train, X_val, X_test, y_train, y_val, y_test):
    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    val_r2 = r2_score(y_val, y_val_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    val_mse = mean_squared_error(y_val, y_val_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)

    print("\n====================================================")
    print(model_name)
    print("====================================================")

    print("Validation R-squared:")
    print(round(val_r2, 4))

    print("Test R-squared:")
    print(round(test_r2, 4))

    print("Validation MSE:")
    print(round(val_mse, 4))

    print("Test MSE:")
    print(round(test_mse, 4))

    return {
        "model": model_name,
        "validation_r2": val_r2,
        "test_r2": test_r2,
        "validation_mse": val_mse,
        "test_mse": test_mse
    }


# 
# STEP 6: Training Tree-Based Regressors and SVR
# Decision Tree Regression
# Try different criteria and validate performance
# Regression metric: R-squared
# 
results = []

criteria = [
    "squared_error",
    "friedman_mse",
    "poisson"
]

decision_tree_results = []

for criterion in criteria:
    base_tree_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", DecisionTreeRegressor(
                criterion=criterion,
                max_depth=20,
                random_state=42
            ))
        ]
    )

    tree_model = TransformedTargetRegressor(
        regressor=base_tree_model,
        func=np.log1p,
        inverse_func=np.expm1
    )

    tree_model.fit(X_train, y_train)

    y_val_pred = tree_model.predict(X_val)

    val_r2 = r2_score(y_val, y_val_pred)

    decision_tree_results.append({
        "criterion": criterion,
        "validation_r2": val_r2
    })

    print(f"Criterion = {criterion:15s} | Validation R-squared = {val_r2:.4f}")


decision_tree_results_df = pd.DataFrame(decision_tree_results)

print("\nDecision Tree validation results:")
print(decision_tree_results_df)

best_tree_row = decision_tree_results_df.loc[
    decision_tree_results_df["validation_r2"].idxmax()
]

best_criterion = best_tree_row["criterion"]

print("\nBest Decision Tree criterion:")
print(best_criterion)


# Final Decision Tree model using best criterion

final_tree_base = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", DecisionTreeRegressor(
            criterion=best_criterion,
            max_depth=20,
            random_state=42
        ))
    ]
)

final_tree_model = TransformedTargetRegressor(
    regressor=final_tree_base,
    func=np.log1p,
    inverse_func=np.expm1
)

results.append(
    evaluate_regression_model(
        "Decision Tree Regressor",
        final_tree_model,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )
)


# 
# SVR Model
# 

svr_base = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", SVR(
            kernel="rbf",
            C=10,
            epsilon=0.1
        ))
    ]
)

svr_model = TransformedTargetRegressor(
    regressor=svr_base,
    func=np.log1p,
    inverse_func=np.expm1
)

results.append(
    evaluate_regression_model(
        "Support Vector Regressor",
        svr_model,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )
)


# 
# STEP 7: Challenge Yourself
# Another regression model: Random Forest Regressor
# 

rf_base = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

rf_model = TransformedTargetRegressor(
    regressor=rf_base,
    func=np.log1p,
    inverse_func=np.expm1
)

results.append(
    evaluate_regression_model(
        "Random Forest Regressor",
        rf_model,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )
)


# 
# Final comparison
# 

results_df = pd.DataFrame(results)

print("\n====================================================")
print("Final Model Comparison")
print("====================================================")

print(results_df.sort_values(by="test_r2", ascending=False))

best_model = results_df.loc[results_df["test_r2"].idxmax()]

print("\nBest model based on test R-squared:")
print(best_model)

print("\nComment:")
print(
    "The Decision Tree Regressor was tested with different criteria, and the best "
    "criterion was selected using validation R-squared. The SVR model was also "
    "trained and evaluated on the same data. Random Forest was added as an optional "
    "challenge model. The model with the highest test R-squared performs best."
)
