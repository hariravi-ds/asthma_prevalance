# src/cdc_asthma/models.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, MinMaxScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error

import statsmodels.api as sm
from scipy.stats.mstats import winsorize
from scipy.stats import skew, probplot
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, RationalQuadratic, WhiteKernel, Matern

from .config import outcome_col, random_state


# -------------------------------------------------------------------
# Feature Selection
# -------------------------------------------------------------------
def feature_selection(clean_data, outcome_col, prevention_cols, behavior_cols, n=5):
    """
    Select top-n important features using RandomForestRegressor.

    Returns
    -------
    selected_features : list
        List of selected feature names
    """
    x_data = clean_data.loc[:, clean_data.columns.isin(
        prevention_cols + behavior_cols +
        ["TotalPopulation", "lat_sin", "lat_cos", "lon_sin", "lon_cos"]
    )]
    y_data = clean_data[outcome_col]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_data)

    rf = RandomForestRegressor(random_state=random_state, n_estimators=200)
    rf.fit(x_scaled, y_data)

    selector = SelectFromModel(
        rf, max_features=n, threshold=-np.inf, prefit=True
    )
    selected_features = x_data.columns[selector.get_support()]

    # Diagnostics plot
    importance_df = (
        pd.DataFrame({
            "Feature": x_data.columns,
            "Importance": rf.feature_importances_
        })
        .sort_values(by="Importance", ascending=False)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        x="Importance", y="Feature",
        data=importance_df[:n], palette="viridis"
    )
    plt.title("Top Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.show()

    return selected_features.tolist()


# -------------------------------------------------------------------
# Multi-Model Analysis
# -------------------------------------------------------------------
def multi_model_analysis(clean_data, prevention_cols, behavior_cols):
    """
    Run feature selection + train Linear, Ridge, and SVR models.
    Prints metrics and produces diagnostic plots.
    """
    print(f"Health Outcome to Analyze: {outcome_col}")

    # ---------------- Feature selection ----------------
    top_features = feature_selection(
        clean_data, outcome_col, prevention_cols, behavior_cols, n=15
    )
    print(f"Selected Features: {top_features}")

    # Add spatial & encoding features
    top_features = top_features + [
        "StateDesc_encoded", "lat_sin", "lat_cos", "lon_sin", "lon_cos"
    ]

    X = clean_data[top_features]
    y = clean_data[outcome_col]

    # ---------------- Target processing ----------------
    print(f"Skewness (raw): {skew(y):.4f}")
    sns.histplot(y, kde=True, color="blue")
    plt.title("CASTHMA Distribution (Raw)")
    plt.show()

    y_log = np.log1p(y)
    y_winsor = winsorize(y_log, limits=[0.02, 0.02])
    print(f"Skewness (winsorized log): {skew(y_winsor):.4f}")

    sns.histplot(y_winsor, kde=True, color="blue")
    plt.title("CASTHMA Distribution (Log + Winsorized)")
    plt.show()

    # ---------------- Train/Test split ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_winsor, train_size=0.8, random_state=random_state
    )

    # ---------------- Linear Regression ----------------
    reg_lm = LinearRegression().fit(X_train, y_train)
    y_pred = reg_lm.predict(X_test)

    print("\nLinear Regression:")
    print(f"Train R²: {reg_lm.score(X_train, y_train):.4f}")
    print(f"Test R²: {reg_lm.score(X_test, y_test):.4f}")
    print(f"MSE: {mean_squared_error(y_test, y_pred):.4f}")

    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.title("Residuals vs Predicted (Linear)")
    plt.show()

    sm.qqplot(residuals, line="s")
    plt.title("Q-Q Plot (Linear)")
    plt.show()

    # ---------------- Ridge Regression ----------------
    poly = PolynomialFeatures(
        degree=2, include_bias=False, interaction_only=True)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge())
    ])

    ridge_params = {"ridge__alpha": [0.1, 1, 10, 100, 1000]}
    ridge_cv = GridSearchCV(ridge_pipeline, ridge_params, cv=5, scoring="r2")
    ridge_cv.fit(X_train_poly, y_train)

    best_ridge = ridge_cv.best_estimator_
    y_pred_ridge = best_ridge.predict(X_test_poly)
    residuals_ridge = y_test - y_pred_ridge

    print("\nRidge Regression:")
    print(f"Best Alpha: {ridge_cv.best_params_['ridge__alpha']}")
    print(f"Train R²: {best_ridge.score(X_train_poly, y_train):.4f}")
    print(f"Test R²: {best_ridge.score(X_test_poly, y_test):.4f}")
    print(f"MSE: {mean_squared_error(y_test, y_pred_ridge):.4f}")
    print(f"Residuals Skewness: {skew(residuals_ridge):.4f}")

    plt.scatter(y_pred_ridge, residuals_ridge, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.title("Residuals vs Predicted (Ridge)")
    plt.show()

    sm.qqplot(residuals_ridge, line="s")
    plt.title("Q-Q Plot (Ridge)")
    plt.show()

    # ---------------- SVR ----------------
    svr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR())
    ])

    param_grid = {
        "svr__kernel": ["linear", "rbf"],
        "svr__C": [0.1, 1, 10, 50, 100],
        "svr__gamma": [0.01, "scale"],
        "svr__epsilon": [0.01]
    }

    grid_search = GridSearchCV(
        svr_pipeline, param_grid, cv=5, scoring="r2", verbose=1, n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    best_svr = grid_search.best_estimator_
    print("\nBest SVR Params:", grid_search.best_params_)

    y_pred_svr_log = best_svr.predict(X_test)
    y_pred_svr = np.expm1(y_pred_svr_log)
    y_test_orig = np.expm1(y_test)

    print("\nSVR Performance:")
    print(
        f"Train R²: {r2_score(np.expm1(y_train), np.expm1(best_svr.predict(X_train))):.4f}")
    print(f"Test R²: {r2_score(y_test_orig, y_pred_svr):.4f}")
    print(f"MSE: {mean_squared_error(y_test_orig, y_pred_svr):.4f}")

    residuals_svr = y_test_orig - y_pred_svr
    sns.histplot(residuals_svr, kde=True, color="green")
    plt.title("SVR Residuals Distribution")
    plt.show()

    plt.scatter(y_pred_svr, residuals_svr, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.title("Residuals vs Predicted (SVR)")
    plt.show()

    sm.qqplot(residuals_svr, line="s")
    plt.title("Q-Q Plot (SVR)")
    plt.show()


# -------------------------------------------------------------------
# Gaussian Process Regression
# -------------------------------------------------------------------
def run_gpr(tract_pv, prevention_cols, behavior_cols, n_features=15):
    """
    Run Gaussian Process Regression with randomized kernel search.
    """
    selected_features = feature_selection(
        tract_pv, outcome_col, prevention_cols, behavior_cols, n=n_features
    )
    spatial_features = ["lat_sin", "lat_cos", "lon_sin", "lon_cos"]
    features = list(set(selected_features + spatial_features))

    X = tract_pv[features]
    y = tract_pv[outcome_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    scaler_X = MinMaxScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = MinMaxScaler()
    y_train_scaled = scaler_y.fit_transform(
        y_train.values.reshape(-1, 1)).ravel()

    kernel_options = [
        1.0 * RBF(length_scale=np.random.uniform(0.1, 10)) +
        WhiteKernel(noise_level=np.random.uniform(0.001, 0.1)),

        1.0 * RationalQuadratic(
            length_scale=np.random.uniform(0.1, 10),
            alpha=np.random.uniform(0.1, 10)
        ) + WhiteKernel(noise_level=np.random.uniform(0.001, 0.1)),

        1.0 * Matern(length_scale=np.random.uniform(0.1, 10), nu=1.5) +
        WhiteKernel(noise_level=np.random.uniform(0.001, 0.1))
    ]

    param_grid = {"kernel": kernel_options}
    gpr = GaussianProcessRegressor(
        n_restarts_optimizer=5, random_state=random_state)

    random_search = RandomizedSearchCV(
        gpr, param_distributions=param_grid, n_iter=10, cv=5,
        scoring="r2", random_state=random_state, verbose=2, n_jobs=-1
    )
    random_search.fit(X_train_scaled, y_train_scaled)

    best_gpr = random_search.best_estimator_
    print("\nBest Kernel Found:", random_search.best_params_["kernel"])

    y_pred_scaled, y_std_scaled = best_gpr.predict(
        X_test_scaled, return_std=True)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print("\nGaussian Process Regression Results:")
    print(f"Test R²: {r2:.4f}")
    print(f"Test MSE: {mse:.4f}")

    residuals = y_test - y_pred
    probplot(residuals, dist="norm", plot=plt)
    plt.title("Q-Q Plot (GPR Residuals)")
    plt.show()

    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.title("Residuals vs Predicted (GPR)")
    plt.show()
