from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error
import pandas as pd


def spatial_cross_validation(tract_pv, features, outcome_col, alpha=10):
    unique_states = tract_pv['LocationName'].unique()
    results = []

    for state in unique_states:
        train_data = tract_pv[tract_pv['LocationName'] != state]
        test_data = tract_pv[tract_pv['LocationName'] == state]

        X_train, y_train = train_data[features], train_data[outcome_col]
        X_test, y_test = test_data[features], test_data[outcome_col]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = Ridge(alpha=alpha).fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        results.append((state, r2_score(y_test, y_pred),
                       mean_squared_error(y_test, y_pred)))

    return pd.DataFrame(results, columns=['State', 'R2', 'MSE'])
