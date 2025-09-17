from scipy.stats import f_oneway, pearsonr
import shap
from sklearn.inspection import PartialDependenceDisplay
import matplotlib.pyplot as plt


def run_correlation_tests(data, features, outcome_col):
    results = {}
    for f in features:
        corr, pval = pearsonr(data[f], data[outcome_col])
        results[f] = (corr, pval)
    return results


def run_anova(data, feature, outcome_col):
    data['quartile'] = pd.qcut(data[feature], 4, labels=False)
    groups = [g[outcome_col].values for _, g in data.groupby('quartile')]
    return f_oneway(*groups)
