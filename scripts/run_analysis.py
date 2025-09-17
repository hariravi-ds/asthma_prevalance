from src.cdc_asthma.data_io import load_and_clean
from src.cdc_asthma.features import build_feature_table
from src.cdc_asthma.models import multi_model_analysis, run_gpr
from src.cdc_asthma.config import data_path, outcome_col


def main():
    data, prevention_cols, behavior_cols = load_and_clean(data_path)
    tract_pv = build_feature_table(data)

    # Classical + ML models
    multi_model_analysis(tract_pv, prevention_cols, behavior_cols)

    # Gaussian Process
    run_gpr(tract_pv, prevention_cols, behavior_cols)


if __name__ == "__main__":
    main()
