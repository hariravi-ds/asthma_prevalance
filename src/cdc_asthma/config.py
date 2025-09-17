import os


random_state = 42
# Target column
outcome_col = "CASTHMA"

# Path to dataset -- relative to project root
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
data_path = os.path.join(base_dir, "data", "CDC.csv")
