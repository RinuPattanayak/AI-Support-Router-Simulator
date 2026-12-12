import os
import pandas as pd

FILE_PATH = "routerbench_0shot.pkl"

if os.path.exists(FILE_PATH):
    df_rb = pd.read_pickle(FILE_PATH)
    print("COLUMNS:", df_rb.columns.tolist())
    print("\nSAMPLE ROWS:\n", df_rb.head(3))
    if "eval_name" in df_rb.columns:
        print("\nTASK TYPES:\n", df_rb["eval_name"].value_counts())
else:
    print(f"{FILE_PATH} not found — you can proceed directly to step2_generate_logs.py.")