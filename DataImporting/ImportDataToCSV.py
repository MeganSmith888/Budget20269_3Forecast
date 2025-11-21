import os
import glob
import pandas as pd
from datetime import datetime
# from openpyxl import load_workbook

#  Define Project Paths
cwd = os.getcwd()
metrics_path     = os.path.join(cwd, 'DataImporting', 'MetricsLists', 'MetricsList.csv')
input_path       = os.path.join(cwd, 'Data', 'Inputs')
clean_csv_path   = os.path.join(cwd, 'Data', 'CleanCSV')
parquet_path     = os.path.join(cwd, 'Data', 'Parquet')
output_directory = "Outputs"
forecast_dir = os.path.join(output_directory, "AllForecasts")
perf_dir = os.path.join(output_directory, "PerformanceMetrics")
log_dir = "logs/data_adjustments"

#  Ensure required directories exist
os.makedirs(parquet_path, exist_ok=True)
os.makedirs(clean_csv_path, exist_ok=True)

#  Load Metrics List
df_metrics   = pd.read_csv(metrics_path, header=0)
metric_list  = df_metrics['Metric'].tolist()
print(metric_list)

for filename in os.listdir(input_path):
    if not filename.lower().endswith('.csv'):
        continue

    print(f"Processing file: {filename}")
    file_path = os.path.join(input_path, filename)

    # Read the full CSV once (outside the metric loop)
    df_raw = pd.read_csv(
        file_path,
        header=0,
        quotechar='"',
        parse_dates=['Observation_Month'],
        date_format="%d%b%Y"
    )
    df_raw
    for metric in metric_list:
        if metric not in df_raw.columns:
            print(f"  → Skipping missing metric: {metric}")
            continue

        print(f"  → Extracting metric: {metric}")

        # Rename relevant columns and extract required slice
        df = df_raw.rename(columns={
            metric: 'Metric',
            'Booked_Period': 'Dimension',
            'Observation_Month': 'Period'
        })[['Period', 'Dimension', 'Metric']]
        df
        df['Period'] = pd.to_datetime(df['Period'], errors='coerce')
        # Format and sort
        df['Period'] = df['Period'].dt.strftime('%d-%b-%y')
        df
        df = df.sort_values(by=['Dimension', 'Period'])
        df['Metric'] = df['Metric'].astype(str).str.replace(",", "").astype(float)

        if metric in ['BTAwayPerLMBalance', 'BTAwayPerPMBalancePerSD', 'PaylessBTAwayPerPMBalancePerSD', 'PaylessBTAwayPerLMBalancePerSD']:
            df['Metric'] = -df['Metric']



        # Save output to clean CSV directory
        output_path = os.path.join(clean_csv_path, f"{metric}.csv")
        df.to_csv(output_path, index=False)

        print(f"Saved: {output_path}")


#  Locate all CSV files in the clean CSV directory
csv_files = glob.glob(os.path.join(clean_csv_path, '*.csv'))

print(f" Found {len(csv_files)} CSV file(s):")
for csv_file in csv_files:
    print(f"  • {csv_file}")

#  Convert each CSV to Parquet
for csv_file in csv_files:
    print(f"\n Converting: {os.path.basename(csv_file)}")

    # Read CSV
    df = pd.read_csv(csv_file)
    print(f"Data types:\n{df.dtypes}")

    # Build output path
    base_name = os.path.splitext(os.path.basename(csv_file))[0]
    parquet_file = os.path.join(parquet_path, f"{base_name}.parquet")

    # Write Parquet
    df.to_parquet(parquet_file, engine='pyarrow')
    print(f"    Saved as: {parquet_file}")

print("\n All files converted successfully.")
