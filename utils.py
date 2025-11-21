# utils.py
import sys
import warnings
import numpy as np
import pandas as pd
import glob
import os

def check_python_version(min_version=(3, 11)):
    if sys.version_info < min_version:
        raise EnvironmentError(
            f"This application requires Python {min_version[0]}.{min_version[1]} or higher. "
            f"You are using Python {sys.version_info.major}.{sys.version_info.minor}."
        )
check_python_version(min_version=(3, 11))
def check_numpy_version(required_version="1.24.3"):
    if np.__version__ != required_version:
        raise EnvironmentError(
            f"This application requires numpy=={required_version}. You are using numpy=={np.__version__}."
        )
#check_numpy_version(required_version="1.24.3")
def monkey_patch_sklearn():
    """
    Some versions of scikit-learn changed 'force_all_finite' to 'ensure_all_finite'.
    This patch handles the rename so older code won't fail with new scikit-learn.
    """
    try:
        from sklearn.utils import validation
        original_check_array = validation.check_array
        def patched_check_array(*args, **kwargs):
            if 'force_all_finite' in kwargs:
                kwargs['ensure_all_finite'] = kwargs.pop('force_all_finite')
            return original_check_array(*args, **kwargs)
        validation.check_array = patched_check_array
    except Exception as e:
        warnings.warn(f"Could not patch sklearn: {e}")

def format_date_for_display(df, date_col='Period'):
    """
    Ensures that the 'Period' column is parsed to datetime and then
    reformatted as a string in 'YYYY-MM-DD' format for display.
    """
    df_disp = df.copy()
    if date_col in df_disp.columns:
        df_disp[date_col] = pd.to_datetime(df_disp[date_col], format='%d-%b-%y', errors='coerce')
        df_disp[date_col] = df_disp[date_col].dt.strftime('%Y-%m-%d')
    return df_disp



def load_all_parquet_files(directory_path):
    """
    Reads all .parquet files in directory_path into a dict {base_name: DataFrame}.
    We assume each file has columns: Period, Dimension, Metric, etc.
    We parse 'Period' from e.g. '01-Jan-16' => datetime via format='%d-%b-%y'.
    """
    all_parquets = {}
    for f in os.listdir(directory_path):
        if f.endswith(".parquet"):
            base_name = os.path.splitext(f)[0]

            full_path = os.path.join(directory_path, f)


            df = pd.read_parquet(full_path)
            df.head()
            df = df[~df.Dimension.isin(['2024', '2025'])]
            # Force parse Period – if some rows are invalid, they become NaT
            df["Period"] = pd.to_datetime(df["Period"], format="%d-%b-%y", errors="coerce")
            all_parquets[base_name] = df
    return all_parquets


            
def prepare_series_dateindex(df, vintage, metric_col="Metric", period_col="Period"):
    """
    Given a dataframe and a vintage selection, return a sorted, numeric Series.
    Converts the period column to datetime, sorts by date, drops missing values, 
    and converts the metric column to numeric.
    """
    sub_df = df[df["Dimension"] == vintage].copy()
    sub_df[period_col] = pd.to_datetime(sub_df[period_col], errors="coerce")
    sub_df = sub_df.sort_values(period_col)
    series = sub_df.set_index(period_col)[metric_col].dropna()
    series = series.astype(str).str.replace(',', '', regex=False)
    series = pd.to_numeric(series, errors="coerce")
    return series

def prepare_df_standardindex(df, vintage, metric_col="Metric", period_col="Period"):
    """
    Given a dataframe and a vintage selection, return a sorted dataframe by date.
    Converts the period column to datetime, sorts by date, drops missing values, 
    and converts the metric column to numeric.
    """
    sub_df = df[df["Dimension"] == vintage].copy()
    sub_df[period_col] = pd.to_datetime(sub_df[period_col], errors="coerce")
    sub_df = sub_df.sort_values(period_col)
    sub_df[metric_col] = sub_df[metric_col].astype(str).str.replace(',', '', regex=False)
    sub_df[metric_col] = pd.to_numeric(sub_df[metric_col], errors="coerce")
    return sub_df

def apply_clipping(df_forecast, last_val, min_pct, max_pct):
    """
    Clips the forecast DataFrame so that the forecast Metric and confidence interval bounds
    are within a lower and upper cap determined by the last observed value.
    
    lower_cap = last_val * (1 + min_pct/100)
    upper_cap = last_val * (1 + max_pct/100)
    """
    lower_cap = last_val * (1 + min_pct / 100)
    upper_cap = last_val * (1 + max_pct / 100)
    df_forecast["Metric"] = df_forecast["Metric"].clip(lower=lower_cap, upper=upper_cap)
    if "CI_lower" in df_forecast.columns:
        df_forecast["CI_lower"] = df_forecast["CI_lower"].clip(lower=lower_cap, upper=upper_cap)
    if "CI_upper" in df_forecast.columns:
        df_forecast["CI_upper"] = df_forecast["CI_upper"].clip(lower=lower_cap, upper=upper_cap)
    return df_forecast



    # Step 2: Define aggregation function
def aggregate_book(dim_list,selected_metric,finalforecast_dir,weighting_var, aggmethod,all_parquets):
    
    combined_df = pd.DataFrame(columns=["Period", "Metric", "CI_lower", "CI_upper"])
    for dim in dim_list:
        forecast_path = os.path.join(finalforecast_dir, f"{selected_metric}_{dim}_Final.parquet")



        if not os.path.exists(forecast_path):
            print(f"Forecast file not found for dimension: {dim}")

            continue

        df = pd.read_parquet(forecast_path)[["Period", "Metric", "CI_lower", "CI_upper"]]
        
        df_loaded_global = all_parquets.get(selected_metric)
        actual = df_loaded_global[df_loaded_global["Dimension"] == dim][["Period", "Metric"]].copy()
        df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
        df = df.sort_values("Period")

        # Merge on Period using outer join
        df = pd.merge(actual, df, on="Period", how="outer", suffixes=("_actual", ""))

        # Prefer Metric from df over actual
        df["Metric"] = df["Metric"].combine_first(df["Metric_actual"])

        # Drop the backup column
        df.drop(columns=["Metric_actual"], inplace=True)

        
        # If weighting is required, load and merge
        if weighting_var != "None":
            weighting_path = os.path.join(finalforecast_dir, f"{weighting_var}_{dim}_Final.parquet")

            if not os.path.exists(weighting_path):

                df["Weight"] = 1
            else:
                df_weighting = pd.read_parquet(weighting_path)[["Period", "Metric"]].rename(columns={"Metric": "Weight"})
                
                df_loaded_global = all_parquets.get(weighting_var)
                # Prepare actualweight
                actualweight = df_loaded_global[df_loaded_global["Dimension"] == dim][["Period", "Metric"]].copy()
                actualweight = actualweight.rename(columns={"Metric": "Weight"})
                df = pd.merge(df, df_weighting, on="Period", how="left")

                # Merge actualweight to fill missing weights
                df = pd.merge(df, actualweight, on="Period", how="left", suffixes=("", "_actual"))

                # Fill missing weights from actualweight
                df["Weight"] = df["Weight"].combine_first(df["Weight_actual"])

                # Drop the backup column
                df.drop(columns=["Weight_actual"], inplace=True)
         
        else:
            df["Weight"] = 1
        

        combined_df = pd.concat([combined_df, df], ignore_index=True)
    
  
    if   aggmethod == 'sum':
        aggregated_df = combined_df.groupby("Period", as_index=False).sum()
    else:
        aggregated_df = combined_df.groupby("Period").agg({
            "Metric": lambda x: np.average(x, weights=combined_df.loc[x.index, "Weight"]),
            "CI_lower": lambda x: np.average(x, weights=combined_df.loc[x.index, "Weight"]),
            "CI_upper": lambda x: np.average(x, weights=combined_df.loc[x.index, "Weight"]),
            "Weight": "sum"  # Optional: keep total weight for reference
        }).reset_index()

    return aggregated_df


def aggregate_book_actuals(dim_list, df_loaded_global, weighting_var, aggmethod, all_parquets):
    combined_df = pd.DataFrame(columns=["Period", "Metric", "Weight"])

    for dim in dim_list:
        df = df_loaded_global[df_loaded_global["Dimension"] == dim][["Period", "Metric"]].copy()
        df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
        df = df.sort_values("Period")

        if weighting_var != "None":
            dft = all_parquets.get(weighting_var)
            if dft is not None:
                alldf = dft.copy()
                df_weighting = alldf[alldf["Dimension"] == dim][["Period", "Metric"]].rename(columns={"Metric": "Weight"})
                df = pd.merge(df, df_weighting, on="Period", how="left")
            else:
                # print(f"Weighting data not found for: {weighting_var}")
                df["Weight"] = 1.0
        else:
            df["Weight"] = 1.0

        combined_df = pd.concat([combined_df, df], ignore_index=True)
        combined_df = combined_df[~combined_df['Metric'].isnull()]


    if aggmethod == 'sum':
        aggregated_df = combined_df.groupby("Period", as_index=False).sum()
    else:
        aggregated_df = combined_df.groupby("Period").agg({
            "Metric": lambda x: np.average(x, weights=combined_df.loc[x.index, "Weight"]),
            "Weight": "sum"
        }).reset_index()

    return aggregated_df


def aggregate_prev_forecasts(dim_list,selected_metric,readin_fc_path,weighting_var, aggmethod):
        
    combined_df = pd.DataFrame(columns=["Period", "Metric", "Weight", "Vintage"])
    valid_dims = 0  # Counter to track how many dimensions were successfully processed

    for dim in dim_list:
        forecast_path = os.path.join(readin_fc_path, f"{selected_metric}_{dim}_Final.parquet")

        if not os.path.exists(forecast_path):
            print(f"Forecast file not found for dimension: {dim} — {forecast_path}")
            continue  # Skip this dimension and continue with the next

        df = pd.read_parquet(forecast_path)[["Period", "Metric"]]
        df['Vintage'] = dim
        df['Period'] = pd.to_datetime(df['Period'], errors="coerce")

        # If weighting is required, load and merge
        if weighting_var != "None":
            weighting_path = os.path.join(readin_fc_path, f"{weighting_var}_{dim}_Final.parquet")

            if os.path.exists(weighting_path):
                df_weighting = pd.read_parquet(weighting_path)[["Period", "Metric"]]
                df_weighting['Vintage'] = dim
                df_weighting['Period'] = pd.to_datetime(df_weighting['Period'], errors="coerce")
                df_weighting = df_weighting[["Period", "Metric"]].rename(columns={"Metric": "Weight"})
                df = pd.merge(df, df_weighting, on="Period", how="left")
            else:
                print(f"Weighting file not found for dimension: {dim} — {weighting_path}")
                df["Weight"] = 1
        else:
            df["Weight"] = 1

        combined_df = pd.concat([combined_df, df], ignore_index=True)
        valid_dims += 1  # Increment counter for successful dimension

    # If no valid dimensions were found, return empty DataFrame
    if valid_dims == 0:
        return pd.DataFrame(columns=["Period", "Metric", "Weight", "Vintage"])

    # Aggregate results
    if aggmethod == 'sum':
        aggregated_df = combined_df.groupby("Period", as_index=False)[["Metric", "Weight"]].sum()
    else:
        aggregated_df = combined_df.groupby("Period").agg({
            "Metric": lambda x: np.average(x, weights=combined_df.loc[x.index, "Weight"]),
            "Weight": "sum"
        }).reset_index()

    return aggregated_df


def compute_spend_days(df,selected_metric='Name',spend_days=False,weighting_var='None',date = 'Period',datatype = 'Actuals', book = 'Backbook'):
#ADD SPEND Days
    if df is None or df.empty:
        print("compute_spend_days received None or empty DataFrame")
        return df   # return early instead of trying to assign
    if spend_days:
        spend_counts = []

        for dt in df[date]:
            # Generate all days in the month
            days_in_month = pd.date_range(start=dt, periods=1, freq="MS") + pd.offsets.MonthEnd(0)
            all_days = pd.date_range(start=dt, end=days_in_month[0], freq="D")

            # Map weekdays to spend day values
            weekday_spend = pd.Series(all_days.weekday).map(
                lambda d: 3 if d == 0 else 1 if d in [1, 2, 3, 4] else 0
            )
            spend_counts.append(weekday_spend.sum())

        # Add to DataFrame
        df["spend_days"] = spend_counts
    else:
        df["spend_days"] = 1


    # Multiply metrics by spend_days
    for col in ["Metric", "CI_lower", "CI_upper"]:
        if col in df.columns:
            df[f"{col}_month"] = df[col] * df["spend_days"]

    
    # Apply weighting if specified
    if weighting_var != 'None':
        print(f"@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@{weighting_var}")
        for col in ["Metric", "CI_lower", "CI_upper"]:
            month_col = f"{col}_month"
            if month_col in df.columns:
                df[f"{col}_month_total"] = df[month_col] * df['Weight']
    else:
        for col in ["Metric", "CI_lower", "CI_upper"]:
            month_col = f"{col}_month"
            if month_col in df.columns:
                df[f"{col}_month_total"] = df[month_col]
            
    df['datatype'] = datatype
    df['book'] = book
    df['MetricName'] = selected_metric



    return df
def compute_var_names(selected_metric,weighting_var):
        # Extract base name by removing everything from 'Per' onward
    metric_base_name = selected_metric.split('Per')[0].strip()

    # Count how many times 'Per' appears
    per_count = selected_metric.count('Per')

    # Apply conditional logic
    if 'PerSD' in selected_metric and per_count >= 2:
        metric_raw_name = f"{metric_base_name} Per {weighting_var} Per Spend Day"
        metric_month_name = f"{metric_base_name} Per {weighting_var}"
        metric_total_name = f"Total {metric_base_name}"

    elif 'Per' in selected_metric:
        metric_raw_name = f"{metric_base_name} Per {weighting_var}"
        metric_month_name = f"{metric_base_name} Per {weighting_var}"
        metric_total_name = f"Total {metric_base_name}"

    else:
        metric_raw_name = f"Total {metric_base_name}"
        metric_month_name = f"Total {metric_base_name}"
        metric_total_name = f"Total {metric_base_name}"


    return metric_raw_name,metric_month_name,metric_total_name