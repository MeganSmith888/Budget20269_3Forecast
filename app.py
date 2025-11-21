# Standard library
import os
import sys
import time
import io
import json
import re
import glob
# forecast.py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from prophet import Prophet
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt
from prophet.plot import plot_plotly, add_changepoints_to_plot,plot_components_plotly
from prophet.utilities import regressor_coefficients
import logging
from datetime import datetime, timezone
import hashlib
# Third-party packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import datetime
import json
import matplotlib
from pathlib import Path
# Internal modules
from utils import (
    check_python_version,
    monkey_patch_sklearn,
    format_date_for_display,
    prepare_series_dateindex,
    prepare_df_standardindex,
    apply_clipping,
    load_all_parquet_files,
    aggregate_book_actuals,
    aggregate_book,
    aggregate_prev_forecasts,
    compute_spend_days,
    compute_var_names
)
from utils_setup import(
    get_selected_folders,
    get_selected_metrics,
    delete_files_by_metric,
    delete_forecast_files,
    clean_json_forecasts
)

from forecast import run_all_forecasts_unified
from plots import (
    plot_forecast_vs_actuals,
    plot_observed_series,
    
    decompose_time_series,
    plot_acf_pacf,
    plot_multiple_forecasts,
    plot_metric_by_axis,
    plot_trend_by_axis,
    plot_interactive_metric_vs_regressor,
    plot_multi_forecasts,
    plot_evalprod_forecasts,
    plot_vintage_act_forecasts,
    build_oct2025_table
    
)




############################
# Session State Initialization
############################
# if "forecast_results" not in st.session_state:
#     st.session_state.forecast_results = {}  # keys: evaluation_forecasts, production_forecasts
# if "forecast_choice" not in st.session_state:
#     st.session_state.forecast_choice = "Naive_Forecast"
if "selected_file" not in st.session_state:
    st.session_state.selected_file = None
if "selected_vintage" not in st.session_state:
    st.session_state.selected_vintage = None

# Forecasting methods available (DeepAR, N-BEATS, TFT removed)
all_methods = [
      "Naive_Forecast",
    "SES_Forecast", "Holt_Forecast", "Holt-Winters_Forecast","ARIMA_Forecast","Prophet_Forecast",
    # "Monte Carlo Forecast",
    "NeuralProphet_Forecast","MOBShape_Forecast"
]

metric_config = {
    'ActiveAccounts': {'weighting': 'None', 'SpendDays': False, 'aggmethod' : 'sum'},
    'SpendPerActivePerSD': {'weighting': 'ActiveAccounts', 'SpendDays': True,'aggmethod' : 'avg'},
    'CashPerActivePerSD': {'weighting': 'ActiveAccounts', 'SpendDays': True,'aggmethod' :'avg'},
    'TransferPerActivePerSD': {'weighting': 'ActiveAccounts', 'SpendDays': True,'aggmethod' : 'avg'},
    'LatesPerActive': {'weighting': 'ActiveAccounts', 'SpendDays': False,'aggmethod' : 'avg'},
    'OverlimitsPerActive': {'weighting': 'ActiveAccounts', 'SpendDays': False,'aggmethod' : 'avg'},
    'VolClosedAccounts_adj': {'weighting': 'None', 'SpendDays': False,'aggmethod' : 'sum'},

    'OpenBalancePM': {'weighting': 'None', 'SpendDays': False,'aggmethod' : 'sum'},
    'PaylessBTAwayPerPMBalancePerSD': {'weighting': 'OpenBalancePM', 'SpendDays': True,'aggmethod' : 'avg'},
    'BTAwayPerPMBalancePerSD': {'weighting': 'OpenBalancePM', 'SpendDays': True,'aggmethod' : 'avg'},

}
prev_forecast = "8+4"
current_forecast = "9+3"
# Define book categories based on dimension labels
backbook_dims = ["2009AndPrior", "2010-2012", "2013", "2014", "2015", "2016", "2017","All"]
middlebook_dims = ["2018", "2019", "2020", "2021", "2022", "2023"]
frontbook_dims = ["2024", "2025"]
totalexcfront_dims = ["2009AndPrior", "2010-2012", "2013", "2014", "2015", "2016", "2017","2018", "2019", "2020", "2021", "2022", "2023","All"]

############################
# Checks
############################
check_python_version((3, 11))
monkey_patch_sklearn()



############################
# Configure Streamlit
############################
st.set_page_config(layout="wide", page_title="Forecasting Application")

#Formatting for charts - borders only

st.markdown("""
    <style>
    div[data-testid="stPlotlyChart"] {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #2c2b75;
    }
    </style>
    """, unsafe_allow_html=True)

import os

# Base directories
output_directory = "Outputs"
event_folder = "Data/Holidays_regressors"
input_data_dir = "Data/Parquet"

# Subdirectories within Outputs
forecast_dir = os.path.join(output_directory, "ProdForecasts")
eval_dir = os.path.join(output_directory, "EvalForecasts")
perf_dir = os.path.join(output_directory, "PerformanceMetrics")
finalforecast_dir = os.path.join(output_directory, "FinalForecasts")
finalevalforecast_dir = os.path.join(output_directory, "FinalEvalForecasts")
figure_dir = os.path.join(output_directory, "Figures")
MOBShape_dir = os.path.join(output_directory, "MOBShape")
previous_fc_dir = os.path.join(output_directory, "Previous_Forecasts")

# Create all necessary directories
os.makedirs(output_directory, exist_ok=True)
os.makedirs(input_data_dir, exist_ok=True)
for path in [    forecast_dir,    eval_dir,    perf_dir,    finalforecast_dir,    finalevalforecast_dir,    figure_dir,    MOBShape_dir,]:
    os.makedirs(path, exist_ok=True)

############################
# Load All Parquet Files
############################

all_parquets = load_all_parquet_files(input_data_dir)
sorted_file_names = sorted(all_parquets.keys())


############################
# Main Tabs
############################

tab_setup, tab_allvintages,  tab_corr, tab_automatedrun, tab_final, tab_viewadjust, tabAGG,tabTrack = st.tabs(["Setup", "Actuals - all Dimensions",
                                                                                                                           
                                                                                                                          "External Regressors" ,
                                                                                                                          "Run Automated Forecasts",
                                                                                                                          "Select Default Best Forecast",
                                                                                                                          "View all Forecasts and Adjust",
                                                                                                                          "Aggregate", "Track"
                                                                                                                          ])



############################
# Sidebar
############################
with st.sidebar:
    st.sidebar.image("Images/VBG_Logo_New.png")
    st.sidebar.title("Credit Cards")
    st.sidebar.header("Vintage Forecasting")
    
    if "selected_file" not in st.session_state or st.session_state.selected_file is None:
        st.session_state.selected_file = sorted_file_names[0]
    selected_file_name = st.selectbox("Select a Metric:",options=sorted_file_names,index=sorted_file_names.index(st.session_state.selected_file)    )
    st.session_state.selected_file = selected_file_name

    # Load Actuals data for specified metric and dimensions
    df_loaded_global = all_parquets[st.session_state.selected_file ].copy()
    

    selectedVintage = st.selectbox("Select a Vintage:", sorted(df_loaded_global["Dimension"].dropna().unique()))
    st.session_state.selected_vintage = selectedVintage


    series_metric_dim_global = prepare_series_dateindex(df_loaded_global,st.session_state.selected_vintage).copy()
    df_metric_dim_global = prepare_df_standardindex(df_loaded_global,st.session_state.selected_vintage).copy()

    ###############################
    ########## Forecasting Options" )
    ###############################
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.sidebar.header("Forecast Options")
    
    forecast_options = {

        "forecast_periods": st.slider("Forecast periods (months):", 1, 65, 64, 1, key="slider_forecast_periods"),
        "ci_interval": st.number_input("Confidence Interval:", value=0.8, step=0.01, format="%.2f", key="ci"),
        "ci_multiplier": st.number_input("Confidence Interval Multiplier (90% by default):", value=1.00, step=0.01, format="%.2f", key="input_ci_multiplier"),
        "exclude_first_year": st.toggle("Exclude first year of vintage from model", value=True, key="exc_year"),
        "exclude_first_2year": st.toggle("Exclude first 2 years of vintage from model", value=False, key="exc_year2"),
        "exclude_first_3year": st.toggle("Exclude first 3 years of vintage from model", value=False, key="exc_year3"),
        "exclude_pre2020": st.toggle("Exclude pre 2020", value=False, key="excpre_year"),
        "eval_window": st.selectbox( "Number periods to evaluate models on", options=['80-20 Split','latest 5 month actuals','latest 12 month actuals'],index=0, key="evalperiods")
    }
    # Store in session state
    st.session_state.forecast_options = forecast_options

    ###############################
    ##########  CV settings
    ###############################
    st.markdown("Cross-Validation Settings (if turned off uses simple 80%/20% train/evaluation split)")
    use_cv = st.toggle("Enable cross-validation", value=False, key="toggle_use_cv")
    if use_cv:
        cv_settings = {
            "use_cv": True,
            "min_train_size": st.number_input("Minimum training size:", min_value=12, value=60, step=1, key="input_min_train_size"),
            "n_splits": st.slider("Number of CV splits:", 2, 10, 5, key="slider_n_splits"),
            "use_fixed_window": st.toggle("Use fixed training window", value=False, key="toggle_fixed_window"),
            "use_fixed_horizon": st.toggle("Use fixed forecast horizon", value=False, key="toggle_fixed_horizon"),
            "forecast_horizon": st.slider("Fixed horizon (months):", 1, 24, 6, key="slider_fixed_horizon")        }
    else:
        # Set all other settings to None
        cv_settings = {  "use_cv": False, "min_train_size": None,"n_splits": None, "use_fixed_window": None, "use_fixed_horizon": None,  "forecast_horizon": None}
    # Save to session state
    st.session_state.cv_settings = cv_settings

    ###############################
    ########## ARIMA Settings
    ###############################
    st.markdown("<br>", unsafe_allow_html=True)
    st.header("ARIMA Settings")
    # Collect settings
    st.session_state.arima_settings = {
        "stepwise_search": st.toggle("Use stepwise search", value=True, key="toggle_stepwise_search"),
        "log_transform": st.toggle("Apply log transform to series", value=True, key="toggle_log_transform"),
        "include_seasonality": st.selectbox( "Include seasonality", options=['None',7,12],index=2, key="toggle_include_arima_seasonality" )
    }
        ###############################
    ########## HW Settings
    ###############################
    st.markdown("<br>", unsafe_allow_html=True)
    st.header("Holt-Winters Forecast Settings")

    # Collect settings
    st.session_state.holt_winters_settings = {
        "trend": st.selectbox("Trend type:",  options=["additive", "multiplicative"],  index=0,   key="select_trend_type"),
        "include_seasonality": st.selectbox( "Include seasonality", options=['None',7,12],index=2, key="toggle_include_seasonality" )
    }


    ###############################
    ########## PROPHET SETTINGS
    ###############################
    st.markdown("<br>", unsafe_allow_html=True)
    st.header(" Prophet Settings")

    # --- Growth Type ---
    st.markdown("**Growth Configuration**")
    growth = st.radio("Growth type:", ["linear", "logistic"], index=0, key="prophet_growth")

    if growth == "logistic":
        cap_option = st.radio("Cap setting:", ["Manual", "Use max of dataset"], index=0, key="cap_option")

        if cap_option == "Manual":
            cap = st.number_input("Cap value (y max)", value=1000000.0, key="prophet_cap")
        else:
            cap = "max"  # Placeholder to calculate later

        floor = st.number_input("Floor value (y min)", value=0.0, key="prophet_floor")
    else:
        cap, floor = None, None

    # --- Changepoints ---
    st.markdown("**Changepoint Settings**")
    changepoint_range = st.number_input("Change Point Range:", value=0.9, step=0.01, max_value=1.00, format="%.2f", key="input_changepoint_range")
    changepoint_prior_scale = st.number_input("Change Point Prior Scale:", value=0.15, step=0.05, max_value=0.5, format="%.2f", key="changepoint_prior_scale")
 
    # --- Seasonality ---
    st.markdown("**Seasonality Mode**")
    seasonality_mode = st.radio("Seasonality mode:", ["additive", "multiplicative","None"], index=0, key="prophet_seasonality_mode")

    # --- Regressors and Events---
    st.markdown("**External Regressors & Events**")
    regressor_df = pd.read_csv(os.path.join(event_folder, "Regressors_2009AndPrior.csv"), parse_dates=['Period'])
    regressor_columns = [col for col in regressor_df.columns if col not in ['Period']] 
    selected_events, selected_regressors = [], []

    add_regressors = st.toggle("Add extra regressors", value=False, key="prophet_add_regressors")
    if add_regressors:
        selected_regressors = st.multiselect("Select Metric Regressors", regressor_columns, key="selected_metric_regressors")

    event_file_list = [f for f in os.listdir(event_folder) if f.startswith("event_") and f.endswith(".csv")]
    event_names = [f.replace(".csv", "") for f in event_file_list]

    add_events = st.toggle("Add holidays", value=False, key="prophet_add_holidays")
    if add_events:
        selected_events = st.multiselect("Select Event Variables", event_names, key="selected_event_regressors")

    # --- Store Settings ---
    prophet_settings = {
        "growth": growth,
        "cap": cap,
        "floor": floor,
        "seasonality_mode": seasonality_mode,
        "add_events": add_events,
        "add_regressors": add_regressors,
        "selected_regressors": selected_regressors,
        "selected_events": selected_events,
        "changepoint_range": changepoint_range,
        "changepoint_prior_scale": changepoint_prior_scale,
    }
    st.session_state.prophet_settings = prophet_settings

    st.markdown("**NP Settings**")
    n_lags = st.number_input("No. autoregressive lags:", value=0, step=1, max_value=20, key="nplags")
    changepoint_range_np = st.number_input("Change Point Range:", value=0.8, step=0.01, max_value=1.01, format="%.2f", key="input_changepoint_rangenp")
    trend_reg = st.number_input("Trend Regulisation (higher value means trend is less flexible)", value=0.0, step=0.001, max_value=100.0, format="%.3f", key="trend_reg")
 
    st.session_state.neuralprophet_settings = {
        "selected_regressors": selected_regressors,
        "add_regressors": add_regressors,
        "n_lags": n_lags,
        "changepoint_range_np": changepoint_range_np,
        "trend_reg": trend_reg
        }
    
    st.session_state.model_settings = {
        "ARIMA_Forecast": st.session_state.arima_settings,
        "Prophet_Forecast": st.session_state.prophet_settings,
        "Holt-Winters_Forecast": st.session_state.holt_winters_settings,
        "NeuralProphet_Forecast": st.session_state.neuralprophet_settings                       
    }
############################
# TAB 0 Set up and Clean Up
############################



with tab_setup:
    st.header("🧹 Reset or Clear Forecasts")

    folder_map = {
        "Final Forecasts": finalforecast_dir,
        "Prod Forecasts": forecast_dir,
        "Figures": figure_dir,
        "Eval Forecasts": eval_dir,
        "Performance": perf_dir,
        "MOBShape": MOBShape_dir
    }

    selected_folders = get_selected_folders(folder_map)
    available_metrics = sorted_file_names if 'sorted_file_names' in globals() else []
    selected_metrics = get_selected_metrics(available_metrics)

    if st.button("🚨 Delete Selected Files"):
        if not selected_folders:
            st.warning("No folders selected.")
        elif not selected_metrics:
            st.warning("No metrics selected.")
        else:
            for label, folder in selected_folders:
                deleted = delete_files_by_metric(label, folder, selected_metrics)
                if deleted > 0:
                    st.success(f"✅ Deleted {deleted} files from `{label}` matching selected metrics.")
                else:
                    st.info(f"ℹ️ No matching files found in `{label}`.")

    st.header("🧹 Delete Specific Forecasts by Metric & Type")

    target_folders = {
        "Eval Forecasts": eval_dir,
        "Prod Forecasts": forecast_dir,
        "Figures": figure_dir,
    }

    selected_metrics = st.multiselect("📊 Select Metric(s):", available_metrics)
    selected_forecasts = st.multiselect("📈 Select Forecast Type(s):", all_methods)

    if st.button("🚨 Delete Forecast Files"):
        if not selected_metrics or not selected_forecasts:
            st.warning("Please select both metrics and forecast types.")
        else:
            delete_forecast_files(target_folders, selected_metrics, selected_forecasts)
            json_deleted = clean_json_forecasts(perf_dir, selected_metrics, selected_forecasts)
            if json_deleted > 0:
                st.success(f"🧹 Cleaned {json_deleted} forecast entries from Performance JSONs.")
            else:
                st.info("ℹ️ No matching forecast entries found in Performance Metrics.")


# TAB 0 View All Vintages
############################

with tab_allvintages:
    selected_metric = st.session_state.selected_file
    weighting_var = metric_config.get(selected_metric, {}).get("weighting", None)    
    metric_raw_name,    metric_month_name,    metric_total_name=compute_var_names(selected_metric,weighting_var)


    st.header(f"View All Vintages - {metric_raw_name}")
    
    # df_loaded = all_parquets[st.session_state.selected_file ]
    df_loaded_global['Period'] = pd.to_datetime(df_loaded_global['Period'])
    
    # Start of year for each vintage cohort
    df_loaded_global['Vintage_Start'] = pd.to_datetime(df_loaded_global['Dimension'].astype(str).str[:4] + '-01-01',errors='coerce')
    # If error ie not a date then give a default value so it doesn't break
    df_loaded_global['Vintage_Start']=df_loaded_global['Vintage_Start'].fillna(pd.Timestamp('2025-01-01'))
    # Calculate MOB: months between vintage start and current period
    df_loaded_global['MOB'] = (
        (df_loaded_global['Period'].dt.year - df_loaded_global['Vintage_Start'].dt.year) * 12 +
        (df_loaded_global['Period'].dt.month - df_loaded_global['Vintage_Start'].dt.month)
    )
    df_loaded_global = df_loaded_global.sort_values(by=['Dimension', 'MOB'])    
        

    st.subheader(f"{metric_raw_name} by calendar month")
    st.plotly_chart(plot_metric_by_axis(df_loaded_global, axis_col='Period', metric_col='Metric',title_str=f"{metric_raw_name} - by Vintage"), width='stretch')

    st.subheader("Decomposed Trend by calendar month")
    st.plotly_chart(plot_trend_by_axis(df_loaded_global, axis_col='Period', metric_col='Metric',title_str=f"{metric_raw_name} - trend by month"), width='stretch')

    st.subheader(f"{st.session_state.selected_file} by month on book")
    st.plotly_chart(plot_metric_by_axis(df_loaded_global, axis_col='MOB', metric_col='Metric',title_str=f"{metric_raw_name} - by month on book"), width='stretch')

    st.subheader("Decomposed Trend by month on book")
    st.plotly_chart(plot_trend_by_axis(df_loaded_global, axis_col='MOB', metric_col='Metric',title_str=f"{metric_raw_name} - trend by month on book"), width='stretch')



    df_loaded_global['metric_norm'] = None  # Initialize column
    # Control the anchor point and which periods contribute to the average shape:
    normalise_month = st.selectbox(    "Select month to normalise at:",    options=list(range(0, 48)),      index=12  )
    excludelastX_months = st.selectbox(    "Select dates to include in average shape",    options=['All', "2024 and earlier"],      index=0  )
   
    # Group by Dimension and apply normalization
    def normalize_by_mob(group, mon = 24):
        reference_value = group.loc[group['MOB'] == mon, 'Metric']
        if not reference_value.empty and reference_value.iloc[0] != 0:
            group['metric_norm'] = group['Metric'] / reference_value.iloc[0]
        else:
            group['metric_norm'] = None  # or np.nan
        return group
    
    df_loaded_global = df_loaded_global.groupby('Dimension', group_keys=False).apply(    lambda g: normalize_by_mob(g, mon=normalise_month))
    
    if excludelastX_months == '2024 and earlier':
        df_loaded_globalcut= df_loaded_global[df_loaded_global['Period']<='2024-12-31'].copy()
    else:
        df_loaded_globalcut=df_loaded_global
    average_by_mob = (
        df_loaded_globalcut
        .dropna(subset=['metric_norm'])  # Remove missing normalized values
        .groupby('MOB')['metric_norm']   # Group by MOB
        .mean()                          # Compute mean per MOB
        .reset_index(name='average_metric_norm')  # Clean output
    )
    average_by_mob['pct_change'] = average_by_mob['average_metric_norm'].pct_change()
    average_by_mob['normalised_month'] = normalise_month
    average_by_mob['excludelastX_months'] = excludelastX_months




    df_curve = df_loaded_globalcut.merge(
        average_by_mob[['MOB', 'pct_change']], on='MOB', how='left'
    )

    # Sort properly
    df_curve = df_curve.sort_values(['Dimension', 'MOB'])

    # Compute one-step expected using previous actual * (1+pct_change)
    df_curve['expected_one_step'] = (
        df_curve.groupby('Dimension')['Metric']
                .shift(1) * (1 + df_curve['pct_change'])
    )

    # Residuals as percentage error
    df_curve['residual_pct'] = (
        (df_curve['Metric'] - df_curve['expected_one_step'])
        / df_curve['expected_one_step']
    )

    # Drop rows where expected is missing (first MOB per Dimension)
    df_curve_valid = df_curve.dropna(subset=['expected_one_step'])

    # Now compute volatility of one-step errors by MOB
    vol_by_mob_pct = (
        df_curve_valid.groupby('MOB')['residual_pct']
        .std()
        .reset_index(name='mob_vol_pct')
    )

    # Merge back into average_by_mob
    average_by_mob = average_by_mob.merge(vol_by_mob_pct, on='MOB', how='left')

        
    

    st.subheader(f"{st.session_state.selected_file} by month on book NORMALISED")
  
    fig = plot_metric_by_axis(df_loaded_global, axis_col='MOB', metric_col='metric_norm',title_str=f"{metric_raw_name} - Normalised vintages by Month on book")
    
    fig.add_trace(go.Scatter(
        x=average_by_mob['MOB'],
        y=average_by_mob['average_metric_norm'],
        mode='lines',        name='Average',        line=dict(color='black', width=3, dash='dash')    ))
    st.plotly_chart(fig)

    if st.button("Save MOB Shape"):
        # Save to CSV using the Streamlit session state variable
        filename = f"{st.session_state.selected_file}_MOBShape.csv"
        filepath = os.path.join(MOBShape_dir, filename)
        average_by_mob.to_csv(filepath, index=False)
        st.write(f"MOB Shape saved for {st.session_state.selected_file}")





    selected_metric = st.session_state.selected_file
    weighting_var = metric_config.get(selected_metric, {}).get("weighting", None)
    aggmethod     = metric_config.get(selected_metric, {}).get("aggmethod", "sum")
    
    

    _backbook_act = aggregate_book_actuals(backbook_dims,df_loaded_global,weighting_var,aggmethod,all_parquets)
    _middlebook_act = aggregate_book_actuals(middlebook_dims,df_loaded_global,weighting_var,aggmethod,all_parquets)
    _total_act = aggregate_book_actuals(totalexcfront_dims,df_loaded_global,weighting_var,aggmethod,all_parquets)
    

    
    
    alldims = ["All"]
    _all = aggregate_book_actuals(alldims,df_loaded_global,weighting_var,aggmethod,all_parquets)
    
     
    
    fig_combined = plot_multiple_forecasts(
    actuals_list=[_backbook_act, _middlebook_act,_total_act],

    forecast_list=[None, None, None,None],
    labels_list=["Backbook", "Middlebook","Total Back + Middle","None"],title_str = f"{metric_raw_name} - Combined")

    st.plotly_chart(fig_combined, width='stretch')




############################
# TAB 0 Correlations
############################

with tab_corr:

    st.header("Explore Metrics available to add as regressors and events")
    

    st.subheader("Available Regressors")

    regressor_df = pd.read_csv(f"Data/Holidays_regressors/Regressors_{st.session_state.selected_vintage}.csv", parse_dates=['Period'])
    
    # List available regressor columns
    regressor_vars = [col for col in regressor_df.columns if col not in ['Period']]
    # Add selected regressor to global data

    selected_regressor = st.selectbox("Select a regressor to view:", regressor_df.columns.drop("Period"))
    

    # Merge onto df_loaded_global by 'Period'
    df_loaded_global_merge = df_loaded_global.merge(regressor_df[['Period', selected_regressor]],on="Period",how="left")        

    correlation = df_loaded_global_merge['Metric'].corr(df_loaded_global_merge[selected_regressor])
    correlation
    

    fig = plot_interactive_metric_vs_regressor(regressor_df, "Period", selected_regressor, None, title = f"{selected_regressor}")
    st.plotly_chart(fig, width='stretch')


     # Filter for selected vintage and plot
    df_filtered = df_loaded_global_merge[df_loaded_global_merge["Dimension"] == st.session_state.selected_vintage]
    title = f"Metric vs {selected_regressor} — Vintage: {st.session_state.selected_vintage}"
    fig = plot_interactive_metric_vs_regressor(df_filtered, "Period", "Metric", selected_regressor, title)
    st.plotly_chart(fig, width='stretch')

    st.subheader("Available Events")

    #  Step 1: Select and load event file
    event_files = [f for f in os.listdir(event_folder) if f.startswith("event")]
    selected_file = st.selectbox("Select an event to view", event_files)
    event_df = pd.read_csv(os.path.join(event_folder, selected_file))
    event_df["Period"] = pd.to_datetime(event_df["ds"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    event_df["Holiday_Flag"] = event_df["holiday"].notna().astype(int)
    #  Step 2: Display event data
    st.write("Event Data")
    st.dataframe(event_df)
    #  Step 3: Merge with metric dataframe and plot
    merged_df = pd.merge(df_metric_dim_global, event_df, on="Period", how="left")
    merged_df["Holiday_Flag"] = merged_df["Holiday_Flag"].notna().astype(int)
    title = f"Metric vs {selected_regressor} — Vintage: {st.session_state.selected_vintage}"
    fig = plot_interactive_metric_vs_regressor(merged_df, "Period", "Metric", "Holiday_Flag", title)
    st.plotly_chart(fig, width='stretch')

############################
# TAB 3: Automated Forecast for All Metrics and Dimensions
############################


with tab_automatedrun:

    st.header("Run Automated Forecast")
    st.subheader("1. Use sidebar to select forecast options and settings that will be used in the automated run")

    st.subheader("2. Choose metrics to include (all dimensions included by default)")

    selected_metrics = st.multiselect("Choose metrics to include in the forecast:",    sorted(sorted_file_names),    key="metric_selector")

    selected_metric_dims = {}

    for chosen_metric in selected_metrics:
        tempdf = all_parquets[chosen_metric].copy()
        dims = sorted(tempdf["Dimension"].dropna().unique().tolist())

        with st.expander(f" {chosen_metric}", expanded=False):
            select_all = st.checkbox(f"Select all dimensions for {chosen_metric}", value=True, key=f"{chosen_metric}_select_all")
            if select_all:
                selected_dims = dims
            else:
                selected_dims = st.multiselect(f"Choose dimensions for {chosen_metric}:", dims, key=f"{chosen_metric}_dims")
            if selected_dims:
                selected_metric_dims[chosen_metric] = selected_dims

    forecast_methods_per_metric = {}

    # Step 3: Apply one method set to all selected metrics
    st.subheader("3. Choose forecast methods to apply to all selected metrics")
    selected_methods = st.multiselect(
        "Choose methods:",
        all_methods,
        default=all_methods,
        key="forecast_methods_global"
    )

    # Create method mapping using the selected methods for each metric
    forecast_methods_per_metric = {
        metric: selected_methods for metric in selected_metric_dims.keys()
    }


    st.subheader("4. Run Forecasts")
    st.write("Runs forecasts for each dimension and metric. Calculates performance metrics RMSE and MAPE. ")
    st.write("Each forecast is saved and can be viewed in 'View forecasts and Adjust' tab" )
    st.write("Parameters used and performance metrics can be viewed in 'Logs' tab")
    if st.button("Run Automated Forecast"):


        for chosen_metric, dims in selected_metric_dims.items():
            df_loaded_local = all_parquets[chosen_metric].copy()
            
            
            methods_selected = forecast_methods_per_metric.get(chosen_metric, [])
            methods_to_run = methods_selected

            if not methods_to_run:
                st.warning(f"No forecast methods chosen.")
                continue

            bar = st.progress(0)
            total_dims = len(dims)
            idx_count = 0

            for d in dims:
                idx_count += 1
                bar.progress(int(idx_count / total_dims * 100))
                st.subheader(f"Running {chosen_metric} - {d}")
                
                y_s = prepare_series_dateindex(df_loaded_local, d)
                
                if len(y_s) < 2:
                    st.write(f"Skipping dimension {d}: not enough data.")
                    continue
                try:

                    print(f"------------>{st.session_state.forecast_options}")
                    print(f"------------>{st.session_state.model_settings}")
                    print(f"------------>{st.session_state.cv_settings}")
                    
                    
                    forecast_outputs = run_all_forecasts_unified(
                        y_s,
                        cv_settings=st.session_state.cv_settings,
                        forecast_options=st.session_state.forecast_options,
                        model_settings=st.session_state.model_settings,
                        methods_to_run=methods_to_run,
                        chosen_metric=chosen_metric,
                        dimension = d
                    )
             
                    fc_all = forecast_outputs.get("production_forecasts", {})
                    eval_results = forecast_outputs.get("evaluation_forecasts", {})

                except Exception as e:
                    st.error(f"Error running forecasts for {d}: {e}")
                    continue

                
                # Display methods which have run succesfully (ie RMSE produced)           
                rmse_methods = [
                    method for method, outc in eval_results.items()
                    if outc.get("RMSE") is not None
                ]
                
                if rmse_methods:
                    method_list = ", ".join(sorted(rmse_methods))
                    st.write(f"Forecasts Successfully Run and Saved: {method_list}")
                else:
                    st.warning("No successful forecast runs for this dimension.")
                


                #  Save all forecasts and performance metrics
                # Initialize collector for performance metrics across methods
                json_filename = f"{chosen_metric}_{d}_all_methods.json"
                json_path = os.path.join(perf_dir, json_filename)
                # Load existing metrics if the file already exists
                if os.path.exists(json_path):
                    with open(json_path, "r") as f:
                        combined_metrics = json.load(f)
                else:
                    combined_metrics = {}               
               
                for method, outc in eval_results.items():
                    forecast_df = fc_all.get(method, {}).get("full_forecast_df")
                    eval_forecast_df = eval_results.get(method, {}).get("forecast_df")
                    rmse,mape = outc.get("RMSE"),outc.get("MAPE")
                    
                    if forecast_df is None:
                        st.info(f"{method} forecast failed or returned no data for dimension {d}.")
                        continue


                    model_options = st.session_state.model_settings.get(method, {})
                    
                    def generate_variant_id(*args):
                        settings_json = json.dumps(args, sort_keys=True)
                        return hashlib.md5(settings_json.encode()).hexdigest()[:8]
                    

                    variant_id = generate_variant_id(
                        st.session_state.forecast_options,
                        st.session_state.cv_settings,
                        model_options
                    )
                    st.write(variant_id)
                    safe_model_name = f"{method}_{variant_id}".replace(" ", "_").replace("/", "_")

              
                    
                        

                    # Retrieve figures from production forecast results
                    fig_forecast = fc_all.get(method, {}).get("fig_forecast")
                    fig_components = fc_all.get(method, {}).get("fig_components")

                    # Helper function to save and display figures
                    def save_and_display_fig(fig, fig_name, fig_path):
                        if isinstance(fig, matplotlib.figure.Figure):
                            fig.savefig(fig_path, bbox_inches="tight")
                            st.caption(f"Saved figure: `{fig_path}`")
                            st.pyplot(fig)
                        elif isinstance(fig, go.Figure):
                            try:
                                fig.write_image(fig_path)
                                st.caption(f"Saved figure: `{fig_path}`")
                            except Exception as e:
                                st.warning(f"⚠️ Could not save Plotly figure: {e}")
                            st.plotly_chart(fig, width='stretch')
                        else:
                            st.warning("⚠️ Unknown figure type. Cannot display or save.")

                    # Save forecast figure if it exists
                    if fig_forecast:
                        forecast_fig_name = f"{chosen_metric}_{d}_{safe_model_name}_forecast.png"
                        forecast_fig_path = os.path.join(figure_dir, forecast_fig_name)
                        save_and_display_fig(fig_forecast, forecast_fig_name, forecast_fig_path)
                    else:
                        st.info(f"No forecast figure to save for {method}.")

                    # Save component figure if it exists
                    if fig_components:
                        components_fig_name = f"{chosen_metric}_{d}_{safe_model_name}_components.png"
                        components_fig_path = os.path.join(figure_dir, components_fig_name)
                        save_and_display_fig(fig_components, components_fig_name, components_fig_path)
                    else:
                        st.info(f"No component figure to save for {method}.")






                    forecast_filename = f"{chosen_metric}_{d}_{safe_model_name}.parquet"
                    # Add metadata reference to forecast dataframe
                    forecast_df = forecast_df.copy()
                    forecast_df["Metric_Name"] = chosen_metric
                    forecast_df["Dimension"] = d
                    forecast_df["Model"] = method
                    forecast_df["Variant_ID"] = variant_id
                    forecast_df["Metadata_JSON"] = json_filename  # Where JSON will be saved for performance/config

                    # Save the enriched forecast
                    forecast_df.to_parquet(os.path.join(forecast_dir, forecast_filename))
                    eval_forecast_df.to_parquet(os.path.join(eval_dir, forecast_filename))

                    # Collect method's performance and settings
                    if method not in combined_metrics:
                        combined_metrics[method] = {}
                    
                    combined_metrics[method][variant_id] = {
                        "Performance": {
                            "RMSE": rmse,
                            "MAPE": mape
                        },
                        "Settings": {
                            "Forecast Options": st.session_state.forecast_options,
                            "CV Settings": st.session_state.cv_settings,
                            "Model Options": model_options
                        },
                        "Saved_Forecast": forecast_filename,
                        "Timestamp": datetime.now().isoformat()
                    }
                    # Save all metrics for this metric/dimension combo in one JSON
                
                    with open(json_path, "w") as f:
                        json.dump(combined_metrics, f, indent=2)
                    st.write(f"ALL FORECASTS RUN")



############################
# TAB 3: Save Best MAPE as final forecast
############################
with tab_final:
    st.subheader("Finalize Best Forecasts")
    st.write(st.session_state.selected_file)
    
    if st.button("Save Best MAPE as final forecast for all dimensions for metric"):    
        # Setup paths and filenames
        metric_name = st.session_state.selected_file.replace(".parquet", "")
        df_loaded_localb = all_parquets[metric_name].copy()
        
        dims = sorted(df_loaded_localb["Dimension"].dropna().unique().tolist())
        
        for d in dims:
            try:
                print(f"----------------------------{d}")
                json_filename = f"{metric_name}_{d}_all_methods.json"
                json_path = Path(perf_dir) / json_filename

                # Load performance metrics and find best variant by MAPE
                with open(json_path, "r") as f:
                    metrics = json.load(f)

                valid = {
                    (m, v): d
                    for m, variants in metrics.items()
                    for v, d in variants.items()
                    if d.get("Performance", {}).get("MAPE") is not None
                }

                best_method, best_variant = min(valid, key=lambda k: valid[k]["Performance"]["MAPE"])
                best_outc = valid[(best_method, best_variant)]

                st.write(f" Best model by MAPE: {best_method} — {best_variant}")

                # Load forecast from file path
                forecast_path = Path(forecast_dir) / best_outc["Saved_Forecast"]
                if not forecast_path.exists():
                    st.error(f" Forecast not found: {forecast_path}")
                    st.stop()
                forecast_df = pd.read_parquet(forecast_path).assign(
                    Metric_Name=metric_name,     Dimension=d, Model=best_method,  Variant_ID=best_variant)
                

                
                # Save final forecast for prod and eval
                forecast_filename = f"{metric_name}_{d}_Final.parquet"
                final_path = Path(finalforecast_dir) / forecast_filename
                forecast_df.to_parquet(final_path)
                st.success(f" Final forecast saved: {forecast_filename}")

                # Load forecast from file path
                eval_forecast_path = Path(eval_dir) / best_outc["Saved_Forecast"]
                if not eval_forecast_path.exists():
                    st.error(f" Forecast not found: {eval_forecast_path}")
                    st.stop()
                eval_forecast_df = pd.read_parquet(eval_forecast_path).assign(
                    Metric_Name=metric_name,     Dimension=d, Model=best_method,  Variant_ID=best_variant)

                eval_final_path = Path(finalevalforecast_dir) / forecast_filename
                eval_forecast_df.to_parquet(eval_final_path)
                st.success(f" Final Eval forecast saved: {forecast_filename}")

                # Update registry log
                registry_path = Path(finalforecast_dir) / "_final_forecasts.json"
                registry_key = f"{metric_name}_{d}"

                try:
                    with open(registry_path, "r") as f:
                        registry = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError):
                    registry = {}

                registry[registry_key] = {
                    "Selection_Method": "Best by MAPE",
                    "Selected_Model": best_method,
                    "Selected_Variant": best_variant,
                    "RMSE": best_outc["Performance"]["RMSE"],
                    "MAPE": best_outc["Performance"]["MAPE"],
                    "Forecast_File": forecast_filename,
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Settings": best_outc.get("Settings", {})  # Includes Forecast Options, CV Settings, Model Options
                }

                with open(registry_path, "w") as f:
                    json.dump(registry, f, indent=2)
            except FileNotFoundError:
                st.warning(f"No performance file found for dimension: {d}")
                continue      

############################
# TAB 3: View And Adjust Forecasts
############################
with tab_viewadjust:


    # Load performance registry from new JSON
    st.subheader("Performance Data for all models")
    metric_name = st.session_state.selected_file.replace(".parquet", "")
    dimension = st.session_state.selected_vintage
    st.write(f"{metric_name} -{dimension}")

    json_path = os.path.join(perf_dir, f"{metric_name}_{dimension}_all_methods.json")

    if not os.path.exists(json_path):
        st.warning("Forecast performance JSON file not found. Please run at least one forecast to generate it.")
        st.stop()

    with open(json_path, "r") as f:
        metrics_data = json.load(f)

    rows = []
    for method, variants in metrics_data.items():
        for variant_id, info in variants.items():
            row = {
                "Model": method,
                "Variant_ID": variant_id,
                "RMSE": info["Performance"].get("RMSE"),
                "MAPE": info["Performance"].get("MAPE"),

                "Model Options": ", ".join(f"{k}: {v}" for k, v in info["Settings"]["Model Options"].items()),
                "Model Settings": ", ".join(f"{k}: {v}" for k, v in info["Settings"]["Forecast Options"].items()),

            }
            rows.append(row)

    df_summary = pd.DataFrame(rows)
    df_summary = df_summary.sort_values("MAPE")


    import streamlit.column_config as cc

    st.data_editor(
        df_summary, height = 400,
        column_config={
            "Model": cc.TextColumn("Model", width="small"),
            "Variant_ID": cc.TextColumn("Variant_ID", width="small"),
            "MAPE": cc.NumberColumn("MAPE (%)", format="%.2f", width="small"),
            "RMSE": cc.NumberColumn("RMSE", format="%.2f", width="small"),
  
            "Model Options": cc.TextColumn("Model Options", width="large"),
            "Model Settings": cc.TextColumn("Model Settings", width="large"),
        },
        width='stretch',
        disabled=True,
        hide_index=True,
        key="forecast_table"
    )   


    
    st.subheader("Forecasts")
    st.write("Best forecast per model:")

    # Drop duplicate models, keeping the row with lowest RMSE for each
    best_forecasts_df = df_summary.drop_duplicates(subset="Model", keep="first")
    # Generate forecast labels
    selected_forecasts = [
        f"{row['Model']}_{row['Variant_ID']}".replace(" ", "_").replace("/", "_")
        for _, row in best_forecasts_df.iterrows()
    ]
    
    plot_multi_forecasts(df_metric_dim_global, forecast_dir, metric_name, dimension,selected_forecasts,chart_key="Prod Forecasts")
    # Toggle to show/hide
    show_eval1 = st.checkbox("Show Eval Forecasts")
    if show_eval1:
        plot_multi_forecasts(df_metric_dim_global, eval_dir, metric_name, dimension,selected_forecasts,chart_key="Eval Forecasts - actual vs forecast")

    show_options1 = st.checkbox("Show More Options")
    if show_options1:
        st.write("All forecasts for given model")     
        grouped = df_summary.groupby("Model")
        selected_model = st.selectbox("Select Model", options=grouped.groups.keys())
        variant_options = [        f"{selected_model}_{row['Variant_ID']}".replace(" ", "_").replace("/", "_")
            for _, row in grouped.get_group(selected_model).iterrows()    ]
        
        filtered_df = df_summary[df_summary["Model"] == selected_model]
        filtered_df["MAPE"] = filtered_df["MAPE"].round(2)
        filtered_df["RMSE"] = filtered_df["RMSE"].round(2)



        st.data_editor(
            filtered_df, 
            column_config={
                "Model": cc.TextColumn("Model", width="small"),
                "Variant_ID": cc.TextColumn("Variant_ID", width="small"),
                "MAPE": cc.NumberColumn("MAPE (%)", format="%.2f", width="small"),
                "RMSE": cc.NumberColumn("RMSE", format="%.4f", width="small"),
                "Model Options": cc.TextColumn("Model Options", width="large"),
                "Model Settings": cc.TextColumn("Model Settings", width="large"),
            },
            width='stretch',
            disabled=True,
            hide_index=True,
            key="forecast_table2"
        )   


        selected_forecasts = variant_options
        plot_multi_forecasts(df_metric_dim_global, forecast_dir, metric_name, dimension,selected_forecasts,chart_key="Prod Forecasts2")

        # Toggle to show/hide
        show_eval2 = st.checkbox("Show Eval Forecasts2")
        if show_eval2:
            plot_multi_forecasts(df_metric_dim_global, eval_dir, metric_name, dimension,selected_forecasts,chart_key="Eval Forecasts - actual vs forecast2")


        # Toggle to show/hide more bespoke forecast options
        show_forecast_options = st.checkbox("Show bespoke forecast selection and plots")
        if show_forecast_options:
            st.write("Choose specific forecast to view")
            forecast_labels = [
                f"{row['Model']}_{row['Variant_ID']}".replace(" ", "_").replace("/", "_")
                for _, row in df_summary.iterrows()
            ]
            selected_forecasts = st.multiselect(
                "Select forecasts to display",
                options=forecast_labels,
                default=forecast_labels[:]  # Optional: preselect top N
            )
            plot_multi_forecasts(df_metric_dim_global, forecast_dir, metric_name, dimension,selected_forecasts,chart_key="Prod Forecasts3")  
            # Toggle to show/hide
            show_eval3 = st.checkbox("Show Eval Forecasts3")
            if show_eval3:
                plot_multi_forecasts(df_metric_dim_global, eval_dir, metric_name, dimension,selected_forecasts,chart_key="Eval Forecasts - actual vs forecast3")  

    st.subheader("Choose forecast view in more detail")
    st.write("By default best by MAPE. Otherwise choose another forecast to use as final")


    # Build the list of forecast labels
    forecast_labels = [
        f"{row['Model']}_{row['Variant_ID']}".replace(" ", "_").replace("/", "_")
        for _, row in df_summary.iterrows()
    ]

    # Use selectbox for single selection
    selected_forecast = st.selectbox(
        "Select forecast",
        options=forecast_labels,
        index=0  # Optional: default to first
    )

    forecast_filename = f"{metric_name}_{dimension}_{selected_forecast}.parquet"
    forecast_path = os.path.join(forecast_dir, forecast_filename)
    eval_forecast_path =os.path.join(eval_dir, forecast_filename)
    df_selectedforecast = pd.read_parquet(forecast_path)
    df_selectedevalforecast = pd.read_parquet(eval_forecast_path)
    
     
    fig_actual_vs_forecast = plot_forecast_vs_actuals(df_metric_dim_global, df_selectedforecast, selected_forecast)
    st.plotly_chart(fig_actual_vs_forecast, width='stretch')
    # Toggle to show/hide
    show_eval4 = st.checkbox("Show Eval Forecasts4")
    if show_eval4:
        fig_actual_vs_forecast = plot_forecast_vs_actuals(df_metric_dim_global, df_selectedevalforecast, selected_forecast)
        st.plotly_chart(fig_actual_vs_forecast, width='stretch')

    compenent_charts_show = st.checkbox("Show Component Charts")
    if compenent_charts_show:
        from PIL import Image
    
        st.header("Component breakdown")
        forecast_fig_name = f"{metric_name}_{dimension}_{selected_forecast}_forecast.png"
        forecast_fig_path = os.path.join(figure_dir, forecast_fig_name)
        if os.path.exists(forecast_fig_path):
            image = Image.open(forecast_fig_path)
            st.image(image, caption=f"{method} Forecast", use_column_width=True)

        forecast_fig_name = f"{metric_name}_{dimension}_{selected_forecast}_components.png"
        forecast_fig_path = os.path.join(figure_dir, forecast_fig_name)
        if os.path.exists(forecast_fig_path):
            image_comp = Image.open(forecast_fig_path)
            st.image(image_comp, caption=f"{method} Components", use_column_width=True)













    st.subheader("Option to Override")

   

    # Extract model and variant ID
    variant_id = selected_forecast.split("_")[-1]
    model = selected_forecast[:-9].strip("_")

    # Load forecast data
    forecast_df = pd.read_parquet(forecast_path).assign(
        Metric_Name=metric_name,
        Dimension=dimension,
        Model=model,
        Variant_ID=variant_id
    )
    eval_forecast_df = pd.read_parquet(eval_forecast_path).assign(
        Metric_Name=metric_name,
        Dimension=dimension,
        Model=model,
        Variant_ID=variant_id
    )

    # Load registry
    registry_path = Path(finalforecast_dir) / "_final_forecasts.json"
    registry_key = f"{metric_name}_{dimension}"
    try:
        with open(registry_path, "r") as f:
            registry = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        registry = {}
    
    # Pre-fill rationale if it exists
    existing_rationale = registry.get(registry_key, {}).get("Selection_Rationale")
    initial_rationale = existing_rationale if existing_rationale not in [None, "Not provided", ""] else ""
    initial_rationale
    if "last_forecast" not in st.session_state:
        st.session_state.last_forecast = None

    if selected_forecast != st.session_state.last_forecast:
        st.session_state.rationale_input = ""
        st.session_state.last_forecast = selected_forecast
    selection_rationale = st.text_area(
        "Selection Rationale",
        value=initial_rationale,
        placeholder="Explain why this model and variant were selected...",
        height=150
    )
    st.write("Registry key:", registry_key)
    st.write("Existing rationale from registry:", existing_rationale)
    st.write("Initial rationale passed to text_area:", initial_rationale)

    if st.button("Save Selected Forecast as Final"):

        # Save forecast files
        final_filename = f"{metric_name}_{dimension}_Final.parquet"
        try:
            forecast_df.to_parquet(Path(finalforecast_dir) / final_filename)
            eval_forecast_df.to_parquet(Path(finalevalforecast_dir) / final_filename)
        except:
            st.success(f"✅ Final forecast saved: {final_filename}")

        # Load performance metrics
        json_path = Path(perf_dir) / f"{metric_name}_{dimension}_all_methods.json"
        with open(json_path, "r") as f:
            metrics = json.load(f)
        variant_data = metrics.get(model, {}).get(variant_id, {})

        # Update registry
        registry[registry_key] = {
            "Selection_Method": "Model Manually Selected",
            "Selection_Rationale": selection_rationale.strip() or "Not provided",
            "Selected_Model": model,
            "Selected_Variant": variant_id,
            "RMSE": variant_data.get("Performance", {}).get("RMSE"),
            "MAPE": variant_data.get("Performance", {}).get("MAPE"),
            "Forecast_File": final_filename,
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Settings": variant_data.get("Settings", {})
        }

        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2)

        st.success(f"📘 Registry updated for: `{registry_key}`")






  
############################
# AGGREGATE
############################

with tabAGG:
     
    registry_path = Path(finalforecast_dir) / "_final_forecasts.json"

    selected_metric = st.session_state.selected_file
    weighting_var = metric_config.get(selected_metric, {}).get("weighting", None)    
    metric_raw_name,    metric_month_name,    metric_total_name=compute_var_names(selected_metric,weighting_var)

    try:
        with open(registry_path, "r") as f:
            registry = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        st.error("Registry file not found - Run Forecasts and Select Best")
        st.stop()

# Transform registry dict into table-ready format
    rows = []
    for key, values in registry.items():
        metric, dimension = key.rsplit("_", 1)
                
        if metric != st.session_state.selected_file :
            continue  #  Skip rows that don't match

        row = {            
            "Dimension": dimension,
            "Chosen Method": values.get("Selection_Method"),
            "Selection_Rationale": values.get("Selection_Rationale"),         
            "Selected Model": values.get("Selected_Model"),
            # "Selected Variant": values.get("Selected_Variant"),    
            "MAPE": values.get("MAPE"), 
            "RMSE": values.get("RMSE"),   
            "Model Options": ", ".join(f"{k}: {v}" for k, v in values["Settings"]["Model Options"].items()),
            "Model Settings": ", ".join(f"{k}: {v}" for k, v in values["Settings"]["Forecast Options"].items()),            
        }
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df[summary_df["Dimension"].isin(totalexcfront_dims)]
    summary_df["MAPE"] = summary_df["MAPE"].round(2)
    summary_df["RMSE"] = summary_df["RMSE"].apply(lambda x: round(x, -int(np.floor(np.log10(abs(x)))) + 1) if x != 0 else 0)


     
    st.header(f"Final Forecast Summary")
    st.write("Use sidebar to select metric to view")
    st.subheader(f"{metric_raw_name} ")
    st.data_editor(
        summary_df, height = 500,
        column_config={
            "Dimension": cc.TextColumn("Dimension", width="medium"),
            "Chosen Method": cc.TextColumn("Method", width="medium"),
            "Selection_Rationale": cc.TextColumn("Rationale", width="small"),
            "Selected Model": cc.TextColumn("Model", width="medium"),
            "MAPE": cc.NumberColumn("MAPE (%)", format="%.2f", width="small"),
            "RMSE": cc.NumberColumn("RMSE",  width="small"),   
            "Model Settings": cc.TextColumn("Model Settings", width="large"),
            "Model Options": cc.TextColumn("Model Options", width="large"),
        },
        width='stretch',
        disabled=True,
        hide_index=True,
        key="forecast_table3"
    )

    forecast_filename = f"{st.session_state.selected_file }_{st.session_state.selected_vintage}_Final.parquet"
    forecast_path = os.path.join(finalforecast_dir, forecast_filename)
  
    try:
        df_selectedforecast = pd.read_parquet(forecast_path)
      
    except:
        st.info(f"No final forecasts found for `{st.session_state.selected_file}`.")

    # Read in Preious
    file_path = os.path.join(previous_fc_dir, f"{st.session_state.selected_file}_{st.session_state.selected_vintage}_Final.parquet")
    
    if os.path.exists(file_path):
        dfprev = pd.read_parquet(file_path)
        dfprev['Period'] = pd.to_datetime(dfprev['Period'], errors="coerce")
        
    else:
        dfprev = None
    
    
    
   

    actuals_df_plot = df_loaded_global[df_loaded_global['Dimension'] == st.session_state.selected_vintage].copy()
    st.subheader(f"{current_forecast} vs {prev_forecast} - {st.session_state.selected_vintage}")
    st.write("Use side bar to select individual vintage to view")
    fig_combined = plot_multiple_forecasts(
    actuals_list=[actuals_df_plot, None,None],
    forecast_list=[None, dfprev,df_selectedforecast],
    labels_list=["Actual", f"{prev_forecast}","Current Forecast"],title_str = f"{metric_raw_name} - {st.session_state.selected_vintage}")

    st.plotly_chart(fig_combined, width='stretch')

    st.subheader(f"{current_forecast} - All vintages")
    fig_allvinta= plot_vintage_act_forecasts(df_loaded_global, finalforecast_dir, selected_metric, title_str=f"{metric_raw_name} - All Vintages",dim_list = totalexcfront_dims)

    st.plotly_chart(fig_allvinta, width='stretch')

    st.write("October 2025 comparison")
    df_oct2025 = build_oct2025_table(df_loaded_global, finalforecast_dir, selected_metric, totalexcfront_dims)

    st.dataframe(df_oct2025)




    st.subheader(f"Total Back/Middle book ")
    aggmethod     = metric_config.get(selected_metric, {}).get("aggmethod", "sum")

    _backbook_p = aggregate_prev_forecasts(backbook_dims,selected_metric,previous_fc_dir,weighting_var, aggmethod)
    _middlebook_p = aggregate_prev_forecasts(middlebook_dims,selected_metric,previous_fc_dir,weighting_var, aggmethod)
    _total_p = aggregate_prev_forecasts(totalexcfront_dims,selected_metric,previous_fc_dir,weighting_var, aggmethod)
    
    
    
    
    _backbook = aggregate_book(backbook_dims,selected_metric,finalforecast_dir,weighting_var, aggmethod,all_parquets)
    _middlebook = aggregate_book(middlebook_dims,selected_metric,finalforecast_dir,weighting_var, aggmethod,all_parquets)
    _total = aggregate_book(    totalexcfront_dims,selected_metric,finalforecast_dir,weighting_var, aggmethod,all_parquets) 
    
    _backbookeval = aggregate_book(backbook_dims,selected_metric,finalevalforecast_dir,weighting_var, aggmethod,all_parquets)
    _middlebookeval = aggregate_book(middlebook_dims,selected_metric,finalevalforecast_dir,weighting_var, aggmethod,all_parquets)
    _totaleval = aggregate_book(    totalexcfront_dims,selected_metric,finalevalforecast_dir,weighting_var, aggmethod,all_parquets) 

    _backbook_act = aggregate_book_actuals(backbook_dims,df_loaded_global,weighting_var,aggmethod,all_parquets)
    _middlebook_act = aggregate_book_actuals(middlebook_dims,df_loaded_global,weighting_var,aggmethod,all_parquets)
    _total_act = aggregate_book_actuals(totalexcfront_dims,df_loaded_global,weighting_var,aggmethod,all_parquets)


    spend_days = metric_config.get(selected_metric, {}).get("SpendDays", None)

    
    _backbook_act=compute_spend_days(_backbook_act,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'Actuals', book = 'Legacybook')
    _middlebook_act=compute_spend_days(_middlebook_act,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'Actuals', book = 'Middlebook')
    _total_act=compute_spend_days(_total_act,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'Actuals', book = 'TotalBackbook')
    _backbook=compute_spend_days(_backbook,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'Forecast', book = 'Legacybook')
    _middlebook=compute_spend_days(_middlebook,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'Forecast', book = 'Middlebook')
    _total=compute_spend_days(_total,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'Forecast', book = 'TotalBackbook')
    _backbook_p=compute_spend_days(_backbook_p,selected_metric,spend_days,weighting_var,date = 'Period',datatype = prev_forecast, book = 'Legacybook')
    _middlebook_p=compute_spend_days(_middlebook_p,selected_metric,spend_days,weighting_var,date = 'Period',datatype = prev_forecast, book = 'Middlebook')
    _total_p=compute_spend_days(_total_p,selected_metric,spend_days,weighting_var,date = 'Period',datatype = prev_forecast, book = 'TotalBackbook') 
    _backbookeval=compute_spend_days(_backbookeval,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'ForecastEval', book = 'Legacybook')
    _middlebookeval=compute_spend_days(_middlebookeval,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'ForecastEval', book = 'Middlebook')
    _totaleval=compute_spend_days(_totaleval,selected_metric,spend_days,weighting_var,date = 'Period',datatype = 'ForecastEval', book = 'TotalBackbook')
    
    
        # List of datasets
    _backbook_p = _backbook_p[_backbook_p["Period"] > pd.to_datetime("2025-08-01")]
    _middlebook_p = _middlebook_p[_middlebook_p["Period"] > pd.to_datetime("2025-08-01")]
    _total_p = _total_p[_total_p["Period"] > pd.to_datetime("2025-08-01")]

    _backbook= _backbook[_backbook["Period"] > pd.to_datetime("2025-09-01")]
    _middlebook = _middlebook[_middlebook["Period"] > pd.to_datetime("2025-09-01")]
    _total= _total[_total["Period"] > pd.to_datetime("2025-09-01")]



    datasets = [
        _backbook_act, _middlebook_act, _total_act,
        _backbook, _middlebook, _total,
        _backbook_p, _middlebook_p, _total_p,
          _backbookeval, _middlebookeval, _totaleval,
    ]

    # Columns to keep
    columns_to_keep = [
        "Period", "Metric", "Weight", "spend_days",
        "Metric_month", "Metric_month_total", "datatype", "book","MetricName","CI_lower_month","CI_upper_month"
    ]
    
    # Filter and concatenate
    # combined_df = pd.concat([df[columns_to_keep] for df in datasets], ignore_index=True)

    valid_dfs = []
    for df in datasets:
        if df is not None and not df.empty:
            # keep only the columns that exist in this df
            subset = df[[col for col in columns_to_keep if col in df.columns]]
            valid_dfs.append(subset)
            # df = df[df["Period"] > pd.to_datetime("2024-01-01")]
        else:
            print("Skipping None or empty DataFrame")

    if valid_dfs:  # only concat if we have something
        combined_df = pd.concat(valid_dfs, ignore_index=True)
        combined_df["Period"] = pd.to_datetime(combined_df["Period"], errors="coerce").dt.strftime("%Y-%m-%d")
    else:
        combined_df = pd.DataFrame(columns=columns_to_keep)
    

    
            # Save to CSV using the Streamlit session state variable
    if st.button("Save Final Output"):
        combined_df
        # Save individual metric forecast as parquet
        parquet_path = os.path.join(finalforecast_dir, f"_{selected_metric}_agg_final.parquet")
        combined_df.to_parquet(parquet_path, index=False)
        st.write(f"📦 Individual forecast saved to: `{parquet_path}`")

        filepath = os.path.join(finalforecast_dir, '_AllFinalForecasts.csv')

        if os.path.exists(filepath):
            st.write("📂 Existing forecast file found. Loading...")
            existing_df = pd.read_csv(filepath)

            if 'MetricName' in existing_df.columns:
                if selected_metric in existing_df['MetricName'].values:
                    st.write(f"🧹 Removing existing rows for MetricName = '{selected_metric}'")
                    existing_df = existing_df[existing_df['MetricName'] != selected_metric]
                else:
                    st.write(f"✅ No existing rows for MetricName = '{selected_metric}' found.")
            else:
                st.write("⚠️ 'MetricName' column not found in existing file. Appending without filtering.")

            # Concatenate new data
            updated_df = pd.concat([existing_df, combined_df], ignore_index=True)
            st.write("📌 Appending new forecast data and saving updated file.")
        else:
            st.write("🆕 No existing forecast file found. Creating new one.")
            updated_df = combined_df

        # Save to file
        updated_df.to_csv(filepath, index=False)
        st.write(f"✅ Forecast data saved to: `{filepath}`")
        

    if         spend_days:

        st.write("Per Spend Day")
        fig_combined = plot_multiple_forecasts(
        actuals_list=[ _backbook_act, _middlebook_act,None,None],
        forecast_list=[_backbook.drop(columns=["CI_upper", "CI_lower"], errors="ignore"), _middlebook.drop(columns=["CI_upper", "CI_lower"], errors="ignore"),
                    _backbook_p, _middlebook_p],
        labels_list=["Backbook", "Middlebook",f"BB {prev_forecast}",f"MB {prev_forecast}"],
        title_str = metric_raw_name
    )

        st.plotly_chart(fig_combined, width='stretch',key = 'spenfsddays')



        fig_combined = plot_multiple_forecasts(
        actuals_list=[_backbook_act, _middlebook_act,None,None],
        forecast_list=[_backbook, _middlebook,
                        
                    _backbook_p, _middlebook_p],
        labels_list=["Backbook", "Middlebook",f"BB {prev_forecast}",f"MB {prev_forecast}"],
        title_str = metric_raw_name,scatter_mode=False,dashed_forecast_lines = True
    )

        st.plotly_chart(fig_combined, width='stretch')

    # if         spend_days:
    if     weighting_var != 'None':
        st.write("Per Month")
        fig_combined = plot_multiple_forecasts(
        actuals_list=[_backbook_act, _middlebook_act,None,None],
        forecast_list=[_backbook.drop(columns=["CI_upper", "CI_lower"], errors="ignore"), _middlebook.drop(columns=["CI_upper", "CI_lower"], errors="ignore"),
                        
                    _backbook_p, _middlebook_p,_total_p],
        labels_list=["Backbook", "Middlebook",f"BB {prev_forecast}",f"MB {prev_forecast}"],
        Metric = 'Metric_month', CI_upper = 'CI_upper',CI_lower = 'CI_lower',
        title_str = metric_month_name,
        scatter_mode=False,dashed_forecast_lines = True
    )

        st.plotly_chart(fig_combined, width='stretch',key = 'spenddays')
        _backbookeval_filtered = _backbookeval[_backbookeval["Period"] > pd.to_datetime("2024-01-01")]
        _middlebookeval_filtered = _middlebookeval[_middlebookeval["Period"] > pd.to_datetime("2025-01-01")]
        fig_combined = plot_multiple_forecasts(
        actuals_list=[_backbook_act, _middlebook_act,None,None],
        forecast_list=[_backbookeval_filtered.drop(columns=["CI_upper", "CI_lower"], errors="ignore"), _middlebookeval_filtered.drop(columns=["CI_upper", "CI_lower"], errors="ignore"),
                        
                    ],
        labels_list=["Backbook","Middlebook" ,"Backbook", "Middlebook",],
        Metric = 'Metric_month', CI_upper = 'CI_upper',CI_lower = 'CI_lower',
        title_str = f"{metric_month_name} - Evaluation Forecast",
        scatter_mode=False,dashed_forecast_lines = True
    )

        st.plotly_chart(fig_combined, width='stretch',key = 'spefdfnddays')


        fig_combined = plot_multiple_forecasts(
        actuals_list=[_backbook_act, _middlebook_act,None,None],
        forecast_list=[_backbook, _middlebook,
                    _backbook_p, _middlebook_p],
        labels_list=["Backbook", "Middlebook",f"BB {prev_forecast}",f"MB {prev_forecast}"],
        Metric = 'Metric_month', CI_upper = 'CI_upper_month',CI_lower = 'CI_lower_month',
        title_str = metric_month_name,
        scatter_mode=False,dashed_forecast_lines = True
    )

        st.plotly_chart(fig_combined, width='stretch',key = 'spendudays')

  
    
    st.write("Total Per Month")
    fig_combined = plot_multiple_forecasts(
    actuals_list=[_backbook_act, _middlebook_act,None,None],
    forecast_list=[_backbook.drop(columns=["CI_upper_month_total", "CI_lower_month_total"], errors="ignore"), 
                    _middlebook.drop(columns=["CI_upper_month_total", "CI_lower_month_total"], errors="ignore"),
                                        _backbook_p, _middlebook_p,_total_p],
    labels_list=["Backbook", "Middlebook",f"BB {prev_forecast}",f"MB {prev_forecast}"],
    Metric = 'Metric_month_total', CI_upper = 'CI_upper_month_total',CI_lower = 'CI_lower_month_total',
    title_str = metric_total_name,
    scatter_mode=False,dashed_forecast_lines = True
)

    st.plotly_chart(fig_combined, width='stretch',key = 'permonthtotal')



    fig_combined = plot_multiple_forecasts(
    actuals_list=[_backbook_act, _middlebook_act,
                    None,None],
    forecast_list=[_backbook, _middlebook ,
                _backbook_p, _middlebook_p],
    labels_list=["Backbook", "Middlebook",f"BB {prev_forecast}",f"MB {prev_forecast}"],
    Metric = 'Metric_month_total', CI_upper = 'CI_upper_month_total',CI_lower = 'CI_lower_month_total',
    title_str = metric_total_name,
    scatter_mode=False,dashed_forecast_lines = True
)

    st.plotly_chart(fig_combined, width='stretch',key = 'permojnthtotal')

    fig_combined = plot_multiple_forecasts(
    actuals_list=[_backbook_act, _middlebook_act,
                    None,None],
    forecast_list=[None,None,_backbookeval, _middlebookeval,
                ],
    labels_list=["Backbook","Middlebook","Backbook", "Middlebook"],
    Metric = 'Metric_month_total', CI_upper = 'CI_upper_month_total',CI_lower = 'CI_lower_month_total',
    title_str = f"{metric_total_name} - Evalution forecast",
    scatter_mode=False,dashed_forecast_lines = True
)

    st.plotly_chart(fig_combined, width='stretch',key = 'permojdddnthtotal')   







################
# Trackign
################



with tabTrack:

    var_list = list(metric_config.keys())
    df_all_tracking = pd.DataFrame()
    for selected_metric in var_list: 
        spend_days = metric_config.get(selected_metric, {}).get("SpendDays", None)
        df_loaded_global_loop = all_parquets[selected_metric].copy()
    # selected_metric = st.session_state.selected_file
        weighting_var = metric_config.get(selected_metric, {}).get("weighting", None)    
        metric_raw_name,    metric_month_name,    metric_total_name=compute_var_names(selected_metric,weighting_var)       
        aggmethod     = metric_config.get(selected_metric, {}).get("aggmethod", "sum")
        
        if (st.session_state.selected_file)== selected_metric:
            if spend_days:
                start_date = pd.to_datetime("2025-10-01")
                end_date = pd.to_datetime("2025-10-31")

                all_days = pd.date_range(start=start_date, end=end_date, freq="D")

                # Map weekdays to spend day values
                weekday_spend = pd.Series(all_days.weekday).map(
                    lambda d: 3 if d == 0 else 1 if d in [1, 2, 3, 4] else 0
                )

                # Total spend days for October 2025
                spend_day_count = weekday_spend.sum()

                # Multiply Actual and Forecast columns by spend days
                df_oct2025["Actual"] = df_oct2025["Actual"] * spend_day_count
                df_oct2025["Forecast"] = df_oct2025["Forecast"] * spend_day_count
            st.header(f"{metric_month_name} ")
            st.subheader("Actuals vs Forecast by Vintage")
            st.dataframe(df_oct2025)
            st.subheader(f"{metric_month_name}")
        parquet_path = Path(finalforecast_dir) / f"_{selected_metric}_agg_final.parquet"
        if parquet_path.exists():
            combined_df = pd.read_parquet(parquet_path)
        else:
            st.write("no file path")
        


        combined_df["Period"] = pd.to_datetime(combined_df["Period"])
     
        
        _backbook = combined_df[(combined_df["book"] == "Legacybook") & (combined_df["datatype"] == "Forecast")]        
        _middlebook = combined_df[(combined_df["book"] == "Middlebook") & (combined_df["datatype"] == "Forecast")]
        _total = combined_df[(combined_df["book"] == "TotalBackbook") & (combined_df["datatype"] == "Forecast")]
        
        _backbook_act = combined_df[(combined_df["book"] == "Legacybook") & (combined_df["datatype"] == "Actuals")]        
        _middlebook_act = combined_df[(combined_df["book"] == "Middlebook") & (combined_df["datatype"] == "Actuals")]
        _total_act = combined_df[(combined_df["book"] == "TotalBackbook") & (combined_df["datatype"] == "Actuals")]

        _backbook_p = combined_df[(combined_df["book"] == "Legacybook") & (combined_df["datatype"] == f"{prev_forecast}")]        
        _middlebook_p = combined_df[(combined_df["book"] == "Middlebook") & (combined_df["datatype"] == f"{prev_forecast}")]
        _total_p = combined_df[(combined_df["book"] == "TotalBackbook") & (combined_df["datatype"] == f"{prev_forecast}")]
        





        # Helper function to calculate % diff for overlapping months
        def calculate_pct_diff_pivot(actual_df, forecast_df, metric_col="Metric_month", period_col="Period", book_label=""):
            if actual_df is None or forecast_df is None:
                return pd.DataFrame()

            # Find common periods
            common_periods = set(actual_df[period_col]).intersection(set(forecast_df[period_col]))

            # Filter and align
            actual_filtered = actual_df[actual_df[period_col].isin(common_periods)].set_index(period_col)
            forecast_filtered = forecast_df[forecast_df[period_col].isin(common_periods)].set_index(period_col)

            # Calculate % diff
            pct_diff = ((actual_filtered[metric_col] - forecast_filtered[metric_col]) / forecast_filtered[metric_col]) * 100
            pct_diff = pd.to_numeric(pct_diff, errors="coerce").round(2)

            # Return as single-row DataFrame with months as columns
            return pd.DataFrame([pct_diff], index=[book_label])

        # Create pivoted rows for each book
        backbook_row = calculate_pct_diff_pivot(_backbook_act, _backbook_p, book_label="Backbook")
        middlebook_row = calculate_pct_diff_pivot(_middlebook_act, _middlebook_p, book_label="Middlebook")
        total_row = calculate_pct_diff_pivot(_total_act, _total_p, book_label="Total Back + Middle")

        # Combine into one table
        pivoted_diff_table = pd.concat([backbook_row, middlebook_row, total_row])
        pivoted_diff_table.columns = [
            col.strftime('%b-%y') if isinstance(col, pd.Timestamp) else col
            for col in pivoted_diff_table.columns
        ]
        # Format % Diff values with a percent sign
        pivoted_diff_table = pivoted_diff_table.apply(
            lambda col: col.map(lambda x: f"{x:.2f}%" if pd.notnull(x) else "")
        )
        pivoted_diff_table['Metric']= selected_metric
        pivoted_diff_table = pivoted_diff_table.reset_index().rename(columns={"index": "Book"})

        
        df_all_tracking = pd.concat([df_all_tracking, pivoted_diff_table], ignore_index=True)


        target_month = pd.to_datetime("2025-10-01")


        if (st.session_state.selected_file)== selected_metric:
            st.write(f"Monthly % Difference Between Actuals and Forecasts - {current_forecast}")
            st.dataframe(pivoted_diff_table.drop(columns = ["Metric"]), width='stretch')

        

            month_option = st.selectbox(
            # Define the target month
            "Chooose month to view detail:",
                ["2025-09-01", "2025-10-01"],index =1, key =f"month_select_{selected_metric}"
            )






            # Convert the selected option to datetime
            target_month = pd.to_datetime(month_option)
        # Helper function to extract values
        def get_metric(df, metric_col, period_col="Period", target=target_month):
            if df is not None and not df.empty:
                row = df[df[period_col] == target]
                if not row.empty:
                    return row.iloc[0][metric_col]
            return None

        # Extract values
        
        books = ["Backbook", "Middlebook", "Total Back + Middle"]
        actual_dfs = [_backbook_act, _middlebook_act, _total_act]
        forecast_dfs = [_backbook, _middlebook, _total]
        rows = []
        for label, act_df, fore_df in zip(books, actual_dfs, forecast_dfs):
            actual = get_metric(act_df, "Metric_month")
            forecast = get_metric(fore_df, "Metric_month")
            pct_diff = None
            
            
            if actual is not None and forecast is not None and actual != 0:
                pct_diff = round((actual - forecast) / forecast * 100, 2)
            rows.append([label, actual, forecast, pct_diff])

        if (st.session_state.selected_file)== selected_metric:
            # Create DataFrame
            summary_df = pd.DataFrame(rows, columns=["Book", "Actual", "Forecast", "% Diff"])
            if spend_days:
                st.write(f"{metric_month_name} {current_forecast}")
                st.table(summary_df)

            rows = []
            for label, act_df, fore_df in zip(books, actual_dfs, forecast_dfs):
                actual = get_metric(act_df, "Metric_month_total")
                forecast = get_metric(fore_df, "Metric_month_total")
                pct_diff = None
                
                
                if actual is not None and forecast is not None and actual != 0:
                    pct_diff = round((actual - forecast) / forecast * 100, 2)
                rows.append([label, actual, forecast, pct_diff])

            # Create DataFrame
            summary_df = pd.DataFrame(rows, columns=["Book", "Actual", "Forecast", "% Diff"])
            
            st.write(f"{metric_total_name} {current_forecast}")
            summary_df

            # Extract values
            rows = []
            books = ["Backbook", "Middlebook", "Total Back + Middle"]
            actual_dfs = [_backbook_act, _middlebook_act, _total_act]
            forecast_dfs = [_backbook_p, _middlebook_p, _total_p]

            for label, act_df, fore_df in zip(books, actual_dfs, forecast_dfs):
                actual = get_metric(act_df, "Metric_month")
                forecast = get_metric(fore_df, "Metric_month")
                pct_diff = None
                if actual is not None and forecast is not None and actual != 0:
                    pct_diff = round((actual - forecast) / forecast * 100, 2)
                rows.append([label, actual, forecast, pct_diff])

            # Create DataFrame
            summary_df = pd.DataFrame(rows, columns=["Book", "Actual", "Forecast", "% Diff"])
            st.write(f"{metric_month_name}  {prev_forecast}")
            summary_df
    st.subheader("All Metrics Tracking Summary")
    df_all_tracking