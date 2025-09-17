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
#############################################
# Classical Forecasting Functions (with CI handling)
#############################################

def compute_MOBShape_forecast(y_train, steps, ci_multiplier=1.00, dimension=None, chosen_metric=None):
    """
    """
    try:
        freq = "MS"
        last_val = y_train.iloc[-1]
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        filename = f"{chosen_metric}_MOBShape.csv"
        filepath = f"Outputs/MOBShape/{filename}"

        try:
            mob_df = pd.read_csv(filepath)
            
        except FileNotFoundError:
            print(f"File not found: {filepath}")    
            return None,None,None,None
        # Create future DataFrame
        y = pd.DataFrame({'Period': future_index})
        y['Dimension'] = dimension
        y['Vintage_Start'] = pd.to_datetime(y['Dimension'].astype(str).str[:4] + '-01-01', errors='coerce')

        y['MOB'] = ((y['Period'].dt.year - y['Vintage_Start'].dt.year) * 12 +
                    (y['Period'].dt.month - y['Vintage_Start'].dt.month))
        y = y.sort_values(by=['Dimension', 'MOB']) 
        y = y.merge(mob_df[['MOB', 'pct_change']], on='MOB', how='left')

        # Estimate volatility
        sigma_pct = mob_df['pct_change'].std()
        z = 1.645  # for 90% CI

        forecast_vals = []
        ci_lower = []
        ci_upper = []

        current_val = last_val
        cumulative_error = 0  # Start with zero uncertainty

        for step, pct in enumerate(y['pct_change']):
            # Use last known pct if current one is missing
            if pd.notnull(pct):
                current_pct = pct
            else:
                current_pct = 0  # If no known pct yet, assume no change

            # Apply percentage change
            current_val *= (1 + current_pct)

            # Growing uncertainty over time
            cumulative_error = np.sqrt(step + 1) * z * ci_multiplier * sigma_pct

            lower = current_val * (1 - cumulative_error)
            upper = current_val * (1 + cumulative_error)

            forecast_vals.append(current_val)
            ci_lower.append(lower)
            ci_upper.append(upper)

        # Final DataFrame
        df = pd.DataFrame({
            'Period': future_index,
            'Metric': forecast_vals,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })

        df['Methodology'] = "MOBShape_Forecast"
        return df, None, None, None

    except Exception as e:
        raise RuntimeError(f"compute_MOBShape_forecast error: {e}")

def compute_arima_forecast(y, forecast_periods,  ci_multiplier=1.00,arima_config=None):
    """
    ARIMA forecast with log-transform.
    Performs log1p(y) => auto_arima => inverse transform via expm1.
    Uses alpha=0.49 to yield a roughly 51% confidence interval.
    """
    try:
        log_transform = arima_config.get("log_transform", True)
        stepwise_search = arima_config.get("stepwise_search", True)
        include_seasonality = arima_config.get("include_seasonality", True)
        seasonal = True if include_seasonality != 'None' else False
        seasonal_periods = include_seasonality if include_seasonality != 'None' else 1

        if log_transform:
            y = np.log1p(y)

                
        model = auto_arima(
            y,
            seasonal=seasonal,
            m=seasonal_periods,
            stepwise=stepwise_search,            
            trace=False,
            error_action='ignore',
            suppress_warnings=True,
            alpha=0.10  # ~90% confidence interval
            #alpha=0.49  # ~51% confidence interval
        )

        fc_log, conf_int_log = model.predict(n_periods=forecast_periods, return_conf_int=True)
        if log_transform:
            fc = np.expm1(fc_log)
            conf_lower = np.expm1(conf_int_log[:, 0])
            conf_upper = np.expm1(conf_int_log[:, 1])
         
        else:
            fc = fc_log
            conf_lower = conf_int_log[:, 0]
            conf_upper = conf_int_log[:, 1]
        
        # Optionally adjust the intervals by ci_multiplier (default 1.0 means no extra scaling)
        ci_lower = fc - ci_multiplier * (fc - conf_lower)
        ci_upper = fc + ci_multiplier * (conf_upper - fc)
        last_date = y.index[-1]
        future_index = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                     periods=forecast_periods, freq='MS')
        df = pd.DataFrame({
            'Period': future_index,
            'Metric': fc,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
     
        df['Methodology'] = "ARIMA_Forecast"

        return df, model,None, None 
    except Exception as e:
        print(f"[ARIMA Exception] {type(e).__name__}: {e}")
        raise RuntimeError(f"compute_arima_forecast error: {e}")



def add_regressors_func(df, regressor_df, selected_regressors):
    df = df.copy()

    # Ensure 'ds' and 'Period' are datetime
    df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
    regressor_df['Period'] = pd.to_datetime(regressor_df['Period'], errors='coerce')

    # Validate selected regressors
    missing_cols = [col for col in selected_regressors if col not in regressor_df.columns]
    if missing_cols:
        raise ValueError(f"Missing regressors in CSV: {missing_cols}")

    if not selected_regressors:
        raise ValueError("No extra regressors found. 'selected_regressors' is empty.")

    # Merge selected regressors on 'ds' = 'Period'
    regressor_df = regressor_df[['Period'] + selected_regressors]
    df = df.merge(regressor_df, left_on='ds', right_on='Period', how='left').drop(columns=['Period'])

    return df

def compute_prophet_forecast(df, forecast_periods, prophet_cfg,dimension=None):
    """
    Forecast using classic Prophet.
    Expects a DataFrame with columns 'Period' and 'Metric'.
    """
    try:
        add_regressors = prophet_cfg.get("add_regressors", False)
        selected_regressors = prophet_cfg.get("selected_regressors", [])
        add_events = prophet_cfg.get("add_events", False)
        selected_events = prophet_cfg.get("selected_events", None)
        seasonality_mode = prophet_cfg.get("seasonality_mode", [])

        if seasonality_mode == 'None':
            yearly_seasonality=False
            seasonality_mode_use ='additive'
        else:
            yearly_seasonality = True
            seasonality_mode_use=seasonality_mode

        growth = prophet_cfg.get("growth", [])
        cap = prophet_cfg.get("cap", None)
        floor = prophet_cfg.get("floor", None)
        changepoint_range=prophet_cfg.get("changepoint_range",[])
        changepoint_prior_scale = prophet_cfg.get("changepoint_prior_scale",[])

        prophet_df = df.rename(columns={'Period': 'ds', 'Metric': 'y'}).sort_values('ds').copy()

        if add_regressors:
            regressor_df = pd.read_csv(f"Data/Holidays_regressors/Regressors_{dimension}.csv", parse_dates=['Period'])
            prophet_df = add_regressors_func(prophet_df, regressor_df, selected_regressors)

        if add_events and selected_events:          
            event_dfs = []
            for event_name in selected_events:
                file_path = f"Data/Holidays_regressors/{event_name}.csv"
                if os.path.exists(file_path):
                    dftt = pd.read_csv(file_path, parse_dates=['ds'])
                    event_dfs.append(dftt)
                else:
                    print(f"Event file not found: {file_path}")
            event_df = pd.concat(event_dfs, ignore_index=True) if event_dfs else pd.DataFrame()
        else:
            event_df = None

        if prophet_df['y'].dropna().shape[0] < 2:
            raise ValueError("Not enough data for Prophet")   
        
        prophet_df['ds'] = pd.to_datetime(prophet_df['ds'], errors='coerce')
        prophet_df["y"] = pd.to_numeric(prophet_df["y"], errors="coerce")

        model = Prophet(
                         yearly_seasonality=yearly_seasonality, weekly_seasonality=False,
                         daily_seasonality=False, seasonality_mode=seasonality_mode_use
                         ,interval_width=0.9,
                         growth = growth
                         ,changepoint_range=changepoint_range
                         ,changepoint_prior_scale=changepoint_prior_scale
                         ,holidays = event_df,
                        #  scaling='minmax'
                        )
        cap_value = prophet_df['y'].max() if cap == 'max' else cap

        prophet_df['cap'] = cap_value
        prophet_df['floor'] = floor

        if add_regressors:
            for reg in selected_regressors:
                model.add_regressor(reg)

        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=forecast_periods, freq='MS')
        if add_regressors:
            future = add_regressors_func(future, regressor_df, selected_regressors)
        future['cap'] = cap_value
        future['floor'] = floor

        forecast = model.predict(future)
        

        # Generate plots
        fig_components = model.plot_components(forecast)       
        fig_forecast = model.plot(forecast, figsize=(10, 4))
        ax = fig_forecast.gca()
        # Add changepoints
        add_changepoints_to_plot(ax, model, forecast)


        future_part = forecast[forecast['ds'] > prophet_df['ds'].max()].copy()
        future_part = future_part[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(
            columns={'ds': 'Period', 'yhat': 'Metric', 'yhat_lower': 'CI_lower', 'yhat_upper': 'CI_upper'}
        )
        future_part['Methodology'] = "Prophet_Forecast"

            # Get regressor coefficients (if applicable)
        coeffs = regressor_coefficients(model) if add_regressors else None
        
        return future_part, model, fig_forecast, fig_components

    except Exception as e:
        raise RuntimeError(f"compute_prophet_forecast error: {e}")


def compute_naive_forecast(y_train, steps, ci_multiplier=1.00):
    """
    Naive forecast using the last observed value.
    """
    try:
        freq = "MS"
        last_val = y_train.iloc[-1]
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        forecast_vals = np.array([last_val] * steps)
        sigma = y_train.diff().std()
        z = 1.645 # for 90% CI, or 1.960 for 95%, 
        ci_lower = forecast_vals - z * ci_multiplier * sigma * np.sqrt(np.arange(1, steps+1))
        ci_upper = forecast_vals + z * ci_multiplier * sigma * np.sqrt(np.arange(1, steps+1))
        df = pd.DataFrame({
            'Period': future_index,
            'Metric': forecast_vals,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        df['Methodology'] = "Naive_Forecast"
        return df, None, None, None
    except Exception as e:
        raise RuntimeError(f"compute_naive_forecast error: {e}")

def compute_ses_forecast(y, y_train, steps, ci_multiplier=1.00):
    """
    Simple Exponential Smoothing forecast.
    """
    try:
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing
        freq = "MS"
        if isinstance(y_train, pd.DataFrame):
            y_train = y_train.iloc[:, 0]
        y_train = y_train.squeeze()
        model = SimpleExpSmoothing(y_train).fit()
        fcast = model.forecast(steps=steps)
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        fcast.index = future_index
        sigma = (y_train - model.fittedvalues).std()
        z = 1.645 # for 90% CI, or 1.960 for 95%, 
        ci_lower = [fcast.iloc[i-1] - z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        ci_upper = [fcast.iloc[i-1] + z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        df = pd.DataFrame({
            'Period': fcast.index,
            'Metric': fcast.values,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        df['Methodology'] = "SES_Forecast"
        fig_forecast = None
        fig_components =None
        return df, model,fig_forecast, fig_components 
    except Exception as e:
        raise RuntimeError(f"compute_ses_forecast error: {e}")

def compute_holt_forecast(y, y_train, steps, ci_multiplier=1.00):
    """
    Holt's Linear Trend forecast.
    """
    try:
        from statsmodels.tsa.holtwinters import Holt
        freq = "MS"
        model = Holt(y_train).fit()
        fcast = model.forecast(steps=steps)
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        fcast.index = future_index
        sigma = (y_train - model.fittedvalues).std()
        z = 1.645 # for 90% CI, or 1.960 for 95%, 
        ci_lower = [fcast.iloc[i-1] - z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        ci_upper = [fcast.iloc[i-1] + z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        df = pd.DataFrame({
            'Period': fcast.index,
            'Metric': fcast.values,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        df['Methodology'] = "Holt_Forecast"
        fig_forecast = None
        fig_components =None
        return df, model,fig_forecast, fig_components 
    except Exception as e:
        raise RuntimeError(f"compute_holt_forecast error: {e}")

def compute_hw_forecast(y, y_train, steps,  ci_multiplier=1.00,hw_cfg=None):
    """
    Holt-Winters (Triple Exponential Smoothing) forecast.
    """
    try:
        trend = hw_cfg.get("trend", "additive")
        include_seasonality = hw_cfg.get("include_seasonality", False)

# Correct mapping
        trend_use = 'add' if trend == 'additive' else 'mul'
        seasonal = trend_use if include_seasonality else None
        seasonal_periods = include_seasonality if include_seasonality != 'None' else None
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        freq = "MS"
        try:
            model = ExponentialSmoothing(
                y_train,
                trend=trend_use,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods
            ).fit()
        except ValueError as e:
            if "Cannot compute initial seasonals" in str(e):
                return compute_holt_forecast(y, y_train, steps, ci_multiplier)
            else:
                raise e
        fcast = model.forecast(steps=steps)
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        fcast.index = future_index
        sigma = (y_train - model.fittedvalues).std()
        z = 1.645 # for 90% CI, or 1.960 for 95%, 
        ci_lower = [fcast.iloc[i-1] - z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        ci_upper = [fcast.iloc[i-1] + z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        df = pd.DataFrame({
            'Period': fcast.index,
            'Metric': fcast.values,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        df['Methodology'] = "Holt-Winters_Forecast"
        fig_forecast = None
        fig_components =None
        return df, model,fig_forecast, fig_components 
    except Exception as e:
        raise RuntimeError(f"compute_hw_forecast error: {e}")

def compute_mc_forecast(y_train, steps, num_simulations=1000000, ci_multiplier=1.00):
    """
    Monte Carlo forecast using random sampling from historical differences.
    Uses the 10th and 90th percentiles for confidence intervals.
    """
    try:
        freq = "MS"
        last_val = y_train.iloc[-1]
        changes = y_train.diff().dropna().values
        sims = np.random.choice(changes, size=(num_simulations, steps))
        sims = np.cumsum(sims, axis=1)
        sims = last_val + sims
        median_fc = np.median(sims, axis=0)
        ci_lower = np.percentile(sims, 5, axis=0) * ci_multiplier
        ci_upper = np.percentile(sims, 95, axis=0) * ci_multiplier
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        df = pd.DataFrame({
            'Period': future_index,
            'Metric': median_fc,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        df['Methodology'] = "Monte_Carlo_Forecast"
        fig_forecast = None
        fig_components =None
        model=None
        return df, model,fig_forecast, fig_components 
    except Exception as e:
        raise RuntimeError(f"compute_mc_forecast error: {e}")

########################################
# Modern Forecasting Methods
########################################



def compute_neuralprophet_forecast(y, forecast_periods,np_cfg,dimension=None):
    """
    Forecast using NeuralProphet with residual-based confidence intervals.
    Expects y as a Series indexed by datetime.
    Returns:
        fc: forecast dataframe with CI
        model: trained NeuralProphet model
        fig_forecast: None
        fig_components: None
    """
    print("📦 Importing NeuralProphet...")
    try:
        from neuralprophet import NeuralProphet
    except ImportError:
        raise ImportError("❌ NeuralProphet not found. Please install it with: pip install neuralprophet")

    import numpy as np
    import pandas as pd
    add_regressors = np_cfg.get("add_regressors", False)
    selected_regressors = np_cfg.get("selected_regressors", None)
    n_lags = np_cfg.get("n_lags", None)
    changepoint_range_np = np_cfg.get("changepoint_range_np", None)
    trend_reg = np_cfg.get("trend_reg", None)
    if trend_reg==0.0:
        trend_reg=0
    # Prepare data
    df = y.reset_index()
    df.columns = ["ds", "y"]



    if add_regressors:
        regressor_df = pd.read_csv(f"Data/Holidays_regressors/Regressors_{dimension}.csv", parse_dates=['Period'])
        last_date = df["ds"].max()
        first_date = df["ds"].min()
        regressor_subset = regressor_df[    (regressor_df["Period"] <= last_date) & (regressor_df["Period"] >= first_date)]  # Check each selected regressor for variability
        static_regressors = [
            reg for reg in selected_regressors
            if regressor_subset[reg].nunique(dropna=False) <= 1
        ]
        if len(static_regressors) >0:
            add_regressors = False
    if add_regressors:

        df = add_regressors_func(df, regressor_df, selected_regressors)


    # Train model


    forecast_periods = min(forecast_periods,len(df))

    try:
        model = NeuralProphet(n_forecasts=forecast_periods,n_lags=n_lags,changepoints_range=changepoint_range_np, trend_reg=trend_reg)
    except Exception as e:
        print("🚨 An error occurred during model setup or training:")
    
    if add_regressors:
        for reg in selected_regressors:
            model.add_future_regressor(reg)
    try:
        model.fit(df, freq='MS', progress='bar')
    except Exception as e:
        print("🚨 An error occurred during model setup or training:")

    # Predict on training data to get residuals

    train_forecast = model.predict(df)

    residuals = df["y"] - train_forecast["yhat1"]
    std_dev = residuals.std()

    # Forecast future
    last_date = df['ds'].iloc[-1]
    future_index = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=forecast_periods, freq='MS')
    dffut = pd.DataFrame({  'ds': future_index,    'y': None      })


    if add_regressors:
        dffut = add_regressors_func(dffut, regressor_df, selected_regressors)
   
    all_df = pd.concat([df, dffut], ignore_index=True)
    

    forecast = model.predict(all_df)

    fig_components = model.plot_components(forecast)
    fig_forecast = model.plot(forecast, figsize=(10, 4))

    # Extract forecasted months
    fc = forecast[["ds", "yhat1"]].iloc[-forecast_periods:].copy()  
    fc.rename(columns={"ds": "Period", "yhat1": "Metric"}, inplace=True)


    if n_lags>0:
        forecast_steps = [f"yhat{i+1}" for i in range(forecast_periods)]
        fc_rows = forecast.tail(forecast_periods).copy()

        # Build a clean forecast DataFrame
        fc = pd.DataFrame({
            "Period": fc_rows["ds"].values,
            "Metric": [fc_rows.iloc[i][forecast_steps[i]] for i in range(forecast_periods)]
        })

    # Random walk-based CI
    freq = "MS"
    last_val = y.iloc[-1]
    start_date = y.index[-1] + pd.DateOffset(months=1)
    future_index = pd.date_range(start=start_date, periods=forecast_periods, freq=freq)    

    sigma = y.diff().std()
    z = 1.645   #  90% CI
    ci_multiplier=1
    ci_lower = fc["Metric"] - z * ci_multiplier * sigma * np.sqrt(np.arange(1, forecast_periods + 1))
    ci_upper = fc["Metric"] + z * ci_multiplier * sigma * np.sqrt(np.arange(1, forecast_periods + 1))

    fc["CI_lower"] = ci_lower
    fc["CI_upper"] = ci_upper
    fc["Methodology"] = "NeuralProphet_Forecast"

    print("🎯 Forecasting complete with residual-based confidence intervals.")
    return fc, model,fig_forecast, fig_components


########################################
# Unified Forecast Function (Approach A)
########################################

def call_method(method_name, y_train, ci_multiplier,  model_settings,n_periods ,dimension=None,chosen_metric=None):
    """Call the appropriate forecasting function based on method_name."""
        # Extract global options
    if method_name == "MOBShape_Forecast":
        return compute_MOBShape_forecast(y_train, n_periods, ci_multiplier=ci_multiplier, dimension=dimension, chosen_metric=chosen_metric)

    elif method_name == "ARIMA_Forecast":
        arima_cfg = model_settings.get("ARIMA_Forecast", {}) if model_settings else {}
        return compute_arima_forecast(y_train, n_periods,  ci_multiplier,arima_cfg)
    elif method_name == "Prophet_Forecast":
        try:
            prophet_cfg = model_settings.get("Prophet_Forecast", {}) if model_settings else {}
            print(f"[Prophet Config] → {prophet_cfg}")
            df_input = y_train.reset_index()
            print(f"[Prophet Input Data] →\n{df_input.head()}")
            return compute_prophet_forecast(df_input, n_periods, prophet_cfg,dimension=dimension)
        except Exception as e:
            print(f"[Prophet_Forecast] failed inside call_method: {e}")
            raise  # re-raise to let outer try-except catch it too
    elif method_name == "Naive_Forecast":
        return compute_naive_forecast(y_train, n_periods, ci_multiplier)
    elif method_name == "SES_Forecast":
        return compute_ses_forecast(y_train, y_train, n_periods, ci_multiplier)
    elif method_name == "Holt_Forecast":
        return compute_holt_forecast(y_train, y_train, n_periods, ci_multiplier)
    elif method_name == "Holt-Winters_Forecast":
        hw_cfg = model_settings.get("Holt-Winters_Forecast", {}) if model_settings else {}
        return compute_hw_forecast(y_train, y_train, n_periods,  ci_multiplier,hw_cfg)
    elif method_name == "Monte Carlo_Forecast":
        return compute_mc_forecast(y_train, n_periods, num_simulations=1000, ci_multiplier=ci_multiplier)
    elif method_name == "NeuralProphet_Forecast":        
        np_cfg= model_settings.get("NeuralProphet_Forecast", {}) if model_settings else {}
        print(f"[NeuralProphet Config] → {np_cfg}")
        return compute_neuralprophet_forecast(y_train, n_periods,np_cfg,dimension=dimension)
    else:
        raise ValueError(f"Unknown forecasting method: {method_name}")  

def run_all_forecasts_unified(
    y,
    cv_settings,
    forecast_options,
    model_settings,
    methods_to_run=None,
    progress_callback=None,
    message_callback=None,
    dimension = None,
    chosen_metric =None
):
    
 
    """
    Runs both evaluation and production forecasts for each selected forecasting method.
    For each method:
      - Trains on the first 80% of the data to generate an evaluation forecast.
      - Trains on the full series to generate a production forecast.
    Returns a dictionary with keys:
      "evaluation_forecasts": {method: forecast_df, ...}
      "production_forecasts": {method: forecast_df, ...}
    """
    print(f"Running unified forecasts for methods: {methods_to_run}")
    print(f"Input series length: {len(y)}")

    # Extract global options
    forecast_periods = forecast_options["forecast_periods"]

    ci_multiplier = forecast_options["ci_multiplier"]

    use_cv = cv_settings["use_cv"]
    min_train_size = cv_settings["min_train_size"]
    n_splits = cv_settings["n_splits"]
    use_fixed_window = cv_settings["use_fixed_window"]
    use_fixed_horizon = cv_settings["use_fixed_horizon"]
    forecast_horizon = cv_settings["forecast_horizon"]
    exclude_first_year = forecast_options["exclude_first_year"]
    exclude_first_2year = forecast_options["exclude_first_2year"]
    exclude_first_3year = forecast_options["exclude_first_3year"]
    exclude_pre2020=forecast_options["exclude_pre2020"]
    eval_window =forecast_options["eval_window"]

    if exclude_first_year:
        start_date = pd.to_datetime(dimension[:4] + '-01-01', errors='coerce')
    # Add one year
        cutoff_date = start_date + pd.DateOffset(years=1)
        y = y[y.index >= cutoff_date]
    if exclude_first_2year:
        start_date = pd.to_datetime(dimension[:4] + '-01-01', errors='coerce')
        cutoff_date = start_date + pd.DateOffset(years=2)
        y = y[y.index >= cutoff_date]
    if exclude_first_3year:
        start_date = pd.to_datetime(dimension[:4] + '-01-01', errors='coerce')
        cutoff_date = start_date + pd.DateOffset(years=3)
        y = y[y.index >= cutoff_date]


    if exclude_pre2020:
        y = y[y.index >= pd.Timestamp('2021-01-01')]
        
  
    
    if methods_to_run is None:
        methods_to_run = [
            "ARIMA_Forecast", "Prophet_Forecast", "Naive_Forecast",
            "SES_Forecast", "Holt_Forecast", "Holt-Winters_Forecast",
             "NeuralProphet_Forecast", "MOBShape_Forecast"
        ]
    

    eval_results = {}
    prod_results = {}     
    y_prod = y                           # Full data for production model

    total_methods = len(methods_to_run)
    for i, method in enumerate(methods_to_run):
        print(f"\n--- Starting method: {method} ---")
        if progress_callback:
            progress_callback(int((i/total_methods)*100))
        if message_callback:
            message_callback(f"Running {method} evaluation forecast...")
        try:

            rmse_scores = []
            mape_scores = []

            if use_cv:
                for split in range(n_splits):
                    if use_fixed_window:
                        train_start = split
                        train_end = train_start + min_train_size
                    else:
                        train_start = 0
                        train_end = min_train_size + split

                    test_start = train_end

                    if use_fixed_horizon:
                        test_end = test_start + forecast_horizon
                        if test_end > len(y):
                            break  # not enough data left
                    else:
                        test_end = len(y)

                    y_eval = y.iloc[train_start:train_end]
                    y_test = y.iloc[test_start:test_end]
                    horizon = len(y_test)

                    if horizon < 1:
                                continue  # skip if nothing to predict

                    try:
                        df_eval, model, fig_forecast, fig_components = call_method(method, y_eval,ci_multiplier, 
                                                                                    model_settings , n_periods=horizon,dimension=dimension, chosen_metric=chosen_metric)
                        if df_eval.empty or "Metric" not in df_eval:
                            print(f"{method} returned empty forecast — check input values!")
                        actual = y_test.values
                        predicted = df_eval['Metric'].values[:len(actual)]

                        rmse = np.sqrt(mean_squared_error(actual, predicted))
                        mape = np.mean(np.abs((actual - predicted) / actual)) * 100

                        # print(f"[Split {split+1}] {method} → RMSE: {rmse:.4f}, MAPE: {mape:.2f}%")

                        rmse_scores.append(rmse)
                        mape_scores.append(mape)

                    except Exception as e:
                        print(f"[Split {split+1}] {method} failed: {e}")
                        continue



            else:
                if eval_window == '80-20 Split':
                    # Simple 80/20 split
                    split_idx = int(len(y) * 0.8)
                    y_eval = y.iloc[:split_idx]
                    y_test = y.iloc[split_idx:]
                    horizon = len(y_test)
                elif eval_window == 'latest 12 month actuals':
                    y_eval = y.iloc[:-12]
                    y_test = y.iloc[-12:]
                    horizon = len(y_test)                
                else:
                    y_eval = y.iloc[:-5]
                    y_test = y.iloc[-5:]
                    horizon = len(y_test)

                if horizon < 1:
                    continue  # skip if nothing to predict

                try:
                    print(f"\n---********************************** Starting EVAL: {method} ---")
                    df_eval, model, fig_forecast, fig_components = call_method(method, y_eval,  ci_multiplier,  model_settings ,n_periods=horizon,dimension=dimension, chosen_metric=chosen_metric)

                    actual = y_test.values
                    predicted = df_eval['Metric'].values[:len(actual)]

                    rmse = np.sqrt(mean_squared_error(actual, predicted))
                    mape = np.mean(np.abs((actual - predicted) / actual)) * 100

                    rmse_scores.append(rmse)
                    mape_scores.append(mape)
                    # print(f"=================sdafasdfds=======asdfdsaf======{rmse_scores}")
                except Exception as e:
                    # print(f"[Split {split+1}] {method} failed: {e}")
                    continue

            # Average results over splits (if not doing CV this will jsut be value for the 80/20 split)
            if rmse_scores:
                avg_rmse = np.mean(rmse_scores)
                avg_mape = np.mean(mape_scores)
                # print(f"{method} CV AVG → RMSE: {avg_rmse:.4f}, MAPE: {avg_mape:.2f}%")

                eval_results[method] = {
                    "forecast_df": df_eval,  # last fold’s forecast
                    "RMSE": avg_rmse,
                    "MAPE": avg_mape,
                    "RMSE_splits": rmse_scores,
                    "MAPE_splits": mape_scores,
                    "fig_forecast": fig_forecast,
                    "fig_components": fig_components
                }
                # print(f"---------------------------------------------{eval_results[method]}")
            else:
                print(f" No successful evaluations for {method}")





        except Exception as e:
            if message_callback:
                message_callback(f"{method} evaluation failed: {e}")
        

        print(f"\n---********************************** Starting PROD: {method} ---")
        if message_callback:
            message_callback(f"Running {method} production forecast...")
        try:
            print(f"\n---********************************** Starting PROD: {method} ---")
            
            df_prod, model, fig_forecast, fig_components = call_method(method, y_prod,ci_multiplier,  
                                                                       model_settings,n_periods=forecast_periods ,dimension=dimension, chosen_metric=chosen_metric)
            print(f"\n---********************************** ENDING PROD: {method} ---")
            print(f"*************************---------************{df_prod}")
            if fig_forecast:
                print(f"{method} production fig_forecast generated.")
            else:
                print(f"{method} production fig_forecast is empty or None.")

            if fig_components:
                print(f"{method} production fig_components generated.")
            else:
                print(f"{method} production fig_components is empty or None.")
            # print(f"{method} production forecast shape: {df_prod.shape}")
            # print(f"{method} production forecast preview:\n{df_prod.head()}")
            prod_results[method] = {
                "forecast_df": df_prod,
                "fig_forecast": fig_forecast,
                "fig_components": fig_components
            }
            
        except Exception as e:
            # print(f"{method} production forecast failed with error: {e}")
            if message_callback:
                message_callback(f"{method} production failed: {e}")
                
    if progress_callback:
        progress_callback(100)
    if message_callback:
        message_callback("Unified forecasting complete.")
    return {"evaluation_forecasts": eval_results, "production_forecasts": prod_results}