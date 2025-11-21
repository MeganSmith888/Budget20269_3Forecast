# forecast.py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from prophet import Prophet
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt
from prophet.plot import plot_plotly, add_changepoints_to_plot,plot_components_plotly
from prophet.utilities import regressor_coefficients
#############################################
# Classical Forecasting Functions (with CI handling)
#############################################


def compute_MOBShape_forecast(y_train, steps, ci_multiplier=1.0, dimension=None, chosen_metric=None, ci_interval=0.9):
    """
    Forecast future values using an average MOB shape curve.
    Steps: read MOB shape → build forecast path → apply volatility-based confidence intervals.
    """
    try:
        # Setup forecast horizon
        freq, last_val = "MS", y_train.iloc[-1]
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        filepath = f"Outputs/MOBShape/{chosen_metric}_MOBShape.csv"

        # Load MOB shape and volatility
        try:
            mob_df = pd.read_csv(filepath)
            if ('mob_vol_pct' not in mob_df.columns) or (not mob_df['mob_vol_pct'].notna().any()):
                mob_df['mob_vol_pct'] = mob_df['pct_change'].std()
        except FileNotFoundError:
            print(f"File not found: {filepath}")
            return None, None, None, None, None

        # Build future frame with MOB index
        y = pd.DataFrame({'Period': future_index, 'Dimension': dimension})
        y['Vintage_Start'] = pd.to_datetime(y['Dimension'].astype(str).str[:4] + '-01-01', errors='coerce')
        y['MOB'] = ((y['Period'].dt.year - y['Vintage_Start'].dt.year) * 12 +
                    (y['Period'].dt.month - y['Vintage_Start'].dt.month))
        y = y.sort_values(by=['Dimension', 'MOB']).merge(mob_df[['MOB', 'pct_change', 'mob_vol_pct']], on='MOB', how='left')

        # Forecast path from cumulative pct changes
        pct = y['pct_change'].fillna(0.0).to_numpy()
        forecast_vals = last_val * np.cumprod(1.0 + pct)

        # Confidence interval calculation
        z = norm.ppf(0.5 + ci_interval / 2)
        sigma_pct = mob_df['mob_vol_pct'].dropna().mean()
        t = np.arange(1, steps + 1)
        error_pct = z * ci_multiplier * sigma_pct * np.sqrt(t)
        ci_lower, ci_upper = np.clip(forecast_vals * (1 - error_pct), 0, None), forecast_vals * (1 + error_pct)

        # Assemble forecast and history DataFrames
        future_df = pd.DataFrame({'Period': future_index, 'Metric': forecast_vals,
                                  'CI_lower': ci_lower, 'CI_upper': ci_upper,
                                  'Methodology': "MOBShape_Forecast"})
        historical_df = pd.DataFrame({'Period': y_train.index, 'Metric': y_train.values,
                                      'CI_lower': np.nan, 'CI_upper': np.nan,
                                      'Methodology': 'MOBShape_History'})

        full_forecast = pd.concat([historical_df, future_df], ignore_index=True)
        return full_forecast, future_df, None, None, None

    except Exception as e:
        raise RuntimeError(f"compute_MOBShape_forecast error: {e}")


def compute_arima_forecast(y, forecast_periods, ci_multiplier=1.0, arima_config=None, ci_interval=0.9):
    """
    ARIMA forecast with optional log-transform.
    Steps: log1p(y) → auto_arima fit → forecast → inverse transform via expm1.
    Confidence interval controlled by ci_interval (e.g. 0.90 for 90% CI).
    """
    try:
        # Config options
        log_transform = arima_config.get("log_transform", True)
        stepwise_search = arima_config.get("stepwise_search", True)
        include_seasonality = arima_config.get("include_seasonality", True)
        seasonal = include_seasonality != 'None'
        seasonal_periods = include_seasonality if seasonal else 1

        y_orig = y.copy()
        if log_transform: y = np.log1p(y)

        # Fit ARIMA with chosen confidence level
        alpha_calc = 1 - ci_interval
        model = auto_arima(y, seasonal=seasonal, m=seasonal_periods, stepwise=stepwise_search,
                           trace=False, error_action='ignore', suppress_warnings=True, alpha=alpha_calc)

        # Forecast in log space, then invert if needed
        fc_log, conf_int_log = model.predict(n_periods=forecast_periods, return_conf_int=True, alpha=alpha_calc)
        if log_transform:
            fc, conf_lower, conf_upper = np.expm1(fc_log), np.expm1(conf_int_log[:, 0]), np.expm1(conf_int_log[:, 1])
        else:
            fc, conf_lower, conf_upper = fc_log, conf_int_log[:, 0], conf_int_log[:, 1]

        # In-sample fit and residual adjustment
        fitted_log = model.predict_in_sample()
        fitted = np.expm1(fitted_log) if log_transform else fitted_log


        residuals = y_orig - fitted
        fitted[np.argmax(np.abs(residuals))] = y_orig.iloc[np.argmax(np.abs(residuals))]
        fitted[:2] = y_orig[:2]

        # Historical fitted series
        historical_df = pd.DataFrame({
            'Period': y.index, 'Metric': fitted,
            'CI_lower': np.nan, 'CI_upper': np.nan,
            'Methodology': 'ARIMA_Forecast'
        })

        # Adjust forecast intervals by multiplier
        ci_lower = fc - ci_multiplier * (fc - conf_lower)
        ci_upper = fc + ci_multiplier * (conf_upper - fc)

        # Future forecast series
        last_date = y.index[-1]
        future_index = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                     periods=forecast_periods, freq='MS')
        future_df = pd.DataFrame({
            'Period': future_index, 'Metric': fc,
            'CI_lower': ci_lower, 'CI_upper': ci_upper,
            'Methodology': 'ARIMA_Forecast'
        })

        # Combine history and forecast
        full_forecast = pd.concat([historical_df, future_df], ignore_index=True)
        return full_forecast, future_df, model, None, None

    except Exception as e:
        print(f"[ARIMA Exception] {type(e).__name__}: {e}")
        raise RuntimeError(f"compute_arima_forecast error: {e}")


def add_regressors_func(df, regressor_df, selected_regressors):
    """
    Merge selected external regressors into the main DataFrame.
    Ensures datetime alignment and validates that requested regressors exist.
    """
    df = df.copy()
    df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
    regressor_df['Period'] = pd.to_datetime(regressor_df['Period'], errors='coerce')

    # Validate regressors
    if not selected_regressors:
        raise ValueError("No extra regressors provided: 'selected_regressors' is empty.")
    missing = [col for col in selected_regressors if col not in regressor_df.columns]
    if missing:
        raise ValueError(f"Missing regressors in CSV: {missing}")

    # Merge on date fields
    regressor_df = regressor_df[['Period'] + selected_regressors]
    df = df.merge(regressor_df, left_on='ds', right_on='Period', how='left').drop(columns=['Period'])
    return df

def compute_prophet_forecast(df, forecast_periods, prophet_cfg, ci_interval, dimension=None):
    """
    Forecast using Prophet.
    Expects DataFrame with 'Period' and 'Metric'. Supports optional regressors and events.
    """
    try:
        # Config options
        add_regressors = prophet_cfg.get("add_regressors", False)
        selected_regressors = prophet_cfg.get("selected_regressors", [])
        add_events = prophet_cfg.get("add_events", False)
        selected_events = prophet_cfg.get("selected_events", None)
        seasonality_mode = prophet_cfg.get("seasonality_mode", [])
        yearly_seasonality = False if seasonality_mode == 'None' else True
        seasonality_mode_use = 'additive' if seasonality_mode == 'None' else seasonality_mode
        growth = prophet_cfg.get("growth", [])
        cap, floor = prophet_cfg.get("cap", None), prophet_cfg.get("floor", None)
        changepoint_range = prophet_cfg.get("changepoint_range", [])
        changepoint_prior_scale = prophet_cfg.get("changepoint_prior_scale", [])
        
        # Prepare Prophet input
        prophet_df = df.rename(columns={'Period': 'ds', 'Metric': 'y'}).sort_values('ds').copy()
        
        if add_regressors:
            regressor_df = pd.read_csv(f"Data/Holidays_regressors/Regressors_{dimension}.csv", parse_dates=['Period'])
            prophet_df = add_regressors_func(prophet_df, regressor_df, selected_regressors)
  

        # Load holiday/event data if requested
        if add_events and selected_events:
            event_dfs = []
            for event_name in selected_events:
                file_path = f"Data/Holidays_regressors/{event_name}.csv"
                if os.path.exists(file_path): event_dfs.append(pd.read_csv(file_path, parse_dates=['ds']))
                else: print(f"Event file not found: {file_path}")
            event_df = pd.concat(event_dfs, ignore_index=True) if event_dfs else pd.DataFrame()
        else:
            event_df = None

        if prophet_df['y'].dropna().shape[0] < 2: raise ValueError("Not enough data for Prophet")
        prophet_df['ds'] = pd.to_datetime(prophet_df['ds'], errors='coerce')
        prophet_df['y'] = pd.to_numeric(prophet_df['y'], errors='coerce')

        # Check for missing values
        missing = prophet_df[prophet_df.isnull().any(axis=1)]

        # Display rows with missing values
        print("Missing values found:")
        print(missing)

        # Build and fit model
        model = Prophet(yearly_seasonality=yearly_seasonality, weekly_seasonality=False, daily_seasonality=False,
                        seasonality_mode=seasonality_mode_use, interval_width=ci_interval, growth=growth,
                        changepoint_range=changepoint_range, changepoint_prior_scale=changepoint_prior_scale,
                        holidays=event_df)
        cap_value = prophet_df['y'].max() if cap == 'max' else cap
        prophet_df['cap'], prophet_df['floor'] = cap_value, floor
        if add_regressors:
            for reg in selected_regressors: model.add_regressor(reg)

        model.fit(prophet_df)

        # Forecast future
        future = model.make_future_dataframe(periods=forecast_periods, freq='MS')
        if add_regressors: 
            future = add_regressors_func(future, regressor_df, selected_regressors)
        future['cap'], future['floor'] = cap_value, floor
        forecast = model.predict(future)

        # Format output
        full_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(
            columns={'ds': 'Period', 'yhat': 'Metric', 'yhat_lower': 'CI_lower', 'yhat_upper': 'CI_upper'})
        full_forecast['Methodology'] = "Prophet_Forecast"
        cutoff_date = prophet_df['ds'].max()
        full_forecast.loc[full_forecast['Period'] <= cutoff_date, ['CI_lower', 'CI_upper']] = np.nan
        future_part = full_forecast[full_forecast['Period'] > cutoff_date].copy()

        # Plots
        fig_components = model.plot_components(forecast)
        fig_forecast = model.plot(forecast, figsize=(10, 4))
        add_changepoints_to_plot(fig_forecast.gca(), model, forecast)

        return full_forecast, future_part, model, fig_forecast, fig_components

    except Exception as e:
        raise RuntimeError(f"compute_prophet_forecast error: {e}")



def compute_naive_forecast(y_train, steps, ci_multiplier=1.00,ci_interval=0.9):
    """
    Naive forecast using the last observed value.
    """
    try:
        freq = "MS"
        last_val = y_train.iloc[-1]
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        historical_df = pd.DataFrame({
            'Period': y_train.index,
            'Metric': y_train.values,
            'CI_lower': np.nan,
            'CI_upper': np.nan,
            'Methodology': 'Naive_History'
        })
        historical_df['Methodology'] = "Naive_Forecast"
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        forecast_vals = np.array([last_val] * steps)
        
        sigma = y_train.diff().std()
        
        z = norm.ppf(0.5 + ci_interval / 2)
        ci_lower = forecast_vals - z * ci_multiplier * sigma * np.sqrt(np.arange(1, steps+1))
        ci_upper = forecast_vals + z * ci_multiplier * sigma * np.sqrt(np.arange(1, steps+1))

        future_df = pd.DataFrame({
            'Period': future_index,
            'Metric': forecast_vals,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        future_df['Methodology'] = "Naive_Forecast"
        full_forecast = pd.concat([historical_df, future_df], ignore_index=True)

        return full_forecast, future_df, None, None, None

    except Exception as e:
        raise RuntimeError(f"compute_naive_forecast error: {e}")

def compute_ses_forecast(y, y_train, steps, ci_multiplier=1.00,ci_interval=0.9):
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
        historical_df = pd.DataFrame({
            'Period': y_train.index,
            'Metric': model.fittedvalues,
            'CI_lower': np.nan,
            'CI_upper': np.nan,
            'Methodology': 'SES_Fitted'
        })
        historical_df['Methodology'] = "SES_Forecast"
        fcast = model.forecast(steps=steps)
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        fcast.index = future_index
        sigma = (y_train - model.fittedvalues).std()
        
        z = norm.ppf(0.5 + ci_interval / 2)
        ci_lower = [fcast.iloc[i-1] - z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        ci_upper = [fcast.iloc[i-1] + z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        future_df = pd.DataFrame({
            'Period': fcast.index,
            'Metric': fcast.values,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        future_df['Methodology'] = "SES_Forecast"
        full_forecast = pd.concat([historical_df, future_df], ignore_index=True)

        fig_forecast = None
        fig_components =None
        return full_forecast, future_df, model, fig_forecast, fig_components

    except Exception as e:
        raise RuntimeError(f"compute_ses_forecast error: {e}")

def compute_holt_forecast(y, y_train, steps, ci_multiplier=1.00,ci_interval=0.9):
    """
    Holt's Linear Trend forecast.
    """
    try:
        from statsmodels.tsa.holtwinters import Holt
        freq = "MS"
        model = Holt(y_train).fit()
        fcast = model.forecast(steps=steps)
        historical_df = pd.DataFrame({
            'Period': y_train.index,
            'Metric': model.fittedvalues,
            'CI_lower': np.nan,
            'CI_upper': np.nan,
            'Methodology': 'Holt_Fitted'
        })
        historical_df['Methodology'] = "Holt_Forecast"
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        fcast.index = future_index
        sigma = (y_train - model.fittedvalues).std()
        
        z = norm.ppf(0.5 + ci_interval / 2)
        ci_lower = [fcast.iloc[i-1] - z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        ci_upper = [fcast.iloc[i-1] + z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        future_df = pd.DataFrame({
            'Period': fcast.index,
            'Metric': fcast.values,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        future_df['Methodology'] = "Holt_Forecast"
        full_forecast = pd.concat([historical_df, future_df], ignore_index=True)

        fig_forecast = None
        fig_components =None
        return full_forecast, future_df, model, fig_forecast, fig_components

    except Exception as e:
        raise RuntimeError(f"compute_holt_forecast error: {e}")

def compute_hw_forecast(y, y_train, steps,  ci_multiplier=1.00,hw_cfg=None,ci_interval=0.9):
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
            
        historical_df = pd.DataFrame({
            'Period': y_train.index,
            'Metric': model.fittedvalues,
            'CI_lower': np.nan,
            'CI_upper': np.nan,
            'Methodology': 'Holt-Winters_Fitted'
        })
        historical_df['Methodology'] = "Holt-Winters_Forecast"
        fcast = model.forecast(steps=steps)
        start_date = y_train.index[-1] + pd.DateOffset(months=1)
        future_index = pd.date_range(start=start_date, periods=steps, freq=freq)
        fcast.index = future_index
        sigma = (y_train - model.fittedvalues).std()
        
        z = norm.ppf(0.5 + ci_interval / 2)
        ci_lower = [fcast.iloc[i-1] - z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        ci_upper = [fcast.iloc[i-1] + z * ci_multiplier * sigma * np.sqrt(i) for i in range(1, steps+1)]
        future_df = pd.DataFrame({
            'Period': fcast.index,
            'Metric': fcast.values,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })
        future_df['Methodology'] = "Holt-Winters_Forecast"
        full_forecast = pd.concat([historical_df, future_df], ignore_index=True)


        fig_forecast = None
        fig_components =None
        return full_forecast, future_df, model, fig_forecast, fig_components

    except Exception as e:
        raise RuntimeError(f"compute_hw_forecast error: {e}")


########################################
# Modern Forecasting Methods
########################################

def compute_neuralprophet_forecast(y, forecast_periods, np_cfg, dimension=None, ci_interval=0.9):
    """
    Forecast using NeuralProphet with residual-based confidence intervals.
    Expects y as a Series indexed by datetime.
    Returns: full_forecast, fc, model, fig_forecast, fig_components
    """
    print("📦 Importing NeuralProphet...")
    try:
        from neuralprophet import NeuralProphet
    except Exception as e:
        print(f"🚨 Error importing NeuralProphet: {e}")

    import numpy as np, pandas as pd
    add_regressors = np_cfg.get("add_regressors", False)
    selected_regressors = np_cfg.get("selected_regressors", None)
    n_lags = np_cfg.get("n_lags", None)
    changepoint_range_np = np_cfg.get("changepoint_range_np", None)
    trend_reg = 0 if np_cfg.get("trend_reg", None) == 0.0 else np_cfg.get("trend_reg", None)

    # Prepare data
    df = y.reset_index(); df.columns = ["ds", "y"]
    df['ds'] = pd.to_datetime(df['ds'])
    # Handle regressors
    if add_regressors:
        regressor_df = pd.read_csv(f"Data/Holidays_regressors/Regressors_{dimension}.csv", parse_dates=['Period'])
        subset = regressor_df[(regressor_df["Period"] <= df["ds"].max()) & (regressor_df["Period"] >= df["ds"].min())]
        static_regs = [reg for reg in selected_regressors if subset[reg].nunique(dropna=False) <= 1]
        if static_regs: add_regressors = False
    if add_regressors: df = add_regressors_func(df, regressor_df, selected_regressors)

    # Train model
    forecast_periods = min(forecast_periods, len(df))
    try:
        model = NeuralProphet(n_forecasts=forecast_periods, n_lags=n_lags,
                              changepoints_range=changepoint_range_np, trend_reg=trend_reg)
    except Exception as e:
        print(f"🚨 Error during model setup: {e}")

    if add_regressors:
        for reg in selected_regressors: model.add_future_regressor(reg)
    try:
        model.fit(df, freq='MS', progress='bar')
    except Exception as e:
        print(f"🚨 Error during model training: {e}")

    # Residuals on training
    train_forecast = model.predict(df)
    residuals, std_dev = df["y"] - train_forecast["yhat1"], (df["y"] - train_forecast["yhat1"]).std()

    # Build future frame
    future_index = pd.date_range(start=df['ds'].iloc[-1] + pd.DateOffset(months=1), periods=forecast_periods, freq='MS')
    dffut = pd.DataFrame({'ds': future_index, 'y': None})
    if add_regressors: dffut = add_regressors_func(dffut, regressor_df, selected_regressors)
    all_df = pd.concat([df, dffut], ignore_index=True)

    # Forecast
    forecast = model.predict(all_df)
    print(f"$$$${forecast}")
    if n_lags and n_lags > 0 and forecast.shape[1] > 2:
        # Collect all available forecast steps (yhat1, yhat2, ...)
        steps = [col for col in forecast.columns if col.startswith("yhat")]
        rows = forecast.tail(forecast_periods)
        # Flatten into one long series of horizon forecasts
        full_forecast = pd.DataFrame({
            "Period": rows["ds"].values[:len(steps)],
            "Metric": [rows.iloc[i][steps[i]] for i in range(len(steps))]
        })
    else:
        # Default: just use yhat1
        full_forecast = forecast[["ds", "yhat1"]].rename(columns={"ds": "Period", "yhat1": "Metric"})



    full_forecast["Methodology"] = "NeuralProphet_Forecast"

    # Plots
    try:
        fig_components = model.plot_components(forecast)
        fig_forecast = model.plot(forecast, figsize=(10, 4))
    except Exception as e:
        print(f"🚨 Error during plotting: {e}"); fig_components = fig_forecast = None

    # Extract forecasted months
    fc = forecast[["ds", "yhat1"]].iloc[-forecast_periods:].rename(columns={"ds": "Period", "yhat1": "Metric"})
    if n_lags and n_lags > 0:
        steps = [f"yhat{i+1}" for i in range(forecast_periods)]
        rows = forecast.tail(forecast_periods)
        fc = pd.DataFrame({"Period": rows["ds"].values,
                           "Metric": [rows.iloc[i][steps[i]] for i in range(forecast_periods)]})
    print(f"£$%{fc}")
    # Random walk-based CI
    sigma = y.diff().std()
    z = norm.ppf(0.5 + ci_interval / 2)
    error = z * 1 * sigma * np.sqrt(np.arange(1, forecast_periods + 1))
    fc["CI_lower"], fc["CI_upper"] = fc["Metric"] - error, fc["Metric"] + error
    fc["Methodology"] = "NeuralProphet_Forecast"
    full_forecast.loc[full_forecast.index[-forecast_periods:], ["CI_lower", "CI_upper"]] = fc[["CI_lower", "CI_upper"]].values
    print(f"$$$${forecast}")
    print(f"$$$${full_forecast}")
    print("🎯 Forecasting complete with residual-based confidence intervals.")
    return full_forecast, fc, model, fig_forecast, fig_components

########################################
# Unified Forecast Function (Approach A)
########################################

def call_method(method_name, y_train, ci_multiplier,  model_settings,n_periods ,ci_interval,dimension=None,chosen_metric=None):
    """Call the appropriate forecasting function based on method_name."""
        # Extract global options
    if method_name == "MOBShape_Forecast":
        return compute_MOBShape_forecast(y_train, n_periods, ci_multiplier=ci_multiplier, dimension=dimension, chosen_metric=chosen_metric,ci_interval=ci_interval)

    elif method_name == "ARIMA_Forecast":
        arima_cfg = model_settings.get("ARIMA_Forecast", {}) if model_settings else {}
        return compute_arima_forecast(y_train, n_periods,  ci_multiplier,arima_cfg,ci_interval=ci_interval)
    elif method_name == "Prophet_Forecast":
        try:
            prophet_cfg = model_settings.get("Prophet_Forecast", {}) if model_settings else {}
            print(f"[Prophet Config] → {prophet_cfg}")
            df_input = y_train.reset_index()
            print(f"[Prophet Input Data] →\n{df_input.head()}")
            return compute_prophet_forecast(df_input, n_periods, prophet_cfg,dimension=dimension,ci_interval=ci_interval)
        except Exception as e:
            print(f"[Prophet_Forecast] failed inside call_method: {e}")
            raise  # re-raise to let outer try-except catch it too
    elif method_name == "Naive_Forecast":
        return compute_naive_forecast(y_train, n_periods, ci_multiplier,ci_interval=ci_interval)
    elif method_name == "SES_Forecast":
        return compute_ses_forecast(y_train, y_train, n_periods, ci_multiplier,ci_interval=ci_interval)
    elif method_name == "Holt_Forecast":
        return compute_holt_forecast(y_train, y_train, n_periods, ci_multiplier,ci_interval=ci_interval)
    elif method_name == "Holt-Winters_Forecast":
        hw_cfg = model_settings.get("Holt-Winters_Forecast", {}) if model_settings else {}
        return compute_hw_forecast(y_train, y_train, n_periods,  ci_multiplier,hw_cfg,ci_interval=ci_interval)
    elif method_name == "Monte Carlo_Forecast":
        return compute_mc_forecast(y_train, n_periods, num_simulations=1000, ci_multiplier=ci_multiplier)
    elif method_name == "NeuralProphet_Forecast":        
        np_cfg= model_settings.get("NeuralProphet_Forecast", {}) if model_settings else {}
        print(f"[NeuralProphet Config] → {np_cfg}")
        return compute_neuralprophet_forecast(y_train, n_periods,np_cfg,dimension=dimension,ci_interval=ci_interval)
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
    ci_interval = forecast_options["ci_interval"]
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
                        full_df_eval, df_eval, model, fig_forecast, fig_components = call_method(method, y_eval,ci_multiplier, 
                                                                                    model_settings , n_periods=horizon,dimension=dimension, chosen_metric=chosen_metric,ci_interval=ci_interval)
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
                    full_df_eval, df_eval, model, fig_forecast, fig_components = call_method(method, y_eval,  ci_multiplier,  model_settings ,n_periods=horizon,dimension=dimension, chosen_metric=chosen_metric,ci_interval=ci_interval)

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
                    "full_df": full_df_eval,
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
            
            full_df_prod, df_prod, model, fig_forecast, fig_components = call_method(method, y_prod,ci_multiplier,  
                                                                       model_settings,n_periods=forecast_periods ,dimension=dimension, 
                                                                       chosen_metric=chosen_metric,ci_interval=ci_interval)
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
                "full_forecast_df": full_df_prod,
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