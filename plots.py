# plots.py
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from plotly.subplots import make_subplots
import plotly.graph_objects as go

from plotly.subplots import make_subplots
import plotly.graph_objects as go
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
import pandas as pd
import plotly.graph_objects as go


import plotly.graph_objects as go
from statsmodels.tsa.seasonal import seasonal_decompose

import plotly.express as px

def plot_metric_by_axis(df, axis_col='MOB', metric_col='Metric', title_prefix='Performance',title_str='ll'):
    fig = px.line(df.sort_values(axis_col), x=axis_col, y=metric_col, color='Dimension', title=f"{title_prefix} by {axis_col}", line_shape='linear')
    # fig.update_traces(line=dict(color="#2c2b75"))
    fig.update_layout(
        height=500,
        paper_bgcolor="white", plot_bgcolor="white", title_font=dict(color="#2c2b75", size=22), font=dict(color="#2c2b75", size=14),
        title=dict( text=title_str, x=0.5,  xanchor='center', font=dict(size=24, color="#2c2b75")),
        yaxis=dict(title=metric_col, title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        xaxis=dict(title=axis_col, title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        legend=dict(title=dict(text="Dimension", font=dict(color="#2c2b75", size=10)),font=dict(color="#2c2b75", size=10)),
        width =800
    )
    return fig



from statsmodels.tsa.seasonal import seasonal_decompose
import plotly.graph_objects as go

def plot_trend_by_axis(df, axis_col='MOB', metric_col='Metric', title_prefix='Decomposed Trend',title_str="atuals"):
    fig = go.Figure()
    for vyear in sorted(df['Dimension'].unique()):
        subset = df[df['Dimension'] == vyear].dropna(subset=[metric_col])
        try:
            trend = seasonal_decompose(subset[metric_col], model='additive', period=12, extrapolate_trend='freq').trend
            fig.add_trace(go.Scatter(x=subset[axis_col], y=trend, mode='lines', name=str(vyear)))
        except Exception:
            print(f"Skipping {vyear}: insufficient data for decomposition.")

    fig.update_layout(
        height = 500,
        title=dict(text=title_str,xanchor='center',x=0.5), paper_bgcolor="white", plot_bgcolor="white", title_font=dict(color="#2c2b75", size=22), font=dict(color="#2c2b75", size=14),
        yaxis=dict(title="Trend Component", title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        xaxis=dict(title=axis_col, title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        legend=dict(title=dict(text="Dimension", font=dict(color="#2c2b75", size=14)),font=dict(color="#2c2b75", size=13)),
        
        hovermode="x unified"
    )
    return fig





def plot_forecast_vs_actuals(actuals_df, forecast_df, title_str):
    fig = go.Figure([
        go.Scatter(x=actuals_df["Period"], y=actuals_df["Metric"], mode="lines", name="Historical Actuals", line=dict(color="black", width=2)),
        go.Scatter(x=forecast_df["Period"], y=forecast_df["Metric"], mode="lines", name=title_str, line=dict(color="#2c2b75", width=2))
    ])
    if {"CI_lower", "CI_upper"}.issubset(forecast_df.columns):
        fig.add_trace(go.Scatter(
            x=list(forecast_df["Period"]) + list(forecast_df["Period"][::-1]),
            y=list(forecast_df["CI_lower"]) + list(forecast_df["CI_upper"][::-1]),
            fill="toself", fillcolor="rgba(44,43,117,0.2)",
            line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip",
            showlegend=True, name="Confidence Interval"
        ))
    fig.update_layout(
        width=800, height=500, paper_bgcolor="white", plot_bgcolor="white",
        title=dict(text=title_str, font=dict(size=22, color="#2c2b75"), xanchor='center',x=0.5),
        font=dict(size=14, color="#2c2b75"),
        xaxis=dict(title="Date", tickformat='%Y-%m-%d', showline=True, linecolor="#2c2b75",
                   tickfont=dict(color="#2c2b75"), title_font=dict(color="#2c2b75"),
                   zeroline=True, zerolinecolor="#2c2b75"),
        yaxis=dict(title="Metric", showline=True, linecolor="#2c2b75",
                   tickfont=dict(color="#2c2b75"), title_font=dict(color="#2c2b75"),
                   zeroline=True, zerolinecolor="#2c2b75"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5,
                    font=dict(color="#2c2b75"))
    )
    return fig

def plot_multiple_forecasts(actuals_list, forecast_list, labels_list, title_str="Forecast vs Actuals",
                            Metric = 'Metric', CI_upper = 'CI_upper',CI_lower = 'CI_lower',scatter_mode=False,dashed_forecast_lines = True):
    fig = go.Figure()
    
    colors = ["#318EC3", "#4CC42B", "#6C439D", "#C0504D", "#F79646", "#897B30"]
    for i, (actuals_df, forecast_df, label) in enumerate(zip(actuals_list, forecast_list, labels_list)):
        if actuals_df is not None and not actuals_df.empty:

            
            fig.add_trace(go.Scatter(
                x=actuals_df["Period"], y=actuals_df[Metric],
                mode="markers" if scatter_mode else "lines",
                name=f"{label} Actuals",
                line=dict(width=2,color=colors[i % len(colors)])
            ))
        if forecast_df is not None and not forecast_df.empty:
            fig.add_trace(go.Scatter(
                x=forecast_df["Period"], y=forecast_df[Metric],
                mode="lines", name=f"{label} Forecast",
                line=dict(width=2, dash="dash" if dashed_forecast_lines else "solid",color=colors[i % len(colors)])
            ))
            if {CI_lower, CI_upper}.issubset(forecast_df.columns):
                fig.add_trace(go.Scatter(
                    x=list(forecast_df["Period"]) + list(forecast_df["Period"][::-1]),
                    y=list(forecast_df[CI_lower]) + list(forecast_df[CI_upper][::-1]),
                    fill="toself", fillcolor="rgba(44,43,117,0.1)",
                    line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip",
                    showlegend=True, name=f"{label} 80% CI"
                ))

    fig.update_layout(
        width=900, height=370, paper_bgcolor="white", plot_bgcolor="white",
        title=dict(text=title_str, font=dict(size=22, color="#2c2b75"), xanchor='center',x=0.5,y=0.95),
        margin=dict(t=40,l=40) ,
        font=dict(size=14, color="#2c2b75"),
        xaxis=dict(title="Date", tickformat='%Y-%m-%d', showline=True, linecolor="#2c2b75",
                   tickfont=dict(color="#2c2b75"), title_font=dict(color="#2c2b75"),
                   zeroline=True, zerolinecolor="#2c2b75", anchor='y', position =0),
        yaxis=dict(title=None, showline=True, linecolor="#2c2b75",
                   tickfont=dict(color="#2c2b75"), title_font=dict(color="#2c2b75"),
                   zeroline=True, zerolinecolor="#2c2b75"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.40, xanchor="center", x=0.5,
                    font=dict(color="#2c2b75"))
    )
    
    return fig



def plot_observed_series(df, x="Period", y="Metric", title="_"):
    fig = px.line(df.sort_values(x), x=x, y=y, title=title, line_shape="linear")
    fig.update_traces(line=dict(color="#2c2b75"))
    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        title_font=dict(color="#2c2b75", size=22, xanchor='center',x=0.5),
        font=dict(color="#2c2b75", size=14),
        yaxis=dict(title=y, title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        xaxis=dict(title=x, title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75")
    )
    return fig


def decompose_time_series(series_df, date_col="Period", value_col="Metric", model="additive", freq=None):
    """
    Decomposes a time series and returns the result, chart, and inferred frequency.
    """
    ts = series_df[[date_col, value_col]].dropna().copy()
    ts[date_col] = pd.to_datetime(ts[date_col])
    ts = ts.set_index(date_col).sort_index()

    # Infer frequency if not provided
    inferred = pd.infer_freq(ts.index)
    freq_label = inferred if inferred else "Could not infer (defaulting to monthly)"
    ts = ts.asfreq(inferred or "MS")  # fallback to Month Start if unknown

    # Add a mapping from frequency alias to seasonal period
    freq_map = {
        "MS": 12,  # Monthly Start → 12 periods/year
        "M": 12,        "W": 52,        "D": 365,        "Q": 4, "A": 1}

    # Use inferred frequency for pandas
    seasonal_period = freq_map.get(inferred, None)


    # Decompose
    decomposition = seasonal_decompose(ts[value_col], model=model)

    # Build plot

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index, y=decomposition.observed, name="Observed"))
    fig.add_trace(go.Scatter(x=ts.index, y=decomposition.trend, name="Trend"))
    fig.add_trace(go.Scatter(x=ts.index, y=decomposition.seasonal, name="Seasonal"))
    fig.add_trace(go.Scatter(x=ts.index, y=decomposition.resid, name="Residual"))

    fig.update_layout(
      
        title="Seasonal Decomposition", height=500, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color="#2c2b75", size=14), title_font=dict(family="Arial", size=22, color="#2c2b75"),
        legend_title=dict(text="Component", font=dict(color="#2c2b75")),
        xaxis=dict(title="Date", title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        yaxis=dict(title="Value", title_font=dict(color="#2c2b75"), tickfont=dict(color="#2c2b75"), showline=True, linecolor="#2c2b75", zeroline=True, zerolinecolor="#2c2b75"),
        legend=dict(
            orientation="v",  # vertical layout
            x=0.75,           # move it slightly inside from the left
            y=1.2,           # near the top
            bgcolor="rgba(255,255,255,0.6)",  # optional: semi-transparent background
            bordercolor="#2c2b75",
            borderwidth=1,
            font=dict(color="#2c2b75")
    )
    )

    return decomposition, fig, freq_label, seasonal_period

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=index, y=decomp.observed, name="Observed", line=dict(color="#2c2b75")))
    fig.add_trace(go.Scatter(x=index, y=decomp.trend, name="Trend", line=dict(dash="dash", color="#8888aa")))
    fig.add_trace(go.Scatter(x=index, y=decomp.seasonal, name="Seasonal", line=dict(dash="dot", color="#aabbee")))
    fig.add_trace(go.Scatter(x=index, y=decomp.resid, name="Residual", line=dict(dash="dashdot", color="#ccccdd")))

    fig.update_layout(
        title="Seasonal Decomposition",
        height=600,
        paper_bgcolor="#f9f9fe",
        plot_bgcolor="#f9f9fe",
        font=dict(color="#2c2b75", size=14),
        title_font=dict(family="Arial", size=22, color="#2c2b75"),
        legend_title=dict(text="Component", font=dict(color="#2c2b75")),
        xaxis=dict(
            title="Date",
            title_font=dict(color="#2c2b75"),
            tickfont=dict(color="#2c2b75"),
            showline=True,
            linecolor="#2c2b75",
            zeroline=True,
            zerolinecolor="#2c2b75"
        ),
        yaxis=dict(
            title="Value",
            title_font=dict(color="#2c2b75"),
            tickfont=dict(color="#2c2b75"),
            showline=True,
            linecolor="#2c2b75",
            zeroline=True,
            zerolinecolor="#2c2b75"
        )
    )

    return fig

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
import streamlit as st

def plot_acf_pacf(series, lags=40, title_prefix=""):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    
    plot_acf(series, lags=lags, ax=axes[0])
    axes[0].set_title(f"{title_prefix} Autocorrelation (ACF)")
    
    plot_pacf(series, lags=lags, ax=axes[1])
    axes[1].set_title(f"{title_prefix} Partial Autocorrelation (PACF)")
    
    plt.tight_layout()
    st.pyplot(fig)


import os
import glob
import pandas as pd
import plotly.express as px
import streamlit as st


def plot_multi_forecasts(sub_df, forecast_dir, metric_name, dimension, selected_forecasts=None, chart_key=None):
    import os, pandas as pd, plotly.express as px
    if not selected_forecasts: return st.warning("No forecasts selected for display.")

    fig = px.line(sub_df, x="Period", y="Metric", title=chart_key)
    fig.update_traces(line=dict(color="#2c2b75"), selector=dict(name="Metric"))

    for label in selected_forecasts:
        path = os.path.join(forecast_dir, f"{metric_name}_{dimension}_{label}.parquet")
        if not os.path.exists(path): st.warning(f"File not found: {label}"); continue
        df_forecast = pd.read_parquet(path)

        fig.add_scatter(x=df_forecast["Period"], y=df_forecast["Metric"], mode="lines", name=label)

    fig.update_layout(
        height=550,
        paper_bgcolor="white", plot_bgcolor="white", font=dict(color="white"),
        title_font=dict(family="Arial", size=22, color="#2c2b75"),
        legend=dict(font=dict(size=14, color="#2c2b75")),
        xaxis=dict(title_font=dict(color="#2c2b75", size=16), tickfont=dict(color="#2c2b75", size=14)),
        yaxis=dict(title_font=dict(color="#2c2b75", size=16), tickfont=dict(color="#2c2b75", size=14))
    )

    st.plotly_chart(fig, width='stretch', key=chart_key)

def plot_evalprod_forecasts(sub_df, eval_dir, forecast_dir, metric_name, dimension, selected_forecasts=None, chart_key=None):
    import os, pandas as pd, plotly.express as px
    if not selected_forecasts: return st.warning("No forecasts selected for display.")

    fig = px.line(sub_df, x="Period", y="Metric", title="Historical + Selected Forecasts")
    fig.update_traces(line=dict(color="#2c2b75"), selector=dict(name="Metric"))

    for label in selected_forecasts:
        path = os.path.join(forecast_dir, f"{metric_name}_{dimension}_{label}.parquet")
        if not os.path.exists(path): st.warning(f"File not found: {label}"); continue
        df_forecast = pd.read_parquet(path)
        fig.add_scatter(x=df_forecast["Period"], y=df_forecast["Metric"], mode="lines", name=f"{label}_prod")
    for label in selected_forecasts:
        path = os.path.join(eval_dir, f"{metric_name}_{dimension}_{label}.parquet")
        if not os.path.exists(path): st.warning(f"File not found: {label}"); continue
        df_forecast = pd.read_parquet(path)
        fig.add_scatter(x=df_forecast["Period"], y=df_forecast["Metric"], mode="lines", name=f"{label}_eval")

    fig.update_layout(
        height=550,
        paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#2c2b75"),
        title_font=dict(family="Arial", size=22, color="#2c2b75"),
        legend=dict(font=dict(size=14, color="#2c2b75")),
        xaxis=dict(title_font=dict(color="#2c2b75", size=16), tickfont=dict(color="#2c2b75", size=14)),
        yaxis=dict(title_font=dict(color="#2c2b75", size=16), tickfont=dict(color="#2c2b75", size=14))
    )

    st.plotly_chart(fig, width='stretch', key=chart_key)



def plot_interactive_metric_vs_regressor(df, x, y1, y2=None, title=None): 
    traces = [
        go.Scatter(x=df[x], y=df[y1], mode='lines', name=y1, line=dict(color="#2c2b75"))
    ]

    if y2 is not None and y2 in df.columns:
        traces.append(
            go.Scatter(x=df[x], y=df[y2], mode='lines', name=y2, line=dict(color="#0f7d38"), yaxis="y2")
        )

    fig = go.Figure(traces)

    layout = dict(
        height=550,
        title=dict(text=title or f"{y1} vs {y2 if y2 else ''}", font=dict(family="Arial", size=24, color="#2c2b75")),
        xaxis=dict(title=dict(text=x, font=dict(size=18, color="#2c2b75")), tickfont=dict(size=14, color="#2c2b75")),
        yaxis=dict(title=dict(text=y1, font=dict(size=18, color="#2c2b75")), tickfont=dict(size=14, color="#2c2b75"), showgrid=False),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color="#2c2b75", size=16),
        legend=dict(font=dict(size=14, color="#2c2b75"))
    )

    if y2 is not None and y2 in df.columns:
        layout["yaxis2"] = dict(
            title=dict(text=y2, font=dict(size=18, color="#0f7d38")),
            tickfont=dict(size=14, color="#0f7d38"),
            overlaying='y',
            side='right',
            showgrid=False
        )

    fig.update_layout(**layout)
    return fig

import plotly.colors

colors = plotly.colors.qualitative.Plotly  # or 'D3', 'Pastel', 'Dark2', etc.

def plot_vintage_act_forecasts(df_loaded_global, finalforecast_dir, selected_metric, title_str="Forecast vs Actuals",dim_list=["2020"]):
    fig = go.Figure()
    
    for i, dim in enumerate(dim_list):
        color = colors[i % len(colors)]  # cycles through the color list
        df = df_loaded_global[df_loaded_global["Dimension"] == dim][["Period", "Metric"]].copy()
        df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
        df = df.sort_values("Period")
        fig.add_trace(go.Scatter(
            x=df["Period"], y=df["Metric"],
            mode="lines", name=f"{dim} Actuals",
            line=dict(width=2, color=color)
        ))
        # forecasts
        try:
            forecast_path = os.path.join(finalforecast_dir, f"{selected_metric}_{dim}_Final.parquet")
            df_forecast = pd.read_parquet(forecast_path)[["Period", "Metric", "CI_lower", "CI_upper"]]    

            fig.add_trace(go.Scatter(
                x=df_forecast["Period"], y=df_forecast["Metric"],
                mode="lines", name=f"{dim} Forecast",
                line=dict(width=2, dash="dash", color=color)
            ))
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"⚠️ Could not load forecast for {dim}: {type(e).__name__} - {e}")


    fig.update_layout(
        width=900, height=450, paper_bgcolor="white", plot_bgcolor="white",
        title=dict(text=title_str, font=dict(size=22, color="#2c2b75"), xanchor='center',x=0.5),
        font=dict(size=14, color="#2c2b75"),
        xaxis=dict(title="Date", tickformat='%Y-%m-%d', showline=True, linecolor="#2c2b75",
                   tickfont=dict(color="#2c2b75"), title_font=dict(color="#2c2b75"),
                   zeroline=True, zerolinecolor="#2c2b75"),
        yaxis=dict(title="Metric", showline=True, linecolor="#2c2b75",
                   tickfont=dict(color="#2c2b75"), title_font=dict(color="#2c2b75"),
                   zeroline=True, zerolinecolor="#2c2b75"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.7,xanchor="center", x=0.5,
                    font=dict(color="#2c2b75"))
    )
    
    return fig



import pandas as pd
import os
import pandas as pd
import os

def build_oct2025_table(df_loaded_global, finalforecast_dir, selected_metric, dim_list):
    results = []
    target_date = pd.to_datetime("2025-10-01")

    for dim in dim_list:
        # actuals
        df_act = df_loaded_global[df_loaded_global["Dimension"] == dim][["Period", "Metric"]].copy()
        df_act["Period"] = pd.to_datetime(df_act["Period"], errors="coerce")
        act_series = df_act.loc[df_act["Period"] == target_date, "Metric"]

        act_val = act_series.item() if len(act_series) == 1 else (
            act_series.mean() if len(act_series) > 1 else None
        )

        # forecasts
        forecast_val = None
        try:
            forecast_path = os.path.join(finalforecast_dir, f"{selected_metric}_{dim}_Final.parquet")
            df_forecast = pd.read_parquet(forecast_path)[["Period", "Metric"]].copy()
            df_forecast["Period"] = pd.to_datetime(df_forecast["Period"], errors="coerce")
            forecast_series = df_forecast.loc[df_forecast["Period"] == target_date, "Metric"]

            forecast_val = forecast_series.item() if len(forecast_series) == 1 else (
                forecast_series.mean() if len(forecast_series) > 1 else None
            )
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"⚠️ Could not load forecast for {dim}: {type(e).__name__} - {e}")

        # % variance
        pc_var = None
        if act_val is not None and forecast_val is not None:
            try:
                pc_var = (act_val - forecast_val) / forecast_val * 100
            except ZeroDivisionError:
                pc_var = None

        results.append({
            "Vintage": dim,
            "Actual": act_val,
            "Forecast": forecast_val,
            "% Variance": pc_var
        })

    return pd.DataFrame(results)
