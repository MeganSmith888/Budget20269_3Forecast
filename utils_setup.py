# utils.py
import sys
import warnings
import numpy as np
import pandas as pd
import glob
import os
import streamlit as st
import json


def get_selected_folders(folder_map):
    st.subheader("📁 Select Folders to Clean")
    selected = []
    for label, path in folder_map.items():
        if st.checkbox(f"Clean `{label}` folder"):
            selected.append((label, path))
    return selected

def get_selected_metrics(available_metrics, label="Choose one or more metrics:"):
    st.subheader("📊 Select Metric(s) to Delete")
    select_all = st.checkbox("Select All Metrics")
    return st.multiselect(
        label,
        options=available_metrics,
        default=available_metrics if select_all else [],
    )

def delete_files_by_metric(folder_label, folder_path, selected_metrics):
    deleted = 0
    for metric in selected_metrics:
        pattern = os.path.join(folder_path, f"{metric}*")
        for file_path in glob.glob(pattern):
            if os.path.isfile(file_path):
                os.remove(file_path)
                deleted += 1
    return deleted

def delete_forecast_files(target_folders, selected_metrics, selected_forecasts):
    total_deleted = 0
    for folder_label, folder_path in target_folders.items():
        if os.path.exists(folder_path):
            deleted = 0
            for metric in selected_metrics:
                for forecast in selected_forecasts:
                    all_files = glob.glob(os.path.join(folder_path, "*"))
                    matching_files = [f for f in all_files if metric in os.path.basename(f) and forecast in os.path.basename(f)]
                    for file_path in matching_files:
                        if os.path.isfile(file_path):
                            os.remove(file_path)
                            deleted += 1
            if deleted > 0:
                st.success(f"✅ Deleted {deleted} files from `{folder_label}`.")
            else:
                st.info(f"ℹ️ No matching files found in `{folder_label}`.")
            total_deleted += deleted
    return total_deleted

def clean_json_forecasts(perf_dir, selected_metrics, selected_forecasts):
    json_deleted = 0
    for metric in selected_metrics:
        json_files = glob.glob(os.path.join(perf_dir, f"*{metric}*.json"))
        for json_path in json_files:
            try:
                with open(json_path, "r") as f:
                    data = json.load(f)
                modified = False
                for forecast in selected_forecasts:
                    if forecast in data:
                        del data[forecast]
                        modified = True
                        json_deleted += 1
                if modified:
                    with open(json_path, "w") as f:
                        json.dump(data, f, indent=2)
            except Exception as e:
                st.error(f"⚠️ Error processing {os.path.basename(json_path)}: {e}")
    return json_deleted