from nixtla import NixtlaClient

nixtla_client = NixtlaClient(
    api_key='nixak-LhIPLIQBAuwBu48h0m6n8eJE7NvID4L9KOofkCPOmWkKfc92UHh2F9DzmgsMBIx844iqFUtjTLsGpgnM'
)

try:
    nixtla_client.validate_api_key()
    print("API key validated successfully.")
except Exception as e:
    print("Validation failed:", e)
