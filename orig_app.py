"""Retired legacy UI entry point."""
# Streamlit executes scripts as __main__; fail closed rather than load old models.
if __name__ == "__main__":
    raise SystemExit(
        "The original app is archived in legacy/orig_app_legacy.py. "
        "Use streamlit run main.py for the maintained workflow after validation."
    )
