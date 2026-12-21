"""Retired legacy ablation entry point; prevents accidental dummy runs."""
if __name__ == "__main__":
    raise SystemExit(
        "The legacy ablation app is archived in legacy/ablation_legacy.py. "
        "It contained dummy data and fixed optimization results. "
        "Use the validated experiment modules; the final ablation runner "
        "will be developed after data and architecture validation."
    )
