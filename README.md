# Member Renewal & Upsell Scoring (demo on SYNTHETIC data)

Scores every member on two probabilities: renewal_score and upsell_score (if they renew).
No Yes/No cutoff is applied; segments are built manually in the dashboard filters.

    pip install -r requirements.txt
    python generate_data.py     # creates data/ (synthetic)
    python train_model.py       # trains models/ + training_report.json
    python backtest.py          # optional: needs the PRIVATE labeled file locally
    streamlit run app.py

All data is fictional. Prices are illustrative, not real SugarFit pricing.
