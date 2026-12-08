# Rebuild the figures and PDF

From the repository root with Python 3.11:

```text
python -m pip install matplotlib reportlab
python tools/build_portfolio_assets.py
python tools/build_portfolio_pdf.py
```

The figure script uses [chart data](../assets/chart_data.json) and the validation schedule in its source. The PDF embeds the rendered figures and uses Matplotlib’s bundled DejaVu Sans fonts. The competition dataset is unnecessary for these builds. [P0 test instructions](../core_tools/README.md)
