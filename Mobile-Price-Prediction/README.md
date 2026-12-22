# Mobile-Price-Prediction

AI-Based Mobile Phone Price Prediction System (B.Tech CSE Individual Project).

## Quick Start (Windows / VS Code)

1. Extract `Mobile-Price-Prediction.zip`.
2. Open the `Mobile-Price-Prediction` folder in VS Code.
3. Open the terminal (`Ctrl+Shift+\``) and run:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python train_model.py
   streamlit run app.py
   ```

## Dataset Note
`mobile_data.csv` is a **synthetic educational dataset** (not real-world market prices).

## Best Model
**Linear Regression** — selected by lowest test RMSE.
