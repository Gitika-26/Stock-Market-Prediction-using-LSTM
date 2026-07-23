# Stock Market Prediction using LSTM's

A reproduction of the methodology from Moghar & Hamiche (2020), *"Stock market prediction using LSTM recurrent neural network"* (Procedia Computer Science, 170, 1168–1173), applied to Alphabet Inc. (GOOGL) and Nike, Inc. (NKE) daily opening prices.

## Overview

Simple models struggle to predict financial time series with high accuracy, since standard architectures don't retain information from earlier time steps. This project reproduces a Long Short-Term Memory (LSTM) recurrent neural network, which uses a memory cell with Forget, Input, and Output gates to capture longer-term temporal patterns in stock price data.

The model is trained to forecast the next day's opening price from the previous 50 days of prices, using GOOGL and NKE as the two target stocks.

## Data

Historical daily opening prices are pulled from Yahoo Finance via the `yfinance` library:

| Ticker | Company | Date range |
|---|---|---|
| GOOGL | Alphabet Inc. | 2004-08-19 to 2019-12-19 |
| NKE | Nike, Inc. | 2010-01-04 to 2019-12-19 |

**Preprocessing:**
- Min-Max scaling to the `[0, 1]` range (LSTMs are sensitive to input scale)
- Sequential (non-shuffled) split: 70% train / 10% validation / 20% test
- Sliding-window sequence generation with a window length of 50 (use the last 50 days to predict the next day)

## Model Architecture

A stacked LSTM built with `tensorflow.keras`:

- 4 LSTM layers, 96 units each
  - Layers 1–3 use `return_sequences=True` to pass the full sequence forward
  - Layer 4 uses `return_sequences=False` to output a single summary vector
- A `Dropout(0.2)` layer after each LSTM layer to reduce overfitting
- A final `Dense(1)` output layer for the predicted price
- Optimizer: Adam, Loss: Mean Squared Error (MSE)

Input shape: `(50, 1)` — 50 time steps, 1 feature (opening price).

## Training

The model is trained separately for each ticker across four epoch budgets (12, 20, 50, and 100), with early stopping monitored on the **validation set** to avoid data leakage into the test set. Patience scales with the epoch budget (5 for shorter runs, up to 30 for the 100-epoch run).

## Evaluation

For each run, performance is reported as **test RMSE in real dollar terms** (after inverse-scaling the predictions) and compared against a **naive persistence baseline** — predicting tomorrow's price as simply today's price. This is a strong, well-known benchmark for daily stock data, so beating it is a meaningful signal, and the comparison is reported honestly either way.

A summary table (`results_df`) collects, for every run:

- Ticker
- Requested vs. actual epochs (accounting for early stopping)
- Patience
- Test RMSE ($)
- Baseline RMSE ($)
- Whether the model beat the baseline

## Requirements

- Python 3
- `numpy`
- `pandas`
- `yfinance`
- `scikit-learn`
- `tensorflow`
- `matplotlib`

Install with:

```bash
pip install numpy pandas yfinance scikit-learn tensorflow matplotlib
```

## Usage

Open and run `Prediction_Pipeline.ipynb` top to bottom (e.g. in Jupyter or Google Colab). The notebook will:

1. Download and preprocess GOOGL and NKE data
2. Build the LSTM model
3. Train and evaluate it across the four epoch configurations
4. Plot real vs. predicted prices for each run
5. Print a final comparison table against the naive baseline

## Reference

Moghar, A., & Hamiche, M. (2020). Stock market prediction using LSTM recurrent neural network. *Procedia Computer Science, 170*, 1168–1173. https://doi.org/10.1016/j.procs.2020.03.049

## Notes / Limitations

- Stock prices are notoriously difficult to predict, and a model that tracks price direction closely can still lose to the naive persistence baseline in RMSE terms - this is expected behavior for daily price data, not a bug.
- This project is for educational/reproduction purposes only and is not intended as financial advice or a trading strategy.
