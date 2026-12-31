"""Log every model run: one row in trials.csv, its daily net returns in trial_returns.csv"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from costs import CostModel
from engine import run_backtest
from metrics import daily_returns, sharpe

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def load_trials(folder=REPORTS_DIR):
    """One row per trial; empty before the first one"""
    path = folder/"trials.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_trial_returns(folder=REPORTS_DIR):
    """One row per day, one column per trial id: "1", "2", ..."""
    path = folder/"trial_returns.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else pd.DataFrame()


def log_trial(model, settings, position_rule, daily, note="", folder=REPORTS_DIR):
    """Add one trial to both files and return its id"""
    trials, returns = load_trials(folder), load_trial_returns(folder)
    trial_id = len(trials) + 1
    row = {
        "id": trial_id,
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "settings": json.dumps(settings),
        "window": f"{daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}",
        "position_rule": position_rule,                                 # "long/flat"
        "sharpe_net": sharpe(daily),
        "note": note,
    }
    trials = pd.concat([trials, pd.DataFrame([row])])
    returns = pd.concat([returns, daily.rename(str(trial_id))], axis=1, sort=True)

    folder.mkdir(parents=True, exist_ok=True)
    trials.to_csv(folder/"trials.csv", index=False)
    returns.to_csv(folder/"trial_returns.csv", index_label="date")
    return trial_id


def run_trial(prices, signal, model, settings, position_rule, start="2020-01-01", note="", folder=REPORTS_DIR):
    """Signal -> engine -> trial log, from the first test day on. Returns the engine's table"""
    result = run_backtest(prices.loc[start:], signal.loc[start:], CostModel().rate)
    log_trial(model, settings, position_rule, daily_returns(result["equity_net"]), note, folder)
    return result