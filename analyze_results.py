import json
import wandb
import pandas as pd

def _to_dict(obj):
    """
    Convert a WandB object (config or summary) to a plain Python dict.
    Handles three possible shapes:
      * dict‑like (wandb.Config, wandb.Summary) → dict(obj)
      * JSON string                                   → json.loads(...)
      * Anything else                                 → {}
    """
    if isinstance(obj, dict):
        return dict(obj)

    if isinstance(obj, str):
        try:
            return json.loads(obj)
        except json.JSONDecodeError:
            return {}

    return {}

def _unwrap_value(val):
    """If a config entry is {'value': X} return X, otherwise return val."""
    if isinstance(val, dict) and "value" in val:
        return val["value"]
    return val

def _get_metric_from_summary_or_history(run, key):
    """
    Try to read the metric `key` from run.summary.
    If it is missing (None), fetch the run’s history and take the last value.
    """
    summary = _to_dict(run.summary)
    metric = summary.get(key)

    if metric is None:
        # Fall back to the history – this works even if the run was logged
        # with `wandb.log` but the summary has not been materialised yet.
        try:
            hist = run.history(keys=[key])
            if not hist.empty:
                # The history DataFrame contains a row per step/epoch.
                # Take the *last* non‑null entry.
                metric = hist[key].dropna().iloc[-1]
        except Exception:   # pragma: no‑cover – defensive
            metric = None
    return metric

def main():
    api = wandb.Api()

    # --------------------------------------------------------------
    #    UPDATE THIS LINE with the entity (your username or team name)
    #    that appears in the W&B URL, e.g. "johnsmith" or "myteam".
    #    Example URL: https://wandb.ai/johnsmith/vgg6-cifar10
    # --------------------------------------------------------------
    runs = api.runs("077rahul770-indian-institute/vgg6-cifar10")

    records = []
    for run in runs:
        if run.state != "finished":
            continue

        cfg_dict = _to_dict(run.config)      # activation, optimizer, etc.
        # Unwrap the {'value': …} containers that appear in the sweep config
        cfg_dict = {k: _unwrap_value(v) for k, v in cfg_dict.items()}

        # Pull metrics – try summary first, then history if needed
        val_acc    = _get_metric_from_summary_or_history(run, "val_acc")
        val_loss   = _get_metric_from_summary_or_history(run, "val_loss")
        train_acc  = _get_metric_from_summary_or_history(run, "train_acc")
        train_loss = _get_metric_from_summary_or_history(run, "train_loss")

        records.append({
            "run_id":     run.id,
            "activation": cfg_dict.get("activation"),
            "optimizer":  cfg_dict.get("optimizer"),
            "batch_size": cfg_dict.get("batch_size"),
            "lr":         cfg_dict.get("lr"),
            "epochs":     cfg_dict.get("epochs"),
            "val_acc":    val_acc,
            "val_loss":   val_loss,
            "train_acc":  train_acc,
            "train_loss": train_loss,
        })

    if not records:
        print(
            "No finished runs were found. "
            "Check that you used the correct W&B entity "
            "and that the sweep actually finished."
        )
        return

    # --------------------------------------------------------------
    # Build a DataFrame and sort by validation accuracy (descending)
    # --------------------------------------------------------------
    df = pd.DataFrame(records).sort_values("val_acc", ascending=False)

    # --------------------------------------------------------------
    # Print a nicely‑formatted table of all finished runs
    # --------------------------------------------------------------
    print("\n=== All finished runs (sorted by validation accuracy) ===")
    print(
        df[
            [
                "run_id",
                "activation",
                "optimizer",
                "batch_size",
                "lr",
                "epochs",
                "val_acc",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------
    # Show the best run and a reproducible command
    # --------------------------------------------------------------
    best = df.iloc[0]
    print("\n=== Best run ===")
    print(best.to_string())

    # Build the exact command you can copy‑paste to re‑run the best config
    cmd = (
        f"python train_vgg6.py "
        f"--activation {best['activation']} "
        f"--optimizer {best['optimizer']} "
        f"--batch_size {best['batch_size']} "
        f"--lr {best['lr']} "
        f"--epochs {best['epochs']} "
        f"--seed 42"
    )
    print("\nRe‑run the best configuration with the following command:")
    print(cmd)

if __name__ == "__main__":
    main()
