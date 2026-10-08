"""Validate and render six loss curves using a headless plotting backend."""
from pathlib import Path
from .common import require_file


def plot_loss(csv_path, output):
    """Plot losses without silently replacing existing evidence."""
    import pandas as pd
    import matplotlib
    # A non-interactive backend also works on servers without a display.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(require_file(csv_path))
    df.columns = df.columns.str.strip()
    columns = [f"{split}/{loss}_loss" for split in ("train", "val")
               for loss in ("box", "cls", "dfl")]
    missing = set(["epoch"] + columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing training columns: {sorted(missing)}")
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for column in columns:
        ax.plot(df["epoch"], df[column], label=column,
                linestyle="--" if column.startswith("val/") else "-")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(target, dpi=200)
    plt.close(fig)
    print(target)
