import subprocess
import yaml
import wandb

def main():
    # Load sweep config
    with open("sweep_config.yaml", "r") as f:
        sweep_cfg = yaml.safe_load(f)

    # Register sweep on W&B
    sweep_id = wandb.sweep(sweep_cfg, project="vgg6-cifar10")
    print(f"Sweep ID: {sweep_id}")

    # Launch a wandb agent that will repeatedly call train_vgg6.py
    # You can control the total number of runs with the --count flag.
    # Here we let the agent run until you interrupt the cell.
    cmd = [
        "wandb",
        "agent",
        sweep_id,
        "--count", "73",   # uncomment to limit the number of runs
    ]
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
