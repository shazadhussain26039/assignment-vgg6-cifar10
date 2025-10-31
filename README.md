# assignment-vgg6-cifar10
This assignment focuses on exploring VGG6 on CIFAR-10 with different configurations and analyzing model performance based on these configurations.

File Structure:
VGG6_CIFAR10/
│
├─ data/                     # (optional) folder where CIFAR‑10 will be downloaded
│
├─ checkpoints/              # saved model checkpoints (e.g. best_model.pth)
│
├─ plots/                    # loss‑/accuracy PNGs generated after training
│
├─ model_vgg6.py             # VGG‑6 architecture with selectable activation
├─ utils.py                  # seed setting, checkpoint saving, plot utilities
├─ train_vgg6.py             # training script (argument parser, logging, W&B)
├─ test_vgg6.py              # test‑set evaluation script
│
├─ sweep_config.yaml         # W&B sweep definition (hyper‑parameter space + early‑terminate)
├─ run_sweep.py              # registers the sweep & launches a wandb agent
├─ analyze_results.py        # pulls finished runs, builds a DataFrame, prints best config

## Steps to run/replicate the results in colab:
1. Setup the work dir in colab.
```python
# %%bash
# Mount Drive so that checkpoints / plots survive a runtime reset
from google.colab import drive
drive.mount('/content/drive')
```
```python
# %%bash
import os
BASE_DIR = '/content/drive/MyDrive/VGG6_CIFAR10'
os.makedirs(BASE_DIR, exist_ok=True)
%cd $BASE_DIR
```
`Make sure to have the files model_vgg6.py, utils.py, train_vgg6.py, test_vgg6.py, sweep_config.yaml, run_sweep.py, analyze_results.py in your mounted workdir`

2. Run a quick baseline
```python
!python train_vgg6.py --activation relu --optimizer sgd --batch_size 128 --lr 0.01 --epochs 30
```

3. Test the checkpoint
```python
!python test_vgg6.py --checkpoint_path ./checkpoints/best_model.pth
```

4. Launch the sweep
```python
!python run_sweep.py
```

5. Analyse results & get the best command
```python
!python analyze_results.py
```

6. Re‑run the best configuration (copy the printed command from above result). Seed is 42.
```python
!python train_vgg6.py --activation leaky_relu --optimizer sgd --batch_size 256 --lr 0.1 --epochs 90 --seed 42
```

7. Test the final model again
```python
!python test_vgg6.py --checkpoint_path ./checkpoints/best_model.pth
```
