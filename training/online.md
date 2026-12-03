# Free online pilot
Open a normal Colab or Kaggle Python notebook with internet access permitted by that platform. Use the existing Python/PyTorch installation or install requirements. In notebook cells:

```python
!git clone https://github.com/itsnotalwin/Aether.git
%cd Aether
!python experiments/aether.py --steps 3 --width 16 --batch 8 --hops 2 --output ''
!python experiments/aether.py --steps 100 --seeds 0 1 2 3 4 --output runs/pilot
```

CPU is sufficient for the smoke test. For an available authorized GPU, add --device cuda. Inspect results.json and download the output folder before the session ends. Record commit hash, torch version, device and actual elapsed time. The pilot saves weights, optimizer and data RNG at the end; exact interrupted resume and portable notebooks are not implemented yet. No full dataset is downloaded; the task generator produces batches in memory. Use public CI only for bounded project tests, not continuous training. Current quotas are platform-dependent.
