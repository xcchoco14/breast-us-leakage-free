# Breast ultrasound segmentation: leakage-free evaluation and external validation

Code for the paper *Leakage-free evaluation and external validation of lightweight MLP-based segmentation networks for breast ultrasound: UNeXt and Rolling-UNet revisited*.

## Data

The images are not included. Download them from the original sources:

- BUSI: https://doi.org/10.1016/j.dib.2019.104863
- BUS-BRA: https://doi.org/10.1002/mp.16812

The splits and the duplicate report are in `code/input/part1-data-duplikat-split-pustaka/data/`.

## Order of the experiments

| File | Content |
|---|---|
| `notebooks/part1-*.ipynb` | data, duplicate audit, splits |
| `notebooks/part2-*.ipynb` | scenario A, published protocol |
| `notebooks/part3-*.ipynb` | scenario B, clean protocol |
| `notebooks/part4-*.ipynb` | scenario C, external test on BUS-BRA |
| `code/part5_pascaproses.py` | TTA, post-processing, ensemble |
| `code/part6_augmentasi_clahe.py` | ultrasound augmentation, CLAHE |
| `code/part7_head.py` | deep supervision, edge head |
| `code/part8_neck.py` | attention gate, lite ASPP |
| `code/part9_analisis.py` | combined analysis |
| `code/part10_pembanding.py` | U-KAN, CMUNeXt, MK-UNet, LV-UNet |
| `figures/` | figures of the paper |
| `results/` | result tables and per-image metrics |

## Usage

Parts 1 to 4 were run on Kaggle. For the other parts, copy the output of Part 1 and Part 3 to:

```
code/input/part1-data-duplikat-split-pustaka/
code/input/part3-skenario-b-protokol-bersih/
```

Then:

```
pip install -r requirements.txt
cd code
python get_lvunet.py
python part5_pascaproses.py
python part6_augmentasi_clahe.py
```

Run the remaining parts in the same way. The output is written to `code/output/`.

## Third-party code

| Model | Source | License |
|---|---|---|
| UNeXt | https://github.com/jeya-maria-jose/UNeXt-pytorch | MIT |
| Rolling-UNet | https://github.com/Jiaoyang45/Rolling-Unet | MIT |
| U-KAN | https://github.com/CUHK-AIM-Group/U-KAN | MIT |
| CMUNeXt | https://github.com/FengheTan9/CMUNeXt | MIT |
| MK-UNet | https://github.com/SLDGroup/MK-UNet | BSD-3-Clause |
| LV-UNet | https://github.com/juntaoJianggavin/LV-UNet | no license, downloaded by `get_lvunet.py` |
