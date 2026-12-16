"""Mengunduh LV-UNet dari repo aslinya ke zoo/lvunet.py."""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/juntaoJianggavin/LV-UNet/main/LV_UNet.py"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zoo", "lvunet.py")
GANTI = [
    ("import timm.layers.weight_init as weight_init\nfrom timm.models.layers import DropPath\n"
     "from timm.models.registry import register_model\n",
     "from ._timm import weight_init, DropPath, register_model, mobilenet_v3_large_imagenet\n"),
    ("mobile = models.mobilenet_v3_large(pretrained=True)", "mobile = mobilenet_v3_large_imagenet()"),
    ("from torchvision import models\n", ""),
]

src = urllib.request.urlopen(URL).read().decode("utf-8").replace("\r\n", "\n")
for lama, baru in GANTI:
    assert lama in src, lama
    src = src.replace(lama, baru)
with open(OUT, "w", encoding="utf-8") as f:
    f.write(src)
print("tersimpan:", OUT)
