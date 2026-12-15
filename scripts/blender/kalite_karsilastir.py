"""EEVEE ve Cycles karelerini aynı kare numaralarında karşılaştırır (Blender gerekmez; .venv python, CPU).

  .venv/Scripts/python scripts/blender/kalite_karsilastir.py --a outputs/render/J03WOH_seg101_yayin_144fps \
      --b outputs/render/J03WOH_seg101_cycles_kiyas --cikis outputs/render/kiyas

Ölçüler (b = referans, Cycles):
  psnr, ssim (parlaklık, 11x11 Gauss)  -> iki motorun görüntü uyumu (yüksek = EEVEE Cycles'a yakın)
  parlaklik_a/b                         -> ortalama parlaklık
  titreme_a/b                           -> ardışık kareler arası ort. mutlak fark (zamansal gürültü + hareket; iki motorda hareket aynı,
                                           fark gürültüden/denoiser titremesinden gelir)
Çıktı: <cikis>.csv (kare başına) + özet ekrana + yan yana mp4 için ffmpeg komutu.
"""
import argparse
import csv
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def yukle(yol):
    a = np.asarray(Image.open(yol).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a)


def parlaklik(x):  # [H,W,3] -> [H,W] (Rec.709)
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def ssim(x, y, s=1.5, k=11):
    g = torch.exp(-((torch.arange(k) - k // 2) ** 2) / (2 * s * s)); g = (g / g.sum())
    w = (g[:, None] * g[None, :])[None, None]
    x, y = x[None, None], y[None, None]
    mx, my = F.conv2d(x, w), F.conv2d(y, w)
    vx = F.conv2d(x * x, w) - mx ** 2; vy = F.conv2d(y * y, w) - my ** 2; cxy = F.conv2d(x * y, w) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))).mean())


def psnr(x, y):
    return float(10 * torch.log10(1.0 / F.mse_loss(x, y).clamp_min(1e-12)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="EEVEE kare klasörü"); p.add_argument("--b", required=True, help="Cycles kare klasörü")
    p.add_argument("--cikis", required=True)
    a = p.parse_args()
    adlar = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a.b, "kare_*.png")))
    adlar = [n for n in adlar if os.path.exists(os.path.join(a.a, n))]
    assert adlar, "ortak kare yok"
    satirlar, onceki = [], None
    for n in adlar:
        xa, xb = yukle(os.path.join(a.a, n)), yukle(os.path.join(a.b, n))
        assert xa.shape == xb.shape, f"çözünürlük farklı: {n} {tuple(xa.shape)} {tuple(xb.shape)}"
        la, lb = parlaklik(xa), parlaklik(xb)
        r = {"kare": n, "psnr": psnr(xa, xb), "ssim": ssim(la, lb), "parlaklik_a": float(la.mean()), "parlaklik_b": float(lb.mean())}
        if onceki is not None:
            r["titreme_a"] = float((la - onceki[0]).abs().mean()); r["titreme_b"] = float((lb - onceki[1]).abs().mean())
        onceki = (la, lb); satirlar.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(a.cikis)), exist_ok=True)
    alanlar = ["kare", "psnr", "ssim", "parlaklik_a", "parlaklik_b", "titreme_a", "titreme_b"]
    with open(a.cikis + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, alanlar); w.writeheader(); w.writerows(satirlar)
    ort = lambda k: np.mean([r[k] for r in satirlar if k in r])
    print(f"kare {len(satirlar)}  PSNR {ort('psnr'):.2f} dB  SSIM {ort('ssim'):.4f}  parlaklık EEVEE {ort('parlaklik_a'):.3f} / Cycles "
          f"{ort('parlaklik_b'):.3f}  titreme EEVEE {ort('titreme_a'):.4f} / Cycles {ort('titreme_b'):.4f}")
    bas = int(adlar[0][5:9])
    print(f'FFMPEG: ffmpeg -framerate 144 -start_number {bas} -i "{a.a}/kare_%04d.png" -framerate 144 -start_number {bas} '
          f'-i "{a.b}/kare_%04d.png" -frames:v {len(adlar)} -filter_complex hstack -c:v libx264 -pix_fmt yuv420p -crf 16 "{a.cikis}_yan_yana.mp4"')


if __name__ == "__main__":
    main()
