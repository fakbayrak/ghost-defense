"""Genel eğitim döngüsü: maskeli Öklid kaybı, AdamW + kosinüs, doğrulama ADE'sinde erken durdurma.

Veri `PencereVeriSeti.yigin()` sözlükleri olarak bir kez cihaza alınır; batch'ler indisle kesilir
(DataLoader işçisi yok). GPU'ya sığmayan eğitim kümesi (PFF) `TembelYigin` ile batch başına CPU'da
kesilip aktarılır. Model arayüzü: `model(yigin) → [B,K,L,11,2]` metre.
"""
import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import metrikler
from .data.ortak_format import N_TAKIM, TOP


@dataclass
class EgitimAyari:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 256
    epoch: int = 40
    sabir: int = 6
    en_az_epoch: int = 0        # bu epoch'a kadar erken durma yok (en iyi epoch yine tüm epoch'lardan seçilir)
    tohum: int = 0
    kayip_bas: int = 0          # kaybın başladığı kare (A: 0, B: geçmiş uzunluğu)
    metrik_bas: int = 20        # doğrulama ADE'sinin başladığı kare (son 3 s)
    isinma: int = 0             # doğrusal ısınma (epoch); >0 ise lr adım başına güncellenir
    bf16: bool = False          # eğitim ileri geçişinde bf16 autocast (yalnız CUDA; değerlendirme fp32)
    kayip_gorunur: bool = False  # kayıp + doğrulama yalnız görünür savunma konumlarında (PFF ESTIMATED dışı)
    secim_metrik: str = "ADE"   # erken durdurma / en iyi epoch (CVAE: "minSADE")
    secim_K: int = 0            # >0: epoch doğrulamasında model.K geçici olarak bu (CVAE hızı; nihai K ayrı ölçülür)
    secim_S: int = 0            # >0: epoch doğrulamasında model.S (difüzyon örnekleme adımı) geçici olarak bu


def cihaza(yigin: dict, cihaz) -> dict:
    return {k: v.to(cihaz) for k, v in yigin.items()}


class TembelYigin:
    """Pencereleri batch başına `ds.yigin(idx)` ile CPU'da kesip cihaza aktaran yığın (büyük kümeler).

    Birden çok veri kümesi verilirse (ör. PFF + IDSSE) uç uca eklenmiş tek küme gibi davranır;
    hepsinin `yigin()` anahtarları aynı olmalı (aynı kurulum)."""

    def __init__(self, ds, cihaz):
        self.dslar = list(ds) if isinstance(ds, (list, tuple)) else [ds]
        self.sinir = np.cumsum([0] + [len(d) for d in self.dslar])
        self.cihaz = torch.device(cihaz)

    def __len__(self):
        return int(self.sinir[-1])

    def dilim(self, idx) -> dict:
        idx = np.asarray(idx.cpu() if torch.is_tensor(idx) else idx)
        if len(self.dslar) == 1:
            return cihaza(self.dslar[0].yigin(idx), self.cihaz)
        kume = np.searchsorted(self.sinir, idx, side="right") - 1
        parcalar = [d.yigin(idx[kume == i] - self.sinir[i]) for i, d in enumerate(self.dslar)
                    if (kume == i).any()]
        return cihaza({k: torch.cat([p[k] for p in parcalar]) for k in parcalar[0]}, self.cihaz)


def dilim(yigin, idx) -> dict:
    if isinstance(yigin, TembelYigin):
        return yigin.dilim(idx)
    return {k: v[idx] for k, v in yigin.items()}


def boyut(yigin) -> int:
    return len(yigin) if isinstance(yigin, TembelYigin) else len(yigin["top"])


def hedef_maskesi(yigin, gorunur: bool = False) -> torch.Tensor:
    """[B,L,11] savunma hedeflerinden hangileri kayba/metriğe girer (gorunur=True: yalnız VISIBLE)."""
    m = yigin["mask"][..., N_TAKIM:TOP]
    if gorunur and "gorunur" in yigin:
        m = m & yigin["gorunur"][..., N_TAKIM:TOP]
    return m


def kayip(tahmin, yigin, bas: int = 0, eps: float = 1e-6, gorunur: bool = False) -> torch.Tensor:
    """Maskeli ortalama Öklid uzaklığı (metre). Sıfır uzaklıkta türev NaN olmasın diye eps."""
    if tahmin.shape[3] == TOP:   # ortak üretim: [B,K,L,22,2], kayıp yalnız üretilen ajanlarda (yigin["uret"])
        gercek = torch.cat([yigin["hucum"], yigin["hedef"]], 2)[:, bas:]
        m = yigin["mask"][..., :TOP]
        if gorunur and "gorunur" in yigin:
            m = m & yigin["gorunur"][..., :TOP]
        mask = (m & yigin["uret"][:, None])[:, bas:].to(gercek.dtype)
    else:
        gercek = yigin["hedef"][:, bas:]
        mask = hedef_maskesi(yigin, gorunur)[:, bas:].to(gercek.dtype)
    fark = tahmin[:, :, bas:] - gercek[:, None]
    d = torch.sqrt((fark ** 2).sum(-1) + eps) * mask[:, None]
    return d.sum() / (mask.sum() * tahmin.shape[1]).clamp_min(1)


@torch.no_grad()
def tahmin_et(model, yigin, batch: int = 256) -> torch.Tensor:
    model.eval()
    n = boyut(yigin)
    return torch.cat([model(dilim(yigin, slice(i, i + batch))) for i in range(0, n, batch)])


def ortak_uret(yigin: dict) -> torch.Tensor:
    """Ortak üretimin sabit doğrulama/ölçüm maskesi [B,22]: savunma + tüm top dışı hücum (topa sahip hücumcular verilir)."""
    ts = yigin["top_sahibi"]
    return torch.cat([~ts, torch.ones(len(ts), N_TAKIM, dtype=torch.bool, device=ts.device)], 1)


def degerlendir(model, yigin, bas: int, son: int | None = None, gorunur: bool = False, tahmin=None) -> dict:
    """`tahmin`: hazır tahmin (üretken modelde aynı örneklerle birden çok aralık ölçmek için).
    Çıkış 22 ajanlıysa (ortak üretim, `yigin["uret"]` ile) ölçü yalnız üretilen ve geçerli (mask=1) ajanlar üzerindedir."""
    t = tahmin_et(model, yigin) if tahmin is None else tahmin
    son = son or t.shape[2]
    if t.shape[3] == TOP:
        gercek = torch.cat([yigin["hucum"], yigin["hedef"]], 2)
        m = yigin["mask"][..., :TOP]
        if gorunur and "gorunur" in yigin:
            m = m & yigin["gorunur"][..., :TOP]
        return metrikler.hepsi(t[:, :, bas:son], gercek[:, bas:son], (m & yigin["uret"][:, None])[:, bas:son])
    mask = hedef_maskesi(yigin, gorunur)[:, bas:son]
    return metrikler.hepsi(t[:, :, bas:son], yigin["hedef"][:, bas:son], mask)


def isinmali_kosinus(opt, isinma_epoch: int, epoch: int, adim_epoch: int):
    """Adım başına LambdaLR: ilk `isinma_epoch` epoch doğrusal artış, sonra kosinüsle 0'a iniş."""
    import math
    w, T = isinma_epoch * adim_epoch, epoch * adim_epoch

    def carpan(s):
        if s < w:
            return (s + 1) / w
        return 0.5 * (1 + math.cos(math.pi * min(s - w, T - w) / max(T - w, 1)))
    return torch.optim.lr_scheduler.LambdaLR(opt, carpan)


def egit(model, egitim: dict, dogrulama: dict, ayar: EgitimAyari, gunluk_yolu: Path | None = None,
         ilerleme: bool = False):
    """En iyi doğrulama ADE'sine sahip ağırlıklarla modeli ve epoch günlüğünü döndürür.
    `ilerleme`: her epoch sonunda bir satır basar (uzun koşularda takip için)."""
    torch.manual_seed(ayar.tohum)
    opt = torch.optim.AdamW(model.parameters(), lr=ayar.lr, weight_decay=ayar.weight_decay)
    gen = torch.Generator().manual_seed(ayar.tohum)
    n = boyut(egitim)
    if getattr(model, "ortak", False) and isinstance(dogrulama, dict) and "uret" not in dogrulama:
        dogrulama = {**dogrulama, "uret": ortak_uret(dogrulama)}   # seçim: üretilen tüm ajanlar (savunma + top dışı hücum)
    cihaz = next(model.parameters()).device
    bf16 = ayar.bf16 and cihaz.type == "cuda"
    if ayar.isinma > 0:   # adım başına: doğrusal ısınma + kosinüs (Transformer)
        sched, adim_basi = isinmali_kosinus(opt, ayar.isinma, ayar.epoch, -(-n // ayar.batch)), True
    else:                 # epoch başına kosinüs (LSTM; önceki davranış)
        sched, adim_basi = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ayar.epoch), False
    en_iyi, en_iyi_durum, en_iyi_epoch, gunluk = float("inf"), None, -1, []
    for ep in range(ayar.epoch):
        t0 = time.time()
        model.train()
        if hasattr(model, "epoch_basi"):   # CVAE: KL ısınması
            model.epoch_basi(ep)
        sira = torch.randperm(n, generator=gen)
        if not isinstance(egitim, TembelYigin):
            sira = sira.to(cihaz)
        toplam, adim = 0.0, 0
        for i in range(0, n, ayar.batch):
            b = dilim(egitim, sira[i:i + ayar.batch])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                k = kayip(model(b).float(), b, ayar.kayip_bas, gorunur=ayar.kayip_gorunur)
                if getattr(model, "ek_kayip", None) is not None:   # CVAE: β · KL (bu ileri geçişin)
                    k = k + model.ek_kayip
            opt.zero_grad(set_to_none=True)
            k.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if adim_basi:
                sched.step()
            toplam, adim = toplam + k.item(), adim + 1
        if not adim_basi:
            sched.step()
        K0, S0 = getattr(model, "K", None), getattr(model, "S", None)
        if ayar.secim_K and K0:
            model.K = ayar.secim_K
        if ayar.secim_S and S0:
            model.S = ayar.secim_S
        m = degerlendir(model, dogrulama, ayar.metrik_bas, gorunur=ayar.kayip_gorunur)
        if ayar.secim_K and K0:
            model.K = K0
        if ayar.secim_S and S0:
            model.S = S0
        dog = m[ayar.secim_metrik]
        gunluk.append(dict(epoch=ep, egitim_kayip=toplam / adim, dogrulama_ADE=m["ADE"],
                           lr=opt.param_groups[0]["lr"], sure_s=round(time.time() - t0, 1)))
        if ayar.secim_metrik != "ADE":   # üretken model: seçim metriği + örnek ortalaması + KL
            gunluk[-1].update(dogrulama_minSADE=m["minSADE"], dogrulama_ortADE=m["ortADE"],
                              kl=getattr(model, "son_kl", float("nan")))
        if ilerleme:
            g = gunluk[-1]
            print(f"  epoch {ep + 1}/{ayar.epoch}: kayıp {g['egitim_kayip']:.2f} doğrulama ADE {dog:.2f}"
                  f" ({g['sure_s']:.0f} s)", flush=True)
        if dog < en_iyi:
            en_iyi, en_iyi_durum, en_iyi_epoch = dog, copy.deepcopy(model.state_dict()), ep
        elif ep + 1 >= ayar.en_az_epoch and ep - en_iyi_epoch >= ayar.sabir:
            break
    model.load_state_dict(en_iyi_durum)
    if gunluk_yolu is not None:
        _csv_yaz(gunluk_yolu, gunluk)
    return model, gunluk, en_iyi_epoch


def kaydet(yol: Path, model, ayar: EgitimAyari, ek: dict | None = None):
    yol.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"durum": model.state_dict(), "model_ayar": model.ayar,
                "egitim_ayar": asdict(ayar), **(ek or {})}, yol)


def yukle(yol: Path, sinif, cihaz="cpu"):
    k = torch.load(yol, map_location=cihaz, weights_only=True)
    model = sinif(**k["model_ayar"]).to(cihaz)
    model.load_state_dict(k["durum"])
    return model, k


def betik_calistir(main) -> None:
    """`main()`'i çalıştırır ve süreci çıkış koduyla kapatır (betiklerin `__main__` bloğu için).

    Windows'ta cuDNN'in katmanlar arası dropout'lu LSTM eğitiminden sonra Python kapanırken süreç
    0xC0000409 ile çöküyor (Git Bash'te 127): cuDNN'in statik dropout durumu, DLL'ler boşaltılırken yok
    ediliyor. İş bitmiş, dosyalar yazılmış oluyor; yalnız çıkış kodu bozuk. Çare: CUDA kullanıldıysa
    akışlar boşaltılıp süreç `TerminateProcess` ile kapatılır (DLL kapanışı atlanır). Diğer durumda
    normal `sys.exit`. Hata olursa traceback basılır, çıkış kodu 1.
    """
    import sys
    import traceback
    try:
        main()
        kod = 0
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            kod = e.code or 0
        else:
            print(e.code, file=sys.stderr)
            kod = 1
    except BaseException:
        traceback.print_exc()
        kod = 1
    if sys.platform == "win32" and torch.cuda.is_initialized():
        import ctypes
        torch.cuda.synchronize()
        sys.stdout.flush()
        sys.stderr.flush()
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), kod)
    sys.exit(kod)


def _csv_yaz(yol: Path, satirlar: list):
    import csv
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
