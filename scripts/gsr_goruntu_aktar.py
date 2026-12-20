"""İşlenmiş SoccerNet-GSR kliplerinden (etiket ve video+r1b_kisa kolu) 2D mini harita GIF/MP4 ve 3D sahne JSON üretir.

Plan: docs/plans/2026-12-18-gsr-gorsel-aktarim.md. Mevcut V4/V5 yardımcılarını yeniden kullanır; model girdileri V4 ile
birebir aynı yuva sırasındadır. Ardışık 5 s pencereler Hann ağırlığıyla birleştirilmeden önce, 40 örtüşen kare üzerindeki
konum uzaklığıyla Macar eşleştirmesi yapılarak pencereler arası yuva takası (3D/bağ çizgisi sıçraması) giderilir.

Kullanım:
    .venv/Scripts/python scripts/gsr_goruntu_aktar.py [--klipler 086 094] [--kat J03WMX] [--cihaz cuda]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ghostdef.data import gsr_on, video_giris as vg
from ghostdef.data.ortak_format import N_TAKIM, TOP
from ghostdef.data.pencere import GECMIS, GELECEK
from ghostdef.data.sablon import Sablon
from ghostdef.data.yuva_hizala import perm_uygula, yuva_hizala
from ghostdef.egitim import betik_calistir, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from mini_harita import ciz
from sahne3d_aktar import aktar
from sifir_atis import MOD, sablon_al
from video_degerlendir import GSR, aglar, kat_haritasi, uret, uret_k, uygula, yigin
from video_hayalet import GRUP_ESIK, birlestir, merkez_pencere
from video_model_doldur import KODLAR, K_ORNEK, ORTAK_YOL, S_ADIM, hucum_uret, video_yigini

KOK = Path(__file__).resolve().parents[1]
L = GECMIS + GELECEK


def en_uzun_bolum(of_v: dict, esik: float) -> list[int]:
    """Video kolunda hücum gözlenen oranı > eşik olan, aynı hücum takımlı en uzun ardışık pencere listesi."""
    S = len(of_v["seg_hucum_takim"])
    baslar = np.rint(of_v["t"][::L] * gsr_on.HZ).astype(int).tolist()
    oran = of_v["gorunur"][:, :N_TAKIM].reshape(S, L, N_TAKIM).mean((1, 2))
    bolumler = vg.boluklere_ayir(baslar, of_v["seg_hucum_takim"].tolist(), oran > esik, gsr_on.ADIM)
    if not bolumler:
        raise SystemExit(f"{of_v['mac_id']}: eşik {esik} üstünde kesintisiz bölüm yok (maks oran {oran.max():.3f})")
    return max(bolumler, key=len)


def bolum_paketle(of: dict, u: dict, idx: list[int], pa: np.ndarray, pd_: np.ndarray,
                  hay_d_w: np.ndarray, hay_t_w: np.ndarray, ad: str,
                  huc_w: np.ndarray | None = None, gen_w: np.ndarray | None = None) -> tuple[dict, dict]:
    """Hizalanmış pencere dizilerini Hann ile birleştirip `mini_harita.ciz` ve `sahne3d_aktar.aktar` girdisine çevirir."""
    W = len(idx)
    rel = np.arange(W) * gsr_on.ADIM
    n = int(rel[-1]) + L
    mw = merkez_pencere(rel, n)
    ki = np.array(idx)[mw] * L + (np.arange(n) - rel[mw])

    att_w = perm_uygula(np.stack([u["pos"][s * L:(s + 1) * L, :N_TAKIM] for s in idx]), pa)
    def_w = perm_uygula(np.stack([u["pos"][s * L:(s + 1) * L, N_TAKIM:TOP] for s in idx]), pd_)
    top_w = np.stack([u["pos"][s * L:(s + 1) * L, TOP:TOP + 1] for s in idx])
    pos = np.concatenate([birlestir(att_w, rel, n), birlestir(def_w, rel, n), birlestir(top_w, rel, n)], axis=1).astype(np.float32)

    m_att = perm_uygula(np.stack([u["mask"][s * L:(s + 1) * L, :N_TAKIM] for s in idx]), pa)[mw, np.arange(n) - rel[mw]]
    m_def = perm_uygula(np.stack([u["mask"][s * L:(s + 1) * L, N_TAKIM:TOP] for s in idx]), pd_)[mw, np.arange(n) - rel[mw]]
    m_top = u["mask"][ki, TOP:TOP + 1]
    mask = np.concatenate([m_att, m_def, m_top], axis=1)

    g_att = perm_uygula(np.stack([u["gorunur"][s * L:(s + 1) * L, :N_TAKIM] for s in idx]), pa)[mw, np.arange(n) - rel[mw]]
    g_def = perm_uygula(np.stack([u["gorunur"][s * L:(s + 1) * L, N_TAKIM:TOP] for s in idx]), pd_)[mw, np.arange(n) - rel[mw]]
    g_top = u["gorunur"][ki, TOP:TOP + 1]
    gor = np.concatenate([g_att, g_def, g_top], axis=1) & mask

    r_att = perm_uygula(np.stack([of["rol"][s * L:(s + 1) * L, :N_TAKIM] for s in idx]), pa)[mw, np.arange(n) - rel[mw]]
    r_def = perm_uygula(np.stack([of["rol"][s * L:(s + 1) * L, N_TAKIM:TOP] for s in idx]), pd_)[mw, np.arange(n) - rel[mw]]
    rol = np.concatenate([r_att, r_def], axis=1)

    s0 = idx[0]
    eski0 = np.arange(2 * N_TAKIM)
    so_att = of["seg_oyuncu"][s0, :N_TAKIM][pa[0]]
    so_def = of["seg_oyuncu"][s0, N_TAKIM:TOP][pd_[0]]
    so = np.concatenate([so_att, so_def])

    hay_d = birlestir(perm_uygula(hay_d_w, pd_), rel, n)
    hay_t = birlestir(perm_uygula(hay_t_w, pd_), rel, n)

    huc = uretilen = None
    if huc_w is not None and gen_w is not None:
        huc = birlestir(perm_uygula(huc_w, pa), rel, n)
        gen_al = perm_uygula(gen_w, pa)
        uretilen = np.zeros((n, N_TAKIM), bool)
        for w, b in enumerate(rel):
            uretilen[b:b + L] |= gen_al[w]
        uretilen &= mask[:, :N_TAKIM]

    d = dict(
        pos=pos, mask=mask, gorunur=gor, top_z=np.zeros(n, np.float32), rol=rol,
        segment_id=np.zeros(n, int), t=of["t"][ki], hz=10.0, period=np.ones(n, np.int8),
        mac_id=np.array(ad), seg_oyuncu=so[None], oyuncu_id=np.append(of["oyuncu_id"], -1),
        rol_kodlari=of["rol_kodlari"],
    )
    return d, dict(n=n, hayalet=hay_d, hayalet_tr=hay_t, hucum=huc, uretilen=uretilen)


def klip_aktar(klip: str, modeller, sab_o: Sablon, kat: str, esik: float, kenar: int, tohum: int, cihaz: str):
    ortak, dif, tr = modeller
    of_e = dict(np.load(GSR / "etiket" / f"{klip}.npz"))
    of_v = dict(np.load(GSR / "video" / f"{klip}.npz"))
    idx = en_uzun_bolum(of_v, esik)

    eski, bos = kat_haritasi(of_e, sab_o)
    ue = uygula(of_e, eski, bos)
    uv = uygula(of_v, eski, bos)

    # Yuva sürekliliği permütasyonu etiket kolundan türetilip her iki kola aynı şekilde uygulanır (kollar arası yuva eşleşmesi korunur).
    pa = yuva_hizala(np.stack([ue["pos"][s * L:(s + 1) * L, :N_TAKIM] for s in idx]))
    pd_ = yuva_hizala(np.stack([ue["pos"][s * L:(s + 1) * L, N_TAKIM:TOP] for s in idx]))

    # 1) Video kolu: r1b kisa hücum doldurma + d3_v / Transformer hayalet
    yv_tum, _ = video_yigini(of_v, eski, bos, KODLAR["kisa"])
    yv = {a: v[idx] for a, v in yv_tum.items()}
    hk, uh = hucum_uret(ortak, yv, K_ORNEK, tohum, cihaz)
    hay_dv = uret_k(dif, yv, hk, cihaz).mean(1).numpy()
    hay_tv = uret_k(tr, yv, hk, cihaz).mean(1).numpy()
    bil = (yv["gorunur"][..., :N_TAKIM] & yv["mask"][..., :N_TAKIM]).numpy()
    gen_w = uh[:, None, :].numpy() & ~bil & yv["mask"][..., :N_TAKIM].numpy()

    ad_v = f"gsr_{klip}_video"
    dv_sahne, rv = bolum_paketle(of_v, uv, idx, pa, pd_, hay_dv, hay_tv, ad_v, hk.mean(1).numpy(), gen_w)

    # 2) Etiket kolu (referans): etiket hücumu + d3_v / Transformer hayalet
    ye_tum = yigin(ue)
    ye = {a: v[idx] for a, v in ye_tum.items()}
    hay_de = uret(dif, ye, cihaz).mean(1).numpy()
    hay_te = uret(tr, ye, cihaz).mean(1).numpy()

    ad_e = f"gsr_{klip}_etiket"
    de_sahne, re_ = bolum_paketle(of_e, ue, idx, pa, pd_, hay_de, hay_te, ad_e)

    # Kayıt: sahne3d JSON (--kenar ile uç kırpmalı) + 2D mini harita GIF/MP4 (aynı kırpılmış aralıkla)
    for ad, d_s, r, ortak_ciz in (
        (ad_v, dv_sahne, rv, True),
        (ad_e, de_sahne, re_, False),
    ):
        js = aktar(d_s, 0, r["hayalet"], r["hucum"], r["uretilen"], kenar=kenar)
        js["hayalet_transformer"] = aktar(d_s, 0, r["hayalet_tr"], kenar=kenar)["hayalet"]
        js["gsr"] = dict(klip=klip, kol="video_model_kisa" if ortak_ciz else "etiket", kat=kat,
                         pencereler=idx, sure_s=round((r["n"] - 2 * kenar) / 10, 1))
        yol_js = KOK / "outputs" / "sahne3d" / f"{ad}.json"
        yol_js.parent.mkdir(parents=True, exist_ok=True)
        yol_js.write_text(json.dumps(js, separators=(",", ":")), encoding="utf-8")

        # Mini haritada da 3D sahneyle aynı kenar kırpmasını uygula
        sl = slice(kenar, r["n"] - kenar) if kenar else slice(None)
        d_ciz = dict(d_s, pos=d_s["pos"][sl], mask=d_s["mask"][sl], gorunur=d_s["gorunur"][sl],
                     top_z=d_s["top_z"][sl], rol=d_s["rol"][sl], segment_id=d_s["segment_id"][sl],
                     t=d_s["t"][sl], period=d_s["period"][sl])
        ort_arg = None
        if ortak_ciz:
            h22 = np.concatenate([r["hucum"][sl], r["hayalet"][sl]], axis=1)
            ur22 = np.concatenate([r["uretilen"][sl], np.ones((len(h22), N_TAKIM), bool)], axis=1)
            ort_arg = (h22, ur22)
        yazilan = ciz(d_ciz, 0, KOK / "outputs" / "mini_harita" / ad, hayalet=r["hayalet"][sl], ortak=ort_arg)
        print(f"{ad}: {js['gsr']['sure_s']} s ({len(idx)} pencere) -> {yol_js.relative_to(KOK)}, "
              f"{', '.join(str(Path(y).relative_to(KOK)) for y in yazilan)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klipler", nargs="+", default=["086", "094"])
    ap.add_argument("--kat", default="J03WMX")
    ap.add_argument("--hucum-esik", type=float, default=GRUP_ESIK)
    ap.add_argument("--kenar", type=int, default=5)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    t0 = time.time()
    ortak, ko = yukle(MOD / ORTAK_YOL.format(kat=a.kat), HayaletDifuzyon, a.cihaz)
    ortak.S, ortak.saha_izdusum = S_ADIM, True
    sab_o = Sablon(np.array(ko["sablon"]["hucum"]), np.array(ko["sablon"]["savunma"]))
    mod = {}
    for kisa, _, sinif, yol in aglar([0]):
        m, ka = yukle(MOD / yol.format(kat=a.kat), sinif, a.cihaz)
        assert np.allclose(sablon_al(ka).hucum, sab_o.hucum), kisa
        mod[kisa] = m.eval()
    modeller = (ortak.eval(), mod["Difüzyon"], mod["Transformer"])

    for klip in a.klipler:
        klip_aktar(klip, modeller, sab_o, a.kat, a.hucum_esik, a.kenar, a.tohum, a.cihaz)
    print(f"Tamamlandı ({time.time() - t0:.1f} s).")


if __name__ == "__main__":
    betik_calistir(main)
