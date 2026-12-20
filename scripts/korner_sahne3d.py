"""Korner 3D sahne (K4b): IDSSE test kornerinden iyi / kötü örnek → web3d/ sahne JSON'u (görüntüleyici değiştirilmeden).
Sahne vuruş karesinde DONUK (korner verisi tek an): 20 aynı kare, 10 Hz; koordinatlar korner yönlendirmesinde (hücum +x'e, köşe y ≤ 34).
Hayalet = modelin tek örneği (difüzyon: sabit tohum, K=1) ↔ gerçek savunmacılarla Macar eşleşmesiyle yuvalara yerleştirilir (bağ şeridi için);
kaleci hedef dışı: kaleci hayaleti gerçek kaleci konumudur. Eşleşmeyen tahmin (gerçek savunmacı eksikse) çizilmez.
Kullanım: python scripts/korner_sahne3d.py --model transformer|difuzyon_ayarli [--aday X --ddim S] [--kat 0]
Çıktı: outputs/sahne3d/korner_<idsse_mac>_<no>.json (+ stdout'ta seçilen örnekler ve hataları)."""
import argparse
import json

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import korner_ortak as ko

KOK = ko.SONUC.parents[1]
KARE, HZ = 20, 10.0


def model_yukle(ad, kat, cihaz, aday=None, ddim=25):
    if ad == "transformer":
        m = ko.KornerTransformer().to(cihaz)
        m.load_state_dict(torch.load(ko.CIKTI / f"agirlik_transformer_kat{kat}.pt", map_location=cihaz))
        return m.eval()
    import korner_ayar as ka
    return ka.yukle(aday, kat, cihaz, ddim)


def sahne(T, D, i, tah, no):
    """Satır i → sahne sözlüğü. tah [10,2] metre."""
    gk = np.flatnonzero(T["d_var"][i] & T["d_kaleci"][i])
    sd = np.flatnonzero(T["d_var"][i] & ~T["d_kaleci"][i])[:ko.N_SD]
    # yuva sırası = savunma slotları (gerçek konumlar `d_xy`); tahmin gerçek saha savunmacılarına Macar ile atanır
    c = np.linalg.norm(T["d_xy"][i][sd][:, None] - tah[None], axis=-1)
    r, s = linear_sum_assignment(c)
    ghost = np.zeros((11, 2))
    for a, b in zip(r, s):
        ghost[sd[a]] = tah[b]
    if len(gk):
        ghost[gk[0]] = T["d_xy"][i][gk[0]]
    vur = T["a_vurucu"][i]
    roller = [("TW" if T["a_kaleci"][i][j] else "Kornerci" if vur[j] else "Hücumcu") for j in range(11)] + \
             [("TW" if T["d_kaleci"][i][j] else "Savunmacı") for j in range(11)]
    xy = np.concatenate([np.nan_to_num(T["a_xy"][i]), np.nan_to_num(T["d_xy"][i])]).reshape(-1)
    maske = np.concatenate([T["a_var"][i], T["d_var"][i]]).astype(int)
    return {
        "mac": str(T["mac_id"][i]), "segment": int(no), "hz": HZ, "saha": [105, 68],
        "oyuncular": [{"takim": "hucum" if j < 11 else "savunma", "rol": roller[j], "id": f"{T['mac_id'][i]}_{j}"} for j in range(22)],
        "t": [round(k / HZ, 2) for k in range(KARE)],
        "xy": [np.round(xy, 2).tolist()] * KARE,
        "maske": [maske.tolist()] * KARE,
        "top": [[round(float(T["top_xy"][i][0]), 2), round(float(T["top_xy"][i][1]), 2), 0.0]] * KARE,
        "hayalet": [np.round(ghost.reshape(-1), 2).tolist()] * KARE,
        "korner": {"tur": "korner", "vurus_t": float(T["t"][i])},
    }


N_ON, N_SON, KENAR, HIZ_ESIK = 10, 50, 5, 10.0   # vuruştan önce 1 s, sonra 5 s (10 Hz); hayalet hız eşiği m/s
UCUS_NOT = ("Uçuş bölümü: vuruş anı korner Transformer; geçişten sonra GENEL açık oyun difüzyon hayaleti (d3_v, kurulum A, "
            "duran topa özel değil, eğitimsiz, ölçülmedi, yalnız görsel).")


def gecis(kor, dif, n_on=N_ON, n_gec=5):
    """kor [11,2] sabit korner hayaleti; dif [n,11,2] açık oyun hayaleti, dif[0] = vuruş karesi.
    Dönüş [n_on+n: vuruş öncesi + vuruş karesi (k=0) = kor; k=1..n_gec smoothstep karışım; sonra dif]."""
    k = np.arange(-n_on, len(dif))
    s = np.clip(k / n_gec, 0, 1)
    w = (3 * s ** 2 - 2 * s ** 3)[:, None, None]
    tam = np.concatenate([np.repeat(dif[:1], n_on, 0), dif])
    return (1 - w) * kor[None] + w * tam


def ucus_sahne(T, i, tah, no, ham_on, model_yol, cihaz="cpu", n_gec=0, eslesme="dif"):
    """Korner satırı i için uçuş sahnesi: gerçek iz [vuruş−1 s, vuruş+5 s] + hayalet (korner Transformer → geçiş → d3_v).
    d3_v penceresi VURUŞ karesinde başlar (ölü top geçmişe girmez); pencere ucu hız sıçraması için sonuna KENAR kare fazladan
    üretilip kırpılır (sahne3d_aktar `--kenar` ile aynı gerekçe). n_gec=0: geçiş süresi, hayalet hızı ≤ HIZ_ESIK olan en kısa
    (5 kare adımlı) süre. Dönüş (sahne sözlüğü, hız istatistikleri)."""
    from dataclasses import replace
    from hayalet_harita import hayalet_uret, yukle_mac
    from ghostdef.data.ortak_format import ortak_formata
    mac, p = str(T["mac_id"][i]), int(T["period"][i])
    kose = np.array([[0, 0], [0, 68], [105, 0], [105, 68]])
    # vuruş karesi = korner t'sine yakın ilk CANLI kare, top köşede (ölü→canlı ara değer karesi topu ortada gösterir)
    f0 = next(f for f in np.flatnonzero((ham_on.period == p) & (ham_on.t >= T["t"][i] - 0.06)) if ham_on.oyunda[f]
              and np.linalg.norm(kose - ham_on.top[f, :2], axis=1).min() < 3.5)
    assert ham_on.t[f0] - T["t"][i] < 0.25
    top = ham_on.top.copy()   # ölü top izi son çıkış yerinde donuk: vuruş öncesi top köşe noktasında dursun (yalnız gösterim)
    top[f0 - N_ON:f0, :2], top[f0 - N_ON:f0, 2] = top[f0, :2], 0.0
    ham_on = replace(ham_on, top=top)
    seg = np.full(len(ham_on.t), -1, np.int32)
    a, b = f0 - N_ON, f0 + N_SON + 1 + KENAR
    seg[a:b] = 0
    # hücum eden takım: vuruş karesinde hücum yuvaları satırın hücumcularıyla eşleşen
    en = None
    for h in (0, 1):
        sahip = ham_on.sahip.copy()
        sahip[a:b] = h
        of = ortak_formata(replace(ham_on, sahip=sahip), seg)
        x, m = of["pos"][N_ON, :11], of["mask"][N_ON, :11]
        for flip in (False, True):
            y = x.copy()
            if flip:
                y[:, 1] = 68 - y[:, 1]
            c = np.linalg.norm(y[m][:, None] - T["a_xy"][i][T["a_var"][i]][None], axis=-1)
            r, s = linear_sum_assignment(c)
            if en is None or c[r, s].mean() < en[0]:
                en = (c[r, s].mean(), of, flip)
    hata, of, flip = en
    assert hata < 1.5, f"hücum takımı/yönü satırla eşleşmedi ({hata:.2f} m)"
    if flip != (of["pos"][N_ON, 22, 1] > 34):
        raise SystemExit("aynalama topun y'siyle tutarsız")
    m, d = yukle_mac(mac, model_yol, cihaz, d=of)
    sl = slice(N_ON, None)
    dif = hayalet_uret(m, d["pos"][sl].astype(np.float32), d["mask"][sl], d["gorunur"][sl], d["top_z"][sl].astype(np.float32), tohum=0)
    ay = lambda x: np.stack([x[..., 0], 68 - x[..., 1]], -1) if flip else x
    dif, pos = ay(dif), ay(d["pos"])
    # korner Transformer: 10 saha tahmini → vuruş karesindeki gerçek saha savunmacılarına Macar (kaleci: gerçek)
    gercek = pos[N_ON, 12:22]
    # eslesme "dif": tahmin d3_v yuvalarına (geçişte sıçrama en az); "gercek": gerçek savunmacılara (bağ şeridi en kısa)
    r, s = linear_sum_assignment(np.linalg.norm((dif[0, 1:] if eslesme == "dif" else gercek)[:, None] - tah[None], axis=-1))
    kor = dif[0].copy()
    kor[0] = pos[N_ON, 11]
    for u, v in zip(r, s):
        kor[1 + u] = tah[v]
    dif, pos = dif[:N_SON + 1], pos[:N_ON + N_SON + 1]
    d = {k: (v[:N_ON + N_SON + 1] if k in ("mask", "top_z") else v) for k, v in d.items()}
    for n_gec in ([n_gec] if n_gec else range(5, 46, 5)):
        ghost = gecis(kor, dif, n_gec=n_gec)
        hiz = np.linalg.norm(np.diff(ghost, axis=0), axis=-1) * HZ
        if hiz.max() <= HIZ_ESIK:
            break
    ist = dict(gecis_kare=n_gec, maks=float(hiz.max()), gecis_maks=float(hiz[N_ON:N_ON + n_gec + 1].max()), dif_maks=float(np.linalg.norm(np.diff(dif, axis=0), axis=-1).max() * HZ),
               kor_dif_ort=float(np.linalg.norm(kor[1:] - dif[0, 1:], axis=-1).mean()), kor_dif_maks=float(np.linalg.norm(kor[1:] - dif[0, 1:], axis=-1).max()))
    n = len(pos)
    top = np.c_[ay(pos[:, 22]), d["top_z"]]
    vur = int(np.argmin(np.linalg.norm(pos[N_ON, 1:11] - pos[N_ON, 22], axis=-1))) + 1
    ids = d["oyuncu_id"][d["seg_oyuncu"][0]]
    roller = [("TW" if j == 0 else "Kornerci" if j == vur else "Hücumcu") for j in range(11)] + ["TW"] + ["Savunmacı"] * 10
    xy = pos[:, :22].reshape(n, -1)
    return {
        "mac": mac, "segment": int(no), "hz": HZ, "saha": [105, 68],
        "oyuncular": [{"takim": "hucum" if j < 11 else "savunma", "rol": roller[j], "id": f"{ids[j]}"} for j in range(22)],
        "t": [round(k / HZ, 2) for k in range(n)],
        "xy": np.round(xy, 2).tolist(), "maske": d["mask"][:, :22].astype(int).tolist(),
        "top": np.round(top, 2).tolist(), "hayalet": np.round(ghost.reshape(n, -1), 2).tolist(),
        "korner": {"tur": "korner", "vurus_t": float(T["t"][i]), "vurus_kare": N_ON, "gecis_kare": n_gec, "ucus_not": UCUS_NOT,
                   "hucum_takim_eslesme_m": round(float(hata), 2)},
    }, ist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["transformer", "difuzyon_ayarli"])
    ap.add_argument("--aday")
    ap.add_argument("--ddim", type=int, default=25)
    ap.add_argument("--kat", type=int, default=0)
    ap.add_argument("--cihaz", default="cpu")
    ap.add_argument("--gecis", type=int, default=0, help="uçuş geçişi kare sayısı (10 Hz); 0 = hayalet hızı ≤10 m/s olan en kısa süre")
    ap.add_argument("--ucus", help="uçuş sahnesi ekle (K4c): d3_v model adı, örn. ayar/d3_v/t0/A (<maç>.pt); yeni dosya korner_ucus_*.json")
    a = ap.parse_args()
    T = {k: v for k, v in np.load(ko._korner.KOK / "idsse.npz").items()}
    D = ko.tensorle(T)
    m = model_yukle(a.model, a.kat, a.cihaz, a.aday, a.ddim)
    tah = (m.uret(D, a.cihaz, K=1, tohum=1234) if a.model != "transformer" else m.uret(D, a.cihaz))[:, 0]
    h = np.array([ko.eslestir_hata(tah[i], D["y"][i], D["y_m"][i]) for i in range(len(tah))])
    ok = (D["tur"] == 0) & (D["y_m"].sum(1) == ko.N_SD) & (D["a_m"].sum(1) >= 10) & ~np.isnan(h)
    # korner sırası: maç içi satır sırası
    no = np.zeros(len(h), int)
    for mac in set(D["mac"]):
        k = np.flatnonzero(D["mac"] == mac)
        no[k] = np.arange(len(k))
    aday = np.flatnonzero(ok)
    sec = {"iyi": aday[np.argmin(h[aday])], "kotu": aday[np.argmax(h[aday])]}
    print(f"IDSSE korner hata (kat {a.kat}, tek örnek): ort {np.nanmean(h[D['tur'] == 0]):.2f} m, uygun {len(aday)}")
    out = KOK / "outputs" / "sahne3d"
    out.mkdir(parents=True, exist_ok=True)
    for ad, i in sec.items():
        j = sahne(T, D, i, tah[i], no[i])
        j["korner"].update(ornek=ad, model=a.model, hata_m=float(h[i]))
        yol = out / f"korner_{D['mac'][i]}_{no[i]}.json"
        if not a.ucus:   # --ucus: mevcut donuk sahneler yeniden yazılmaz
            yol.write_text(json.dumps(j, separators=(",", ":")), encoding="utf-8")
        print(f"{ad}: {yol.name} hata {h[i]:.2f} m (t={T['t'][i]:.1f} s)")
        if a.ucus:
            from ghostdef.data import idsse
            from ghostdef.data.ortak_format import yeniden_ornekle
            mac = str(D["mac"][i])
            ju, ist = ucus_sahne(T, i, tah[i], no[i], yeniden_ornekle(idsse.yukle(mac), 10.0),
                                 KOK / "outputs" / "modeller" / a.ucus / f"{mac}.pt", a.cihaz, a.gecis)
            ju["korner"].update(ornek=ad, model=f"{a.model} -> {a.ucus}", hata_m=float(h[i]), hayalet_hiz=ist)
            yu = out / f"korner_ucus_{mac}_{no[i]}.json"
            yu.write_text(json.dumps(ju, separators=(",", ":")), encoding="utf-8")
            print(f"  uçuş: {yu.name} kare {len(ju['t'])}; hayalet hız maks {ist['maks']:.1f} m/s (geçiş {ist['gecis_kare']} kare, hız {ist['gecis_maks']:.1f}, yalnız d3_v {ist['dif_maks']:.1f}); "
                  f"korner-d3_v vuruş karesi ort {ist['kor_dif_ort']:.1f} / maks {ist['kor_dif_maks']:.1f} m")


if __name__ == "__main__":
    main()
