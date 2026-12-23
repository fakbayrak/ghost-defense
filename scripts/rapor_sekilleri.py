"""Rapor şekilleri E1, E2, E3, E5, E6 -> outputs/rapor_sekiller/*.png (300 dpi).
Kullanım: .venv/Scripts/python scripts/rapor_sekilleri.py"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "outputs" / "rapor_sekiller"
CIKTI.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
HUC, SAV, HAY, GRI = "#e0546a", "#1fa5b8", "#8fd3e0", "#4a4a4a"
AÇIK = {HUC: "#fbe3e7", SAV: "#dff2f5", HAY: "#eef9fb", GRI: "#f0f0f0"}
W = 16 / 2.54  # inç


def tuval(h, xl=100, yl=None):
    yl = yl or xl * h / W
    fig = plt.figure(figsize=(W, W * yl / xl))  # eşit ölçek: veri birimi x ve y'de aynı uzunluk
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xl)
    ax.set_ylim(0, yl)
    ax.axis("off")
    return fig, ax


def kutu(ax, x, y, w, h, metin, renk=GRI, fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=AÇIK[renk], ec=renk, lw=1))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def ok(ax, a, b, renk=GRI, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=renk, lw=1.1, **kw))


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad, dpi=300, facecolor="white")
    plt.close(fig)


def e1():
    fig, ax = tuval(10.2, 100, 63.75)
    # sütun başlıkları
    for x, w, t in [(1, 18, "Veri kaynakları"), (22, 20, "Ortak format"), (45, 18, "Modeller"),
                    (66, 16, "Değerlendirme"), (85, 14, "Çıktılar")]:
        ax.text(x + w / 2, 61.5, t, ha="center", fontsize=8.5, fontweight="bold")
    kaynak = ["IDSSE (7 maç, 25 Hz)", "PFF 2022 DK (64 maç)", "Metrica (3 maç)", "StatsBomb 360"]
    for i, t in enumerate(kaynak):
        kutu(ax, 1, 51 - i * 7.2, 18, 5.6, t, SAV)
    kutu(ax, 1, 14.5, 18, 5.6, "SoccerNet-GSR /\nyayın videosu", HUC)
    # video kolu
    kutu(ax, 1, 3, 40.5, 8.2, "Video kolu (V7): YOLO11 + BoT-SORT +\nPnLCalib + SigLIP/KMeans + Macar hizalama", HUC, fs=6.8)
    ok(ax, (10, 14.5), (10, 11.2), HUC)
    ok(ax, (41.5, 7), (51, 7), HUC)
    ax.text(51.8, 7, "ortak formata", fontsize=6.5, va="center", color=HUC)
    # ortak format
    kutu(ax, 22, 22, 20, 36.5,
         "10 Hz örnekleme\n\n105 × 68 m saha,\n[0, 1] normalize\n\nHücum hep\nsoldan sağa\n\nŞablon yuvaları\n(kaleci + 10 rol)\n\nMaske kanalı\n(görünürlük)\n\n5 s pencere\n(2 s geçmiş + 3 s gelecek)",
         GRI, fs=6.8)
    for i in range(4):
        ok(ax, (19, 53.8 - i * 7.2), (22, 53.8 - i * 7.2))
    ok(ax, (19, 17.3), (22, 24), HUC)
    # modeller
    for i, t in enumerate(["Baseline'lar (sabit hız,\nrol ortalaması)", "LSTM", "Transformer", "CVAE", "Difüzyon (B-spline\nkatsayı uzayında)"]):
        kutu(ax, 45, 50 - i * 9.3, 18, 7, t, SAV if i < 4 else HAY, fs=6.8, bold=(i == 4))
    ok(ax, (42, 40), (45, 40))
    # değerlendirme
    for i, t in enumerate(["ADE / FDE,\nminSADE, ortADE", "Gerçekçilik\n(hız, ivme, şekil)", "C2ST", "Transfer\n(PFF → IDSSE)", "Sağlamlık\n(AS3, video)"]):
        kutu(ax, 66, 50 - i * 9.3, 16, 7, t, GRI, fs=6.5)
    ok(ax, (63, 40), (66, 40))
    # çıktılar
    for i, t in enumerate(["2B mini harita", "3B sahne\n(Three.js)", "FastAPI web\narayüzü", "Maç modu"]):
        kutu(ax, 85, 50 - i * 9.3 - 4.65, 14, 7, t, HUC if False else HAY, fs=6.8)
    ok(ax, (82, 40), (85, 40))
    ax.text(50, 0.8, "Renk: mavi = veri / model, kırmızı = video kolu, açık mavi = hayalet çıktı", ha="center", fontsize=6, color=GRI)
    kaydet(fig, "E1_mimari.png")


def e2():
    fig, ax = tuval(7.2, 100, 45)
    x0, x1, xh = 12, 96, 12 + (96 - 12) * 2 / 5  # 0 s, 5 s, 2 s
    ax.annotate("", (98, 36), (x0 - 1, 36), arrowprops=dict(arrowstyle="-|>", color=GRI, lw=1))
    for s in range(6):
        x = x0 + (x1 - x0) * s / 5
        ax.plot([x, x], [35.2, 36.8], color=GRI, lw=1)
        ax.text(x, 38.2, f"{s} s", ha="center", fontsize=7)
    ax.text(98, 33.3, "zaman (10 Hz, 50 kare)", ha="right", fontsize=6.5, color=GRI)
    ax.plot([xh, xh], [4, 36], color=GRI, ls="--", lw=0.9, zorder=0)
    ax.text((x0 + xh) / 2, 41, "geçmiş (H = 20 kare)", ha="center", fontsize=7, fontweight="bold")
    ax.text((xh + x1) / 2, 41, "gelecek (F = 30 kare)", ha="center", fontsize=7, fontweight="bold")
    # kurulum A
    ax.text(1, 27.5, "Kurulum A\n(hayalet)", fontsize=7.5, fontweight="bold", va="center")
    kutu(ax, x0, 25, x1 - x0, 3.6, "Koşul: hücum (11 oyuncu) + top (x, y, z), 5 s boyunca", HUC)
    kutu(ax, x0, 19.5, x1 - x0, 3.6, "Hedef: savunma, tüm pencere üretilir (savunma hiç verilmez)", HAY)
    # kurulum B
    ax.text(1, 11.5, "Kurulum B\n(tahmin)", fontsize=7.5, fontweight="bold", va="center")
    kutu(ax, x0, 12.8, x1 - x0, 3.6, "Koşul: hücum + top, 5 s boyunca", HUC)
    kutu(ax, x0, 7.5, xh - x0, 3.6, "Koşul: savunma geçmişi (2 s)", SAV)
    kutu(ax, xh, 7.5, x1 - xh, 3.6, "Hedef: savunmanın son 3 s'si tahmin edilir", HAY)
    # metrik köprüsü
    ax.annotate("", (x1, 3.2), (xh, 3.2), arrowprops=dict(arrowstyle="<->", color=GRI, lw=1))
    ax.text((xh + x1) / 2, 0.8, "ADE / FDE yalnız son 3 s üzerinden", ha="center", fontsize=7)
    # kutu(ax, ... "") üstteki boş şerit gereksiz; silmek yerine görünmez bırakmıyoruz
    kaydet(fig, "E2_kurulum.png")


def e3():
    fig, ax = tuval(10.5, 100, 65.6)
    ax.text(50, 63.5, "Eğitim", ha="center", fontsize=8.5, fontweight="bold")
    kutu(ax, 2, 49, 19, 10, "Gerçek savunma\nyörüngesi\nx (50 kare × 11 yuva)", SAV, fs=6.8)
    kutu(ax, 26, 49, 19, 10, "10 kübik B-spline\nkatsayısına izdüşüm\nc₀ = B⁺ (x − taban) / ölçek", HAY, fs=6.5)
    kutu(ax, 50, 49, 23, 10, "İleri süreç, T = 100,\nkosinüs çizelgesi\ncₜ = √ᾱₜ c₀ + √(1−ᾱₜ) ε", GRI, fs=6.5)
    kutu(ax, 78, 49, 20, 10, "Transformer\ngürültü giderici\nv̂ tahmini", SAV, fs=6.8, bold=True)
    ok(ax, (21, 54), (26, 54)); ok(ax, (45, 54), (50, 54)); ok(ax, (73, 54), (78, 54))
    kutu(ax, 64, 34, 34, 9, "Koşul: hücum (kare başı) + top (x, y, z)\n+ gürültü seviyesi (zaman) gömmesi", HUC, fs=6.5)
    ok(ax, (88, 43), (88, 49), HUC)
    kutu(ax, 18, 34, 40, 9, "ĉ₀ = √ᾱₜ cₜ − √(1−ᾱₜ) v̂\nKayıp: B ĉ₀ yörüngesi ile gerçek yörünge\narasındaki ortalama Öklid uzaklığı (m)", GRI, fs=6.3)
    ok(ax, (88, 49), (58, 41.5), GRI, connectionstyle="arc3,rad=0.15")
    ax.text(50, 28.5, "Çıkarım (kurulum A: yalnız hücum + top verilir)", ha="center", fontsize=8.5, fontweight="bold")
    ax.plot([2, 98], [27, 27], color="#bbbbbb", lw=0.6)
    y = 12
    kutu(ax, 2, y, 17, 11, "Saf gürültü\nc_T ~ N(0, I)\n(10 katsayı × 11 yuva)", GRI, fs=6.5)
    kutu(ax, 24, y, 24, 11, "DDIM (η = 0), S = 5 adım\nher adımda Transformer:\nv̂ → ĉ₀ → bir sonraki cₜ", SAV, fs=6.5, bold=False)
    kutu(ax, 53, y, 20, 11, "K = 20 örnek\n(farklı gürültü\ntohumları)", HAY, fs=6.5)
    kutu(ax, 78, y, 20, 11, "Katsayılardan yörünge\nB ĉ₀ → taban + ölçek·B ĉ₀\n(5 s, 10 saha savunmacısı\n+ kaleci)", HAY, fs=6.1, bold=True)
    ok(ax, (19, 17.5), (24, 17.5)); ok(ax, (48, 17.5), (53, 17.5)); ok(ax, (73, 17.5), (78, 17.5))
    kutu(ax, 24, 1, 24, 7, "koşul: hücum + top", HUC, fs=6.5)
    ok(ax, (36, 8), (36, 12), HUC)
    ax.text(98, 3.2, "Ölçek: A'da 0,2 (saha ortasına göre artık),\nB'de 0,03 (sabit hız tabanına göre artık)",
            ha="right", fontsize=5.8, color=GRI)
    kaydet(fig, "E3_difuzyon.png")


def e6():
    fig, ax = tuval(7.6, 100, 47.5)
    adim = [("Yayın videosu\n(25 fps)", HUC), ("Sahne kesme +\ngeniş açı süzgeci", GRI), ("Tespit: YOLO11m\noyuncu, YOLO11n top", SAV),
            ("İzleme\nBoT-SORT", SAV), ("Kalibrasyon\nPnLCalib: homografi,\nsaha koordinatı", SAV),
            ("Takım ayrımı\nSigLIP + KMeans(2)", SAV), ("Yuva hizalama\n(Macar) + kadraj\ndışı doldurma", GRI),
            ("Hayalet modeli\n(difüzyon, ortak)", HAY), ("3B sahne /\nweb arayüzü", HAY)]
    # 3 satır x 3 sütun, yılan düzeni
    w, h, gx, gy = 26, 9, 8, 5
    konum = []
    for i in range(9):
        r, c = divmod(i, 3)
        c = c if r % 2 == 0 else 2 - c
        konum.append((4 + c * (w + gx), 36 - r * (h + gy)))
    for i, ((t, r), (x, y)) in enumerate(zip(adim, konum)):
        kutu(ax, x, y, w, h, f"{i + 1}. {t}", r, fs=6.8, bold=(i == 7))
    for i in range(8):
        (xa, ya), (xb, yb) = konum[i], konum[i + 1]
        if ya == yb:
            s = 1 if xb > xa else -1
            ok(ax, (xa + w / 2 + s * w / 2, ya + h / 2), (xb + w / 2 - s * w / 2, yb + h / 2))
        else:
            ok(ax, (xa + w / 2, ya), (xb + w / 2, yb + h))
    ax.text(50, 1.2, "Aynı hat GSR 54 test klibinde ve kesiksiz maç kesitinde çalıştırılmıştır (yerel RTX 5070).", ha="center", fontsize=6.5, color=GRI)
    kaydet(fig, "E6_video_hatti.png")


def e5():
    """J03WOH seg 101, kare 106: gerçek + hayalet (d3_v, tohum 0, 5 örnek) doğrudan yüksek çözünürlükte çizilir (video karesi büyütülmez)."""
    import sys
    sys.path.insert(0, str(KOK / "scripts"))
    from hayalet_harita import hayalet_uret, yukle_mac
    from mini_harita import ciz
    mac, seg = "J03WOH", 101
    model, d = yukle_mac(mac, KOK / "outputs" / "modeller" / "ayar" / "d3_v" / "t0" / "A" / f"{mac}.pt")
    sec = d["segment_id"] == seg
    h, orn = hayalet_uret(model, d["pos"][sec].astype(np.float32), d["mask"][sec], d["gorunur"][sec],
                          d["top_z"][sec].astype(np.float32), n_ornek=5, tohum=0)
    ciz(d, seg, CIKTI / "E5_mini_harita", hayalet=h, ornekler=orn, kare_no=106, figsize=(W, W * 0.72), olcek=0.55, dpi=300, font=7.5)


if __name__ == "__main__":
    for fn in (e1, e2, e3, e5, e6):
        fn()
    print("tamam", sorted(p.name for p in CIKTI.iterdir()))
