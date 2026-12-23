import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ghostdef.grafik import tr_kaydet, tr_sayi


def test_tr_sayi():
    assert tr_sayi("5.80 m, v1.5; 2026-12.") == "5,80 m, v1,5; 2026-12."


def test_tr_kaydet_tik_ve_metin(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0.0, 2.5])
    ax.text(0.5, 1, "ADE 5.8")
    tr_kaydet(fig, tmp_path / "a.png")
    fig.canvas.draw()
    assert all("." not in t.get_text() for t in ax.get_yticklabels())
    assert "5,8" in ax.texts[0].get_text()
