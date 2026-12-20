"""Saf Python video işleme servisi testleri (W1)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ghostdef.servis import (
    BolumOzeti,
    IlerlemeOlayi,
    ServisAyar,
    ServisMesgulHatasi,
    VideoDogrulamaHatasi,
    VideoServis,
    sahne_listele,
    video_dogrula,
)
from ghostdef.servis import video_servis as vs


def _sahte_bilgi(sure_s: float = 20.0, fps: float = 25.0) -> dict:
    return {
        "genislik": 1280,
        "yukseklik": 720,
        "fps": fps,
        "sure_s": sure_s,
        "n_kare": int(round(sure_s * fps)),
    }


def _sahte_video_dosyasi(yol: Path, boyut: int = 1024) -> Path:
    yol.write_bytes(b"\x00" * boyut)
    return yol


def test_web_kutuphanesi_import_edilmez():
    kod = (
        "import sys; "
        "import ghostdef.servis.video_servis; "
        "yasak = [m for m in ('fastapi', 'starlette', 'uvicorn') if m in sys.modules]; "
        "assert not yasak, f'Yasak modüller yüklendi: {yasak}'"
    )
    pr = subprocess.run([sys.executable, "-c", kod], capture_output=True, text=True, check=False)
    assert pr.returncode == 0, pr.stderr or pr.stdout


def test_video_dogrula_reddetmeleri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi(20.0))

    # 1. Geçersiz uzantı
    txt = _sahte_video_dosyasi(tmp_path / "deneme.txt")
    with pytest.raises(VideoDogrulamaHatasi, match="uzantı"):
        video_dogrula(txt, ServisAyar())

    # 2. Dosya yok
    with pytest.raises(VideoDogrulamaHatasi, match="bulunamadı"):
        video_dogrula(tmp_path / "yok.mp4", ServisAyar())

    # 3. Boş dosya
    bos = tmp_path / "bos.mp4"
    bos.write_bytes(b"")
    with pytest.raises(VideoDogrulamaHatasi, match="boş"):
        video_dogrula(bos, ServisAyar())

    # 4. Boyut aşımı
    buyuk = _sahte_video_dosyasi(tmp_path / "buyuk.mp4", boyut=2 * 1024 * 1024)
    with pytest.raises(VideoDogrulamaHatasi, match="boyut"):
        video_dogrula(buyuk, ServisAyar(maks_boyut_mb=1))

    # 5. Kısa süre
    gecerli = _sahte_video_dosyasi(tmp_path / "ok.mp4")
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi(3.5))
    with pytest.raises(VideoDogrulamaHatasi, match="kısa"):
        video_dogrula(gecerli, ServisAyar())

    # 6. Maksimum süreyi aşan video
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi(200.0))
    with pytest.raises(VideoDogrulamaHatasi, match="süre"):
        video_dogrula(gecerli, ServisAyar(maks_sure_s=120.0))

    # 7. Bozuk kırpma aralıkları
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi(60.0))
    with pytest.raises(VideoDogrulamaHatasi):
        video_dogrula(gecerli, ServisAyar(baslangic_s=20.0, bitis_s=10.0))
    with pytest.raises(VideoDogrulamaHatasi):
        video_dogrula(gecerli, ServisAyar(baslangic_s=10.0, bitis_s=12.0))
    with pytest.raises(VideoDogrulamaHatasi):
        video_dogrula(gecerli, ServisAyar(baslangic_s=10.0, bitis_s=90.0))
    with pytest.raises(VideoDogrulamaHatasi):
        video_dogrula(gecerli, ServisAyar(baslangic_s=-1.0))

    # 8. Geçerli kırpılmış aralık kabul edilir
    bilgi = video_dogrula(gecerli, ServisAyar(baslangic_s=5.0, bitis_s=25.0))
    assert bilgi["kirpma_gerekli"] is True
    assert bilgi["etkili_sure_s"] == 20.0


def test_is_calistir_ilerleme_ve_gpu_kilidi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi(15.0))
    video = _sahte_video_dosyasi(tmp_path / "mac.mp4")

    basladi = threading.Event()
    devam = threading.Event()

    def _sahte_calistirici(is_id, _video_yolu, _orijinal_ad, _ayar, _bilgi, _ofset, yay):
        yay("sahne", 1.0, "Kesme tamam", {"n_kesme": 1})
        basladi.set()
        assert devam.wait(timeout=5.0)
        yay("tespit", 0.5, "Oyuncu tespiti", None)
        yay("tespit", 1.0, "Tespit tamam", None)
        yay("takip", 1.0, "Takip tamam", None)
        yay("kalibrasyon", 0.5, "PnLCalib kp", None)
        yay("kalibrasyon", 1.0, "Kalibrasyon tamam", None)
        yay("takim", 1.0, "Takım kümeleme tamam", None)
        yay("on_isleme", 1.0, "Ön işleme tamam", None)
        yay("doldurma", 1.0, "Doldurma tamam", None)
        yay("hayalet", 1.0, "Hayalet tamam", None)
        yay("paketleme", 0.8, "Kaydediliyor", None)
        bolum = BolumOzeti(
            ad=f"web_{is_id}_p01_b1",
            dosya=f"web_{is_id}_p01_b1.json",
            veri_url=f"/outputs/sahne3d/web_{is_id}_p01_b1.json",
            izleyici_url=f"/web3d/index.html?veri=/outputs/sahne3d/web_{is_id}_p01_b1.json",
            sure_s=10.0,
            pencere_sayisi=6,
            hucum_gozlenen=0.72,
            hucum_takim=0,
            baslangic_s=0.5,
            bitis_s=10.5,
        )
        return [bolum], [], 0.94, 0.81

    servis = VideoServis(cikti_dizini=tmp_path / "sahne3d", calistirici=_sahte_calistirici)
    olaylar: list[IlerlemeOlayi] = []
    sonuc_kutusu: dict = {}

    def _birinci():
        sonuc_kutusu["sonuc"] = servis.is_calistir(
            video,
            ServisAyar(),
            is_id="test01",
            orijinal_ad="orijinal.mp4",
            ilerleme_cb=olaylar.append,
        )

    t = threading.Thread(target=_birinci)
    t.start()
    assert basladi.wait(timeout=5.0)
    assert servis.mesgul_mu() is True
    assert servis.aktif_is_id() == "test01"

    # Eşzamanlı ikinci iş ServisMesgulHatasi fırlatmalı
    with pytest.raises(ServisMesgulHatasi) as exc_info:
        servis.is_calistir(video, ServisAyar(), is_id="test02", mesgul_hata=True)
    assert exc_info.value.aktif_is_id == "test01"

    devam.set()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert servis.mesgul_mu() is False
    assert servis.aktif_is_id() is None

    sonuc = sonuc_kutusu["sonuc"]
    sozluk = sonuc.sozluge()
    assert sozluk["is_id"] == "test01"
    assert sozluk["video_adi"] == "orijinal.mp4"
    assert len(sozluk["bolumler"]) == 1
    assert sozluk["kalib_ok_oran"] == 0.94
    assert sozluk["top_kapsama"] == 0.81

    yuzdeler = [o.yuzde for o in olaylar]
    assert yuzdeler[0] >= 0.0
    assert yuzdeler[-1] == 1.0
    assert all(0.0 <= y <= 1.0 for y in yuzdeler)
    assert yuzdeler == sorted(yuzdeler), f"İlerleme tekdüze değil: {yuzdeler}"
    asamalar = [o.asama for o in olaylar]
    for beklenen in ("dogrulama", "sahne", "tespit", "takip", "kalibrasyon", "takim", "on_isleme", "doldurma", "hayalet", "paketleme"):
        assert beklenen in asamalar


def test_sahne_listele_tolerans_ve_siralama(tmp_path: Path):
    eski_dosya = tmp_path / "J03WOH_seg101.json"
    yeni_dosya = tmp_path / "web_abc123_p01_b1.json"
    trt_dosya = tmp_path / "video_v7_trt_p01_b1.json"
    bozuk_json = tmp_path / "bozuk.json"
    semasiz_json = tmp_path / "semasiz.json"

    for p, n_kare in [(eski_dosya, 50), (trt_dosya, 100), (yeni_dosya, 140)]:
        p.write_text(json.dumps({"t": [i * 0.1 for i in range(n_kare)], "hz": 10.0}), encoding="utf-8")
    bozuk_json.write_text("{gecersiz json", encoding="utf-8")
    semasiz_json.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")

    simdi = time.time()
    os.utime(eski_dosya, (simdi - 300, simdi - 300))
    os.utime(trt_dosya, (simdi - 100, simdi - 100))
    os.utime(yeni_dosya, (simdi, simdi))

    liste = sahne_listele(tmp_path)
    assert [x["dosya"] for x in liste] == [
        "web_abc123_p01_b1.json",
        "video_v7_trt_p01_b1.json",
        "J03WOH_seg101.json",
    ]
    ilk = liste[0]
    assert ilk["kaynak"] == "web"
    assert ilk["sure_s"] == 14.0
    assert ilk["n_kare"] == 140
    assert ilk["veri_url"] == "/outputs/sahne3d/web_abc123_p01_b1.json"
    assert ilk["izleyici_url"] == "/web3d/index.html?veri=/outputs/sahne3d/web_abc123_p01_b1.json"
    assert liste[1]["kaynak"] == "trt"
    assert liste[2]["kaynak"] == "idsse"
