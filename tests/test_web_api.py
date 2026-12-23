"""FastAPI yerel web sunucusu testleri (W2)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ghostdef.servis import BolumOzeti, ServisAyar, VideoServis
from ghostdef.servis import video_servis as vs
from ghostdef.web.app import uygulama_olustur


def _sahte_bilgi() -> dict:
    return {"genislik": 1280, "yukseklik": 720, "fps": 25.0, "sure_s": 20.0, "n_kare": 500}


def _sse_olaylari_coz(govde: str) -> list[tuple[str, dict]]:
    olaylar: list[tuple[str, dict]] = []
    for blok in govde.strip().split("\n\n"):
        if not blok.strip() or blok.lstrip().startswith(":"):
            continue
        event_ad = "message"
        data_ham = ""
        for satir in blok.splitlines():
            if satir.startswith("event:"):
                event_ad = satir.split(":", 1)[1].strip()
            elif satir.startswith("data:"):
                data_ham = satir.split(":", 1)[1].strip()
        if data_ham:
            olaylar.append((event_ad, json.loads(data_ham)))
    return olaylar


def _test_uygulamasi(
    tmp_path: Path,
    *,
    calistirici=None,
    maks_boyut_mb: int = 200,
):
    sahne_dizin = tmp_path / "sahne3d"
    yukleme_dizin = tmp_path / "uploads"
    statik_dizin = tmp_path / "static"
    web3d_dizin = Path(__file__).parents[1] / "web3d"
    sahne_dizin.mkdir(parents=True, exist_ok=True)
    statik_dizin.mkdir(parents=True, exist_ok=True)
    (statik_dizin / "index.html").write_text("<html><body>test</body></html>", encoding="utf-8")
    (sahne_dizin / "web_ornek_p01_b1.json").write_text(
        json.dumps({"t": [0.0, 0.1, 0.2], "hz": 10.0}),
        encoding="utf-8",
    )
    servis = VideoServis(cikti_dizini=sahne_dizin, calistirici=calistirici)
    app = uygulama_olustur(
        servis=servis,
        sahne_dizin=sahne_dizin,
        yukleme_dizin=yukleme_dizin,
        statik_dizin=statik_dizin,
        web3d_dizin=web3d_dizin,
        maks_boyut_mb=maks_boyut_mb,
    )
    return app, sahne_dizin, yukleme_dizin


def test_saglik_sahneler_ve_web3d_statik(tmp_path: Path):
    app, _, _ = _test_uygulamasi(tmp_path)
    with TestClient(app) as client:
        r_saglik = client.get("/api/saglik")
        assert r_saglik.status_code == 200
        g = r_saglik.json()
        assert g["durum"] == "hazir"
        assert isinstance(g["gpu_var"], bool)
        assert isinstance(g["gpu_adi"], str)
        assert isinstance(g["vram_toplam_mb"], int)
        assert g["aktif_is_id"] is None
        assert g["sahne_sayisi"] == 1

        r_sahneler = client.get("/api/sahneler")
        assert r_sahneler.status_code == 200
        sahneler = r_sahneler.json()["sahneler"]
        assert len(sahneler) == 1
        assert sahneler[0]["dosya"] == "web_ornek_p01_b1.json"
        assert sahneler[0]["veri_url"] == "/outputs/sahne3d/web_ornek_p01_b1.json"

        r_web3d = client.get("/web3d/index.html")
        assert r_web3d.status_code == 200
        assert r_web3d.headers["cache-control"] == "no-cache"  # güncellemeden sonra eski JS modülü kalmasın
        r_ana = client.get("/")
        assert r_ana.status_code == 200
        assert r_ana.headers["cache-control"] == "no-cache"  # kabuk HTML'i de eski kalmasın
        r_cikti = client.get("/outputs/sahne3d/web_ornek_p01_b1.json")
        assert r_cikti.status_code == 200


def test_video_yukle_dogrulama_hatalari(tmp_path: Path):
    app, _, yukleme_dizin = _test_uygulamasi(tmp_path, maks_boyut_mb=1)
    with TestClient(app) as client:
        # Geçersiz uzantı -> 400
        r_uz = client.post("/api/videolar", files={"dosya": ("kotu.txt", b"abc", "text/plain")})
        assert r_uz.status_code == 400

        # Boş dosya -> 400
        r_bos = client.post("/api/videolar", files={"dosya": ("bos.mp4", b"", "video/mp4")})
        assert r_bos.status_code == 400

        # Boyut aşımı -> 413 (yarım dosya silinir)
        buyuk_veri = b"\x01" * (1024 * 1024 + 128)
        r_buyuk = client.post("/api/videolar", files={"dosya": ("dev.mp4", buyuk_veri, "video/mp4")})
        assert r_buyuk.status_code == 413
        assert list(yukleme_dizin.iterdir()) == []

        # Geçersiz kırpma aralığı -> 400
        r_aralik = client.post(
            "/api/videolar",
            files={"dosya": ("ok.mp4", b"0" * 100, "video/mp4")},
            data={"baslangic_s": "10", "bitis_s": "12"},
        )
        assert r_aralik.status_code == 400

        # Geçersiz sayısal alan -> 400
        r_sayi = client.post(
            "/api/videolar",
            files={"dosya": ("ok.mp4", b"0" * 100, "video/mp4")},
            data={"top_bosluk_s": "abc"},
        )
        assert r_sayi.status_code == 400


def test_video_yukle_basarili_ve_sse_tamamlandi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi())

    def _calistirici(is_id, _video_yolu, _orijinal_ad, _ayar, _bilgi, _ofset, yay):
        yay("tespit", 0.5, "Tespit yapılıyor", None)
        yay("kalibrasyon", 1.0, "Kalibrasyon tamam", None)
        yay("paketleme", 1.0, "Bitti", None)
        bolum = BolumOzeti(
            ad=f"web_{is_id}_p01_b1",
            dosya=f"web_{is_id}_p01_b1.json",
            veri_url=f"/outputs/sahne3d/web_{is_id}_p01_b1.json",
            izleyici_url=f"/web3d/index.html?veri=/outputs/sahne3d/web_{is_id}_p01_b1.json",
            sure_s=12.0,
            pencere_sayisi=8,
            hucum_gozlenen=0.68,
            hucum_takim=1,
            baslangic_s=0.5,
            bitis_s=12.5,
        )
        return [bolum], [], 0.91, 0.77

    app, _, yukleme_dizin = _test_uygulamasi(tmp_path, calistirici=_calistirici)
    with TestClient(app) as client:
        r = client.post(
            "/api/videolar",
            files={"dosya": ("../../kötü_yol.mp4", b"x" * 2048, "video/mp4")},
            data={"top_bosluk_s": "1.0", "hucum_gozlenen_esik": "0.5"},
        )
        assert r.status_code == 202
        govde = r.json()
        is_id = govde["is_id"]
        assert govde["durum"] == "bekliyor"
        assert "/" not in govde["dosya_adi"] and "\\" not in govde["dosya_adi"]

        # İşin tamamlanmasını bekle
        son = None
        for _ in range(100):
            r_durum = client.get(f"/api/isler/{is_id}")
            assert r_durum.status_code == 200
            son = r_durum.json()
            if son["durum"] == "tamamlandi":
                break
            time.sleep(0.02)
        assert son is not None and son["durum"] == "tamamlandi"
        assert son["yuzde"] == 1.0
        assert son["sonuc"]["is_id"] == is_id
        assert son["sonuc"]["bolumler"][0]["ad"] == f"web_{is_id}_p01_b1"
        assert list(yukleme_dizin.iterdir()) == []

        # SSE üzerinden terminal olayı al
        with client.stream("GET", f"/api/isler/{is_id}/olaylar") as sse:
            assert sse.status_code == 200
            assert "text/event-stream" in sse.headers["content-type"]
            assert sse.headers["cache-control"] == "no-cache"
            assert sse.headers["x-accel-buffering"] == "no"
            metin = "".join(sse.iter_text())
        olaylar = _sse_olaylari_coz(metin)
        assert len(olaylar) >= 1
        assert olaylar[-1][0] == "tamamlandi"
        assert olaylar[-1][1]["sonuc"]["is_id"] == is_id


def test_eszamanli_ikinci_yukleme_409_ve_bilinmeyen_is_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(vs, "video_bilgi_oku", lambda _p: _sahte_bilgi())
    basladi = threading.Event()
    birak = threading.Event()

    def _yavas_calistirici(_is_id, _video_yolu, _orijinal_ad, _ayar, _bilgi, _ofset, yay):
        yay("tespit", 0.2, "Bekleniyor", None)
        basladi.set()
        assert birak.wait(timeout=5.0)
        return [], [], 0.8, 0.5

    app, _, _ = _test_uygulamasi(tmp_path, calistirici=_yavas_calistirici)
    with TestClient(app) as client:
        # Bilinmeyen is_id -> 404
        assert client.get("/api/isler/yokboyleis").status_code == 404
        assert client.get("/api/isler/yokboyleis/olaylar").status_code == 404

        r1 = client.post("/api/videolar", files={"dosya": ("birinci.mp4", b"a" * 512, "video/mp4")})
        assert r1.status_code == 202
        id1 = r1.json()["is_id"]
        assert basladi.wait(timeout=5.0)

        r2 = client.post("/api/videolar", files={"dosya": ("ikinci.mp4", b"b" * 512, "video/mp4")})
        assert r2.status_code == 409
        assert r2.json()["aktif_is_id"] == id1

        birak.set()
        for _ in range(100):
            if client.get(f"/api/isler/{id1}").json()["durum"] == "tamamlandi":
                break
            time.sleep(0.02)
        assert client.get(f"/api/isler/{id1}").json()["durum"] == "tamamlandi"


def test_maclar_listesi_ve_mac3d_statik(tmp_path: Path):
    mac_dizin = tmp_path / "mac3d"
    mac_dizin.mkdir()
    meta = {"mac": "X1", "hz": 10.0, "n": 600, "takimlar": [{"takim": 0, "ad": "Ev"}, {"takim": 1, "ad": "Dep"}],
            "segmentler": [{"no": 0}, {"no": 1}]}
    (mac_dizin / "X1.json").write_text(json.dumps(meta), encoding="utf-8")
    (mac_dizin / "bozuk.json").write_text("{", encoding="utf-8")
    (mac_dizin / "nan.json").write_text(json.dumps({**meta, "mac": "nan", "hz": float("nan")}), encoding="utf-8")  # NaN meta listeyi 500e düşürmemeli
    (mac_dizin / "X1.bin").write_bytes(b"\x00" * 5000)
    app = uygulama_olustur(
        sahne_dizin=tmp_path / "sahne3d", yukleme_dizin=tmp_path / "uploads", statik_dizin=tmp_path / "static",
        mac_dizin=mac_dizin,
    )
    with TestClient(app) as client:
        m = client.get("/api/maclar").json()["maclar"]
        assert len(m) == 1 and m[0]["mac"] == "X1"
        assert m[0]["segment_sayisi"] == 2 and m[0]["sure_s"] == 60.0
        assert m[0]["veri_url"] == "/outputs/mac3d/X1.json"
        r = client.get("/outputs/mac3d/X1.bin")
        assert r.status_code == 200 and len(r.content) == 5000
        assert r.headers.get("content-encoding") == "gzip"


def test_pas_demo_statik_ve_dizin_yoksa_sessiz(tmp_path: Path):
    pas = tmp_path / "pas_demo"
    pas.mkdir()
    (pas / "paslar.json").write_text('{"a":1}', encoding="utf-8")
    kw = dict(sahne_dizin=tmp_path / "sahne3d", yukleme_dizin=tmp_path / "uploads", statik_dizin=tmp_path / "static",
              mac_dizin=tmp_path / "mac3d")
    with TestClient(uygulama_olustur(pas_dizin=pas, **kw)) as client:
        r = client.get("/outputs/pas_demo/paslar.json")
        assert r.status_code == 200 and r.json() == {"a": 1}
        assert r.headers["cache-control"] == "no-cache"
    with TestClient(uygulama_olustur(pas_dizin=tmp_path / "yok", **kw)) as client:   # dizin yok: uygulama açılır, 404
        assert client.get("/outputs/pas_demo/paslar.json").status_code == 404
    assert not (tmp_path / "yok").exists()
