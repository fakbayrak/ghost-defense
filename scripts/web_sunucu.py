"""Yerel Hayalet Savunma web sunucusunu başlatır.

Kullanım:
  .venv/Scripts/python scripts/web_sunucu.py [--host 127.0.0.1] [--port 8000]
"""
from __future__ import annotations

import argparse

import uvicorn

from ghostdef.web.app import uygulama_olustur


def main() -> None:
    ap = argparse.ArgumentParser(description="Hayalet Savunma yerel FastAPI sunucusu")
    ap.add_argument("--host", default="127.0.0.1", help="Dinleme adresi (varsayılan: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Dinleme portu (varsayılan: 8000)")
    args = ap.parse_args()

    if not (1 <= args.port <= 65535):
        raise SystemExit(f"Geçersiz port: {args.port} (1..65535 olmalı)")

    gosterim_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"Hayalet Savunma web sunucusu başlatılıyor: http://{gosterim_host}:{args.port}", flush=True)
    app = uygulama_olustur()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
