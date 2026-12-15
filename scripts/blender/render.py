"""sahne_kur.py'nin .blend çıktısını render eder (PNG dizisi) ve ffmpeg komutunu basar. GPU gerektirir; GPU boşken çalıştırılır.

  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background outputs/render/J03WOH_seg101.blend \
      --python scripts/blender/render.py -- --motor eevee --cikis outputs/render/J03WOH_seg101_onizleme [--bas 1 --son 506]
  --motor eevee   önizleme: 1280x720, EEVEE (GPU), 64 örnek, hareket bulanıklığı açık.
  --motor cycles  final: 1920x1080, Cycles GPU (OptiX/CUDA), 256 örnek (uyarlamalı), OpenImageDenoise, hareket bulanıklığı.
  --katmanlar Ana,Gercek,Hayalet   render edilecek görüntü katmanları (varsayılan yalnız Ana; hayalet kompozit için üçü).
  --kamera yayin|goz   etkin kamera (KameraYayin / KameraGoz).
Çıktı: <cikis>/kare_####.png (çok katmanda <cikis>/<katman>/kare_####.png) + sonunda mp4 için ffmpeg komutu.
Not: --bas/--son verilmezse tüm aralık render edilir (506 kare, EEVEE ~dakikalar, Cycles saatler).
"""
import argparse
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--motor", choices=["eevee", "cycles"], default="eevee")
p.add_argument("--cikis", required=True)
p.add_argument("--bas", type=int); p.add_argument("--son", type=int)
p.add_argument("--ornek", type=int); p.add_argument("--olcek", type=int, default=100, help="çözünürlük yüzdesi (hızlı kontrol)")
p.add_argument("--pozlama", type=float, help="motor varsayılan pozlamasını ez (EV)")
p.add_argument("--katmanlar", default="Ana"); p.add_argument("--kamera", choices=["yayin", "goz", "yakin"], default="yayin")
a = p.parse_args(argv)

sc = bpy.context.scene
sc.camera = bpy.data.objects[{"yayin": "KameraYayin", "goz": "KameraGoz", "yakin": "KameraYakin"}[a.kamera]]
sc.frame_start = a.bas or sc.frame_start; sc.frame_end = a.son or sc.frame_end
sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.15 if a.kamera == "goz" else 0.5  # göz kamerası dönüşte bulanmasın
if a.motor == "eevee":
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1280, 720, 100
    sc.eevee.taa_render_samples = a.ornek or 64
else:
    sc.render.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences
    for tur in ("OPTIX", "CUDA"):
        try:
            pr.compute_device_type = tur; pr.get_devices(); break
        except TypeError:
            continue
    for dv in pr.devices:
        dv.use = dv.type != "CPU"
    sc.cycles.device = "GPU"; sc.cycles.samples = a.ornek or 256; sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, 100
sc.render.resolution_percentage = a.olcek
sc.render.image_settings.file_format = "PNG"

# pozlama (EV): iki motor aynı karede benzer parlaklıkta; EEVEE'de küresel aydınlatma yok -> ~+1,0 EV göreli (a.pozlama ile ezilir)
POZLAMA = {"eevee": 1.15, "cycles": -0.4}
sc.view_settings.exposure = POZLAMA[a.motor] if a.pozlama is None else a.pozlama
sc.eevee.light_threshold = 1e-5

kat = a.katmanlar.split(",")
# Blender 5.3: view_layer.use'a False yazmak tamamen saydam (boş) kare üretiyor (2026-12-15'te yeniden üretildi); katman layer= ile seçilir.
for ad in kat:
    sc.view_layers[ad].use = True
for ad in kat:
    sc.render.filepath = os.path.join(os.path.abspath(a.cikis), *([ad] if len(kat) > 1 else []), "kare_")
    # shortcut: çok katmanda her katman ayrı geçişte render edilir (tek geçişte çok katman kompozit düğümü ister); gerekirse kompozite taşınır.
    bpy.ops.render.render(animation=True, layer=ad)
fps = sc.render.fps
print(f'FFMPEG: ffmpeg -framerate {fps} -i "{os.path.abspath(a.cikis)}/kare_%04d.png" -c:v libx264 -pix_fmt yuv420p -crf 16 "{os.path.abspath(a.cikis)}.mp4"')
