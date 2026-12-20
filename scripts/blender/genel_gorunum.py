"""Sahneyi geçici bir kameradan tek karelik EEVEE ile render eder (sahneye KAYDETMEZ): stadyum genel görünümü için.

  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background outputs/render/J03WOH_seg101_144.blend \
      --python scripts/blender/genel_gorunum.py -- --konum 0 -150 70 --hedef 0 0 8 --lens 24 --kare 200 --cikis outputs/render/a9/genel1.png
"""
import argparse
import sys

import bpy
from mathutils import Vector

p = argparse.ArgumentParser()
p.add_argument("--konum", type=float, nargs=3, required=True); p.add_argument("--hedef", type=float, nargs=3, required=True)
p.add_argument("--lens", type=float, default=24); p.add_argument("--kare", type=int, default=200); p.add_argument("--ornek", type=int, default=32)
p.add_argument("--cikis", required=True)
a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
sc = bpy.context.scene
cam = bpy.data.cameras.new("Genel"); cam.lens = a.lens; cam.sensor_width = 36; cam.clip_end = 1000
o = bpy.data.objects.new("Genel", cam); sc.collection.objects.link(o); o.location = a.konum
o.rotation_euler = (Vector(a.hedef) - Vector(a.konum)).to_track_quat("-Z", "Y").to_euler()
sc.camera = o; sc.frame_set(a.kare)
sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = a.ornek; sc.eevee.light_threshold = 1e-5
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, 100
sc.view_settings.exposure = 1.15; sc.render.use_motion_blur = False
import os; sc.render.filepath = os.path.abspath(a.cikis); sc.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
