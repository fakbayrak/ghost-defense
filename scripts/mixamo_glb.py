"""Mixamo karakteri + animasyon kliplerini tek GLB'ye birleştirir (web3d/assets/oyuncu.glb).

Çağrı (proje kökünden; Blender 5.x, arka planda):
  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python scripts/mixamo_glb.py

- Karakter: web3d/assets/mixamo/karakter/shannon.fbx; klipler aşağıdaki KLIPLER tablosundan.
- Gömlek/şort/çorap ayrı mesh ama gövdeyle aynı malzemeyi paylaşıyordu: her biri kendi malzemesine ayrılır
  (taban rengi beyaz, normal haritası korunur) -> three.js'te takım rengi `material.color` ile verilir.
- Dokular 2048 px'e küçültülür, JPEG gömülür. Armatür ölçeği 0.01 (cm -> m) düğümde kalır; boy ~1,8 m.
- Kök hareketi burada silinmez: oyuncular.js Hips konum kanalının yatay bileşenlerini sabitler (shortcut: ayrıca ölçülen
  doğal hızlar HIZ tablosuna elle yazılır, klip değişirse yeniden ölçülmeli; bu betik ölçümü basar).
"""
import bpy, os, sys

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VARLIK = os.path.join(KOK, "web3d", "assets")
MX = os.path.join(VARLIK, "mixamo")
PAK = os.path.join(MX, "animasyon", "soccer_pack")
ANI = os.path.join(MX, "animasyon")
KLIPLER = {  # ad -> dosya
    "idle": os.path.join(PAK, "offensive idle.fbx"),
    "walk": os.path.join(ANI, "standard_walk.fbx"),
    "jog": os.path.join(PAK, "jog forward.fbx"),
    "run": os.path.join(ANI, "running.fbx"),
    "sprint": os.path.join(ANI, "fast_run.fbx"),
    "jog_back": os.path.join(PAK, "jog backward.fbx"),
    "strafe_l": os.path.join(PAK, "jog strafe left.fbx"),
    "strafe_r": os.path.join(PAK, "jog strafe right.fbx"),
    "gk_idle": os.path.join(PAK, "goalkeeper idle.fbx"),
    "gk_side": os.path.join(PAK, "goalkeeper sidestep.fbx"),
}
FORMA = ["Ch38_Shirt", "Ch38_Shorts", "Ch38_Socks"]
TEX = 2048

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
bpy.ops.import_scene.fbx(filepath=os.path.join(MX, "karakter", "shannon.fbx"))
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
arm.animation_data_create()

# --- forma malzemeleri ---
for ad in FORMA:
    o = bpy.data.objects[ad]
    m = o.material_slots[0].material.copy()
    m.name = "kit_" + ad.split("_")[1].lower()
    pb = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for l in list(pb.inputs["Base Color"].links):
        m.node_tree.links.remove(l)
    pb.inputs["Base Color"].default_value = (1, 1, 1, 1)
    for s in ("Metallic", "Specular IOR Level"):
        if s in pb.inputs:
            for l in list(pb.inputs[s].links):
                m.node_tree.links.remove(l)
    pb.inputs["Metallic"].default_value = 0
    pb.inputs["Roughness"].default_value = 0.75
    o.material_slots[0].material = m

# --- klipler ---
for ad, yol in KLIPLER.items():
    onceki = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.fbx(filepath=yol)
    yeni_o = [o for o in bpy.data.objects if o not in onceki[0]]
    act = next(a for a in bpy.data.actions if a not in onceki[1])
    act.name = ad
    fcs = [fc for l in act.layers for st_ in l.strips for cb in st_.channelbags for fc in cb.fcurves]  # Blender 5 dilimli eylem
    hips = [fc for fc in fcs if fc.data_path.endswith('Hips"].location')]
    fr = act.frame_range
    sure = (fr[1] - fr[0]) / 30
    # yatay kayma (cm) -> doğal hız tahmini (Hips konum kanalının uç farkı; In Place klipte ~0)
    d = [round((fc.evaluate(fr[1]) - fc.evaluate(fr[0])) / 100, 2) for fc in hips]
    print(f"KLIP {ad}: {sure:.2f} sn, Hips uç farkı (m) {d}")
    for o in yeni_o:
        bpy.data.objects.remove(o, do_unlink=True)
    tr = arm.animation_data.nla_tracks.new(); tr.name = ad
    st = tr.strips.new(ad, int(fr[0]), act); st.name = ad
arm.animation_data.action = None

# --- doku küçült ---
def dokulari_kucult(hedef):
    for im in bpy.data.images:
        w, h = im.size
        if max(w, h) > hedef:
            k = hedef / max(w, h)  # en-boy oranı korunur (kare olmayan doku bozulmasın)
            im.scale(max(1, round(w * k)), max(1, round(h * k)))

def disa_aktar(ad):
    cikis = os.path.join(VARLIK, ad)
    bpy.ops.export_scene.gltf(
        filepath=cikis, export_format="GLB", export_animation_mode="NLA_TRACKS", export_yup=True,
        export_image_format="JPEG", export_jpeg_quality=85, export_apply=False, export_optimize_animation_size=True,
        export_force_sampling=True, export_def_bones=False,
    )
    print("YAZILDI", cikis, os.path.getsize(cikis) // 1024, "KB")

dokulari_kucult(TEX)
disa_aktar("oyuncu.glb")

# --- LOD: aynı iskelet ve klipler, ~%20 üçgen, kirpiksiz, 512 px doku (hayalet / düşük kalite / gölge geçişi) ---
LOD_ORAN = 0.2
for o in [o for o in bpy.data.objects if o.type == "MESH"]:
    if "Eyelashes" in o.name:
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    bpy.context.view_layer.objects.active = o
    if o.data.shape_keys:  # şekil anahtarı modifier uygulamayı engeller
        bpy.ops.object.shape_key_remove(all=True)
    md = o.modifiers.new("Decimate", "DECIMATE")
    md.ratio = LOD_ORAN
    bpy.ops.object.modifier_move_to_index(modifier="Decimate", index=0)
    bpy.ops.object.modifier_apply(modifier="Decimate")
    print("LOD", o.name, len(o.data.polygons), "üçgen (dörtgenler dahil)")
dokulari_kucult(512)
disa_aktar("oyuncu_lod.glb")
