import os
import shutil
mask_root_dir='/mnt/d/Datasets/ZJU-MoCap/CoreView_313/mask_cihp'
out_dir='/mnt/d/yunfei/MV_VGGT/examples/ZJU-Mocap/masks'

os.makedirs(out_dir, exist_ok=True)

# 遍历所有 Camera 文件夹
for cam_name in sorted(os.listdir(mask_root_dir)):
    cam_dir = os.path.join(mask_root_dir, cam_name)
    if not os.path.isdir(cam_dir):
        continue

    # 找该 Camera 下的所有图片
    imgs = [
        f for f in os.listdir(cam_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    if len(imgs) == 0:
        print(f"[Warning] No images in {cam_dir}")
        continue

    imgs.sort()  # 确保第一帧是时间最早的
    first_img = imgs[0]

    src = os.path.join(cam_dir, first_img)

    # 输出文件名：Camera (1) -> Camera_1.png
    # cam_id = cam_name.replace(" ", "").replace("(", "_").replace(")", "")
    # dst = os.path.join(out_dir, f"{cam_id}.png")
    cam_id= src.split('/')[-1]
    dst= os.path.join(out_dir, cam_id)
    shutil.copy(src, dst)
    print(f"Copied {src} -> {dst}")

print(f"\nDone. Samples saved to: {out_dir}")