import os
from vis import show_tensor_images  # noqa
import torch
from src.vggt.models.vggt import VGGT
from src.vggt.utils.load_fn import load_and_preprocess_images, load_mask_as_binary

device = "cuda" if torch.cuda.is_available() else "cpu"
# bfloat16 is supported on Ampere GPUs (Compute Capability 8.0+)
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

# Initialize the model and load the pretrained weights.
# This will automatically download the model weights the first time it's run, which may take a while.
pretrained_dir = '/mnt/d/yunfei/VGGT/checkpoint/model.pt'
# model = VGGT.from_pretrained(pretrained_dir, local_files_only=True).to(device)
model = VGGT().to(device)
model.load_state_dict(torch.load(pretrained_dir, map_location=device), strict=False)
# Load and preprocess example images (replace with your own image paths)
image_root = '/mnt/d/yunfei/MV_VGGT/examples/ZJU-Mocap/images-8/images'
mask_root = '/mnt/d/yunfei/MV_VGGT/examples/ZJU-Mocap/masks-8'
img_list = os.listdir(image_root)
img_list.sort()
img_list = [os.path.join(image_root, i) for i in img_list if i.endswith('png') or i.endswith('jpg')]
image_names = img_list[:25]
mask_names = [os.path.join(mask_root, i.split('/')[-1].replace('jpg', 'png')) for i in image_names]

images = load_and_preprocess_images(image_names).to(device)
masks = [load_mask_as_binary(mask_name, out_size=images.shape[2:], threshold=0.1).to(device) for mask_name in
         mask_names]
masks = torch.stack(masks)

with torch.no_grad():
    with torch.cuda.amp.autocast(dtype=dtype):
        # Predict attributes including cameras, depth maps, and point maps.
        predictions = model(images)
print(predictions)
pass
# 将predictions中的world_points转为ply文件
from point_cloud_generations import point_map_to_pointcloud, save_pointcloud_ply

save_dir = os.path.join(os.path.dirname(image_root), 'point_clouds')
os.makedirs(save_dir, exist_ok=True)
for id in range(len(image_names)):
    pred_points = predictions['ress'][id]['pts3d_in_other_view']
    conf = predictions['ress'][id]['conf']
    mask = masks[id:id + 1]
    points = point_map_to_pointcloud(pred_points, mask)
    save_name = os.path.join(save_dir, f'{image_names[id].split("/")[-1]}.ply')
    save_pointcloud_ply(points, save_name)
    print(f'Saved point cloud to {save_name}')
    # break

print(f'Point clouds saved to {save_dir}')
