import os

from diffusers import StableDiffusionImg2ImgPipeline
from peft import LoraConfig, get_peft_model
import torch
from vis import show_tensor_images

# 1. Load pretrained diffusion model
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

unet = pipe.unet

# 2. Wrap with LoRA adapter (trainable)
config = LoraConfig(
    r=4,  # low rank
    lora_alpha=16,
    target_modules=["to_q", "to_v"],  # only attention layers
    lora_dropout=0.1,
    bias="none"
)
unet_lora = get_peft_model(unet, config)

# 3. Training loop skeleton
optimizer = torch.optim.Adam(unet_lora.parameters(), lr=1e-4)


class frameDataset(torch.utils.data.Dataset):
    def __init__(self):
        # Initialize dataset, e.g., load image paths
        dataroot = '/mnt/d/Pycharm_jobs/MV_VGGT/examples/I3D-human'
        img_root = dataroot + '/images'
        imgls = os.listdir(img_root)
        imgls.sort()
        self.img_paths = [os.path.join(img_root, img) for img in imgls]
        # use mask as coarse image
        self.coarse_img_paths = [x.replace('images', 'masks') for x in imgls]
        assert len(self.img_paths) == len(self.coarse_img_paths)
        # give me the data pre-process used for stable diffusion

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        from PIL import Image
        from torchvision import transforms
        img = Image.open(self.img_paths[idx]).convert('RGB')
        coarse_img = Image.open(self.coarse_img_paths[idx]).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        img = transform(img)
        coarse_img = transform(coarse_img)
        return img, coarse_img


train_loader = torch.utils.data.DataLoader(frameDataset(), batch_size=4, shuffle=True)
for it, batch in enumerate(train_loader):
    I_gt = batch[0].cuda()  # ground truth
    I_recon = batch[1].cuda()  # coarse image

    # Diffusion loss: denoise prediction
    noise = torch.randn_like(I_gt)
    timesteps = torch.randint(0, pipe.scheduler.num_train_timesteps, (I_gt.shape[0],), device=I_gt.device)

    noisy_imgs = pipe.scheduler.add_noise(I_gt, noise, timesteps)
    pred = unet_lora(noisy_imgs, timesteps, encoder_hidden_states=None).sample

    loss = ((pred - noise) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # vis
    if it % 100 == 0:
        print(f"Iter {it}, loss: {loss.item()}")
        # show prediction
        try:
            show_tensor_images(pred)
        except:
            pass
