# demo_check_static_camera_and_color.py
import os, math, numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from vis import show_tensor_images
# 你的实现
from scene.gaussian_model_yf import GaussianModel  # 确保 sh_degree=3
from utils.sh_utils import RGB2SH
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


def build_P_row(znear, zfar, FovX, FovY):
    import math, torch
    P = torch.zeros(4, 4, dtype=torch.float32)
    tanx = math.tan(FovX * 0.5);
    tany = math.tan(FovY * 0.5)
    top, bottom = tany * znear, -tany * znear
    right, left = tanx * znear, -tanx * znear
    z_sign = 1.0
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def pick_mats_for_rasterizer(pos_t, V_row, P_row, device):
    """
    尝试四种组合，挑选“合法 NDC”的那组：
    组合:
      A: V^T, P^T
      B: V,   P
      C: V^T, P
      D: V,   P^T
    规则:
      取随机点，计算 clip = P @ V @ X(齐次)，看 w>0 且 0<=z/w<=1 的比例。
    返回:
      (V_use, P_use) 两个 4x4 torch.float32 (device)
    """
    import torch
    def score(V_use, P_use):
        S = min(512, pos_t.shape[0])
        idx = torch.linspace(0, pos_t.shape[0] - 1, S, device=device).long()
        X = torch.cat([pos_t[idx], torch.ones(S, 1, device=device)], dim=1)  # [S,4]
        clip = (P_use @ (V_use @ X.T)).T  # 列向量约定
        w = clip[:, 3];
        z = clip[:, 2]
        ok = (w > 0) & (z / w >= 0) & (z / w <= 1)
        return ok.float().mean().item()

    Vt = torch.tensor(V_row, dtype=torch.float32, device=device).T
    Pt = torch.tensor(P_row, dtype=torch.float32, device=device).T
    V = torch.tensor(V_row, dtype=torch.float32, device=device)
    P = torch.tensor(P_row, dtype=torch.float32, device=device)

    cands = [
        ("A(V^T,P^T)", Vt, Pt),
        ("B(V,P)", V, P),
        ("C(V^T,P)", Vt, P),
        ("D(V,P^T)", V, Pt),
    ]
    best = max(cands, key=lambda t: score(t[1], t[2]))
    name, V_use, P_use = best
    print(f"[pick] choose {name} (best NDC rate)")
    return V_use, P_use


def save_image(t_hw3, path):
    arr = (t_hw3.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path)


def make_projection(znear, zfar, FovX, FovY):
    P = torch.zeros(4, 4, dtype=torch.float32)
    tanx = math.tan(FovX * 0.5);
    tany = math.tan(FovY * 0.5)
    top, bottom = tany * znear, -tany * znear
    right, left = tanx * znear, -tanx * znear
    z_sign = 1.0
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def lookat_w2c(cam_pos, target, up=(0, 1, 0)):
    c = np.asarray(cam_pos, np.float32)
    t = np.asarray(target.cpu().numpy(), np.float32)
    up = np.asarray(up, np.float32)
    z = c - t;
    z /= (np.linalg.norm(z) + 1e-9)
    x = np.cross(up, z);
    x /= (np.linalg.norm(x) + 1e-9)
    y = np.cross(z, x)
    V = np.eye(4, dtype=np.float32);
    V[0, :3] = x;
    V[1, :3] = y;
    V[2, :3] = z;
    V[:3, 3] = -V[:3, :3] @ c
    return V


@torch.no_grad()
def render_static_once(model: GaussianModel, out_dir="./outputs_static"):
    import pickle
    from PIL import Image
    dev = next(model.parameters()).device

    # === 点云（t=0） ===
    P = model.num_primitives
    if P == 0:
        raise RuntimeError("No primitives in model. Did you call create_from_pcd()?")

    pos  = model.positions.detach().to(dev).float()      # [N,3]
    mu_t = model.times.detach().to(dev).float()          # [N,1]
    vel  = model.velocities.detach().to(dev).float()     # [N,3]
    dt   = 0              # [N,1]
    pos_t = pos + vel * dt                               # [N,3]

    scales    = (F.softplus(model.scales.detach().to(dev).float()) + 1e-6) * 2.0
    rotations = F.normalize(model.orientations.detach().to(dev).float(), dim=-1)  # [N,4]
    opacity   = torch.full((P,1), 0.99, device=dev)       # 先亮起来

    # === 读相机 ===
    cameras_pkl = '/mnt/d/Datasets/I3D-Human/ID1_1-train/cameras.pkl'
    with open(cameras_pkl, 'rb') as f:
        cameras = pickle.load(f)                          # 用 pickle 读 .pkl 更稳

    image_path = '/mnt/d/Datasets/I3D-Human/ID1_1-train/images/frame_000301_view_01.png'
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    intr = cameras[image_name]['intrinsics']              # 3x3
    extr = cameras[image_name]['extrinsics']              # 4x4 或 3x4

    # === 从图像拿 H,W，用 intrinsics 求 FOV (弧度) ===
    # （若你有原图就读原图尺寸；否则用 intrinsics 记录的分辨率）
    im = Image.open(image_path)
    W, H = im.size
    fx, fy = intr[0,0], intr[1,1]
    FovX = 2.0 * math.atan(W / (2.0 * fx))               # ✅ 弧度
    FovY = 2.0 * math.atan(H / (2.0 * fy))               # ✅ 弧度

    # === R,T：尽量直接用数据约定 ===
    # 假设 extr 是 W2C:  x_cam = R_wc @ x_world + t_wc
    if extr.shape[0] == 4:
        R_wc = torch.as_tensor(extr[:3,:3], device=dev, dtype=torch.float32)
        t_wc = torch.as_tensor(extr[:3, 3], device=dev, dtype=torch.float32)
    else: # 3x4
        R_wc = torch.as_tensor(extr[:,:3], device=dev, dtype=torch.float32)
        t_wc = torch.as_tensor(extr[:, 3], device=dev, dtype=torch.float32)

    # 4DGS 的 getWorld2View2 里会自己处理转置/平移，这里不要再做奇怪的取负
    V_use = torch.tensor(getWorld2View2(R_wc.cpu().numpy(), t_wc.cpu().numpy()),
                         dtype=torch.float32, device=dev).transpose(0,1)  # 列主
    P_use = getProjectionMatrix(znear=0.01, zfar=100.0,
                                FovX=FovX, FovY=FovY).to(dev).transpose(0,1)

    full = (V_use.unsqueeze(0).bmm(P_use.unsqueeze(0))).squeeze(0)       # ✅ 4DGS 的 full_proj_transform

    # campos 一定用 V 的逆求（和 4DGS 一致）
    campos = torch.linalg.inv(V_use)[3, :3]

    # === 直传白色（先确认亮起来） ===
    colors_precomp = torch.full((P,3), 0.9, device=dev)

    # === Rasterizer ===
    raster_settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=math.tan(FovX*0.5),            # ✅ 用弧度
        tanfovy=math.tan(FovY*0.5),
        bg=torch.tensor([1.0,1.0,1.0], device=dev),
        scale_modifier=1.0,
        viewmatrix=V_use,                      # V
        projmatrix=full,                       # full_proj_transform (W→Clip)
        sh_degree=0,                           # 先不用 SH
        campos=campos,                         # 由 V 反算
        prefiltered=False, debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # === 调试：用 full 算 z/w（与传入保持一致）
    sel = torch.randint(0, P, (min(5,P),), device=dev)
    X = torch.cat([pos_t[sel], torch.ones(len(sel),1, device=dev)], dim=1)  # [S,4]
    clip = (full @ X.T).T
    z_over_w = clip[:,2] / (clip[:,3] + 1e-9)
    print("z/w (with full):", z_over_w)

    means2D = torch.zeros_like(pos_t, requires_grad=True, device=dev)
    rendered, radii, depth = rasterizer(
        means3D=pos_t, means2D=means2D,
        shs=None, colors_precomp=colors_precomp,
        opacities=opacity, scales=scales, rotations=rotations,
        cov3D_precomp=None,
    )
    vis_cnt = int((radii > 0).sum().item())
    print(f"[static] visible points: {vis_cnt} / {P}, use_sh=False")

    # === 保存 ===
    out = rendered[0].permute(1,2,0) if rendered.dim()==4 else rendered.permute(1,2,0)
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray((out.clamp(0,1).cpu().numpy()*255).astype('uint8')).save(
        os.path.join(out_dir, "static_useSH_4.png")
    )
    # === 若要开 SH（确认亮起来后再打开） ===
    settings_sh = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=math.tan(FovX*0.5), tanfovy=math.tan(FovY*0.5),
        bg=torch.tensor([1.0,1.0,1.0], device=dev),
        scale_modifier=1.0,
        viewmatrix=V_use, projmatrix=full,
        sh_degree=0,             # L=3
        campos=campos,
        prefiltered=False, debug=False,
    )
    rasterizer_sh = GaussianRasterizer(raster_settings=settings_sh)
    rendered_sh, radii_sh, _ = rasterizer_sh(
        means3D=pos_t, means2D=means2D,
        shs=model.sh_coeffs.detach().to(dev).float(), colors_precomp=None,
        opacities=opacity, scales=scales, rotations=rotations,
        cov3D_precomp=None,
    )
    out_sh = rendered_sh[0].permute(1,2,0) if rendered_sh.dim()==4 else rendered_sh.permute(1,2,0)
    Image.fromarray((out_sh.clamp(0,1).cpu().numpy()*255).astype('uint8')).save(
        os.path.join(out_dir, "static_useSH_5.png")
    )

if __name__ == "__main__":
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = GaussianModel(img_size=518, patch_size=14, embed_dim=1024, device=dev).to(dev)

    # === 用你的 PLY 初始化 ===
    # 你的 create_from_pcd() 已设置：sh[0,:]=RGB2SH(rgb)（DC 放 0 号通道），opacity=1.0
    # 注意：模型里 opacities 是“raw”，渲染前会做 sigmoid
    model.create_from_pcd("/mnt/d/Datasets/I3D-Human/ID1_1-train/points.ply")

    # Step-1: 直传颜色（sh_degree=0）
    render_static_once(model,  out_dir="./outputs_static")
