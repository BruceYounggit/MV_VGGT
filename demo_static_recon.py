import os, math, numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

# ==== 你工程里的类/函数 ====
from scene.gaussian_model_yf import GaussianModel  # 你的高斯模型（带 sh_degree=3）
from utils.sh_utils import RGB2SH  # 假设已有


# from scene.camera import Camera                  # 如果你要用自己的 Camera 类，可引入；本 demo 直接构造属性

# ---------------------------
# 简单工具
# ---------------------------
def logit(p, eps=1e-6):
    p = torch.clamp(torch.as_tensor(p, dtype=torch.float32), eps, 1 - eps)
    return torch.log(p / (1 - p))


def lookat_w2c(cam_pos, target=(0, 0, 0), up=(0, 1, 0), opengl=True):
    """
    构造 W2C（View）矩阵，返回 4x4 (numpy, float32).
    opengl=True: 右手坐标，摄像机看向 -Z；OpenGL 惯例
    """
    c = np.asarray(cam_pos, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)

    z = c - t
    z = z / (np.linalg.norm(z) + 1e-9)
    x = np.cross(up, z)
    x = x / (np.linalg.norm(x) + 1e-9)
    y = np.cross(z, x)

    # 行优先写 W2C
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = x
    V[1, :3] = y
    V[2, :3] = z
    V[:3, 3] = -V[:3, :3] @ c

    if not opengl:
        # OpenCV → OpenGL 的最简轴变换：这里保持 OpenGL，通常不需要再变
        pass
    return V


def make_projection(znear, zfar, FovX, FovY):
    # 你的 getProjectionMatrix 的同构实现（PyTorch 版在内部）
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


def save_image(tensor_hw3, path):
    arr = (tensor_hw3.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


# ---------------------------
# 构造一个小场景：从点云或合成
# ---------------------------
def init_gaussians(model: GaussianModel, use_pcd_path=""):
    """
    如果有 PLY 点云，优先用它；否则合成一个带颜色的小球
    """
    dev = next(model.parameters()).device
    if use_pcd_path and os.path.exists(use_pcd_path):
        print(f"[demo] load pcd: {use_pcd_path}")
        model.create_from_pcd(use_pcd_path)  # 你已有的函数，记得修正 DC: sh[0,:] = RGB2SH(rgb)
    else:
        print("[demo] build synthetic colored sphere")
        N = 5000
        # 均匀分布在球内
        xyz = torch.randn(N, 3)
        xyz = xyz / (xyz.norm(dim=-1, keepdim=True) + 1e-9)
        r = torch.rand(N, 1) ** (1 / 3) * 0.5  # 半径 0.5
        pos = (xyz * r).to(dev)

        t = torch.zeros(N, 1, device=dev)  # μ_t=0
        dur = torch.full((N, 1), 0.2, device=dev)  # 时间用不上
        vel = torch.zeros(N, 3, device=dev)

        # 尺度 raw：softplus 后 ~ 1.5cm
        scl_raw = torch.full((N, 3), 0.02, device=dev)
        # 方向：单位四元数
        quat = torch.zeros(N, 4, device=dev);
        quat[:, 0] = 1.0  # 恒等旋转
        # 不透明度 raw：sigmoid(2.0)≈0.88
        opc_raw = torch.full((N, 1), logit(0.88), device=dev)

        sh = torch.zeros(N, model.sh_dim, 3, device=dev)  # L=3 => 16 × 3
        # 根据位置给颜色（红-绿-蓝）
        rgb = (pos - pos.min(0).values) / (pos.max(0).values - pos.min(0).values + 1e-9)
        rgb = rgb.clamp(0, 1)
        # **关键：DC 在 index=0**
        sh[:, 0, :] = RGB2SH(rgb)  # 你的工具函数：把 [0,1] 的 RGB 转成 DC 系数

        model.add_primitives(position=pos, time=t, duration=dur, velocity=vel,
                             scale=scl_raw, orientation=quat, opacity=opc_raw, sh_coeffs=sh)


# ---------------------------
# 只做“静态渲染”的 output（不走网络）
# ---------------------------
@torch.no_grad()
def model_output_static(model: GaussianModel, frame_t: float):
    """
    直接从当前参数导出 t 时刻需要的量（不用 Aggregator/Heads）
    """
    dev = next(model.parameters()).device
    # 位置 μx(t) = μx0 + v (t-μt0)
    mu_x0 = model.positions  # [N,3]
    mu_t0 = model.times  # [N,1]
    vel = model.velocities  # [N,3]
    t = torch.tensor(frame_t, dtype=mu_x0.dtype, device=dev).view(1, 1)
    dt = (t - mu_t0)  # [N,1]
    pos_t = mu_x0 + vel * dt  # [N,3]

    # 尺度：正值
    scales = F.softplus(model.scales) + 1e-6  # [N,3]
    # 旋转：3×3
    quat = F.normalize(model.orientations, dim=-1)
    R = model.quat_to_rotmat(quat)  # [N,3,3]

    # 不透明度：这里先不加时空门控，先用 base σ0 验证颜色/相机
    opacity = torch.sigmoid(model.opacities)  # [N,1]

    # SH 系数： [N, (L+1)^2, 3]
    sh = model.sh_coeffs

    return pos_t, scales, R, opacity, sh


# ---------------------------
# 渲染
# ---------------------------
def render_static(model: GaussianModel, H=518, W=518, FovX_deg=60.0, FovY_deg=60.0, use_color_precomp=False):
    dev = next(model.parameters()).device
    # 相机：放在 (0,0,3) 看原点
    V = lookat_w2c(cam_pos=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0), opengl=True)  # (4,4)
    Vt = torch.tensor(V, dtype=torch.float32, device=dev).T  # 列主

    FovX = math.radians(FovX_deg)
    FovY = math.radians(FovY_deg)
    P = make_projection(0.01, 100.0, FovX, FovY).to(dev).T  # 列主

    # t=0 渲染
    pos_t, scales, R, opacity, sh = model_output_static(model, frame_t=0.0)

    # 屏幕点（叶子张量）
    means2D = torch.zeros_like(pos_t, requires_grad=True, device=dev)

    # Rasterizer
    tanfovx = math.tan(FovX * 0.5)
    tanfovy = math.tan(FovY * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=tanfovx, tanfovy=tanfovy,
        bg=torch.tensor([0.0, 0.0, 0.0], device=dev, dtype=torch.float32),
        scale_modifier=1.0,
        viewmatrix=Vt,
        projmatrix=P,  # **传 P**
        sh_degree=3,  # **L=3**
        campos=torch.tensor([0.0, 0.0, 3.0], device=dev, dtype=torch.float32),
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    color_precomp = torch.ones(size=(pos_t.shape[0], 3), dtype=torch.float32, device=dev) * 0.9  # 显式指定 size 参数
    if use_color_precomp:
        print("Warning: use_color_precomp=True will ignore SH!")
        rendered, radii, depth = rasterizer(
            means3D=pos_t,
            means2D=means2D,
            shs=None,  # 使用 SH
            colors_precomp=color_precomp,  # 只要 sh 不为 None，就不会用这个
            opacities=opacity,
            scales=scales,
            rotations=R,
            cov3D_precomp=None,
        )
    else:
        rendered, radii, depth = rasterizer(
            means3D=pos_t,
            means2D=means2D,
            shs=sh,  # 使用 SH
            colors_precomp=None,  # 只要 sh 不为 None，就不会用这个
            opacities=opacity,
            scales=scales,
            rotations=R,
            cov3D_precomp=None,
        )
    # 保存 # [H,W,3]
    return rendered


# ---------------------------
if __name__ == "__main__":
    from vis import show_tensor_images

    torch.set_grad_enabled(False)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    # 构建模型（用你的实现）
    model = GaussianModel(img_size=518, patch_size=14, embed_dim=1024, device=dev)
    model = model.to(dev)

    # 初始化高斯（PCD 或合成）
    init_gaussians(model, use_pcd_path="/mnt/d/Datasets/I3D-Human/ID1_1-train/points.ply")  # 可填你的 .ply 路径

    # 渲染
    use_color_precomp = True
    out = render_static(model, H=518, W=518, FovX_deg=60.0, FovY_deg=60.0, use_color_precomp=use_color_precomp)
    show_tensor_images(out)
    print(f'Demo done.')
