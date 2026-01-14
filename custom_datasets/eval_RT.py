import numpy as np
import torch, math
import PIL.Image
from plyfile import PlyData
from utils.graphics_utils import BasicPointCloud

S3 = np.diag([1., -1., -1.]).astype(np.float32)  # OpenCV(y↓,z→) -> OpenGL(y↑,z←)


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    # try:
    #     normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    # except:
    #     print(f'ply file {path} has no normal information.')
    #     normals = estimate_normals(positions)
    return BasicPointCloud(points=positions, colors=colors, normals=None)


def ndc_hit_rate_rowmajor(V_row, P_row, pts_world):
    """与 rasterizer 一致：X_row(1x4) @ V_row(4x4) @ P_row(4x4)"""
    device = pts_world.device
    X = torch.cat([pts_world, torch.ones(len(pts_world),1, device=device)], dim=1)  # [N,4]
    clip = (X @ V_row) @ P_row
    w = clip[:, 3]; z = clip[:, 2]
    ok = (w > 0) & (z / w >= 0) & (z / w <= 1)
    return ok.float().mean().item()

def w2v_row(R, t):
    """用你项目里的 getWorld2View2，保持 row-major（不要转置）"""
    from utils.graphics_utils import getWorld2View2
    # getWorld2View2 返回的就是 row-major 的 W2C（世界到相机）矩阵
    return torch.tensor(getWorld2View2(R, t), dtype=torch.float32)

def pick_RT_rowmajor(extrinsic, P_row, pts_world):
    """
    P_row: 直接用 viewpoint_camera.projection_matrix（别转置）
    extrinsic: 3x4/4x4 numpy
    pts_world: [N,3] torch
    """
    R_e = extrinsic[:3,:3].astype(np.float32)
    t_e = extrinsic[:3, 3].astype(np.float32)

    # 四个候选（W2C/C2W × 是否翻相机 y,z；翻轴在 row-major 下“左乘”到 V 或“左乘”到 R,t）
    cands = []

    # A) 假设 extrinsic 已是 W2C（不翻轴）
    R_A, t_A = R_e, t_e
    V_A = w2v_row(R_A, t_A)
    cands.append(("W2C", V_A))

    # B) W2C + 相机坐标翻 y,z（左乘到 V）
    S4 = torch.diag(torch.tensor([1., -1., -1., 1.], dtype=torch.float32))
    V_B = S4 @ V_A
    cands.append(("W2C+flip", V_B))

    # C) 假设 extrinsic 是 C2W，先转 W2C（不翻轴）
    R_C = R_e.T
    t_C = -(R_e.T @ t_e)
    V_C = w2v_row(R_C, t_C)
    cands.append(("C2W->W2C", V_C))

    # D) C2W->W2C + 相机坐标翻 y,z（左乘）
    V_D = S4 @ V_C
    cands.append(("C2W->W2C+flip", V_D))

    # 逐个打分（与 rasterizer 一致的 row-major）
    scores = []
    for name, V in cands:
        s = ndc_hit_rate_rowmajor(V.to(pts_world.device), P_row.to(pts_world.device).float(), pts_world)
        scores.append((s, name, V))
    scores.sort(key=lambda x: x[0], reverse=True)

    print("[pick RT row]", [(round(s,4), n) for s,n,_ in scores], "->", scores[0][1])
    best_name, best_V = scores[0][1], scores[0][2]

    # 若你仍然想要 R,T（W2C）而不是 V：从 best case 反推
    # 注意：我们只在“构造 V 时”做了 S4 左乘；要烘焙回 R,T：
    #   若 best 来自 A：R=R_e, t=t_e
    #   若 best 来自 B：相当于翻相机轴，R'=S3@R_e, t'=S3@t_e
    #   若 best 来自 C：R'=R_e.T, t'=-(R_e.T@t_e)
    #   若 best 来自 D：R''=S3@(R_e.T), t''=S3@(-(R_e.T@t_e))
    if best_name == "W2C":
        R_best, t_best = R_e, t_e
    elif best_name == "W2C+flip":
        R_best, t_best = (S3 @ R_e), (S3 @ t_e)
    elif best_name == "C2W->W2C":
        R_best, t_best = R_e.T, (-(R_e.T @ t_e))
    else:  # "C2W->W2C+flip"
        R_tmp, t_tmp = R_e.T, (-(R_e.T @ t_e))
        R_best, t_best = (S3 @ R_tmp), (S3 @ t_tmp)

    return R_best.astype(np.float32), t_best.astype(np.float32), best_V


if __name__ == '__main__':
    from utils.graphics_utils import getWorld2View2, getProjectionMatrix

    cameras_dir = '/mnt/d/Datasets/I3D-Human/ID1_1-train/cameras.pkl'
    with open(cameras_dir, 'rb') as f:
        cameras = np.load(f, allow_pickle=True)
    ply_path = '/mnt/d/Datasets/I3D-Human/ID1_1-train/points.ply'
    pcd = fetchPly(ply_path)
    pts_world = torch.tensor(pcd.points, dtype=torch.float32)
    print(f'Loaded {len(pts_world)} points from {ply_path}')
    for key in cameras.keys():
        print("Camera:", key)
        cam = cameras[key]
        intrinsic = cam['intrinsics']
        extrinsic = cam['extrinsics']
        # world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1)
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        W, H = 512, 512
        FovX = 2 * math.atan(W / (2 * fx))
        FovY = 2 * math.atan(H / (2 * fy))
        projection_matrix = getProjectionMatrix(0.01, 100, FovX, FovY).transpose(0, 1)
        R, t, V_row = pick_RT_rowmajor(extrinsic, torch.tensor(projection_matrix), pts_world)
        print("Result R:\n", R)
        print("Result t:\n", t)
        break
