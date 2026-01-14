import numpy as np
import open3d as o3d

# -----------------------------
# 参数
# -----------------------------
filepath = "./test/fbocc-r50-cbgs_depth_16f_16x4_20e/Tue_Jan_13_15_59/occupancy_pred/048a45dd2cf54aa5808d8ccc85731d44.npz"
voxel_size = 0.2
origin = np.array([0.0, 0.0, 0.0])
exclude_label = 17  # 要丢掉的 label

# -----------------------------
# 加载体素
# -----------------------------
y_pred = np.load(filepath)["arr_0"]  # (200,200,16)

# -----------------------------
# 过滤非空 voxel 并排除 label=17
# -----------------------------
mask = (y_pred > 0) & (y_pred != exclude_label)
coords = np.stack(np.nonzero(mask), axis=1)  # (N,3)
labels = y_pred[mask].astype(np.float32)      # 保存为 float (Open3D 要求)

# -----------------------------
# voxel center -> 世界坐标
# -----------------------------
points = (coords.astype(np.float32) + 0.5) * voxel_size + origin

# -----------------------------
# 构建点云
# -----------------------------
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)

# 将 label 当作 intensity 保存
# Open3D 里没有直接 intensity 字段，可以用 colors 来存 label（0~1）
# 先归一化（可选），也可以直接用 float 值
pcd.colors = o3d.utility.Vector3dVector(np.tile(labels[:, None], (1,3)) / 255.0)

# -----------------------------
# 保存 PCD
# -----------------------------
o3d.io.write_point_cloud("occupancy_label.pcd", pcd)
print("Saved: occupancy_label.pcd")
