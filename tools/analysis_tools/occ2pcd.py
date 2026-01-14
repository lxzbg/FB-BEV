import numpy as np
import open3d as o3d

# -----------------------------
# 参数
# -----------------------------
filepath = "./test/fbocc-r50-cbgs_depth_16f_16x4_20e/Tue_Jan_13_15_59/occupancy_pred/048a45dd2cf54aa5808d8ccc85731d44.npz"
voxel_size = 0.2
origin = np.array([0.0, 0.0, 0.0])

# -----------------------------
# 自定义类别颜色（RGB 0~255）
# -----------------------------
classname_to_color= {
    'ignore_class': (0, 0, 0),       # Black
    'barrier': (112, 128, 144),      # Slategrey
    'bicycle': (220, 20, 60),        # Crimson
    'bus': (255, 127, 80),           # Coral
    'car': (255, 158, 0),            # Orange
    'construction_vehicle': (233, 150, 70), # Darksalmon
    'motorcycle': (255, 61, 99),     # Red
    'pedestrian': (0, 0, 230),       # Blue
    'traffic_cone': (47, 79, 79),    # Darkslategrey
    'trailer': (255, 140, 0),        # Darkorange
    'truck': (255, 99, 71),          # Tomato
    'driveable_surface': (0, 207, 191), # nuTonomy green
    'other_flat': (175, 0, 75),
    'sidewalk': (75, 0, 75),
    'terrain': (112, 180, 60),
    'manmade': (222, 184, 135),      # Burlywood
    'vegetation': (0, 175, 0)
}

# 颜色数组 (N_class, 3)
color_array = np.array(list(classname_to_color.values()), dtype=np.float32)

# -----------------------------
# 加载体素
# -----------------------------
y_pred = np.load(filepath)["arr_0"]  # (200,200,16)

mask = (y_pred > 0) & (y_pred != 17)
coords = np.stack(np.nonzero(mask), axis=1)  # (N,3)
labels = y_pred[mask]                         # (N,)

# -----------------------------
# voxel center -> 世界坐标
# -----------------------------
points = (coords.astype(np.float32) + 0.5) * voxel_size + origin

# -----------------------------
# 通过 label 索引颜色
# 注意：labels 的值必须是 0~len(color_array)-1
# 如果不是，需要提前映射到数组索引
# -----------------------------
colors = color_array[labels]  # shape (N,3)

# -----------------------------
# 构建点云
# -----------------------------
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# -----------------------------
# 保存 PCD
# -----------------------------
o3d.io.write_point_cloud("occupancy_colored.pcd", pcd)
print("Saved: occupancy_colored.pcd")
