import open3d as o3d
import numpy as np
import os
import glob
import argparse

class VoxelViewer:
    def __init__(self, folder_path, voxel_size=0.2):
        folder_path = os.path.abspath(folder_path)
        self.files = sorted(glob.glob(os.path.join(folder_path, "*.npz")))
        if not self.files:
            raise ValueError(f"No .npz files found in folder: {folder_path}")
        print(f"Found {len(self.files)} .npz files in {folder_path}")

        self.voxel_size = voxel_size
        self.idx = 0  # 当前文件索引
        self.pcd = o3d.geometry.PointCloud()

        # 颜色表
        self.label_to_color = {
            0: [0, 0, 0],          # ignore_class / 空
            1: [112, 128, 144],    # barrier
            2: [220, 20, 60],      # bicycle
            3: [255, 127, 80],     # bus
            4: [255, 158, 0],      # car
            5: [233, 150, 70],     # construction_vehicle
            6: [255, 61, 99],      # motorcycle
            7: [0, 0, 230],        # pedestrian
            8: [47, 79, 79],       # traffic_cone
            9: [255, 140, 0],      # trailer
            10:[255, 99, 71],      # truck
            11:[0, 207, 191],      # driveable_surface
            12:[175, 0, 75],       # other_flat
            13:[75, 0, 75],        # sidewalk
            14:[112, 180, 60],     # terrain
            15:[222, 184, 135],    # manmade
            16:[0, 175, 0],        # vegetation
        }
        # 归一化
        for k in self.label_to_color:
            self.label_to_color[k] = np.array(self.label_to_color[k]) / 255.0

        # 初始化点云
        self.load_file(self.idx)

    def npz_to_points(self, voxels):
        """把 voxel 网格转换成点云和颜色"""
        coords = np.argwhere((voxels > 0) & (voxels != 17))
        labels = voxels[(voxels > 0) & (voxels != 17)]
        colors = np.array([self.label_to_color.get(l, [1,0,0]) for l in labels])
        coords = coords.astype(np.float32) * self.voxel_size + self.voxel_size / 2
        return coords, colors

    def load_file(self, idx):
        """加载指定索引的 npz 文件"""
        file = self.files[idx]
        print(f"Loading {file} ({idx+1}/{len(self.files)})")
        data = np.load(file)
        voxels = data['arr_0']  # 根据你的 npz 文件键
        coords, colors = self.npz_to_points(voxels)
        self.pcd.points = o3d.utility.Vector3dVector(coords)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)

    def run(self):
        """使用 draw_geometries_with_key_callbacks 浏览点云"""
        # 按 C 键切换下一个文件
        def next_file(vis):
            self.idx = (self.idx + 1) % len(self.files)
            self.load_file(self.idx)
            vis.update_geometry(self.pcd)
            return False  # 必须返回 False

        key_to_callback = {ord("C"): next_file}

        # 显示点云 + 坐标系
        o3d.visualization.draw_geometries_with_key_callbacks(
            [self.pcd, o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0)],
            key_to_callback
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='vis occ')
    parser.add_argument('path', help='path to npz')
    args = parser.parse_args()

    viewer = VoxelViewer(folder_path=args.path, voxel_size=0.2)
    viewer.run()
