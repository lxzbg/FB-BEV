import open3d as o3d
import numpy as np
import os
import glob
import argparse
import torch
import cv2

class MultiViewer:
    def __init__(self, folder_path, voxel_size=0.2):
        folder_path = os.path.abspath(folder_path)
        self.files = sorted(glob.glob(os.path.join(folder_path, "*.npz")))
        if not self.files:
            raise ValueError(f"No .npz files found in folder: {folder_path}")
        print(f"Found {len(self.files)} .npz files in {folder_path}")

        self.voxel_size = voxel_size
        self.idx = 0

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

        # Open3D 对象
        self.occ_pcd = o3d.geometry.PointCloud()
        self.lidar_pcd = o3d.geometry.PointCloud()

        # 加载第一个文件
        self.load_file(self.idx)

    def npz_to_points(self, voxels):
        """把 voxel 网格转换成点云和颜色（原点在体素中心）"""
        mask = (voxels > 0) & (voxels != 17)

        coords = np.argwhere(mask).astype(np.float32)
        labels = voxels[mask]

        # voxel 中心
        coords = (coords + 0.5)

        # 体素网格中心
        grid_center = np.array(voxels.shape, dtype=np.float32) / 2.0

        # 平移到以体素中心为原点
        coords = (coords - grid_center) * self.voxel_size

        colors = np.array(
            [self.label_to_color.get(int(l), [1, 0, 0]) for l in labels],
            dtype=np.float32
        )
        return coords, colors
    
    def make_nuscenes_image_grid(self, imgs, rows=2, cols=3):
        """
        imgs.shape == [6, H, W, 3]
        顺序固定为：
        0: CAM_FRONT_LEFT
        1: CAM_FRONT
        2: CAM_FRONT_RIGHT
        3: CAM_BACK_RIGHT
        4: CAM_BACK
        5: CAM_BACK_LEFT
        
        layer out:
            FL | F  | FR
            BR | B  | BL
        """
        assert imgs.shape[0] == 6
        assert rows == 2 and cols == 3

        # 对应 grid 位置
        cam_labels = [
            "FRONT_LEFT", "FRONT", "FRONT_RIGHT",
            "BACK_RIGHT", "BACK", "BACK_LEFT"
        ]

        imgs = np.clip(imgs, 0, 1)
        imgs = (imgs * 255).astype(np.uint8)

        H, W, C = imgs.shape[1:]
        grid = np.zeros((rows * H, cols * W, C), dtype=np.uint8)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        color = (255, 255, 255)  # 白色
        shadow = (0, 0, 0)       # 黑色阴影

        idx = 0
        for r in range(rows):
            for c in range(cols):
                img = imgs[idx].copy()

                label = cam_labels[idx]

                # 左上角文字位置
                org = (10, 30)

                # 阴影（更清楚）
                cv2.putText(img, label, org, font,
                            font_scale, shadow, thickness + 2, cv2.LINE_AA)
                # 正文
                cv2.putText(img, label, org, font,
                            font_scale, color, thickness, cv2.LINE_AA)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                grid[
                    r * H:(r + 1) * H,
                    c * W:(c + 1) * W
                ] = img

                idx += 1

        return grid

    def load_file(self, idx):
        """加载 npz"""
        file = self.files[idx]
        print(f"Loading {file} ({idx+1}/{len(self.files)})")
        data = np.load(file)
        
        # occupancy
        voxels = data['pred_occupancy']
        coords, colors = self.npz_to_points(voxels)
        self.occ_pcd.points = o3d.utility.Vector3dVector(coords)
        self.occ_pcd.colors = o3d.utility.Vector3dVector(colors)

        # points
        points_raw = data['points']  # object array
        # import pdb; pdb.set_trace()
        # 只取前 3 列 x,y,z
        points_xyz = points_raw[:, :3].astype(np.float64)

        # 给 open3d
        self.lidar_pcd.points = o3d.utility.Vector3dVector(points_xyz)
        self.lidar_pcd.paint_uniform_color([0,1,0])

        # img
        self.imgs = data['img']  # shape: [num_cam, H, W, C]
        img_grid = self.make_nuscenes_image_grid(self.imgs)
        self.o3d_image = o3d.geometry.Image(img_grid)
        
        # # 只取第一帧第一相机显示
        # self.img_to_show = self.imgs[0]
        # # 确保值在 0-1
        # self.img_to_show = np.clip(self.img_to_show, 0, 1)
        # # 转成 Open3D Image
        # self.o3d_image = o3d.geometry.Image((self.img_to_show*255).astype(np.uint8))
    

    def run(self):
        """启动两个独立窗口"""
        # 点云窗口
        def next_file(vis):
            self.idx = (self.idx + 1) % len(self.files)
            self.load_file(self.idx)
            vis.update_geometry(self.occ_pcd)
            vis.update_geometry(self.lidar_pcd)

            # 图像窗口也刷新
            self.img_vis.clear_geometries()
            self.img_vis.add_geometry(self.o3d_image)
            return False

        # 创建点云可视化窗口
        self.pcd_vis = o3d.visualization.VisualizerWithKeyCallback()
        self.pcd_vis.create_window(window_name="Points + Occupancy")
        self.pcd_vis.add_geometry(self.occ_pcd)
        self.pcd_vis.add_geometry(self.lidar_pcd)
        self.pcd_vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0))
        self.pcd_vis.register_key_callback(ord("C"), next_file)

        # 创建图像窗口
        self.img_vis = o3d.visualization.Visualizer()
        self.img_vis.create_window(window_name="Image")
        self.img_vis.add_geometry(self.o3d_image)

        print("Press 'C' to load next sample")
        
        while True:
            self.pcd_vis.update_geometry(self.occ_pcd)
            self.pcd_vis.update_geometry(self.lidar_pcd)
            self.pcd_vis.poll_events()
            self.pcd_vis.update_renderer()

            self.img_vis.poll_events()
            self.img_vis.update_renderer()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Vis occupancy + points + img')
    parser.add_argument('path', help='path to npz folder')
    args = parser.parse_args()

    viewer = MultiViewer(folder_path=args.path, voxel_size=0.4)
    viewer.run()
