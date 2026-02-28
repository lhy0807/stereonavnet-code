import os
from torch.utils.data import Dataset
import numpy as np
import torch
import ros_numpy
import torchvision.transforms as transforms

from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import TransformStamped


class StereoDataset(Dataset):
    """Dataset for StereoNavNet training.

    Each sample contains:
      - Stereo images (left, right)
      - Ground-truth 3D occupancy voxel grid
      - Goal relative position
      - Velocity pair (expert action)
    """

    def pc_to_voxel(self, pc_data):
        """Convert point cloud to voxel occupancy grid."""
        xyz_q = np.floor(np.array(pc_data / self.voxel_size)).astype(int)
        vox_grid = np.zeros((self.voxel_dim, self.voxel_dim, self.voxel_dim))
        offsets = np.array([0, int(self.voxel_dim / 2), 0])
        xyz_offset_q = xyz_q + offsets
        vox_grid[xyz_offset_q[:, 0], xyz_offset_q[:, 1], xyz_offset_q[:, 2]] = 1
        return vox_grid

    def vox_to_pc(self, vox):
        """Convert voxel grid back to point cloud (for filtering)."""
        offsets = np.array([0, int(self.voxel_dim / 2), 0])
        xyz_pred = np.asarray(np.where(vox == 1))
        cloud = np.asarray([(pt - offsets) * self.voxel_size for pt in xyz_pred.T])

        data = np.zeros(cloud.shape[0], dtype=[
            ('x', np.float32), ('y', np.float32), ('z', np.float32)
        ])
        data['x'] = cloud[:, 0]
        data['y'] = cloud[:, 1]
        data['z'] = cloud[:, 2]
        msg = ros_numpy.msgify(PointCloud2, data)
        pc_wrt_camera = do_transform_cloud(msg, self.base_to_cam)
        return pc_wrt_camera

    def filter_cloud(self, cloud):
        """Filter point cloud to camera field of view."""
        c_u = 330.2775
        c_v = 183.934
        f_u = 581.9674257507463
        f_v = 581.9674257507463

        uv_depth = np.zeros((len(cloud), 2))
        uv_depth[:, 0] = (cloud[:, 0] * f_u) / cloud[:, 2] + c_u
        uv_depth[:, 1] = (cloud[:, 1] * f_v) / cloud[:, 2] + c_v

        min_mask = uv_depth >= [0, 0]
        max_mask = uv_depth <= [672, 376]
        min_mask = min_mask[:, 0] & min_mask[:, 1]
        max_mask = max_mask[:, 0] & max_mask[:, 1]
        filter_mask = min_mask & max_mask
        cloud = cloud[filter_mask]

        data = np.zeros(cloud.shape[0], dtype=[
            ('x', np.float32), ('y', np.float32), ('z', np.float32)
        ])
        data['x'] = cloud[:, 0]
        data['y'] = cloud[:, 1]
        data['z'] = cloud[:, 2]
        msg = ros_numpy.msgify(PointCloud2, data)
        pc_wrt_base = do_transform_cloud(msg, self.cam_to_base)

        pc = ros_numpy.numpify(pc_wrt_base)
        pc_data = np.zeros((pc['x'].shape[0], 3))
        pc_data[:, 0] = pc['x']
        pc_data[:, 1] = pc['y']
        pc_data[:, 2] = pc['z']
        return pc_data

    def __init__(self, datapath, config, args) -> None:
        super().__init__()
        self.datapath = datapath
        self.config = config
        self.args = args

        self.voxel_size = self.config["voxel_grid"]["size"]
        self.voxel_dim = self.config["voxel_grid"]["dim"]
        self.robot_height = self.config["trajectory"]["robot_height"]
        self.timestamps = self.config["timestamps"]
        self.map_list = os.listdir(self.datapath)
        self.file_list = []
        for map in self.map_list:
            for data in sorted(os.listdir(os.path.join(self.datapath, map))):
                self.file_list.append(os.path.join(map, data))

        # Frame transformations (base_link <-> camera)
        self.base_to_cam = TransformStamped()
        self.base_to_cam.transform.translation.x = self.config["base_to_cam_transform"]["transform"]["translation"]["x"]
        self.base_to_cam.transform.translation.y = self.config["base_to_cam_transform"]["transform"]["translation"]["y"]
        self.base_to_cam.transform.translation.z = self.config["base_to_cam_transform"]["transform"]["translation"]["z"]
        self.base_to_cam.transform.rotation.x = self.config["base_to_cam_transform"]["transform"]["rotation"]["x"]
        self.base_to_cam.transform.rotation.y = self.config["base_to_cam_transform"]["transform"]["rotation"]["y"]
        self.base_to_cam.transform.rotation.z = self.config["base_to_cam_transform"]["transform"]["rotation"]["z"]
        self.base_to_cam.transform.rotation.w = self.config["base_to_cam_transform"]["transform"]["rotation"]["w"]

        self.cam_to_base = TransformStamped()
        self.cam_to_base.transform.translation.x = self.config["cam_to_base_transform"]["transform"]["translation"]["x"]
        self.cam_to_base.transform.translation.y = self.config["cam_to_base_transform"]["transform"]["translation"]["y"]
        self.cam_to_base.transform.translation.z = self.config["cam_to_base_transform"]["transform"]["translation"]["z"]
        self.cam_to_base.transform.rotation.x = self.config["cam_to_base_transform"]["transform"]["rotation"]["x"]
        self.cam_to_base.transform.rotation.y = self.config["cam_to_base_transform"]["transform"]["rotation"]["y"]
        self.cam_to_base.transform.rotation.z = self.config["cam_to_base_transform"]["transform"]["rotation"]["z"]
        self.cam_to_base.transform.rotation.w = self.config["cam_to_base_transform"]["transform"]["rotation"]["w"]

    def get_transform(self):
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)])

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        file = self.file_list[index]
        try:
            sample = np.load(f"{os.path.join(self.datapath, file)}", allow_pickle=True)
        except:
            print(f"{os.path.join(self.datapath, file)}")
            return

        ts, voxel, relative_to_goal, vel_pair, prev_vel_pair, left_img, right_img, _ = sample
        voxel = voxel.toarray().reshape((64, 64, 64))

        data = {}
        data["relative_to_goal"] = torch.tensor(relative_to_goal)
        data["vel_pair"] = torch.tensor(vel_pair)

        # Transform voxel grid from base_link to camera frame and filter by FOV
        pc = self.vox_to_pc(voxel)
        pc = ros_numpy.numpify(pc)
        pc_data = np.zeros((pc['x'].shape[0], 3))
        pc_data[:, 0] = pc['x']
        pc_data[:, 1] = pc['y']
        pc_data[:, 2] = pc['z']

        pc = self.filter_cloud(pc_data)
        pc[pc[:, 2] < 0.0, 2] = 0.0
        voxel = self.pc_to_voxel(pc)

        data["occupancy"] = torch.tensor(voxel)
        data["left_img"] = self.get_transform()(left_img)
        data["right_img"] = self.get_transform()(right_img)

        return data