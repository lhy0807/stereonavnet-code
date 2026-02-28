import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import os
import numpy as np
from pathlib import Path
from dataset import StereoDataset
from submodule import feature_extraction, convbn, interweave_tensors
import math
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

import logging, coloredlogs

logger = logging.getLogger(__name__)
coloredlogs.install(level="INFO", logger=logger)


class LitCommon(pl.LightningModule):
    """Base Lightning module with shared dataset loading and utility methods."""

    def __init__(self, config, args) -> None:
        super(LitCommon, self).__init__()
        # training/val dataset
        train_splits_dir = os.path.join(Path(os.path.abspath(__file__)).parent, "file_splits/train_set.pth")
        val_splits_dir = os.path.join(Path(os.path.abspath(__file__)).parent, "file_splits/val_set.pth")
        try:
            self.train_set, self.val_set = torch.load(train_splits_dir), torch.load(val_splits_dir)
            logger.warning(f"Loaded train/val splits from {train_splits_dir}")
            self.train_set.dataset.args = args
            self.val_set.dataset.args = args
        except:
            training_dataset_path = os.path.join(Path(os.path.abspath(__file__)).parent.parent.parent, "dataset/training/")
            dataset = StereoDataset(training_dataset_path, config, args)
            train_set_len = math.floor(len(dataset) * 0.8)
            val_set_len = len(dataset) - train_set_len
            self.train_set, self.val_set = torch.utils.data.random_split(dataset, [train_set_len, val_set_len])
            torch.save(self.train_set, train_splits_dir)
            torch.save(self.val_set, val_splits_dir)
            logger.warning(f"Saved train/val splits to {train_splits_dir}")

        # testing dataset
        testing_dataset_path = os.path.join(Path(os.path.abspath(__file__)).parent.parent.parent, "dataset/testing/")
        self.testing_set = StereoDataset(testing_dataset_path, config, args)

    def calc_IoU(self, pred, gt):
        intersect = pred * gt
        total = pred + gt
        union = total - intersect
        return (intersect.sum() + 1.0) / (union.sum() + 1.0)

    def IoU_loss(self, pred, gt):
        return 1 - self.calc_IoU(pred, gt)

    def train_dataloader(self):
        self.train_set.indices = self.train_set.indices[:int(len(self.train_set.indices) * self.args.dataset_portion)]
        return DataLoader(self.train_set, self.batch_size, num_workers=self.workers, shuffle=True,
                          persistent_workers=True, multiprocessing_context='spawn', prefetch_factor=8)

    def val_dataloader(self):
        return DataLoader(self.val_set, 1, num_workers=1,
                          persistent_workers=True, multiprocessing_context='spawn', prefetch_factor=8)

    def test_dataloader(self):
        return DataLoader(self.testing_set, 1, num_workers=1,
                          persistent_workers=True, multiprocessing_context='spawn', prefetch_factor=8)


# =============================================================================
# Perception Module: StereoVoxelNet (SVN)
# =============================================================================

class UNet(nn.Module):
    """2D-to-3D encoder-decoder for voxel occupancy grid prediction."""

    def __init__(self) -> None:
        super(UNet, self).__init__()
        # Encoder
        self.conv1 = nn.Sequential(nn.Conv2d(20, 32, kernel_size=(6, 6), stride=(2, 2), padding=(2, 10)),
                                   nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=(4, 4), stride=(4, 4), padding=(0, 0)),
                                   nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, kernel_size=(4, 4), stride=(4, 4), padding=(0, 0)),
                                   nn.ReLU(inplace=True))

        # Latent space
        self.linear1 = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(inplace=True))
        self.linear2 = nn.Sequential(nn.Linear(256, 64), nn.ReLU(inplace=True))

        # 3D Decoder
        self.deconv1 = nn.Sequential(nn.ConvTranspose3d(64, 32, kernel_size=(5, 5, 5), stride=(2, 2, 2), padding=0, bias=False),
                                     nn.BatchNorm3d(32), nn.ReLU(inplace=True),
                                     nn.Conv3d(32, 32, kernel_size=2, bias=False),
                                     nn.BatchNorm3d(32), nn.ReLU(inplace=True))
        self.deconv2 = nn.Sequential(nn.ConvTranspose3d(32, 16, kernel_size=(5, 5, 5), stride=(2, 2, 2), padding=(1, 1, 1), bias=False),
                                     nn.BatchNorm3d(16), nn.ReLU(inplace=True),
                                     nn.Conv3d(16, 16, kernel_size=2, bias=False),
                                     nn.BatchNorm3d(16), nn.ReLU(inplace=True))
        self.deconv3 = nn.Sequential(nn.ConvTranspose3d(16, 8, kernel_size=6, stride=2, padding=1, bias=False),
                                     nn.BatchNorm3d(8), nn.ReLU(inplace=True),
                                     nn.Conv3d(8, 8, kernel_size=3, bias=False),
                                     nn.BatchNorm3d(8), nn.ReLU(inplace=True))
        self.deconv4 = nn.Sequential(nn.ConvTranspose3d(8, 4, kernel_size=6, stride=2, padding=1, bias=False),
                                     nn.BatchNorm3d(4), nn.ReLU(inplace=True),
                                     nn.Conv3d(4, 4, kernel_size=3, bias=False),
                                     nn.BatchNorm3d(4), nn.ReLU(inplace=True))
        self.deconv5 = nn.Sequential(nn.ConvTranspose3d(4, 1, kernel_size=6, stride=2, padding=2),
                                     nn.Sigmoid())

    def forward(self, x, level=None, label=None):
        B, C, H, W = x.shape

        # Encoding
        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)
        conv3 = torch.reshape(conv3, (B, -1,))

        # Latent
        linear1 = self.linear1(conv3)
        latent = self.linear2(linear1)

        # Decoding (3D)
        latent = torch.reshape(latent, (B, 64, 1, 1, 1))
        deconv1 = self.deconv1(latent)
        deconv2 = self.deconv2(deconv1)
        deconv3 = self.deconv3(deconv2)
        deconv4 = self.deconv4(deconv3)
        out = self.deconv5(deconv4)

        out = torch.squeeze(out, 1)
        return out


class SVN(nn.Module):
    """StereoVoxelNet: Stereo image pair → 3D voxel occupancy grid.

    Uses MobileNet-based feature extraction, stereo cost volume construction,
    and a UNet encoder-decoder to predict occupancy voxels.
    """

    def __init__(self, config, args):
        super(SVN, self).__init__()

        self.feature_extraction = feature_extraction(add_relus=True)

        self.preconv11 = nn.Sequential(convbn(80, 64, 1, 1, 0, 1),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(64, 32, 1, 1, 0, 1))

        self.conv3d = nn.Sequential(nn.Conv3d(1, 8, kernel_size=(8, 3, 3), stride=[8, 1, 1], padding=[0, 1, 1], bias=False),
                                    nn.BatchNorm3d(8), nn.ReLU(),
                                    nn.Conv3d(8, 16, kernel_size=(4, 3, 3), stride=[4, 1, 1], padding=[0, 1, 1], bias=False),
                                    nn.BatchNorm3d(16), nn.ReLU(),
                                    nn.Conv3d(16, 8, kernel_size=(2, 3, 3), stride=[2, 1, 1], padding=[0, 1, 1], bias=False),
                                    nn.BatchNorm3d(8), nn.ReLU())

        self.volume11 = nn.Sequential(convbn(8, 1, 1, 1, 0, 1),
                                      nn.ReLU(inplace=True))

        self.encoder_decoder = UNet()

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
            elif isinstance(m, nn.Conv3d):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)

    def forward(self, L, R, voxel_cost_vol=[0]):
        features_L = self.feature_extraction(L)
        features_R = self.feature_extraction(R)

        featL = self.preconv11(features_L)
        featR = self.preconv11(features_R)

        B, C, H, W = featL.shape

        iter_size = len(voxel_cost_vol) + 1
        volume = featL.new_zeros([B, 1, iter_size, H, W])

        for i in range(iter_size):
            if i > 0:
                j = int(voxel_cost_vol[i - 1][0])
                x = interweave_tensors(featL[:, :, :, j:], featR[:, :, :, :-j])
                x = torch.unsqueeze(x, 1)
                x = self.conv3d(x)
                x = torch.squeeze(x, 2)
                x = self.volume11(x)
                volume[:, :, i, :, j:] = x
            else:
                x = interweave_tensors(featL, featR)
                x = torch.unsqueeze(x, 1)
                x = self.conv3d(x)
                x = torch.squeeze(x, 2)
                x = self.volume11(x)
                volume[:, :, i, :, :] = x

        volume = volume.contiguous()
        volume = torch.squeeze(volume, 1)

        out = self.encoder_decoder(volume)
        return out


class LitSVN(LitCommon):
    """Lightning wrapper for training the perception module (SVN) independently."""

    def __init__(self, svn, config, args, lr, batch_size, workers) -> None:
        super().__init__(config, args)
        self.model = svn(config, args)
        self.lr = lr
        self.batch_size = batch_size
        self.workers = workers
        self.save_hyperparameters(ignore="svn")

        self.config = config
        self.args = args
        self.loss_fn = self.IoU_loss

        # Calculate voxel cost volume disparity set
        self.vox_cost_vol_disps = self._compute_disparity_set()

    def _compute_disparity_set(self):
        vox_cost_vol_disp_set = set()
        max_disp = 192
        f_u = 581.9674257507463
        baseline = 0.12
        for z in np.arange(0.1, 6.4, 0.1):
            d = f_u * baseline / z
            if d > max_disp:
                continue
            vox_cost_vol_disp_set.add(round(d / 4))
        vox_cost_vol_disps = sorted(list(vox_cost_vol_disp_set))[1:]
        return [torch.unsqueeze(torch.Tensor([i]), 0) for i in vox_cost_vol_disps]

    def forward(self, left_img, right_img, vox_cost_vol_disps):
        return self.model(left_img, right_img, vox_cost_vol_disps)

    def training_step(self, sample, batch_idx):
        occupancy_grid, left_img, right_img = sample["occupancy"], sample["left_img"], sample["right_img"]
        result = self.model(left_img, right_img, self.vox_cost_vol_disps)
        loss = self.loss_fn(result, occupancy_grid)
        self.log("train_loss", loss, on_epoch=True)
        return loss

    def validation_step(self, sample, batch_idx):
        occupancy_grid, left_img, right_img = sample["occupancy"], sample["left_img"], sample["right_img"]
        result = self.model(left_img, right_img, self.vox_cost_vol_disps)
        loss = self.loss_fn(result, occupancy_grid)
        self.log("val_loss", loss, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return {"optimizer": optimizer, "lr_scheduler": StepLR(optimizer, step_size=100, gamma=0.1)}


# =============================================================================
# Policy Module: Planner (3D CNN feature extraction)
# =============================================================================

class Planner(nn.Module):
    """Policy module that extracts geometric features from the occupancy grid
    using 3D convolutional layers and predicts velocity actions.

    As described in the paper (Sec. IV-A):
      - Four 3D conv layers with channels [4, 8, 16, 32], kernel_size=4, stride=2
      - Produces a 256-dim obstacle feature h_o
      - An MLP takes [h_o (256) + goal (2)] and predicts action (v, ω)
    """

    def __init__(self, config, args) -> None:
        super().__init__()
        self.config = config
        self.args = args

        # 3D CNN to extract obstacle feature h_o from occupancy grid G
        # Input: (B, 1, 64, 64, 64) → Output: (B, 32, 2, 2, 2) → flatten → FC → 256
        self.conv_1 = nn.Sequential(nn.Conv3d(1, 4, kernel_size=4, stride=2, bias=False), nn.BatchNorm3d(4), nn.ReLU())
        self.conv_2 = nn.Sequential(nn.Conv3d(4, 8, kernel_size=4, stride=2, bias=False), nn.BatchNorm3d(8), nn.ReLU())
        self.conv_3 = nn.Sequential(nn.Conv3d(8, 16, kernel_size=4, stride=2, bias=False), nn.BatchNorm3d(16), nn.ReLU())
        self.conv_4 = nn.Sequential(nn.Conv3d(16, 32, kernel_size=4, stride=2, bias=False), nn.BatchNorm3d(32), nn.ReLU())
        self.linear_to_feature = nn.Sequential(nn.Linear(32 * 2 * 2 * 2, 256), nn.BatchNorm1d(256), nn.ReLU())

        # Policy MLP: [h_o(256) + goal(2)] → action(2)
        self.mlp = nn.Sequential(
            nn.Linear(258, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 8), nn.BatchNorm1d(8), nn.ReLU(),
            nn.Linear(8, 2)
        )

        # Weight initialization
        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)
            if isinstance(m, nn.Conv3d):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
        self.apply(init_weights)

    def forward(self, occupancy_grid, to_goal):
        B, H, W, D = occupancy_grid.shape

        # Extract obstacle feature h_o via 3D CNN
        occupancy_grid = occupancy_grid.float()
        occupancy_grid = torch.unsqueeze(occupancy_grid, 1)  # (B, 1, H, W, D)
        x = self.conv_1(occupancy_grid)
        x = self.conv_2(x)
        x = self.conv_3(x)
        x = self.conv_4(x)
        x = torch.reshape(x, (B, -1))
        h_o = self.linear_to_feature(x)  # (B, 256)

        # Goal representation: (distance, angle)
        goal = torch.zeros((B, 2)).to(occupancy_grid)
        goal[:, 0] = torch.sqrt(to_goal[:, 0] ** 2 + to_goal[:, 1] ** 2)
        goal[:, 1] = to_goal[:, 2]

        # Predict action
        combined = torch.concat((h_o, goal), 1).float()  # (B, 258)
        action = self.mlp(combined)  # (B, 2) → (v, ω)

        return action


class LitPlanner(LitCommon):
    """Lightning wrapper for training the policy module (Planner) independently.

    During modular learning Stage 2, the planner is trained with ground-truth
    occupancy grids as input.
    """

    def __init__(self, planner, config, args, lr, batch_size, workers) -> None:
        super().__init__(config, args)
        self.model = planner(config, args)
        self.lr = lr
        self.batch_size = batch_size
        self.workers = workers
        self.save_hyperparameters(ignore="planner")

        self.config = config
        self.args = args
        self.loss_fn = F.mse_loss

    def forward(self, occupancy_grid, to_goal):
        return self.model(occupancy_grid, to_goal)

    def training_step(self, sample, batch_idx):
        occupancy_grid, to_goal = sample["occupancy"], sample["relative_to_goal"]
        vel_pair = sample["vel_pair"].float()
        result = self.model(occupancy_grid, to_goal)
        loss = self.loss_fn(result, vel_pair)
        self.log("train_loss", loss, on_epoch=True)
        return loss

    def validation_step(self, sample, batch_idx):
        occupancy_grid, to_goal = sample["occupancy"], sample["relative_to_goal"]
        vel_pair = sample["vel_pair"].float()
        result = self.model(occupancy_grid, to_goal)
        loss = self.loss_fn(result, vel_pair)
        self.log("val_loss", loss, on_epoch=True)
        linear_l1 = F.l1_loss(result[:, 0], vel_pair[:, 0])
        angular_l1 = F.l1_loss(result[:, 1], vel_pair[:, 1])
        self.log("L1/Linear", linear_l1)
        self.log("L1/Angular", angular_l1)
        return loss

    def test_step(self, sample, batch_idx):
        occupancy_grid, to_goal = sample["occupancy"], sample["relative_to_goal"]
        vel_pair = sample["vel_pair"].float()
        result = self.model(occupancy_grid, to_goal)
        loss = self.loss_fn(result, vel_pair)
        self.log("test_loss", loss, on_epoch=True)
        linear_l1 = F.l1_loss(result[:, 0], vel_pair[:, 0])
        angular_l1 = F.l1_loss(result[:, 1], vel_pair[:, 1])
        self.log("L1/Linear", linear_l1)
        self.log("L1/Angular", angular_l1)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return {"optimizer": optimizer, "lr_scheduler": StepLR(optimizer, step_size=50, gamma=0.1)}


# =============================================================================
# Full Model: StereoNavNet (SNN) = SVN + Planner
# =============================================================================

class SNN(nn.Module):
    """StereoNavNet: End-to-end stereo visual navigation.

    Combines the perception module (SVN) and policy module (Planner) into
    a unified architecture. Takes stereo images and goal as input, outputs
    predicted occupancy grid and velocity actions.

    Architecture:
        Stereo Images (I_L, I_R) → SVN → Occupancy Grid G
        (G, goal) → Planner → Action (v, ω)
    """

    def __init__(self, config, args, svn_ckpt=None, planner_ckpt=None) -> None:
        super().__init__()
        self.config = config
        self.args = args

        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)
            if isinstance(m, nn.Conv2d):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
            if isinstance(m, nn.Conv3d):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)

        if svn_ckpt is None or planner_ckpt is None:
            # Train from scratch (no pretrained modules)
            self.svn = SVN(config, args)
            self.planner = Planner(config, args)
            self.apply(init_weights)
        else:
            # Load pretrained perception and policy modules (modular learning)
            trained_SVN = LitSVN.load_from_checkpoint(svn_ckpt, svn=SVN, config=config, args=args)
            self.svn = trained_SVN.model
            trained_planner = LitPlanner.load_from_checkpoint(planner_ckpt, planner=Planner, config=config, args=args)
            self.planner = trained_planner.model

    def forward(self, L, R, to_goal, voxel_cost_vol=[0]):
        occupancy_grid = self.svn(L, R, voxel_cost_vol)
        action = self.planner(occupancy_grid, to_goal)
        return occupancy_grid, action


class LitSNN(LitCommon):
    """Lightning wrapper for end-to-end SNN training (joint fine-tuning).

    Loss = IoU_loss(occupancy) + α * MSE_loss(velocity)
    """

    def __init__(self, snn, config, args, lr, batch_size, workers, svn_ckpt=None, planner_ckpt=None) -> None:
        super().__init__(config, args)
        self.model = snn(config, args, svn_ckpt, planner_ckpt)
        self.lr = lr
        self.batch_size = batch_size
        self.workers = workers
        self.save_hyperparameters(ignore=["snn", svn_ckpt, planner_ckpt])

        self.config = config
        self.args = args
        self.vel_loss_fn = F.mse_loss
        self.voxel_loss_fn = self.IoU_loss

        # Calculate voxel cost volume disparity set
        self.vox_cost_vol_disps = self._compute_disparity_set()

    def _compute_disparity_set(self):
        vox_cost_vol_disp_set = set()
        max_disp = 192
        f_u = 581.9674257507463
        baseline = 0.12
        for z in np.arange(0.1, 6.4, 0.1):
            d = f_u * baseline / z
            if d > max_disp:
                continue
            vox_cost_vol_disp_set.add(round(d / 4))
        vox_cost_vol_disps = sorted(list(vox_cost_vol_disp_set))[1:]
        return [torch.unsqueeze(torch.Tensor([i]), 0) for i in vox_cost_vol_disps]

    def forward(self, L, R, to_goal, voxel_cost_vol=[0]):
        return self.model(L, R, to_goal, voxel_cost_vol)

    def training_step(self, sample, batch_idx):
        left_img, right_img = sample["left_img"], sample["right_img"]
        occupancy_grid, to_goal = sample["occupancy"], sample["relative_to_goal"]
        vel_pair = sample["vel_pair"].float()

        occupancy_grid_pred, vel_pair_pred = self.model(left_img, right_img, to_goal, self.vox_cost_vol_disps)

        occ_loss = self.voxel_loss_fn(occupancy_grid_pred, occupancy_grid)
        vel_loss = self.vel_loss_fn(vel_pair_pred, vel_pair)
        loss = occ_loss + self.args.alpha * vel_loss

        self.log("train_loss", loss, on_epoch=True)
        return loss

    def validation_step(self, sample, batch_idx):
        left_img, right_img = sample["left_img"], sample["right_img"]
        occupancy_grid, to_goal = sample["occupancy"], sample["relative_to_goal"]
        vel_pair = sample["vel_pair"].float()

        occupancy_grid_pred, vel_pair_pred = self.model(left_img, right_img, to_goal, self.vox_cost_vol_disps)

        occ_loss = self.voxel_loss_fn(occupancy_grid_pred, occupancy_grid)
        vel_loss = self.vel_loss_fn(vel_pair_pred, vel_pair)
        loss = occ_loss + self.args.alpha * vel_loss

        self.log("occ_loss", occ_loss, on_epoch=True)
        self.log("vel_loss", vel_loss, on_epoch=True)
        self.log("val_loss", loss, on_epoch=True)
        linear_l1 = F.l1_loss(vel_pair_pred[:, 0], vel_pair[:, 0])
        angular_l1 = F.l1_loss(vel_pair_pred[:, 1], vel_pair[:, 1])
        self.log("L1/Linear", linear_l1)
        self.log("L1/Angular", angular_l1)
        return loss

    def test_step(self, sample, batch_idx):
        left_img, right_img = sample["left_img"], sample["right_img"]
        occupancy_grid, to_goal = sample["occupancy"], sample["relative_to_goal"]
        vel_pair = sample["vel_pair"].float()

        occupancy_grid_pred, vel_pair_pred = self.model(left_img, right_img, to_goal, self.vox_cost_vol_disps)

        occ_loss = self.voxel_loss_fn(occupancy_grid_pred, occupancy_grid)
        vel_loss = self.vel_loss_fn(vel_pair_pred, vel_pair)
        loss = occ_loss + self.args.alpha * vel_loss

        self.log("test_loss", loss, on_epoch=True)
        linear_l1 = F.l1_loss(vel_pair_pred[:, 0], vel_pair[:, 0])
        angular_l1 = F.l1_loss(vel_pair_pred[:, 1], vel_pair[:, 1])
        self.log("L1/Linear", linear_l1)
        self.log("L1/Angular", angular_l1)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer