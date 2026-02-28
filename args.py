import argparse


def get_args():
    parser = argparse.ArgumentParser(description='StereoNavNet')
    parser.add_argument('--epochs', type=int, default=400,
                        help='training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='training/validation batch size')
    parser.add_argument('--workers', type=int, default=2,
                        help='dataloader workers')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='learning rate')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='weight for velocity loss in joint training (L = L_p + alpha * L_o)')
    parser.add_argument('--stereo_only', action='store_true',
                        help='only train the perception module (StereoVoxelNet)')
    parser.add_argument('--planner_only', action='store_true',
                        help='only train the policy module (with GT occupancy)')
    parser.add_argument('--gpus', type=int, default=1,
                        help='number of GPUs')
    parser.add_argument('--val_frequency', type=int, default=3,
                        help='frequency of validation (epochs)')
    parser.add_argument('--test', action='store_true',
                        help='run in test mode')
    parser.add_argument('--dataset_portion', type=float, default=1.0,
                        help='portion of training dataset to use')

    args = parser.parse_args()
    return args