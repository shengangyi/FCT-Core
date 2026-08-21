import torch
import numpy as np
import torch.nn as nn
from utils.Endecoder import anchor_decoder

class Head(nn.Module):
    def __init__(self, in_channel, n_anchors, n_classes):
        super().__init__()

        self.conv_cls = nn.Conv2d(in_channel, n_anchors *n_classes, 1)
        self.conv_reg = nn.Conv2d(in_channel, n_anchors *7, 1)
        self.conv_dir_cls = nn.Conv2d(in_channel, n_anchors *2, 1)

        conv_layer_id = 0
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if conv_layer_id == 0:
                    # 如果是第一个卷积层，设置一个先验概率和偏置初始化值
                    prior_prob = 0.01
                    bias_init = float(-np.log((1 - prior_prob) / prior_prob))
                    nn.init.constant_(m.bias, bias_init) # 初始化偏置项
                else:
                    nn.init.constant_(m.bias, 0) # 初始化偏置项
                conv_layer_id += 1

    def forward(self, x):
        '''
        x: (bs, 384, 248, 216)
        return:
              bbox_cls_pred: (bs, n_anchors*3, 248, 216)
              bbox_pred: (bs, n_anchors*7, 248, 216)
              bbox_dir_cls_pred: (bs, n_anchors*2, 248, 216)
        '''
        bbox_cls_pred = self.conv_cls(x)
        bbox_pred = self.conv_reg(x)
        bbox_dir_cls_pred = self.conv_dir_cls(x)
        return bbox_cls_pred, bbox_pred, bbox_dir_cls_pred


class Anchors():
    def __init__(self, ranges, sizes, rotations):
        assert len(ranges) == len(sizes)
        self.ranges = ranges
        self.sizes = sizes
        self.rotations = rotations

    @staticmethod
    def anchors_generation(anchors_config, bbox_cls_pred, batch_size):
        anchors_range = [arg["anchor_bottom_heights"] for arg in anchors_config]
        anchors_size = [arg["anchor_sizes"] for arg in anchors_config]
        rotations = anchors_config[0]["anchor_rotations"]

        pos_anchors_threshold = [arg["matched_threshold"] for arg in anchors_config]
        neg_anchors_threshold = [arg["unmatched_threshold"] for arg in anchors_config]
        data = [pos_anchors_threshold, neg_anchors_threshold]
        assigners = []
        for values in zip(*data):
            assigners.append({
                'pos_iou_thr': values[0],
                'neg_iou_thr': values[1],
                'min_iou_thr': values[1]
            })

        feature_map_size = torch.tensor(list(bbox_cls_pred.size()[-2:]))
        anchors_generator = Anchors(anchors_range, anchors_size, rotations)
        anchors = anchors_generator.get_multi_anchors(feature_map_size)
        batched_anchors = [anchors for _ in range(batch_size)]

        return batched_anchors, assigners
    def get_anchors(self, feature_map_size, anchor_range, anchor_size, rotations):
        '''
        feature_map_size: (y_l, x_l)
        anchor_range: [x1, y1, z1, x2, y2, z2]
        anchor_size: [w, l, h]
        rotations: [0, 1.57]
        return: shape=(y_l, x_l, 2, 7)
        '''
        device = feature_map_size.device
        x_centers = torch.linspace(anchor_range[0], anchor_range[3], feature_map_size[1] + 1, device=device)
        y_centers = torch.linspace(anchor_range[1], anchor_range[4], feature_map_size[0] + 1, device=device)
        z_centers = torch.linspace(anchor_range[2], anchor_range[5], 1 + 1, device=device)

        x_shift = (x_centers[1] - x_centers[0]) / 2
        y_shift = (y_centers[1] - y_centers[0]) / 2
        z_shift = (z_centers[1] - z_centers[0]) / 2
        x_centers = x_centers[:feature_map_size[1]] + x_shift  # (feature_map_size[1], )
        y_centers = y_centers[:feature_map_size[0]] + y_shift  # (feature_map_size[0], )
        z_centers = z_centers[:1] + z_shift  # (1, )

        # [feature_map_size[1], feature_map_size[0], 1, 2] * 4
        meshgrids = torch.meshgrid(x_centers, y_centers, z_centers, rotations, indexing='ij')
        meshgrids = list(meshgrids)
        for i in range(len(meshgrids)):
            meshgrids[i] = meshgrids[i][..., None]  # [feature_map_size[1], feature_map_size[0], 1, 2, 1]

        anchor_size = anchor_size[None, None, None, None, :]
        repeat_shape = [feature_map_size[1], feature_map_size[0], 1, len(rotations), 1]
        anchor_size = anchor_size.repeat(repeat_shape)  # [feature_map_size[1], feature_map_size[0], 1, 2, 3]
        meshgrids.insert(3, anchor_size)
        anchors = torch.cat(meshgrids, dim=-1).permute(2, 1, 0, 3, 4).contiguous()  # [1, feature_map_size[0], feature_map_size[1], 2, 7]
        return anchors.squeeze(0)

    def get_multi_anchors(self, feature_map_size):
        '''
        feature_map_size: (y_l, x_l)
        ranges: [[x1, y1, z1, x2, y2, z2], [x1, y1, z1, x2, y2, z2], [x1, y1, z1, x2, y2, z2]]
        sizes: [[w, l, h], [w, l, h], [w, l, h]]
        rotations: [0, 1.57]
        return: shape=(y_l, x_l, 3, 2, 7)
        '''
        device = feature_map_size.device
        ranges = torch.tensor(self.ranges, device=device)
        sizes = torch.tensor(self.sizes, device=device)
        rotations = torch.tensor(self.rotations, device=device)
        multi_anchors = []
        for i in range(len(ranges)):
            anchors = self.get_anchors(feature_map_size=feature_map_size,
                                       anchor_range=ranges[i],
                                       anchor_size=sizes[i],
                                       rotations=rotations)
            multi_anchors.append(anchors[:, :, None, :, :])
        multi_anchors = torch.cat(multi_anchors, dim=2)

        return multi_anchors

    @staticmethod
    def GPAdjuster(anchors_config, bbox_cls_pred, batch_size, gt_bboxes, gt_labels, det_num_classes,
                   bbox_class_pred, bbox_pred, bbox_dir_class_pred, device):
        batched_anchors, assigners = Anchors.anchors_generation(anchors_config, bbox_cls_pred, batch_size)
        anchor_target_dict = anchor_decoder(device).anchor_target(batched_anchors=batched_anchors,
                                                                    batched_gt_bboxes=gt_bboxes,
                                                                    batched_gt_labels=gt_labels,
                                                                    assigners=assigners,
                                                                    nclasses=det_num_classes)

        bbox_cls_pred = bbox_class_pred.permute(0, 2, 3, 1).reshape(-1, det_num_classes)
        bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(-1, 7)
        bbox_dir_cls_pred = bbox_dir_class_pred.permute(0, 2, 3, 1).reshape(-1, 2)

        batched_bbox_labels = anchor_target_dict['batched_labels'].reshape(-1)
        batched_label_weights = anchor_target_dict['batched_label_weights'].reshape(-1)
        batched_bbox_reg = anchor_target_dict['batched_bbox_reg'].reshape(-1, 7)
        batched_dir_labels = anchor_target_dict['batched_dir_labels'].reshape(-1)

        pos_idx = (batched_bbox_labels >= 0) & (batched_bbox_labels < det_num_classes)
        bbox_pred = bbox_pred[pos_idx]
        batched_bbox_reg = batched_bbox_reg[pos_idx].to(device)

        bbox_pred[:, -1] = torch.sin(bbox_pred[:, -1].clone()) * torch.cos(batched_bbox_reg[:, -1].clone())
        batched_bbox_reg[:, -1] = torch.cos(bbox_pred[:, -1].clone()) * torch.sin(batched_bbox_reg[:, -1].clone())
        bbox_dir_cls_pred = bbox_dir_cls_pred[pos_idx]
        batched_dir_labels = batched_dir_labels[pos_idx].to(device)

        num_cls_pos = (batched_bbox_labels < det_num_classes).sum().to(device)

        bbox_cls_pred = bbox_cls_pred[batched_label_weights > 0]
        batched_bbox_labels[batched_bbox_labels < 0] = det_num_classes
        batched_bbox_labels = batched_bbox_labels[batched_label_weights > 0].to(device)

        return bbox_cls_pred, bbox_pred, bbox_dir_cls_pred, batched_bbox_labels, num_cls_pos, batched_bbox_reg, batched_dir_labels