import torch.nn as nn
import torch
import numpy as np
from utils.WhiteRabbi import multi_apply, draw_heatmap_gaussian, gaussian_radius

class centerhead(nn.Module):
    def __init__(self, in_channels, out_channels,
                 task=[['person'], ['flag', 'hat']],
                 contain={"heatmap": 1, "center": 2, "offset": 2}):
        super(centerhead, self).__init__()
        self.contain = contain
        self.shared_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True))

        self.predictions = nn.ModuleDict()
        for idx, i in enumerate(task):
            self.contain.update({"heatmap": len(i)})
            task_name = f"{idx}"
            prediction = nn.ModuleDict()

            for j, key in enumerate(self.contain.keys()):
                prediction[key] = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(out_channels, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
                    nn.ReLU(),
                    nn.Conv2d(out_channels, list(self.contain.values())[j], kernel_size=1, stride=1)
                )
            self.predictions[task_name] = prediction

    def forward(self, x):
        feature = self.shared_conv(x)
        result = []
        for task_name, task_layer in self.predictions.items():
            sub_result = {}
            for key, sub_layer in task_layer.items():
                sub_result[key] = sub_layer(feature)
            result.append(sub_result)
        return result

class Labelassigner():
    def get_targets_single(self, gt, info, class_names=[['person', 'flag', 'hat']]):
        input_size, down_ratio, num_classes, max_objs = 512, 4, 3, 256
        real_w, real_h = info[0], info[1]

        # get the absolute ratio
        w_ratio = input_size / real_w / down_ratio
        h_ratio = input_size / real_h / down_ratio
        heatmap_size = input_size // down_ratio

        draw_gaussian = draw_heatmap_gaussian

        new_gt = torch.tensor(gt)
        gt_labels = new_gt[:, -1].long()
        gt_boxs = new_gt[:, :-1]

        task_masks = []
        flag = 0
        for class_name in class_names:
            task_masks.append([torch.where(gt_labels == class_name.index(i) + flag) for i in class_name])
            flag += len(class_name)

        task_gt = []
        flag2 = 0
        for idx, mask in enumerate(task_masks):
            task_box = []
            task_class = []
            for m in mask:
                task_box.append(gt_boxs[m])
                # 0 is background for each task, so we need to add 1 here.
                task_class.append(gt_labels[m] + 1 - flag2)
            bbox = torch.cat(task_box, axis=0)
            label = torch.cat(task_class)
            task_gt.append(torch.cat((bbox, label.unsqueeze(1)), dim=1))
            flag2 += len(mask)

        hms, whs, regs, inds, reg_masks = [], [], [], [], []
        for i in range(len(class_names)):
            hm = np.zeros((len(class_names[i]), heatmap_size, heatmap_size), dtype=np.float32)
            wh = np.zeros((max_objs, 2), dtype=np.float32)
            reg = np.zeros((max_objs, 2), dtype=np.float32)
            ind = np.zeros((max_objs), dtype=np.int)
            reg_mask = np.zeros((max_objs), dtype=np.uint8)

            for k, gt in enumerate(task_gt[i]):
                cls = gt[-1].long() - 1
                bbox = gt[:-1]

                # original bbox size -> heatmap bbox size
                bbox = bbox[0] * w_ratio, bbox[1] * h_ratio, bbox[2] * w_ratio, bbox[3] * h_ratio
                width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                # center point(x,y)
                center = np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], dtype=np.float32)
                center_int = center.astype(np.int)
                reg[i] = center - center_int
                wh[i] = 1. * width, 1. * height
                reg_mask[i] = 1
                ind[i] = center_int[1] * heatmap_size + center_int[0]
                radius = gaussian_radius((height, width), min_overlap=0.7)
                # 半径保证为整数
                radius = max(0, int(radius))
                draw_gaussian(hm[cls], center_int, radius)

            hms.append(torch.tensor(hm))
            whs.append(torch.tensor(wh))
            regs.append(torch.tensor(reg))
            inds.append(torch.tensor(ind))
            reg_masks.append(torch.tensor(reg_mask))

        return hms, whs, regs, inds, reg_masks
    def get_targets(self, gt, info):
        heatmaps, anno_boxes, offsets, inds, masks = multi_apply(
            self.get_targets_single, gt, info)

        # Transpose heatmaps
        heatmaps = list(map(list, zip(*heatmaps)))
        heatmaps = [torch.stack(hms_) for hms_ in heatmaps]
        # Transpose anno_boxes
        anno_boxes = list(map(list, zip(*anno_boxes)))
        anno_boxes = [torch.stack(anno_boxes_) for anno_boxes_ in anno_boxes]
        # Transpose offsets
        offsets = list(map(list, zip(*offsets)))
        offsets = [torch.stack(offsets_) for offsets_ in offsets]
        # Transpose inds and masks
        inds = list(map(list, zip(*inds)))
        inds = [torch.stack(inds_) for inds_ in inds]
        masks = list(map(list, zip(*masks)))
        masks = [torch.stack(masks_) for masks_ in masks]

        return heatmaps, anno_boxes, offsets, inds, masks