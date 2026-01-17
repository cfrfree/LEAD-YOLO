import argparse
import os
import sys
import json
import csv
import torch
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
from osgeo import gdal, osr
from tqdm import tqdm

# 强制设置 PROJ 库路径，防止地理坐标转换失败
os.environ['PROJ_LIB'] = '/opt/conda/share/proj'

# 将 YOLOv5 根目录添加到系统路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

from models.common import DetectMultiBackend
from utils.general import (LOGGER, check_img_size, non_max_suppression, scale_boxes, box_iou, colorstr)
from utils.torch_utils import select_device, smart_inference_mode

# ================= 1. 核心地理与坐标工具 =================

def get_pixel_coords(lon, lat, geo_transform, coord_trans):
    """将地理经纬度转换为大图层级的像素坐标"""
    # 强制使用原生 float 防止 numpy 2.0 兼容性问题
    point_proj = coord_trans.TransformPoint(float(lon), float(lat), 0.0)
    origin_x, pixel_w, _, origin_y, _, pixel_h = geo_transform
    col = (point_proj[0] - origin_x) / pixel_w
    row = (point_proj[1] - origin_y) / pixel_h
    return float(col), float(row)

def parse_vif_gt(vif_path, geo_transform, projection_wkt, class_map):
    """解析VIF标注，返回基于原始大图像素坐标的GT框列表"""
    gt_boxes = []
    # 设置地理坐标系
    src_srs = osr.SpatialReference()
    src_srs.ImportFromEPSG(4326)
    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER) # 锁定 lon,lat 顺序
    
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromWkt(projection_wkt)
    dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    
    coord_trans = osr.CoordinateTransformation(src_srs, dst_srs)

    try:
        tree = ET.parse(vif_path)
        root = tree.getroot()
        for child in root.findall(".//Child[@typename='VectorItem']"):
            name = child.get("name")
            if name not in class_map: continue
            geo_points = child.findall(".//GeoShape/GeoShapePoint")
            if not geo_points: continue
            
            pxs, pys = [], []
            for p in geo_points:
                px, py = get_pixel_coords(p.get("x"), p.get("y"), geo_transform, coord_trans)
                pxs.append(px)
                pys.append(py)
            
            gt_boxes.append({
                "class_id": class_map[name],
                "bbox": [min(pxs), min(pys), max(pxs), max(pys)] # [x1, y1, x2, y2]
            })
    except Exception as e:
        LOGGER.error(f"解析标注失败 {vif_path}: {e}")
    return gt_boxes

# ================= 2. 目标匹配与指标计算工具 =================

def match_predictions(pred_boxes, gt_boxes, iou_threshold=0.3):
    """
    匹配当前切片的预测结果和真实标签。
    pred_boxes: tensor(N, 6) -> [x1, y1, x2, y2, conf, cls]
    gt_boxes: list of dict -> [{"class_id": 0, "bbox": [x1, y1, x2, y2]}, ...]
    """
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0

    p_boxes = pred_boxes[:, :4]
    p_cls = pred_boxes[:, 5]
    g_boxes = torch.tensor([b['bbox'] for b in gt_boxes])
    g_cls = torch.tensor([b['class_id'] for b in gt_boxes])

    # 计算 IoU 矩阵
    ious = box_iou(p_boxes, g_boxes)
    
    tp, fp = 0, 0
    matched_gt = set()
    
    # 对预测框按置信度从高到低排序已经由 NMS 完成
    for i in range(len(p_boxes)):
        best_iou = 0
        best_gt_idx = -1
        
        for j in range(len(g_boxes)):
            if j in matched_gt: continue
            if p_cls[i] != g_cls[j]: continue
            
            iou = ious[i, j]
            if iou > iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = j
        
        if best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1
            
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn

# ================= 3. 主评估流程 =================

@smart_inference_mode()
def run_eval(opt):
    # 参数解包
    weights, source_list, class_map_path, imgsz, conf_thres, iou_thres, device, half, out_csv = \
        opt.weights, opt.source, opt.class_map, opt.imgsz, opt.conf_thres, opt.iou_thres, \
        select_device(opt.device), opt.half, opt.out_csv

    # 加载类别映射
    with open(class_map_path, 'r', encoding='utf-8') as f:
        class_map = json.load(f)
    inv_class_map = {v: k for k, v in class_map.items()}

    # 初始化全局统计
    # stats = {class_id: {"tp": 0, "fp": 0, "gt_total": 0}}
    global_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "gt_total": 0})
    
    # 加载模型
    model = DetectMultiBackend(weights, device=device, dnn=False, data=opt.data, fp16=half)
    stride, pt = model.stride, model.pt
    imgsz = check_img_size(imgsz, s=stride)

    # 读取待测大图路径
    with open(source_list, 'r', encoding='utf-8') as f:
        img_paths = [line.strip() for line in f if line.strip()]

    LOGGER.info(f"开始大图层级推理评估，共 {len(img_paths)} 张影像...")

    # 遍历每一张大图
    for img_path in img_paths:
        vif_path = os.path.splitext(img_path)[0] + ".vif"
        if not os.path.exists(vif_path):
            LOGGER.warning(f"跳过: {img_path} (未找到对应.vif文件)")
            continue

        # 使用 GDAL 打开原始大图
        ds = gdal.Open(img_path)
        if ds is None: continue
        gt_trans = ds.GetGeoTransform()
        projection = ds.GetProjection()
        width, height = ds.RasterXSize, ds.RasterYSize
        
        # 1. 解析该图层级的真实标签
        all_gt_in_image = parse_vif_gt(vif_path, gt_trans, projection, class_map)
        
        # 记录每类的GT总数
        for obj in all_gt_in_image:
            global_stats[obj['class_id']]["gt_total"] += 1

        # 2. 滑动窗口切片处理 (1024x1024)
        crop_size = 1024
        stride_size = 1024 # 设置为无重叠。若设为有重叠需添加跨切片去重逻辑。

        pbar = tqdm(total=((width//stride_size)*(height//stride_size)), desc=f"Scanning {os.path.basename(img_path)}")
        
        for y in range(0, height - crop_size + 1, stride_size):
            for x in range(0, width - crop_size + 1, stride_size):
                pbar.update(1)
                
                # 读取切片
                patch = ds.ReadAsArray(x, y, crop_size, crop_size)
                if patch is None: continue
                if len(patch.shape) == 3: patch = patch.transpose(1, 2, 0)
                
                # SAR 图像预处理: 2%-98% 线性拉伸并转 8-bit
                low, high = np.nanpercentile(patch, 2), np.nanpercentile(patch, 98)
                patch_norm = (((np.clip(patch, low, high) - low) / (high - low + 1e-6)) * 255).astype(np.uint8)
                img0 = cv2.cvtColor(patch_norm, cv2.COLOR_GRAY2BGR) if len(patch_norm.shape) == 2 else patch_norm[:, :, :3]
                
                # YOLO 格式转换
                im = torch.from_numpy(img0.transpose(2, 0, 1)).to(device)
                im = im.half() if half else im.float()
                im /= 255
                if len(im.shape) == 3: im = im[None]

                # 推理与 NMS
                pred = model(im, augment=False)
                pred = non_max_suppression(pred, conf_thres, iou_thres, max_det=1000)

                # 3. 在当前切片区域内匹配目标
                # 寻找中心落在当前切片内的GT
                local_gt = []
                for obj in all_gt_in_image:
                    b = obj['bbox']
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    if x <= cx < x + crop_size and y <= cy < y + crop_size:
                        # 转换到切片局部坐标
                        local_gt.append({
                            "class_id": obj['class_id'],
                            "bbox": [b[0]-x, b[1]-y, b[2]-x, b[3]-y]
                        })

                # 计算切片级指标
                for i, det in enumerate(pred):
                    if len(det):
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], img0.shape).round()
                        
                        # 按类别分别统计
                        for cid in inv_class_map.keys():
                            c_local_gt = [g for g in local_gt if g['class_id'] == cid]
                            c_det = det[det[:, 5] == cid]
                            
                            tp, fp, _ = match_predictions(c_det.cpu(), c_local_gt, iou_threshold=opt.match_iou)
                            global_stats[cid]["tp"] += tp
                            global_stats[cid]["fp"] += fp
        pbar.close()
        ds = None

    # ================= 4. 指标统计与 CSV 导出 =================
    
    csv_rows = []
    total_tp, total_fp, total_gt = 0, 0, 0
    header = ['Class_Name', 'Class_ID', 'TP', 'FP', 'GT_Total', 'Detection_Rate(Recall)', 'False_Alarm_Rate']
    
    print("\n" + "="*70)
    print(f"{'Class':<15} | {'TP':<6} | {'FP':<6} | {'GT':<6} | {'DR(Recall)':<12} | {'FAR':<12}")
    print("-"*70)

    for cid in sorted(inv_class_map.keys()):
        name = inv_class_map[cid]
        data = global_stats[cid]
        
        # DR = TP / Total GT (漏警的补集)
        dr = data['tp'] / (data['gt_total'] + 1e-6)
        # FAR = FP / (TP + FP) (虚警比例)
        far = data['fp'] / (data['tp'] + data['fp'] + 1e-6)
        
        print(f"{name:<15} | {data['tp']:<6} | {data['fp']:<6} | {data['gt_total']:<6} | {dr:>11.2%} | {far:>11.2%}")
        
        csv_rows.append([name, cid, data['tp'], data['fp'], data['gt_total'], f"{dr:.4f}", f"{far:.4f}"])
        total_tp += data['tp']
        total_fp += data['fp']
        total_gt += data['gt_total']

    # 计算整体指标 (OVERALL)
    overall_dr = total_tp / (total_gt + 1e-6)
    overall_far = total_fp / (total_tp + total_fp + 1e-6)
    
    print("-"*70)
    print(f"{'OVERALL':<15} | {total_tp:<6} | {total_fp:<6} | {total_gt:<6} | {overall_dr:>11.2%} | {overall_far:>11.2%}")
    print("="*70 + "\n")

    csv_rows.append(['OVERALL', '-', total_tp, total_fp, total_gt, f"{overall_dr:.4f}", f"{overall_far:.4f}"])

    # 写入 CSV
    with open(out_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)
    
    LOGGER.info(f"统计结果已保存至: {colorstr('bold', out_csv)}")

def parse_opt():
    parser = argparse.ArgumentParser()
    # 基础配置
    parser.add_argument('--weights', type=str, default='best.pt', help='训练好的模型权重路径')
    parser.add_argument('--source', type=str, default='test_tifs.txt', help='包含待测tif路径的txt文件')
    parser.add_argument('--class-map', type=str, default='class_mapping.json', help='类别映射JSON文件')
    parser.add_argument('--data', type=str, default='data/coco128.yaml', help='YOLO 数据集配置文件')
    
    # 推理设置
    parser.add_argument('--imgsz', '--img', nargs='+', type=int, default=[1024, 1024], help='推理尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU 阈值')
    parser.add_argument('--match-iou', type=float, default=0.3, help='TP判定时的IoU阈值')
    
    # 硬件与输出
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--half', action='store_true', help='使用 FP16 半精度推理')
    parser.add_argument('--out-csv', type=str, default='eval_report.csv', help='CSV 报表输出路径')
    
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1 
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    run_eval(opt)