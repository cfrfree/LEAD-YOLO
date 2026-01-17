import os
import cv2
import numpy as np
import random
import json
import xml.etree.ElementTree as ET
from osgeo import gdal, osr
from tqdm import tqdm
from collections import Counter
import glob

# ================= 配置区域 =================

# 【重要】自动设置 PROJ 路径，防止坐标转换报错
os.environ['PROJ_LIB'] = '/opt/conda/share/proj'

# 1. 路径配置
DATA_ROOT = r"/workspace/dataset/dataset_raw"
JSON_MAPPING_PATH = "class_mapping.json"
OUTPUT_ROOT = r"/workspace/dataset/dataset_yolo"

# 2. 划分配置
TRAIN_RATIO = 1

# 3. 核心参数
CROP_SIZE = 1024
STRIDE = 1024
K = 10
NEG_SAMPLE_RATIO = K / 100.0

# 4. 功能开关
DO_STATISTICS = True
DO_VISUALIZATION = True
NUM_VIS_SAMPLES = 20

random.seed(42)

# ================= 核心工具函数 =================

def load_class_mapping():
    if not os.path.exists(JSON_MAPPING_PATH):
        print(f"警告: 找不到 {JSON_MAPPING_PATH}, 将尝试使用默认类别。")
        return {"ship": 0} 
    with open(JSON_MAPPING_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def get_all_pairs(root_dir):
    all_pairs = []
    extensions = ['*.tif', '*.tiff', '*.TIF', '*.TIFF']
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    
    for img_path in image_files:
        file_prefix = os.path.splitext(img_path)[0]
        vif_path = file_prefix + ".vif"
        if os.path.exists(vif_path):
            all_pairs.append(img_path)
        else:
            print(f"跳过: {img_path} (未找到对应的 .vif 标注文件)")
    
    all_pairs = list(set(all_pairs))
    print(f"找到有效匹配对: {len(all_pairs)} 组")
    return all_pairs

def split_tasks(all_pairs, ratio):
    random.shuffle(all_pairs)
    split_idx = int(len(all_pairs) * ratio)
    train_list = all_pairs[:split_idx]
    test_list = all_pairs[split_idx:]
    tasks = {p: "train" for p in train_list}
    for p in test_list: tasks[p] = "test"
    print(f"划分结果: 训练集 {len(train_list)} 张大图, 测试集 {len(test_list)} 张大图")
    return tasks

def get_pixel_coords(lon, lat, geo_transform, coord_trans):
    point_proj = coord_trans.TransformPoint(float(lon), float(lat), 0.0)
    origin_x, pixel_w, _, origin_y, _, pixel_h = geo_transform
    col = (point_proj[0] - origin_x) / pixel_w
    row = (point_proj[1] - origin_y) / pixel_h
    return float(col), float(row)

def parse_vif_geo(vif_path, geo_transform, projection_wkt, class_map):
    objects = []
    src_srs = osr.SpatialReference()
    src_srs.ImportFromEPSG(4326)
    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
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
            objects.append({
                "class_id": class_map[name], 
                "bbox": [min(pxs), min(pys), max(pxs), max(pys)]
            })
    except Exception as e:
        print(f"解析 VIF 报错 {vif_path}: {e}")
    return objects

def draw_yolo_labels(image, yolo_lines):
    h, w = image.shape[:2]
    vis_img = image.copy()
    for line in yolo_lines:
        cls_id, xc, yc, wc, hc = map(float, line.split())
        x1 = int((xc - wc / 2) * w)
        y1 = int((yc - hc / 2) * h)
        x2 = int((xc + wc / 2) * w)
        y2 = int((yc + hc / 2) * h)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_text = str(int(cls_id))
        cv2.putText(vis_img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return vis_img

# ================= 主程序 =================

def process_sar_data():
    gdal.UseExceptions()
    class_map = load_class_mapping()
    tasks = get_all_pairs(DATA_ROOT)
    split_info = split_tasks(tasks, TRAIN_RATIO)

    stats = {"train": Counter(), "test": Counter()}
    vis_counts = {"train": 0, "test": 0}
    
    # 【新增】用于记录原始大图路径
    original_path_records = {"train": [], "test": []}

    for s in ["train", "test"]:
        os.makedirs(os.path.join(OUTPUT_ROOT, "images", s), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_ROOT, "labels", s), exist_ok=True)
    if DO_VISUALIZATION:
        os.makedirs(os.path.join(OUTPUT_ROOT, "visualizations"), exist_ok=True)

    for img_path, target_split in tqdm(split_info.items(), desc="Processing"):
        # 【核心修改】记录原始大图的绝对路径
        original_path_records[target_split].append(os.path.abspath(img_path))
        
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        vif_path = os.path.splitext(img_path)[0] + ".vif"

        ds = gdal.Open(img_path)
        if ds is None: continue
        gt, proj = ds.GetGeoTransform(), ds.GetProjection()
        width, height = ds.RasterXSize, ds.RasterYSize
        global_objs = parse_vif_geo(vif_path, gt, proj, class_map)

        for y in range(0, height - CROP_SIZE + 1, STRIDE):
            for x in range(0, width - CROP_SIZE + 1, STRIDE):
                patch = ds.ReadAsArray(x, y, CROP_SIZE, CROP_SIZE)
                if patch is None: continue
                if len(patch.shape) == 3:
                    patch = patch.transpose(1, 2, 0)

                # 局部量化
                low, high = np.nanpercentile(patch, 2), np.nanpercentile(patch, 98)
                patch_8bit = (((np.clip(patch, low, high) - low) / (high - low + 1e-6)) * 255).astype(np.uint8)
                img_final = cv2.cvtColor(patch_8bit, cv2.COLOR_GRAY2BGR) if len(patch_8bit.shape) == 2 else patch_8bit[:, :, :3]

                patch_rect = [x, y, x + CROP_SIZE, y + CROP_SIZE]
                yolo_lines = []
                for obj in global_objs:
                    b = obj["bbox"]
                    inter = max(0, min(b[2], patch_rect[2]) - max(b[0], patch_rect[0])) * \
                            max(0, min(b[3], patch_rect[3]) - max(b[1], patch_rect[1]))
                    
                    if inter / ((b[2] - b[0]) * (b[3] - b[1]) + 1e-6) > 0.5:
                        lx_min, lx_max = max(0, b[0] - x), min(CROP_SIZE, b[2] - x)
                        ly_min, ly_max = max(0, b[1] - y), min(CROP_SIZE, b[3] - y)
                        xc, yc = (lx_min + lx_max) / 2 / CROP_SIZE, (ly_min + ly_max) / 2 / CROP_SIZE
                        wc, hc = (lx_max - lx_min) / CROP_SIZE, (ly_max - ly_min) / CROP_SIZE
                        yolo_lines.append(f"{obj['class_id']} {xc:.6f} {yc:.6f} {wc:.6f} {hc:.6f}")
                        if DO_STATISTICS:
                            stats[target_split][obj["class_id"]] += 1

                is_neg = len(yolo_lines) == 0
                if not is_neg or random.random() < NEG_SAMPLE_RATIO:
                    out_name = f"{base_name}_{x}_{y}"
                    img_save_path = os.path.join(OUTPUT_ROOT, "images", target_split, f"{out_name}.png")
                    
                    cv2.imwrite(img_save_path, img_final)
                    with open(os.path.join(OUTPUT_ROOT, "labels", target_split, f"{out_name}.txt"), "w") as f:
                        f.write("\n".join(yolo_lines))

                    if DO_VISUALIZATION and not is_neg and vis_counts[target_split] < NUM_VIS_SAMPLES:
                        vis_img = draw_yolo_labels(img_final, yolo_lines)
                        cv2.imwrite(os.path.join(OUTPUT_ROOT, "visualizations", f"vis_{target_split}_{out_name}.jpg"), vis_img)
                        vis_counts[target_split] += 1
        ds = None

    # 【新增】将原始 TIF 路径写入 TXT 文件
    print("\n正在生成原始大图路径索引文件...")
    for split in ["train", "test"]:
        txt_out_path = os.path.join(OUTPUT_ROOT, f"{split}.txt")
        with open(txt_out_path, "w") as f:
            f.write("\n".join(original_path_records[split]))
        print(f"✅ {split.upper()} 原始路径已保存至: {txt_out_path}")

    if DO_STATISTICS:
        print("\n" + "=" * 25 + " Dataset Statistics (Mapped IDs) " + "=" * 25)
        for split in ["train", "test"]:
            print(f"[{split.upper()}] split:")
            print(f"  - 原始大图总数: {len(original_path_records[split])}")
            total_objs = sum(stats[split].values())
            for cid in sorted(stats[split].keys()):
                print(f"    - Class ID {cid}: {stats[split][cid]} boxes")
            print(f"  - 切图后总框数: {total_objs}\n")

if __name__ == "__main__":
    process_sar_data()