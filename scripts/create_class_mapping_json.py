import os
import glob
import json
import xml.etree.ElementTree as ET
from tqdm import tqdm

def scan_vif_classes(input_folder, output_json):
    all_classes = set()
    vif_files = glob.glob(os.path.join(input_folder, "**", "*.vif"), recursive=True)
    
    print(f"正在扫描目录: {input_folder}，共找到 {len(vif_files)} 个 VIF 文件...")
    
    for vif_path in tqdm(vif_files):
        try:
            tree = ET.parse(vif_path)
            root = tree.getroot()
            # 查找所有 VectorItem 节点并提取 name
            for child in root.findall(".//Child[@typename='VectorItem']"):
                name = child.get("name")
                if name:
                    all_classes.add(name)
        except Exception as e:
            print(f"解析失败 {vif_path}: {e}")

    # 将集合转为字典，初始 ID 全部设为 0
    # 你可以在生成后手动修改 JSON 里的 0 为 1, 2, 3...
    class_map = {cls_name: 0 for cls_name in sorted(list(all_classes))}
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(class_map, f, ensure_ascii=False, indent=4)
    
    print(f"\n扫描完成！共发现 {len(all_classes)} 个类别。")
    print(f"映射文件已保存至: {output_json}")
    print("提示：请在运行切分脚本前，手动打开该 JSON 修改各类别对应的 ID。")

if __name__ == "__main__":
    # 配置你的输入路径
    SAR_DIR = r"/workspace/dataset/dataset_raw"
    JSON_SAVE_PATH = "class_mapping.json"
    scan_vif_classes(SAR_DIR, JSON_SAVE_PATH)