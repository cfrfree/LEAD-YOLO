python inference.py \
	--weights ./runs/train/test_train/weights/best.pt \
	--source ../dataset/dataset_yolo/train.txt \
	--class-map ./scripts/class_mapping.json \
	--data ./data/wb.yaml \
	