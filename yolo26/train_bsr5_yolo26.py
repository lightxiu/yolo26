#!/usr/bin/env python3
"""
BSR5-YOLO26 混合模型训练脚本
融合 BSR5-DETR 的 LCPP、LCVIT、AIFI 模块与 YOLO26 架构

使用方法:
    python train_bsr5_yolo26.py  # 检测任务
    python train_bsr5_yolo26.py --seg  # 分割任务
"""

import argparse
import torch
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description='BSR5-YOLO26 混合模型训练')
    parser.add_argument('--model', type=str, default='cfg/models/26/bsr5-yolo26.yaml',
                        help='模型配置文件路径')
    parser.add_argument('--data', type=str, default='dataset_Anomaly/dataset.yaml',
                        help='数据集配置文件路径')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=4,
                        help='批处理大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像大小')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备 (0=cuda:0, cpu=cpu)')
    parser.add_argument('--name', type=str, default='bsr5-yolo26',
                        help='实验名称')
    parser.add_argument('--seg', action='store_true',
                        help='使用分割模型')
    parser.add_argument('--pretrained', type=str, default='yolo26n.pt',
                        help='预训练权重路径')
    return parser.parse_args()

def main():
    args = parse_args()

    model_path = 'cfg/models/26/bsr5-yolo26-seg.yaml' if args.seg else 'cfg/models/26/bsr5-yolo26.yaml'
    task = 'segment' if args.seg else 'detect'

    print(f"=" * 60)
    print(f"BSR5-YOLO26 混合模型训练")
    print(f"=" * 60)
    print(f"任务类型: {task}")
    print(f"模型配置: {model_path}")
    print(f"数据集: {args.data}")
    print(f"训练轮数: {args.epochs}")
    print(f"批处理大小: {args.batch}")
    print(f"图像大小: {args.imgsz}")
    print(f"训练设备: {args.device}")
    print(f"实验名称: {args.name}")
    print(f"=" * 60)

    try:
        model = YOLO(model_path)

        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            name=args.name,
            pretrained=args.pretrained,
            workers=8,
            patience=50,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            warmup_epochs=3,
            close_mosaic=10,
            amp=True,
            cache=True,
            verbose=True
        )

        print(f"\n{'=' * 60}")
        print(f"✅ 训练完成!")
        print(f"模型保存目录: {results.save_dir}")
        print(f"最优权重: {results.save_dir}/weights/best.pt")
        print(f"最后权重: {results.save_dir}/weights/last.pt")
        print(f"{'=' * 60}")

    except Exception as e:
        print(f"❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
