from ultralytics import YOLO
import shutil
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ============================================================
#                    【自定义参数区域】
#                    修改以下参数来配置训练
# ============================================================

# ----- 数据集配置 -----
# 分割数据集的 yaml 需要包含 path, train, val, test 和 nc, names
# 如果是实例分割，需要有 segments: True 配置
DATA_YAML = "/home/lxw/yolov11/dataset_seg/dataset.yaml"

# ----- 模型配置 -----
# YOLO26 分割预训练权重，可选：yolo26n-seg.pt, yolo26s-seg.pt, yolo26m-seg.pt 等
MODEL_WEIGHTS = "yolo26m-seg.pt"

# ----- 训练参数 -----
EPOCHS = 200
BATCH_SIZE = 4
IMG_SIZE = 640
DEVICE = "0"
WORKERS = 4

# ----- 优化器配置 -----
OPTIMIZER = "SGD"
CLOSE_MOSAIC = 10

# ----- 保存配置 -----
PROJECT = "runs/segment"
NAME = "yolo26m_seg_eel_200"

# ----- 其他配置 -----
PATIENCE = 50
AMP = True
RESUME = False

# ============================================================
#                    【训练代码区域】
# ============================================================

def show_results(results_dir):
    """训练完成后显示 results.png"""
    results_path = os.path.join(results_dir, "results.png")

    if os.path.exists(results_path):
        print(f"\n{'='*60}")
        print(f"📊 训练结果图表路径: {results_path}")
        print(f"{'='*60}")

        try:
            img = plt.imread(results_path)
            fig, ax = plt.subplots(1, 1, figsize=(14, 10))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title('Training Results - YOLO26 Segmentation', fontsize=14, fontweight='bold')
            plt.tight_layout()

            save_display_path = os.path.join(results_dir, "results_display.png")
            plt.savefig(save_display_path, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"✅ 结果图表已生成: {save_display_path}")
            print(f"   请打开查看训练效果!")
        except Exception as e:
            print(f"⚠️  显示结果图表时出错: {e}")
    else:
        print(f"⚠️  未找到 results.png，路径: {results_path}")

def print_training_summary(save_dir, best_path, last_path):
    """打印训练摘要"""
    print("\n" + "=" * 60)
    print("🎉 分割训练完成！")
    print("=" * 60)

    print(f"\n📁 模型保存目录: {save_dir}")

    if os.path.exists(best_path):
        size = os.path.getsize(best_path) / (1024 * 1024)
        print(f"   ✅ 最佳模型: best.pt ({size:.2f} MB)")

    if os.path.exists(last_path):
        size = os.path.getsize(last_path) / (1024 * 1024)
        print(f"   ✅ 最后模型: last.pt ({size:.2f} MB)")

    print(f"\n📊 训练结果图表:")
    results_png = os.path.join(save_dir, "results.png")
    if os.path.exists(results_png):
        print(f"   {results_png}")

    print(f"\n💡 使用方法 (分割预测):")
    print(f"   from ultralytics import YOLO")
    print(f"   model = YOLO('{best_path}')")
    print(f"   results = model.predict('your_image.jpg', task='segment')")
    print(f"\n   # 获取分割掩码")
    print(f"   results[0].plot()  # 包含分割结果的图像")
    print("=" * 60)

def main():
    print("=" * 60)
    print("🚀 开始训练 YOLO26 分割模型")
    print("=" * 60)
    print(f"📋 配置信息:")
    print(f"   - 数据集: {DATA_YAML}")
    print(f"   - 预训练权重: {MODEL_WEIGHTS}")
    print(f"   - 训练轮次: {EPOCHS}")
    print(f"   - 批次大小: {BATCH_SIZE}")
    print(f"   - 图片尺寸: {IMG_SIZE}")
    print(f"   - 设备: GPU {DEVICE}")
    print(f"   - 优化器: {OPTIMIZER}")
    print(f"   - 早停耐心: {PATIENCE}")
    print("=" * 60 + "\n")

    model = YOLO(MODEL_WEIGHTS)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        device=DEVICE,
        workers=WORKERS,
        optimizer=OPTIMIZER,
        close_mosaic=CLOSE_MOSAIC,
        patience=PATIENCE,
        project=PROJECT,
        name=NAME,
        resume=RESUME,
        amp=AMP,
        save=True,
        val=True,
        verbose=True,
        task='segment',
    )

    save_dir = os.path.join(PROJECT, NAME)
    weights_dir = os.path.join(save_dir, "weights")
    best_path = os.path.join(weights_dir, "best.pt")
    last_path = os.path.join(weights_dir, "last.pt")

    print_training_summary(save_dir, best_path, last_path)

    show_results(save_dir)

    return results

if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')
    main()
