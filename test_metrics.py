import os

def interactive_confusion_matrix():
    print("=" * 60)
    print("      深度学习指标手动交互推演沙盒 (Accuracy / Precision / Recall)")
    print("=" * 60)
    
    try:
        # 1. 引导用户手动输入四个核心要素
        print("\n[请根据你的假设，输入以下 4 个核心计数]：")
        tp = int(input("1. 输入 TP (真正例：真猫且AI猜是猫的个数): "))
        fp = int(input("2. 输入 FP (伪正例：真狗但AI冤枉成猫的个数): "))
        fn = int(input("3. 输入 FN (伪负例：真猫但AI漏掉成狗的个数): "))
        tn = int(input("4. 输入 TN (真负例：真狗且AI猜是狗的个数): "))
    except ValueError:
        print("\n❌ 别闹，请输入整数数字！")
        return

    total = tp + fp + fn + tn
    if total == 0:
        print("❌ 总样本数不能为 0")
        return

    # 2. 实时在终端绘制视觉混淆矩阵
    print("\n" + "-" * 45)
    print("         【 实时生成的混淆矩阵面板 】")
    print("-" * 45)
    print(f"               真实是猫(1)      真实是狗(0)")
    print(f"预测是猫(1)     TP = {tp:<6}       FP = {fp:<6}  --> AI一共猜了 {tp+fp} 只猫")
    print(f"预测是狗(0)     FN = {fn:<6}       TN = {tn:<6}  --> AI一共猜了 {fn+tn} 只狗")
    print("-" * 45)
    print(f"实际总数       猫 = {tp+fn:<6}       狗 = {fp+tn:<6}  --> 全局总样本: {total}")
    print("-" * 45)

    # 3. 动态计算并展示数学推演路径
    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

    print("\n【 核心指标公式与手动步骤拆解 】：")
    print("." * 55)
    print(f"▶ 准确率 Accuracy  (所有猜对的占总数的比例):")
    print(f"  公式: (TP + TN) / Total")
    print(f"  算式: ({tp} + {tn}) / {total}")
    print(f"  结果: {acc:.4f} ({acc*100:.1f}%)")
    print("." * 55)
    print(f"▶ 精确率 Precision (在所有被AI判定为猫的样本里，有多少是真的猫):")
    print(f"  公式: TP / (TP + FP)  <-- 注意看矩阵横向第一行！")
    print(f"  算式: {tp} / ({tp} + {fp})")
    print(f"  结果: {prec:.4f} ({prec*100:.1f}%)")
    print("." * 55)
    print(f"▶ 召回率 Recall    (在全天下所有真正的真猫里，AI成功捞回来了多少):")
    print(f"  公式: TP / (TP + FN)  <-- 注意看矩阵纵向第一列！")
    print(f"  算式: {tp} / ({tp} + {fn})")
    print(f"  结果: {rec:.4f} ({rec*100:.1f}%)")
    print("." * 55)
    print(f"▶ 综合 F1-Score   (平衡精确率和召回率的综合实力):")
    print(f"  算式: 2 * (P * R) / (P + R)")
    print(f"  结果: {f1:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    interactive_confusion_matrix()