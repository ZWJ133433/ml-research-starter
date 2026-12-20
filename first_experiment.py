# -*- coding: utf-8 -*-
"""
从零手写一个 KNN 分类器，并用"控制变量法"观察参数 k 对准确率的影响。
不依赖 scikit-learn，只用 numpy 和 matplotlib，任何 Python 环境都能跑。
运行：python first_experiment.py
"""

import numpy as np                                        # 数值计算
import matplotlib                                         # 画图
matplotlib.use("Agg")                                     # 用不弹窗的后端，只保存图片文件
import matplotlib.pyplot as plt                           # 画图的接口


def make_data(n_per_class=100, seed=42):
    """造三类二维数据（模拟三个类别的样本），返回特征矩阵 X 和标签 y。
    三个类别的分布故意有重叠，这样参数 k 才会真的影响准确率。"""
    rng = np.random.default_rng(seed)                     # 固定随机种子：保证每次结果一样
    centers = [(2, 2), (5, 4), (3, 6)]                    # 三个类别各自的中心点（彼此靠近）
    X, y = [], []                                          # 分别存特征和标签
    for label, (cx, cy) in enumerate(centers):            # 逐类生成
        pts = rng.normal(loc=(cx, cy), scale=2.0, size=(n_per_class, 2))  # 围绕中心撒高斯点
        X.append(pts)                                      # 收集特征
        y += [label] * n_per_class                         # 收集标签
    return np.vstack(X), np.array(y)                       # 拼成矩阵、转成数组


def train_test_split(X, y, test_ratio=0.2, seed=42):
    """按比例随机切分训练集和测试集（打乱后再切）。"""
    rng = np.random.default_rng(seed)                      # 独立随机源，便于复现
    idx = rng.permutation(len(X))                          # 生成打乱的索引
    n_test = int(len(X) * test_ratio)                      # 测试集样本数
    test_idx, train_idx = idx[:n_test], idx[n_test:]        # 前一部分做测试，其余做训练
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def knn_predict(X_train, y_train, X_test, k=5):
    """手写 KNN：对每个测试样本，找最近的 k 个训练样本，多数投票决定类别。"""
    preds = []                                             # 存放预测结果
    for x in X_test:                                       # 逐个测试样本处理
        dist = np.sqrt(((X_train - x) ** 2).sum(axis=1))   # 到所有训练样本的欧氏距离
        nn_idx = np.argsort(dist)[:k]                      # 取距离最近的 k 个下标
        votes = y_train[nn_idx]                            # 取出这 k 个邻居的标签
        preds.append(np.bincount(votes).argmax())          # 票数最多的类别即预测结果
    return np.array(preds)                                 # 返回预测数组


def accuracy(y_true, y_pred):
    """准确率 = 预测正确的样本数 / 总样本数。"""
    return float((y_true == y_pred).mean())                # 逐元素比较后求均值


def sweep_k(X_train, y_train, X_test, y_test, ks=range(1, 41, 2)):
    """核心实验：只改 k，其他全部固定，记录测试集准确率的变化。"""
    records = []                                           # 存 (k, 准确率)
    for k in ks:                                           # 遍历候选 k
        pred = knn_predict(X_train, y_train, X_test, k)    # 用当前 k 做预测
        acc = accuracy(y_test, pred)                       # 计算准确率
        records.append((k, acc))                           # 记录一组结果
        print(f"k={k:2d}  测试集准确率={acc:.2%}")          # 打印便于观察趋势
    return records


def plot_curve(records, out_path="k_vs_acc.png"):
    """把结果画成曲线——论文里的第一张图通常就是这个形式。"""
    ks = [r[0] for r in records]                           # 横轴：k
    accs = [r[1] for r in records]                         # 纵轴：准确率
    plt.figure(figsize=(6, 4))                             # 画布大小
    plt.plot(ks, accs, marker="o")                         # 折线加数据点
    plt.xlabel("k (number of neighbours)")                 # 横轴标签
    plt.ylabel("test accuracy")                            # 纵轴标签
    plt.title("KNN: k vs Accuracy")                        # 图标题
    plt.grid(alpha=0.3)                                    # 浅网格便于读数
    plt.tight_layout()                                     # 防止标签被裁掉
    plt.savefig(out_path, dpi=150)                         # 保存图片
    print(f"已保存图表：{out_path}")                        # 提示保存路径


def main():
    """主流程：造数据 -> 切分 -> 扫参数 -> 画图 -> 报告最优点。"""
    X, y = make_data()                                     # 生成数据
    X_train, y_train, X_test, y_test = train_test_split(X, y)  # 切分
    records = sweep_k(X_train, y_train, X_test, y_test)    # 批量实验
    best = max(records, key=lambda r: r[1])                # 挑准确率最高的 k
    print(f"\n最优 k={best[0]}，对应准确率={best[1]:.2%}")  # 报告结论
    plot_curve(records)                                    # 画出曲线


if __name__ == "__main__":                                 # 只有直接运行本文件才执行
    main()
