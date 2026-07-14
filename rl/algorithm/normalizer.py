import numpy as np

class RunningMeanStd:
    """在线更新均值和方差的工具，用于观测归一化。"""
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0

    def update(self, x):
        """用一条新数据更新统计量"""
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += delta + delta2

    def normalize(self, x):
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)
