import pandas as pd
import numpy as np
import attachement.data_processing as dp
from submission_script import program

# 选择一个小型数据集快速测试
dataset = "SBN5"
mix = dp.read_hdf5(f'data/mixes_{dataset}.h5')
truth = dp.read_hdf5(f'ground_truth/groundtruth_{dataset}.h5')
ref = dp.read_hdf5('data/reference_pdac.h5')

pred = program(
    mix['mix_rna'],
    ref['ref_bulkRNA'],
    mix_met=mix.get('mix_met'),
    ref_met=ref.get('ref_met')
)

true_prop = truth['proportions']  # 假设真实比例存储在该键下
true_prop = true_prop.loc[pred.index, pred.columns]  # 对齐
rmse = np.sqrt(np.mean((pred.values - true_prop.values) ** 2))
print(f"RMSE on {dataset}: {rmse:.4f}")