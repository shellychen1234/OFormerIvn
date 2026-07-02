import os
import numpy as np

#"""
directory = '/data/cxy/OpenFWI/0-split_files/'
data_type = '70-5_more_marmousi'
task0 = 'loc_2dsr' 
task1 = 'loc' 
task = f'{task1}'
file_name0 = f'{data_type}_{task}_train_5_5.txt'
file_path0 = os.path.join(directory, file_name0)
file_name1 = f'{data_type}_{task}_test_5_5.txt'
file_path1 = os.path.join(directory, file_name1)

# 创建文件（如果文件已存在，会清空内容）
with open(file_path0, 'w', encoding='utf-8') as file:
    # 可以选择写入初始内容，或者留空
    file.write("")  # 创建空文件

# 创建文件（如果文件已存在，会清空内容）
with open(file_path1, 'w', encoding='utf-8') as file:
    # 可以选择写入初始内容，或者留空
    file.write("")  # 创建空文件

if data_type == 'cfa':
    with open(file_path0, "w") as f: 
        for j in range(2,5):
            for i in range(0,32):
                f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/seis{j}_1_{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{j}_1_{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{j}_1_{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/vel{j}_1_{i}.npy\n')

    with open(file_path1, "w") as f:
        for j in range(2,5):
            for i in range(32, 36):
                f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/seis{j}_1_{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{j}_1_{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{j}_1_{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/vel{j}_1_{i}.npy\n')

elif data_type == 'sta':
    with open(file_path0, "w") as f: 
        for i in range(1,121):
            f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/data{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/model{i}.npy\n')
    
    with open(file_path1, "w") as f:
        for i in range(121, 135):
            f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/data{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/model{i}.npy\n')

elif data_type == 'cva' or data_type == 'fvb' :
    with open(file_path0, "w") as f: 
        for i in range(1,49):
            f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/data{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/model{i}.npy\n')

    with open(file_path1, "w") as f:
        for i in range(49, 61):
            f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/data{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/model{i}.npy\n')

elif data_type == 'seg':
    with open(file_path0, "w") as f: 
        f.write(f'/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/seismic/loc_xz/data_train.npy\t/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/loc/loc_train.npy\t/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/loc/loc_xz_train.npy\t/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/salt_2d_submodel/salt_sub_train.npy\n')

    with open(file_path1, "w") as f:
        f.write(f'/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/seismic/loc_xz/data_test.npy\t/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/loc/loc_test.npy\t/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/loc/loc_xz_test.npy\t/data/cxy/OpenFWI/salt_and_overthrust_models/3-D_Salt_Model/ClassicA/salt_2d_submodel/salt_sub_test.npy\n')

elif task == 'loc_2dsr':
    with open(file_path0, "w") as f: 
        for i in range(1,49):
            f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/data{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/model{i}.npy\n')

    with open(file_path1, "w") as f:
        for i in range(49, 61):
            f.write(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/seismic/{task}/data{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/loc/sz_loc{i}.npy\t/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/{data_type}/velocity/model{i}.npy\n')

elif data_type == 'marmousi':
    with open(file_path0, "w") as f: 
        for i in range(1,25):
            f.write(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/seismic/data{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/loc/loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/loc/sz_loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/sub_model/model{i}.npy\n')

    with open(file_path1, "w") as f:
        for i in range(25, 31):
            f.write(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/seismic/data{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/loc/loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/loc/sz_loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/sub_model/model{i}.npy\n')

elif data_type == 'only_test_more_marmousi':
    with open(file_path0, "w") as f: 
        for i in range(1,2):
            f.write(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/seismic/data{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/loc/loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/loc/sz_loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/partitioned_model_new/model{i}.npy\n')

    with open(file_path1, "w") as f:
        for i in range(48, 49):
            f.write(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/seismic/data{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/loc/loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/loc/sz_loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/partitioned_model_new/model{i}.npy\n')

elif data_type == '70-5_more_marmousi':
    with open(file_path0, "w") as f: 
        for i in range(1,49):
            print(f"{i}:")
            f.write(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-seismic/data{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/5-loc/loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-partitioned_model_new/model{i}.npy\n')

    with open(file_path1, "w") as f:
        for i in range(48, 61):
            print(f'{i}')
            f.write(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-seismic/data{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/5-loc/loc{i}.npy\t/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-partitioned_model_new/model{i}.npy\n')

#"""
"""
a = 15 * np.ones((500, 1))
np.save("/data/cxy/OpenFWI/0-split_files/mean_frequency.npy",a)
for i in range(5):
    for j in range(500):
        a[i,j] = 700./4 * i
        """
"""if not os.path.isdir('/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc_xz'):
    os.mkdir('/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc_xz')
for j in range(2,5):
    for iii in range(0, 36):
        sx_i = np.load(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc/loc{j}_1_{iii}.npy')  # (500,5)
        sz_i = np.load(f'/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc/sz_loc{j}_1_{iii}.npy')  # (500,5)
        loc_i = np.concatenate([sx_i, sz_i], axis=1)  # (500,10)
        np.save(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc_xz/loc_xz{j}_1_{iii}.npy", loc_i)
        print(f"已保存合并后的 loc_xz{iii}.npy（sx+sz），形状: {loc_i.shape}")"""