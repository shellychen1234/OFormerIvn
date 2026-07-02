import numpy as np


def log_transform(data, k=1, c=0):
    return (np.log1p(np.abs(k * data) + c)) * np.sign(data)


def minmax_normalize(vid, vmin, vmax, scale=2):
    vid -= vmin
    vid /= (vmax - vmin)
    return (vid - 0.5) * 2 if scale == 2 else vid


def minmax_denormalize(vid, vmin, vmax, scale=2):
    if scale == 2:
        vid = vid / 2 + 0.5
    return vid * (vmax - vmin) + vmin


def data_marmousi_test(task, noise):
    num_dataset = 6
    start_idx = 25
    y_test = []
    for i in range(start_idx, num_dataset + start_idx, 1):
        y_test.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/sub_model/model{i}.npy"))
    y_test = np.concatenate(y_test).astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_test_branch = []
    for i in range(start_idx, num_dataset + start_idx, 1):
        if noise == True:
            X_test_branch.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/seismic/data{i}.npy"))
        else:
            X_test_branch.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/seismic/data{i}.npy"))
    X_test_branch = np.concatenate(X_test_branch).astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_test_trunk = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk.append(np.load(f"../data/fvb/{task}/{task}{i}.npy"))
        X_test_trunk = np.concatenate(X_test_trunk).astype(np.float32)
        
        if noise:
            deviation = []
            for i in range(start_idx, num_dataset + start_idx, 1):
                deviation.append(np.load(f"../data/fvb/seismic/noise/deviation_{i}.npy"))
            deviation = np.concatenate(deviation).astype(np.float32)
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_loc_noise_deviation.npy',deviation)

        X_test_trunk_no_transform = X_test_trunk
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_loc.npy',X_test_trunk_no_transform)
            loc_diff = []
            for i_loc in X_test_trunk_no_transform:
                diff = (np.fabs(i_loc[0]-0.) + np.fabs(i_loc[1]-700./4) + np.fabs(i_loc[2]-1400./4) + np.fabs(i_loc[3]-2100./4) + np.fabs(i_loc[4]-700.))/5.
                loc_diff.append(diff)
            print(min(loc_diff),max(loc_diff))
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_loc.npy',loc_diff)
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        
        if task == 'f':
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_f.npy',X_test_trunk_no_transform)
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))
    elif task == 'loc_xz':
        X_test_trunk1 = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk1.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk2.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/loc/sz_loc{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(0), log_transform(49))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    elif task == 'loc_f':
        X_test_trunk1 = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk1.append(np.load(f"../data/fvb/loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk2.append(np.load(f"../data/fvb/f/f{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_test = (X_test_branch, X_test_trunk)

    return X_test, y_test


def data_more_marmousi_test(task, noise = False):
    num_dataset = 12
    start_idx = 48
    y_test = []
    for i in range(start_idx, num_dataset + start_idx, 1):
        y_test.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-partitioned_model_new/model{i}.npy"))
    y_test = np.concatenate(y_test).astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_test_branch = []
    for i in range(start_idx, num_dataset + start_idx, 1):
        if noise == True:
            X_test_branch.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-seismic/data{i}.npy"))
        else:
            X_test_branch.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/70-5-seismic/data{i}.npy"))
    X_test_branch = np.concatenate(X_test_branch).astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_test_trunk = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk.append(np.load(f'/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/5-loc/loc{i}.npy'))
        X_test_trunk = np.concatenate(X_test_trunk).astype(np.float32)
        
        if noise:
            deviation = []
            for i in range(start_idx, num_dataset + start_idx, 1):
                deviation.append(np.load(f"../data/fvb/seismic/noise/deviation_{i}.npy"))
            deviation = np.concatenate(deviation).astype(np.float32)
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_loc_noise_deviation.npy',deviation)

        X_test_trunk_no_transform = X_test_trunk
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            """np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_loc.npy',X_test_trunk_no_transform)
            loc_diff = []
            for i_loc in X_test_trunk_no_transform:
                diff = (np.fabs(i_loc[0]-0.) + np.fabs(i_loc[1]-700./4) + np.fabs(i_loc[2]-1400./4) + np.fabs(i_loc[3]-2100./4) + np.fabs(i_loc[4]-700.))/5.
                loc_diff.append(diff)
            print(min(loc_diff),max(loc_diff))
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_loc.npy',loc_diff)
            """
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        
        if task == 'f':
            np.save('/data/cxy/OpenFWI/lines_plot/fdon_fvb_f.npy',X_test_trunk_no_transform)
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))
    elif task == 'loc_xz':
        X_test_trunk1 = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk1.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/5-loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk2.append(np.load(f"/data/cxy/OpenFWI/elastic-marmousi-model/model/new_data/5-loc/sz_loc{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(0), log_transform(49))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    elif task == 'loc_f':
        X_test_trunk1 = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk1.append(np.load(f"../data/fvb/loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk2.append(np.load(f"../data/fvb/f/f{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_test = (X_test_branch, X_test_trunk)

    return X_test, y_test

def data_fvb_train(task):
    num_dataset = 48
    y_train = []
    for i in range(1, num_dataset + 1, 1):
        y_train.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/velocity/model{i}.npy"))
    y_train = np.concatenate(y_train).astype(np.float32)
    y_train = minmax_normalize(y_train, 1500, 4500)

    y_test = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/velocity/model60.npy")[:50].astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_train_branch = []
    for i in range(1, num_dataset + 1, 1):
        X_train_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/seismic/data{i}.npy"))
    X_train_branch = np.concatenate(X_train_branch).astype(np.float32)
    X_train_branch = log_transform(X_train_branch)
    X_train_branch = minmax_normalize(X_train_branch, log_transform(-30), log_transform(60))

    X_test_branch = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/seismic/data60.npy")[:50].astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_train_trunk = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/{task}/{task}{i}.npy"))
        X_train_trunk = np.concatenate(X_train_trunk).astype(np.float32)
        X_train_trunk = log_transform(X_train_trunk)
        if task == 'loc':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(5), log_transform(25))
        X_test_trunk = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/{task}/{task}60.npy")[:50].astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_train_trunk1 = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/loc/loc{i}.npy"))
        X_train_trunk1 = np.concatenate(X_train_trunk1).astype(np.float32)
        X_train_trunk1 = log_transform(X_train_trunk1)
        X_train_trunk1 = minmax_normalize(X_train_trunk1, log_transform(0), log_transform(690))

        X_train_trunk2 = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/f/f{i}.npy"))
        X_train_trunk2 = np.concatenate(X_train_trunk2).astype(np.float32)
        X_train_trunk2 = log_transform(X_train_trunk2)
        X_train_trunk2 = minmax_normalize(X_train_trunk2, log_transform(5), log_transform(25))

        X_train_trunk = np.concatenate([X_train_trunk1, X_train_trunk2], axis=1)

        X_test_trunk1 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/loc/loc60.npy")[:50].astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/f/f60.npy")[:50].astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_train = (X_train_branch, X_train_trunk)
    X_test = (X_test_branch, X_test_trunk)

    return X_train, y_train, X_test, y_test


def data_cva_train(task):
    num_dataset = 48
    y_train = []
    for i in range(1, num_dataset + 1, 1):
        y_train.append(np.load(f"/data/cxy/OpenFWI/basic_data/curvevel1/model/model{i}.npy"))
    y_train = np.concatenate(y_train).astype(np.float32)
    y_train = minmax_normalize(y_train, 1500, 4500)

    y_test = np.load(f"/data/cxy/OpenFWI/basic_data/curvevel1/model/model60.npy")[:50].astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_train_branch = []
    for i in range(1, num_dataset + 1, 1):
        X_train_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/seismic/{task}/data{i}.npy"))
    X_train_branch = np.concatenate(X_train_branch).astype(np.float32)
    X_train_branch = log_transform(X_train_branch)
    X_train_branch = minmax_normalize(X_train_branch, log_transform(-30), log_transform(60))

    X_test_branch = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/seismic/{task}/data60.npy")[:50].astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_train_trunk = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/{task}/{task}{i}.npy"))
        X_train_trunk = np.concatenate(X_train_trunk).astype(np.float32)
        X_train_trunk = log_transform(X_train_trunk)
        if task == 'loc':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(5), log_transform(25))
        X_test_trunk = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/{task}/{task}60.npy")[:50].astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))
        
    elif task == 'loc_f':
        X_train_trunk1 = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/loc/loc{i}.npy"))
        X_train_trunk1 = np.concatenate(X_train_trunk1).astype(np.float32)
        X_train_trunk1 = log_transform(X_train_trunk1)
        X_train_trunk1 = minmax_normalize(X_train_trunk1, log_transform(0), log_transform(690))
        
        X_train_trunk2 = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/f/f{i}.npy"))
        X_train_trunk2 = np.concatenate(X_train_trunk2).astype(np.float32)
        X_train_trunk2 = log_transform(X_train_trunk2)
        X_train_trunk2 = minmax_normalize(X_train_trunk2, log_transform(5), log_transform(25))

        X_train_trunk = np.concatenate([X_train_trunk1, X_train_trunk2], axis=1)

        X_test_trunk1 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/loc/loc60.npy")[:50].astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))
        
        X_test_trunk2 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/f/f60.npy")[:50].astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_train = (X_train_branch, X_train_trunk)
    X_test = (X_test_branch, X_test_trunk)

    return X_train, y_train, X_test, y_test


def data_cfa_train(task):
    print(f'0')
    num_dataset = 96
    y_train = []
    for i in [2, 3, 4]:
        for j in range(num_dataset//3):
            y_train.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/velocity/CurvelFaultVel/vel{i}_1_{j}.npy"))
    y_train = np.concatenate(y_train).astype(np.float32)
    y_train = minmax_normalize(y_train, 1500, 4500)

    y_test = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/velocity/CurvelFaultVel/vel3_1_35.npy")[:50].astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)
    
    print(f'1')
    """
    X_train_branch = []
    for i in [2, 3, 4]:
        for j in range(num_dataset//3):
            print(f'load {i}-{j} data')
            X_train_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/seismic/{task}/seis{i}_1_{j}.npy"))
            print(f'{i}-{j} data loaded already')
            #此处被killed
    print("1 loaded already")
    X_train_branch = np.concatenate(X_train_branch).astype(np.float32)
    print("concatenate already")
    X_train_branch = log_transform(X_train_branch)
    print("log already")
    X_train_branch = minmax_normalize(X_train_branch, log_transform(-30), log_transform(60))
    print("1 trasnform already")
    """
    # 使用生成器逐个加载和处理
    def data_generator():
        for i in [2, 3, 4]:
            for j in range(num_dataset//3):
                print(f'load {i}-{j} data')
                data = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/seismic/{task}/seis{i}_1_{j}.npy")
                yield data
    
    # 首次遍历获取总形状和数据类型
    first_data = None
    total_shape = [0]
    dtype = None
    
    print("Calculating total size...")
    for i, data in enumerate(data_generator()):
        if i == 0:
            first_data = data
            total_shape = list(data.shape)
            total_shape[0] = 0  # 重置第一个维度
            dtype = data.dtype
        
        total_shape[0] += data.shape[0]
    
    print(f"Total shape: {total_shape}")
    
    # 预分配最终数组
    X_train_branch = np.zeros(total_shape, dtype=np.float32)
    
    # 第二次遍历填充数据
    current_idx = 0
    for data in data_generator():
        data = data.astype(np.float32)
        data = log_transform(data)
        data = minmax_normalize(data, log_transform(-30), log_transform(60))
        
        end_idx = current_idx + data.shape[0]
        X_train_branch[current_idx:end_idx] = data
        current_idx = end_idx
        
        # 立即释放内存
        del data
    
    print("1 transform already")
    

    X_test_branch = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/seismic/{task}/seis3_1_35.npy")[:50].astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))
    
    print(f'2')
    if task == 'loc' or task == 'f':
        X_train_trunk = []
        for i in [2, 3, 4]:
            for j in range(num_dataset // 3):
                print(f'load {i}-{j} data')
                X_train_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/{task}/{task}{i}_1_{j}.npy"))
        X_train_trunk = np.concatenate(X_train_trunk).astype(np.float32)
        X_train_trunk = log_transform(X_train_trunk)
        if task == 'loc':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(5), log_transform(25))
        X_test_trunk = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/{task}/{task}3_1_35.npy")[:50].astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_train_trunk1 = []
        for i in [2, 3, 4]:
            for j in range(num_dataset // 3):
                X_train_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc/loc{i}_1_{j}.npy"))
        X_train_trunk1 = np.concatenate(X_train_trunk1).astype(np.float32)
        X_train_trunk1 = log_transform(X_train_trunk1)
        X_train_trunk1 = minmax_normalize(X_train_trunk1, log_transform(0), log_transform(690))

        X_train_trunk2 = []
        for i in [2, 3, 4]:
            for j in range(num_dataset // 3):
                X_train_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/f/f{i}_1_{j}.npy"))
        X_train_trunk2 = np.concatenate(X_train_trunk2).astype(np.float32)
        X_train_trunk2 = log_transform(X_train_trunk2)
        X_train_trunk2 = minmax_normalize(X_train_trunk2, log_transform(5), log_transform(25))

        X_train_trunk = np.concatenate([X_train_trunk1, X_train_trunk2], axis=1)

        X_test_trunk1 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc/loc3_1_35.npy")[:50].astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/f/f3_1_35.npy")[:50].astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_train = (X_train_branch, X_train_trunk)
    X_test = (X_test_branch, X_test_trunk)
    
    print(f'3')
    return X_train, y_train, X_test, y_test


def data_sta_train(task):
    num_dataset = 120
    y_train = []
    for i in range(1, num_dataset + 1, 1):
        y_train.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/velocity0/model/model{i}.npy"))
    y_train = np.concatenate(y_train).astype(np.float32)
    y_train = minmax_normalize(y_train, 1500, 4500)

    y_test = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/velocity0/model/model134.npy")[:50].astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)
    """ branch = []
    for i in range(1, num_dataset + 1, 1):
        X_train_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/seismic/{task}/data{i}.npy"))
    X_train_branch = np.concatenate(X_train_branch).astype(np.float32)
    X_train_branch = log_transform(X_train_branch)
    X_train_branch = minmax_normalize(X_train_branch, log_transform(-30), log_transform(60))
    """
    # 使用生成器逐个加载和处理
    def data_generator():
        for i in range(1, num_dataset+1, 1):
            data = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/seismic/{task}/data{i}.npy")
            yield data
    
    # 首次遍历获取总形状和数据类型
    first_data = None
    total_shape = [0]
    dtype = None
    
    #print("Calculating total size...")
    for i, data in enumerate(data_generator()):
        if i == 0:
            first_data = data
            total_shape = list(data.shape)
            total_shape[0] = 0  # 重置第一个维度
            dtype = data.dtype
        
        total_shape[0] += data.shape[0]
    
    #print(f"Total shape: {total_shape}")
    
    # 预分配最终数组
    X_train_branch = np.zeros(total_shape, dtype=np.float32)
    
    # 第二次遍历填充数据
    current_idx = 0
    for data in data_generator():
        data = data.astype(np.float32)
        data = log_transform(data)
        data = minmax_normalize(data, log_transform(-30), log_transform(60))
        
        end_idx = current_idx + data.shape[0]
        X_train_branch[current_idx:end_idx] = data
        current_idx = end_idx
        
        # 立即释放内存
        del data
    #X_train_branch = log_transform(X_train_branch)
    #X_train_branch = minmax_normalize(X_train_branch, log_transform(-30), log_transform(60))
    #print("1 transform already")

    X_test_branch = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/seismic/{task}/data134.npy")[:50].astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_train_trunk = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/{task}/{task}{i}.npy"))
        X_train_trunk = np.concatenate(X_train_trunk).astype(np.float32)
        X_train_trunk = log_transform(X_train_trunk)
        if task == 'loc':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_train_trunk = minmax_normalize(X_train_trunk, log_transform(5), log_transform(25))
        X_test_trunk = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/{task}/{task}134.npy")[:50].astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_train_trunk1 = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/loc/loc{i}.npy"))
        X_train_trunk1 = np.concatenate(X_train_trunk1).astype(np.float32)
        X_train_trunk1 = log_transform(X_train_trunk1)
        X_train_trunk1 = minmax_normalize(X_train_trunk1, log_transform(0), log_transform(690))

        X_train_trunk2 = []
        for i in range(1, num_dataset + 1, 1):
            X_train_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/f/f{i}.npy"))
        X_train_trunk2 = np.concatenate(X_train_trunk2).astype(np.float32)
        X_train_trunk2 = log_transform(X_train_trunk2)
        X_train_trunk2 = minmax_normalize(X_train_trunk2, log_transform(5), log_transform(25))

        X_train_trunk = np.concatenate([X_train_trunk1, X_train_trunk2], axis=1)

        X_test_trunk1 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/loc/loc134.npy")[:50].astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/f/f134.npy")[:50].astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_train = (X_train_branch, X_train_trunk)
    X_test = (X_test_branch, X_test_trunk)

    return X_train, y_train, X_test, y_test


def data_fvb_test(task):
    num_dataset = 12
    y_test = []
    for i in range(49, num_dataset + 49, 1):
        y_test.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/velocity/model{i}.npy"))
    y_test = np.concatenate(y_test).astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_test_branch = []
    for i in range(49, num_dataset + 49, 1):
        X_test_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/seismic/data{i}.npy"))
    X_test_branch = np.concatenate(X_test_branch).astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_test_trunk = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/loc/{task}{i}.npy"))
        X_test_trunk = np.concatenate(X_test_trunk).astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_test_trunk1 = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(49, num_dataset + 49, 1):
            X_test_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/fvb/f/f{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_test = (X_test_branch, X_test_trunk)

    return X_test, y_test


def data_cva_test(task):
    num_dataset = 12
    start_idx = 49
    y_test = []
    for i in range(start_idx, num_dataset + start_idx, 1):
        y_test.append(np.load(f"/data/cxy/OpenFWI/basic_data/curvevel1/model/model{i}.npy"))
    y_test = np.concatenate(y_test).astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_test_branch = []
    for i in range(start_idx, num_dataset + start_idx, 1):
        X_test_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/seismic/{task}/data{i}.npy"))
    X_test_branch = np.concatenate(X_test_branch).astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_test_trunk = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/{task}/{task}{i}.npy"))
        X_test_trunk = np.concatenate(X_test_trunk).astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_test_trunk1 = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(start_idx, num_dataset + start_idx, 1):
            X_test_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/f/f{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_test = (X_test_branch, X_test_trunk)

    return X_test, y_test


def data_cfa_test(task):
    num_dataset = 12
    y_test = []
    for i in [2, 3, 4]:
        for j in range(32, num_dataset//3 + 32, 1):
            y_test.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/velocity/CurvelFaultVel/vel{i}_1_{j}.npy"))
    y_test = np.concatenate(y_test).astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)

    X_test_branch = []
    for i in [2, 3, 4]:
        for j in range(32, num_dataset//3 + 32, 1):
            X_test_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/seismic/{task}/seis{i}_1_{j}.npy"))
    X_test_branch = np.concatenate(X_test_branch).astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))

    if task == 'loc' or task == 'f':
        X_test_trunk = []
        for i in [2, 3, 4]:
            for j in range(32, num_dataset // 3 + 32, 1):
                X_test_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/{task}/{task}{i}_1_{j}.npy"))
        X_test_trunk = np.concatenate(X_test_trunk).astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_test_trunk1 = []
        for i in [2, 3, 4]:
            for j in range(32, num_dataset // 3 + 32, 1):
                X_test_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/loc/loc{i}_1_{j}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in [2, 3, 4]:
            for j in range(32, num_dataset // 3 + 32, 1):
                X_test_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cfa/f/f{i}_1_{j}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_test = (X_test_branch, X_test_trunk)

    return X_test, y_test


def data_sta_test(task):
    num_dataset = 14
    y_test = []
    for i in range(121, num_dataset + 121, 1):
        y_test.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/velocity0/model/model{i}.npy"))
    y_test = np.concatenate(y_test).astype(np.float32)
    y_test = minmax_normalize(y_test, 1500, 4500)
    """
    X_test_branch = []
    for i in range(121, num_dataset + 121, 1):
        X_test_branch.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/seismic/{task}/data{i}.npy"))
    X_test_branch = np.concatenate(X_test_branch).astype(np.float32)
    X_test_branch = log_transform(X_test_branch)
    X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))
    """
    # 使用生成器逐个加载和处理
    def data_generator():
        for i in range(121, num_dataset+121, 1):
            data = np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/seismic/{task}/data{i}.npy")
            yield data
    
    # 首次遍历获取总形状和数据类型
    first_data = None
    total_shape = [0]
    dtype = None
    
    #print("Calculating total size...")
    for i, data in enumerate(data_generator()):
        if i == 0:
            first_data = data
            total_shape = list(data.shape)
            total_shape[0] = 0  # 重置第一个维度
            dtype = data.dtype
        
        total_shape[0] += data.shape[0]
    
    #print(f"Total shape: {total_shape}")
    
    # 预分配最终数组
    X_test_branch = np.zeros(total_shape, dtype=np.float32)
    
    # 第二次遍历填充数据
    current_idx = 0
    for data in data_generator():
        data = data.astype(np.float32)
        data = log_transform(data)
        data = minmax_normalize(data, log_transform(-30), log_transform(60))
        
        end_idx = current_idx + data.shape[0]
        X_test_branch[current_idx:end_idx] = data
        current_idx = end_idx
        
        # 立即释放内存
        del data
    #X_test_branch = log_transform(X_test_branch)
    #X_test_branch = minmax_normalize(X_test_branch, log_transform(-30), log_transform(60))
    
    #print("1 transform already")
    if task == 'loc' or task == 'f':
        X_test_trunk = []
        for i in range(121, num_dataset + 121, 1):
            X_test_trunk.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/{task}/{task}{i}.npy"))
        X_test_trunk = np.concatenate(X_test_trunk).astype(np.float32)
        X_test_trunk = log_transform(X_test_trunk)
        if task == 'loc':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(0), log_transform(690))
        if task == 'f':
            X_test_trunk = minmax_normalize(X_test_trunk, log_transform(5), log_transform(25))

    elif task == 'loc_f':
        X_test_trunk1 = []
        for i in range(121, num_dataset + 121, 1):
            X_test_trunk1.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/loc/loc{i}.npy"))
        X_test_trunk1 = np.concatenate(X_test_trunk1).astype(np.float32)
        X_test_trunk1 = log_transform(X_test_trunk1)
        X_test_trunk1 = minmax_normalize(X_test_trunk1, log_transform(0), log_transform(690))

        X_test_trunk2 = []
        for i in range(121, num_dataset + 121, 1):
            X_test_trunk2.append(np.load(f"/data/cxy/fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/sta/f/f{i}.npy"))
        X_test_trunk2 = np.concatenate(X_test_trunk2).astype(np.float32)
        X_test_trunk2 = log_transform(X_test_trunk2)
        X_test_trunk2 = minmax_normalize(X_test_trunk2, log_transform(5), log_transform(25))

        X_test_trunk = np.concatenate([X_test_trunk1, X_test_trunk2], axis=1)

    else:
        raise NotImplementedError(f"task name should be 'loc', 'f', or 'loc_f'")

    X_test = (X_test_branch, X_test_trunk)

    return X_test, y_test