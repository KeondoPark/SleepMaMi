TARGET_RESAMPLE=100
EPOCH_LEN_MAX=1080
EPOCH_LEN_MIN=360
DATASET_PATH = {
    'phy-tr': 'physionet_2018/mmap_signals_MAE_processed',
    'phy-te': 'physionet_test/mmap_signals_MAE_processed',
    'shhs1': 'shhs1/mmap_signals_MAE_processed',
    'shhs2': 'shhs2/mmap_signals_MAE_processed',
    'kiss': 'kiss/mmap_signals_MAE_processed',
    'kvss': 'kvss/mmap_signals_MAE_processed',
    'mros1': 'mros1/mmap_signals_MAE_processed',    
    'mros2': 'mros2/mmap_signals_MAE_processed',    
    'mesa': 'mesa/mmap_signals_MAE_processed',
    'mros1-val': 'mros1_val',
    'mros1-te': 'mros1_te',
    'mros2-val': 'mros2_val',
    'mros2-te': 'mros2_te',
    'mesa-val': 'mesa/mmap_signals_MAE_processed/val',  # main: 'mesa_val' (-> mesa/mmap_wav2sleep/val: no SaO2, overlaps the mesa train split)
    'mesa-te': 'mesa/mmap_signals_MAE_processed/test',  # main: 'mesa_te' (-> mesa/mmap_wav2sleep/test: no SaO2)
    'isruc_sg1': 'isruc_all/mmap_signals_MAE_processed',
    'isruc_sg1_1': 'isruc_all/mmap_signals_MAE_processed_train1',
    'isruc_sg1_5': 'isruc_all/mmap_signals_MAE_processed_train5',
    'isruc_sg1_10': 'isruc_all/mmap_signals_MAE_processed_train10',
    'isruc_sg1_20': 'isruc_all/mmap_signals_MAE_processed_train20',
    'isruc_sg1_30': 'isruc_all/mmap_signals_MAE_processed_train30',
    'isruc_sg1_50': 'isruc_all/mmap_signals_MAE_processed_train50',
    'cfs': 'cfs/mmap_signals_MAE_processed',
    'cfs_1': 'cfs/mmap_signals_MAE_processed_train1',
    'cfs_5': 'cfs/mmap_signals_MAE_processed_train5',
    'cfs_10': 'cfs/mmap_signals_MAE_processed_train10',
    'cfs_30': 'cfs/mmap_signals_MAE_processed_train30',
    'cfs_100': 'cfs/mmap_signals_MAE_processed_train100',
    'sof': 'sof/mmap_signals_MAE_processed',
    
}
LABELS_PATH = {
    'sleep_staging': {
        'phy-tr': 'physionet_2018/annotations',
        'shhs1': 'shhs1/annotations_split',
        'kiss': 'kiss/annotations_split',
        'isruc_sg1': 'isruc_all/annotations',       
        'isruc_sg1_1': 'isruc_all/annotations',
        'isruc_sg1_5': 'isruc_all/annotations',
        'isruc_sg1_10': 'isruc_all/annotations',
        'isruc_sg1_20': 'isruc_all/annotations',
        'isruc_sg1_30': 'isruc_all/annotations',
        'isruc_sg1_50': 'isruc_all/annotations',
        'cfs': 'cfs/annotations_split',
        'cfs_1': 'cfs/annotations',
        'cfs_5': 'cfs/annotations',
        'cfs_10': 'cfs/annotations',
        'cfs_30': 'cfs/annotations',
        'cfs_100': 'cfs/annotations',
        'sof': 'sof/annotations',
    },
    'apnea_seg': {
        'phy-tr': 'physionet_2018/ah_labels',
        'kiss': 'kiss/ah_labels_split',
        'shhs1': 'shhs1/ah_labels_split',
        'cfs': 'cfs/ah_labels_split',
        'cfs_1': 'cfs/ah_labels',
        'cfs_5': 'cfs/ah_labels',
        'cfs_10': 'cfs/ah_labels',
        'cfs_30': 'cfs/ah_labels',
        'cfs_100': 'cfs/ah_labels',
        'sof': 'sof/ah_labels',

    }
}

# Should be located in 'datasets/demographics/' directory
DEMO_MAPS = {
    'phy-tr': 'phy_demographics.pkl',
    'phy-te': 'phy_demographics.pkl',
    'mros1': 'mros1_demographics.pkl',
    'mros1-val': 'mros1_demographics.pkl',
    'mros1-te': 'mros1_demographics.pkl',
    'mros2': 'mros2_demographics.pkl',
    'mros2-val': 'mros2_demographics.pkl',
    'mros2-te': 'mros2_demographics.pkl',
    'mesa': 'mesa_demographics.pkl',
    'mesa-val': 'mesa_demographics.pkl',
    'mesa-te': 'mesa_demographics.pkl',
}

PID_PREFIX_MAP = {
                'shhs1': 'shhs1',
                'shhs2': 'shhs2',
                'mros1': 'mros-visit1',
                'mros1-val': 'mros-visit1',
                'mros1-te': 'mros-visit1',
                'mros2': 'mros-visit2',
                'mros2-val': 'mros-visit2',
                'mros2-te': 'mros-visit2',
                'mesa': 'mesa-sleep',
                'mesa-val': 'mesa-sleep',
                'mesa-te': 'mesa-sleep',
            }

CLASSIFICATION_TASKS = ['sleep_staging', 'apnea_seg', 'sex']
REGRESSION_TASKS = ['age', 'ahi']