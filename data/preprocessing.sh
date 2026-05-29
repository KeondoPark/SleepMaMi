python physionet_preprocess.py
# python kiss_preprocess.py --chn_grp SaO2 --chn SaO2
python kiss_preprocess.py --chn_grp EEG --chn O1-A2
python kiss_preprocess.py --chn_grp EEG --chn O2-A1
python kiss_preprocess.py --chn_grp EEG --chn C4-A1
python kiss_preprocess.py --chn_grp EEG --chn C3-A2
python kiss_preprocess.py --chn_grp EOG --chn Right-A1
python kiss_preprocess.py --chn_grp EOG --chn Left-A2
# python kiss_preprocess.py --chn_grp AIRFLOW --chn AIRFLOW
# python kiss_preprocess.py --chn_grp EMG --chn EMG
python kiss_preprocess.py --chn_grp ECG --chn ECG
# python kiss_preprocess.py --chn_grp CHEST --chn CHEST
# python kiss_preprocess.py --chn_grp ABD --chn ABD
python shhs_preprocess.py --chn_grp EEG --chn C3-A2
python shhs_preprocess.py --chn_grp EEG --chn C4-A1
python shhs_preprocess.py --chn_grp EOG --chn EOG-Diff
python shhs_preprocess.py --chn_grp ECG --chn ECG

