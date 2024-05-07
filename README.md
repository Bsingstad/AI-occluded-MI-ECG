# AI-occluded-MI-ECG

Run training using this command

    python train.py -d data_folder -l label_file_path -c config_file -r results_folder -m model_folder -t task

with actuall filepaths

    python train.py -d "../../bjorn_jostein_singstad/data/npy_ecg_ahus_100hz/" -l "../../bjorn_jostein_singstad/labels.csv" -c "./configs/task1.yaml" -r "../Results/" -m "../Models/" -t "task1"

