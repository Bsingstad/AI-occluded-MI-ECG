# AI-occluded-MI-ECG

Run training using this command

    python train.py -d data_folder -l label_file_path -c config_file -r results_folder -m model_folder -t task

New command (14.06.24 - task 1)

    python train.py -d "../npy_ecg_ahus_100hz/" -l "../labels_train.csv" -c "./configs/tasks.yaml" -r "../Results/" -p "../bayesian_tuning/" -m "../Models/" -t "task1"

with actuall filepaths

    python train.py -d "../../bjorn_jostein_singstad/data/npy_ecg_ahus_100hz/" -l "../../bjorn_jostein_singstad/labels.csv" -c "./configs/task1.yaml" -r "../Results/" -m "../Models/" -t "task1"

Perform prediction on test set:
    python prediction_testset.py -d "../npy_ecg_ahus_100hz/" -s "ahus" -l "../labels_test.csv" -t "task1"

