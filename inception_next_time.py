import argparse
import sys
import yaml
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from src.models.utils import *
from src.models.model import build_inception_model, build_convNeXt_model
import matplotlib.pyplot as plt
import os
import coral_ordinal as coral
from scipy import signal
import shutil
from src.models.model import *
from src.models.utils import get_best_hyperparameters
from src.models.train_model import run_training
from src.data.ecg.preprocess import exclude_flat_ecgs,process_ecg_signals,read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion,inclusion_exclusion_new, read_config_file, load_data, preprocess_labels, parse_csv
from src.data.ecg.load_data import load_ecg, BalancedBatchGeneratorECG, BalancedBatchGeneratorBinary, batch_generator, generate_data, read_cv_file
from src.data.ecg.augmentation import scale_all_signals, standardize_ecg_signals, myscaler, preprocess_signals,scheduler, create_ecg_dataloader, random_shift_ecg_numpy, augment_ecg_batch, add_noise, remove_baseline_wander, scale_signals, notch_filter
from src.visualization.visualize import plot_12_lead_ecg
from src.data.labels.metrics import compute_metrics
import psutil
import json
from sklearn.metrics import precision_score, recall_score, confusion_matrix

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress warnings and info messages
import tensorflow as tf
import tensorflow.keras.layers as layers
import tensorflow.keras.models as models
import numpy as np

import tensorflow as tf
import tensorflow.keras as keras
import tensorflow.keras.layers as layers
import tensorflow as tf
from tensorflow.keras import layers, Model

class InceptionDWConv1D(layers.Layer):
    def __init__(self, in_channels, square_kernel_size=3, band_kernel_size=11, branch_ratio=0.125):
        super(InceptionDWConv1D, self).__init__()
        gc = int(in_channels * branch_ratio)
        self.dwconv_hw = layers.Conv1D(gc, square_kernel_size, padding='same', groups=gc)
        self.dwconv_w = layers.Conv1D(gc, band_kernel_size, padding='same', groups=gc)
        self.split_indexes = (in_channels - 2 * gc, gc, gc)

    def call(self, x):
        x_id, x_hw, x_w = tf.split(x, self.split_indexes, axis=-1)
        return tf.concat([x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w)], axis=-1)


class ConvMlp1D(layers.Layer):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=tf.nn.relu, drop=0.):
        super(ConvMlp1D, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = layers.Conv1D(hidden_features, kernel_size=1)
        self.act = act_layer
        self.drop = layers.Dropout(drop)
        self.fc2 = layers.Conv1D(out_features, kernel_size=1)

    def call(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class MetaNeXtBlock1D(layers.Layer):
    def __init__(self, dim, token_mixer=InceptionDWConv1D, mlp_ratio=4,
                 drop_path=0., ls_init_value=1e-6):
        super(MetaNeXtBlock1D, self).__init__()
        self.token_mixer = token_mixer(dim)
        self.norm = layers.BatchNormalization()
        self.mlp = ConvMlp1D(dim, int(mlp_ratio * dim))
        self.gamma = (
            tf.Variable(ls_init_value * tf.ones(dim))
            if ls_init_value else None
        )
        self.drop_path = (
            layers.Dropout(drop_path)
            if drop_path > 0.0 else layers.Lambda(lambda x: x)
        )

    def call(self, x):
        shortcut = x
        x = self.token_mixer(x)
        x = self.norm(x)
        x = self.mlp(x)
        if self.gamma is not None:
            x = x * self.gamma
        x = self.drop_path(x) + shortcut
        return x


def make_stage(depth, in_channels, out_channels):
    """
    Returns a `Sequential` block that:
      - processes `depth` blocks at `in_channels`,
      - then (optionally) uses a bridging Conv1D to project from in_channels -> out_channels,
      - so that the output shape is (None, None, out_channels).
    """
    stage = tf.keras.Sequential()
    
    # 1) Input layer for shape inference (optional if using nested Sequentials in Keras)
    stage.add(layers.Input(shape=(None, in_channels)))
    
    # 2) Add the repeated blocks, each keeping channel dimension = in_channels
    for _ in range(depth):
        stage.add(MetaNeXtBlock1D(in_channels))

    # 3) If out_channels != in_channels, add bridging conv
    if out_channels != in_channels:
        stage.add(layers.Conv1D(out_channels, kernel_size=1, strides=1, padding="same"))

    return stage


class MetaNeXt1D(Model):
    def __init__(self,
                 in_chans=12,
                 depths=(3, 3, 9, 3),
                 dims=(96, 192, 384, 768),
                 drop_rate=0.,
                 **kwargs):
        super(MetaNeXt1D, self).__init__()

        # Stem: produces (None, 1000/4=250, dims[0]=96) if padding='valid'.
        self.stem = tf.keras.Sequential([
            layers.Conv1D(
                filters=dims[0],
                kernel_size=4,
                strides=4,
                padding='valid',
                input_shape=(1000, in_chans)  # (time=1000, channels=in_chans)
            ),
            layers.BatchNormalization()
        ])

        # Stages
        self.stages = tf.keras.Sequential(name="stages_container")
        for i in range(len(depths)):
            # If we are at the last stage, out_channels = dims[i] so no bridging needed.
            # Otherwise, we bridge dims[i] -> dims[i+1].
            out_channels = dims[i+1] if i < len(dims) - 1 else dims[i]
            stage = make_stage(depths[i], in_channels=dims[i], out_channels=out_channels)
            self.stages.add(stage)

        # Head
        self.head = tf.keras.Sequential([
            layers.GlobalAveragePooling1D(),
            layers.Dense(1, activation='sigmoid')
        ])

    def call(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return x



# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 50
    BS = 64
    MONITOR_METRIC = "val_AUPRC"
    MONITOR_MODE = "max"
    RMV_BLW = False
    STD_SCALE = False
    NOTCH_FILTER = False
    DEPTH = 6
    USE_RESIDUAL = True
    LR_INIT = 0.001
    KERNEL_SIZE = 40
    BOTTLENECK_SIZE = 32
    NB_FILTERS = 32
    FS = 100
    TASK = "task6"
    LR_SCHEDULE = False

    ECG_SAMPLE_PLOT = 102

    model_str = f"basic_{FS}Hz_inception_next_{TASK}_depth_{DEPTH}_bsize_{BS}_lr_schedule_{str(LR_SCHEDULE)}_scaling"

    
    train_name = "train_ecgs"
    test_name = "test_ecgs"
    
    ecg_len = int(FS *10)
    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"
    aug="augementation"

    df_dev = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)
    cv_split = read_cv_file(args.cv_files)


    #print(cv_split["Fold_1"]["Train"])
    df_train = df_dev.iloc[cv_split["Fold_1"]["Train"]]
    df_val = df_dev.iloc[cv_split["Fold_1"]["Val"]]


    
    # Set memory limit for GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=12240)]  # 10 GB, adjust as needed
            )
        except RuntimeError as e:
            print(e)


    if FS == 500:
        df_train = inclusion_exclusion(df_train, TASK)
        df_train["label"] = preprocess_labels(df_train["label"], TASK)
        X_train_, X_val_, _,_ = train_test_split(df_train, df_train["label"], test_size=0.25, random_state=1)
        model = build_inception_model(input_shape = (ecg_len,12), num_classes=1, clf=TASK)
        model.fit(batch_generator(generate_data(X_train_, args.data_folder, fs=FS), batch_size=BS,ecg_len=ecg_len), epochs=EPOCHS, 
                  steps_per_epoch=(len(X_train_)/BS), 
                  validation_data=batch_generator(generate_data(X_val_, args.data_folder, fs=FS), batch_size=BS, ecg_len=ecg_len),
                  validation_steps=(len(X_val_)/BS)
        )


    elif FS == 1000:
        df_train = inclusion_exclusion(df_train, TASK)
        df_train["label"] = preprocess_labels(df_train["label"], TASK)
        X_train_, X_val_, _,_ = train_test_split(df_train, df_train["label"], test_size=0.25, random_state=1)
        train_file_names = X_train_['jobID'].values
        val_file_names = X_val_['jobID'].values
        train_labels = X_train_['label'].values
        val_labels = X_val_['label'].values

        # Convert them to TensorFlow tensors
        train_file_names_tensor = tf.constant(train_file_names)
        train_labels_tensor = tf.constant(train_labels, dtype=tf.int32)

        val_file_names_tensor = tf.constant(val_file_names)
        val_labels_tensor = tf.constant(val_labels, dtype=tf.int32)

        # Create a tf.data.Dataset
        train_dataset = tf.data.Dataset.from_tensor_slices((train_file_names_tensor, train_labels_tensor))
        train_dataset = train_dataset.map(parse_csv)

        val_dataset = tf.data.Dataset.from_tensor_slices((val_file_names_tensor, val_labels_tensor))
        val_dataset = val_dataset.map(parse_csv)      

        # Batch, shuffle, and prefetch the dataset
        train_dataset = train_dataset.batch(BS).prefetch(tf.data.AUTOTUNE)
        val_dataset = val_dataset.batch(BS).prefetch(tf.data.AUTOTUNE)

        for data_batch, label_batch in train_dataset.take(1):
            print("Data batch shape:", data_batch.shape)
            print("Label batch shape:", label_batch.shape)


        model = inceptionnext_1d_tiny(num_classes=1)
        # Build and train the model
        #model = build_inception_model(input_shape = (ecg_len,12), num_classes=4, clf=TASK, use_residual=USE_RESIDUAL, 
        #                              lr_init = LR_INIT, kernel_size=KERNEL_SIZE, bottleneck_size=BOTTLENECK_SIZE, nb_filters=NB_FILTERS)

        
        #model.fit(
        #    train_dataset,
        #    epochs=EPOCHS,
        #    steps_per_epoch=(len(X_train_) // BS),
        #    validation_data=val_dataset,
        #    validation_steps=(len(X_val_) // BS),
        #    verbose=1
        #) 
        


    elif FS == 100:    
        load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
        #load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

        X_dev = np.load(train_path)
        #X_test = np.load(test_path)
                

        X_train = X_dev[cv_split["Fold_1"]["Train"]]
        X_val = X_dev[cv_split["Fold_1"]["Val"]]


        print(f"Total number of ECGs in train set: {X_train.shape[0]}")
        print(f"Total number of ECGs in val set: {X_val.shape[0]}")
        #print(f"Total number of ECGs in test set: {X_test.shape[0]}")

         
        X_train, df_train = inclusion_exclusion_new(X_train, df_train, TASK)
        X_val, df_val = inclusion_exclusion_new(X_val, df_val, TASK)
        #X_test, df_test = inclusion_exclusion_new(X_test, df_test, TASK)

        print(f"Total number of ECGs in train set (after exclusions): {X_train.shape[0]}")
        print(f"Total number of ECGs in val set (after exclusions): {X_val.shape[0]}")
        #print(f"Total number of ECGs in test set (after exclusions): {X_val.shape[0]}")

        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="before_preprocessing")

        if RMV_BLW == True:
            print("Removing baseline wander..")
            X_train = remove_baseline_wander(X_train, fs = FS)
            X_val = remove_baseline_wander(X_val, fs = FS)
            plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal")
        
        if NOTCH_FILTER == True:
            print("Applying notch filter..")
            X_train = notch_filter(X_train)
            X_val = notch_filter(X_val)
            plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

        if STD_SCALE == True:
            print("Applying standard scaler..")
            X_train, X_val = scale_signals(X_train, X_val, "./models/scaler/" + model_str)
            plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale")



        y_train = df_train["label"]
        y_val = df_val["label"]
        #y_test = df_test["label"]

        y_train = preprocess_labels(y_train, TASK)
        y_val = preprocess_labels(y_val, TASK)
        #y_test = preprocess_labels(y_test, TASK)

        #X_train = process_ecg_signals(X_train,name="train")
        #X_val = process_ecg_signals(X_val, name="val")
        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="signal_quality_check")
        

        #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
        #X_val, y_val = exclude_flat_ecgs(X_val, y_val)        


        #X_train = scale_all_signals(X_train)
        #X_val = scale_all_signals(X_val)
        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="after_preprocessing")
        #X_train, X_val = preprocess_signals(X_train, X_val)
     
        if TASK == "task5":
            y_train = tf.keras.utils.to_categorical(y_train)
            y_val = tf.keras.utils.to_categorical(y_val)
            #y_test = tf.keras.utils.to_categorical(y_test)
        
        print(X_train.shape)
        print(y_train.shape)
        
        print("Klasser trening :",np.unique(y_train, return_counts=True))
        print("Klasser validering :",np.unique(y_val, return_counts=True))
        #print("Klasser test :",np.unique(y_test, return_counts=True))

        my_callbacks = []
        csv_logger = tf.keras.callbacks.CSVLogger("./reports/logs/" + model_str + ".csv")
        my_callbacks.append(csv_logger)



        if len(y_train.shape) == 1:
            num_classes = 1
        else:
           num_classes = y_train.shape[1]


        checkpoint_filepath = f'./temp_train/'
        os.makedirs(checkpoint_filepath, exist_ok=True)
        checkpoint_filepath += 'model.weights.h5'

        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_best_only=True,
            monitor=MONITOR_METRIC,
            mode=MONITOR_MODE,
            save_weights_only=True
        )
        my_callbacks.append(checkpoint_callback)

        if LR_SCHEDULE == True:
            lr_scheduler = tf.keras.callbacks.LearningRateScheduler(scheduler, verbose=1)

            my_callbacks.append(lr_scheduler)
    

        model = MetaNeXt1D()
        model.compile(optimizer = tf.keras.optimizers.AdamW(learning_rate = 0.001), loss = tf.keras.losses.BinaryFocalCrossentropy(), #loss = tf.keras.losses.CategoricalCrossentropy(), 
            metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC"),tf.keras.metrics.AUC(curve='PR',name="AUPRC"),
                    tf.keras.metrics.RecallAtPrecision(0.9, name="SensAtPrec"),tf.keras.metrics.SensitivityAtSpecificity(0.95, name="SensAtSpec")])

        history = model.fit(x=X_train, y=y_train, batch_size=BS, epochs=EPOCHS, steps_per_epoch=X_train.shape[0]/BS, 
        #history = model.fit(training_generator, epochs=EPOCHS, steps_per_epoch=X_train.shape[0]/BS, 
                            validation_data=(X_val,y_val), validation_steps=X_val.shape[0]/BS, 
                            callbacks=my_callbacks, shuffle=True,
                            verbose=1) 


        y_pred_probs = model.predict(X_val)
        if TASK == "task4":
            y_pred_probs = coral.ordinal_softmax(y_pred_probs)
            y_val = tf.keras.utils.to_categorical(y_val)

        if ((TASK == "task4") | (TASK == "task5")):
            metrics_data = []
            for class_index in range(4):
                precision, sensitivity, specificity = compute_metrics(y_val, y_pred_probs, class_index)
                print(f"Class {class_index}: Precision={precision:.2f}, Sensitivity={sensitivity:.2f}, Specificity={specificity:.2f}")
                metrics_data.append({
                "Class": class_index,
                "Precision": precision,
                "Sensitivity": sensitivity,
                "Specificity": specificity
                })
        
        else:
            metrics_data=[]
            y_pred = (y_pred_probs >= 0.5).astype(int)
            precision = precision_score(y_val.ravel(), y_pred.ravel())
            sensitivity = recall_score(y_val.ravel(), y_pred.ravel(), pos_label=1)
            specificity = recall_score(y_val.ravel(), y_pred.ravel(), pos_label=0)
            metrics_data.append({
                "Precision": precision,
                "Sensitivity": sensitivity,
                "Specificity": specificity
                })

        # Convert the list to a DataFrame
        metrics_df = pd.DataFrame(metrics_data)

        # Save the DataFrame to a CSV file
        metrics_df.to_csv(f"./reports/train_val_results/" + model_str + ".csv", index=False)
        shutil.rmtree("./temp_train/")


    

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
