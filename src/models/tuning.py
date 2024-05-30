import tensorflow as tf
from sklearn.model_selection import KFold
import numpy as np
import os
import shutil
import coral_ordinal as coral
from tensorflow.keras import backend as K


def ordinal_roc_auc(y_true, y_pred):
    def auc(y_true, y_pred):
        sorted_indices = tf.argsort(y_pred)
        y_true_sorted = tf.gather(y_true, sorted_indices)
        true_positive_rate = tf.cumsum(y_true_sorted) / (tf.reduce_sum(y_true_sorted) + K.epsilon())
        false_positive_rate = tf.cumsum(1 - y_true_sorted) / (tf.reduce_sum(1 - y_true_sorted) + K.epsilon())
        auc_value = tf.reduce_sum((false_positive_rate[1:] - false_positive_rate[:-1]) * 
                                  (true_positive_rate[1:] + true_positive_rate[:-1]) / 2)
        return auc_value

    def cumulative_probs_to_classes(cum_probs):
        probs = cum_probs[:, :-1] - cum_probs[:, 1:]
        return tf.argmax(probs, axis=-1)

    # Ensure the y_pred and y_true are of the same shape
    y_true = K.cast(K.flatten(y_true), 'float32')
    
    # Convert cumulative logits to cumulative probabilities
    cum_probs = tf.math.sigmoid(y_pred)
    
    # Get the predicted class from the cumulative probabilities
    y_pred_class = cumulative_probs_to_classes(cum_probs)
    
    # Convert y_true to one-hot encoding
    y_true = tf.one_hot(K.cast(y_true, 'int32'), 4)
    
    auc_total = 0.0
    for i in range(4):
        auc_total += auc(y_true[:, i], y_pred_class)
    
    return auc_total / 4



from src.models.model import _inception_module, _shortcut_layer


def cross_val_score(model_fn, x, y, hp, task, cv=5):
    if task == "task1":
        CLF = "binary"
    elif task == "task2":
        CLF = "binary"
    elif task == "task3":
        CLF = "binary"
    elif task == "task4":
        CLF = "ordinal"
    elif task == "task5":
        CLF = "cat"
    elif task == "task6":
        CLF = "binary"
    kf = KFold(n_splits=cv)
    outcomes = []

    for fold, (train_index, test_index) in enumerate(kf.split(x)):
        train_x, test_x = x[train_index], x[test_index]
        train_y, test_y = y[train_index], y[test_index]

        # Set up the model using the model function that uses hyperparameters
        model = model_fn(hp, clf=CLF)

        # Define the checkpoint directory and file
        checkpoint_filepath = f'./cv_models/fold_{fold + 1}/'
        os.makedirs(checkpoint_filepath, exist_ok=True)
        checkpoint_filepath += 'model.h5'

        if CLF == "ordinal":
            MONITOR_METRIC = "val_loss"
            MONITOR_MODE = "min"
        else: 
            MONITOR_METRIC = "val_AUROC"
            MONITOR_MODE = "max"

        # Create the ModelCheckpoint callback
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_best_only=True,
            monitor=MONITOR_METRIC,
            mode=MONITOR_MODE
        )

        # Fit the model
        model.fit(train_x, train_y, validation_data=(test_x, test_y),
                  epochs=15, verbose=1, callbacks=[checkpoint_callback])
        
        # Load the best model for evaluation
        best_model = tf.keras.models.load_model(checkpoint_filepath)
        scores = best_model.evaluate(test_x, test_y, verbose=0)
        outcomes.append(scores[-1])  # Assuming the metric of interest is the last one
    shutil.rmtree("./cv_models/")
    return np.mean(outcomes)
    


def build_model(hp, clf="binary"):
    print("Build " + clf + " model..")
    input_layer = tf.keras.layers.Input((1000,12))
    x = input_layer
    input_res = input_layer
    for _ in range(hp.Int('depth', min_value=3, max_value=12, step=3, default=6)):
        x = _inception_module(x,
                            #kernel_size=40,
                            kernel_size=hp.Int('kernel_size', min_value=6, max_value=60, step=1, default = 40),
                            bottleneck_size=hp.Int('bottleneck_size', min_value=16, max_value=64, step=1, default = 32),
                            nb_filters=hp.Int('nb_filters', min_value=16, max_value=64, step=1, default = 32))
        if hp.Boolean('use_residual', default=True):
            x = _shortcut_layer(input_res, x)
            input_res = x

    gap_layer = tf.keras.layers.GlobalAveragePooling1D(name="feature_vector")(x)

    if clf == "binary":
        output_layer = tf.keras.layers.Dense(units = 1 ,activation="sigmoid")(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=hp.Choice('learning_rate', values=[1e-5, 1e-4, 1e-3, 1e-2], default=1e-3)),
            loss=tf.keras.losses.BinaryFocalCrossentropy(), metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC")])
    
    elif clf == "cat":
        output_layer = tf.keras.layers.Dense(units = 4 ,activation="softmax")(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=hp.Choice('learning_rate', values=[1e-5, 1e-4, 1e-3, 1e-2], default=1e-3)),
            loss=tf.keras.losses.CategoricalFocalCrossentropy(), metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC", multi_label=True, num_labels=4)])

    elif clf == "ordinal":
        output_layer = coral.CoralOrdinal(num_classes = 4)(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
        model.compile(optimizer=tf.keras.optimizers.Adam(
            learning_rate=hp.Choice('learning_rate', values=[1e-5, 1e-4, 1e-3, 1e-2], default=1e-3)),
            loss=coral.OrdinalCrossEntropy(), metrics=[ordinal_roc_auc])

    return model

def model_builder(hp, clf="binary"):
    return build_model(hp, clf)


