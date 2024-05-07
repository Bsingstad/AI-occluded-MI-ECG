from tensorflow import tf
from kerastuner import HyperModel, BayesianOptimization, HyperParameter
from sklearn.model_selection import KFold
import numpy as np
import os

from model import _inception_module, _shortcut_layer




def cross_val_score(model_fn, x, y, cv=5):
    kf = KFold(n_splits=cv)
    outcomes = []

    for fold, (train_index, test_index) in enumerate(kf.split(x)):
        train_x, test_x = x[train_index], x[test_index]
        train_y, test_y = y[train_index], y[test_index]

        # Set up the model using the model function that uses hyperparameters
        model = model_fn()

        # Define the checkpoint directory and file
        checkpoint_filepath = f'models/fold_{fold + 1}/'
        os.makedirs(checkpoint_filepath, exist_ok=True)
        checkpoint_filepath += 'model-{epoch:02d}-{val_loss:.2f}.h5'

        # Create the ModelCheckpoint callback
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_best_only=True,
            monitor='val_loss',
            mode='min'
        )

        # Fit the model
        model.fit(train_x, train_y, validation_data=(test_x, test_y),
                  epochs=20, verbose=1, callbacks=[checkpoint_callback])
        
        # Load the best model for evaluation
        best_model = tf.keras.models.load_model(checkpoint_filepath)
        scores = best_model.evaluate(test_x, test_y, verbose=0)
        outcomes.append(scores[-1])  # Assuming the metric of interest is the last one

    return -np.mean(outcomes)  # Negative for maximization in Keras Tuner


def build_model(hp):
    input_layer = tf.keras.layers.Input((1000,12))
    x = input_layer
    input_res = input_layer
    for _ in range(6):
        x = _inception_module(x,
                            kernel_size=hp.Int('kernel_size', min_value=3, max_value=40, step=1),
                            bottleneck_size=hp.Int('bottleneck_size', min_value=16, max_value=64, step=1),
                            nb_filters=hp.Int('nb_filters', min_value=16, max_value=64, step=1))
        if hp.Boolean('use_residual'):
            x = _shortcut_layer(input_res, x)
            input_res = x

    gap_layer = tf.keras.layers.GlobalAveragePooling1D(name="feature_vector")(x)
    output_layer = tf.keras.layers.Dense(units=1, activation="sigmoid")(gap_layer)
    model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)

    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=hp.Choice('learning_rate', values=[1e-5, 1e-4, 1e-3, 1e-2])),
        loss=tf.keras.losses.BinaryFocalCrossentropy())

    return model

def model_builder(hp):
    return build_model(hp)


