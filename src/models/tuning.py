from tensorflow import tf
from kerastuner import HyperModel, BayesianOptimization, HyperParameter

from model import _inception_module, _shortcut_layer

class InceptionHyperModel(HyperModel):
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes

    def build(self, hp):
        input_layer = tf.keras.layers.Input(self.input_shape)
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
        output_layer = tf.keras.layers.Dense(units=self.num_classes, activation="softmax")(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)

        # Compile the model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=hp.Choice('learning_rate', values=[1e-5, 1e-4, 1e-3, 1e-2])),
            loss=tf.keras.losses.BinaryFocalCrossentropy(),
            metrics=[tf.keras.metrics.AUC(curve='ROC',name="AUROC")])

        return model