import tensorflow as tf
import coral_ordinal as coral
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


class ROCMetric(tf.keras.metrics.Metric):
    """Computes mean absolute error for ordinal labels."""

    def __init__(
        self,
        num_classes = 4,
        corn_logits: bool = False,
        threshold: float = 0.5,
        curve = "ROC",
        name="AUROC",
        **kwargs
        ):
        """Creates a `MeanAbsoluteErrorLabels` instance.

        Args:
          corn_logits: if True, inteprets y_pred as CORN logits; otherwise (default)
            as CORAL logits.
          threshold: which threshold should be used to determine the label from
            the cumulative probabilities. Defaults to 0.5.
          name: name of metric.
          **kwargs: keyword arguments passed to parent Metric().
        """
        super().__init__(name=name, **kwargs)
        self._corn_logits = corn_logits
        self._threshold = threshold
        self.num_classes = num_classes
        self.count = self.add_weight(name="count", initializer="zeros")
        self.aucs = tf.keras.metrics.AUC(curve=curve,name=name, multi_label=True, num_labels=num_classes)

    def update_state(self, y_true, y_pred, sample_weight=None):

        cumprobs = coral.ordinal_softmax(y_pred)
        y_true = tf.one_hot(tf.cast(y_true[:, 0], tf.int32), depth=self.num_classes)
        y_true = tf.cast(y_true, cumprobs.dtype)
        self.aucs.update_state(y_true, cumprobs, sample_weight=sample_weight)

    def result(self):
        """
        Computes the average AUROC across all classes.
        """
        return self.aucs.result()

    def reset_state(self):
        """
        Resets all AUROC metrics.
        """
        self.aucs.reset_states()

def _inception_module(input_tensor, stride=1, activation='linear', use_bottleneck=True, kernel_size=40, bottleneck_size=32, nb_filters=32, parallel_b=3):

    if use_bottleneck and int(input_tensor.shape[-1]) > 1:
        input_inception = tf.keras.layers.Conv1D(filters=bottleneck_size, kernel_size=1,
                                              padding='same', activation=activation, use_bias=False)(input_tensor)
    else:
        input_inception = input_tensor

    # kernel_size_s = [3, 5, 8, 11, 17]
    kernel_size_s = [kernel_size // (2 ** i) for i in range(parallel_b)]

    conv_list = []

    for i in range(len(kernel_size_s)):
        conv_list.append(tf.keras.layers.Conv1D(filters=nb_filters, kernel_size=kernel_size_s[i],
                                              strides=stride, padding='same', activation=activation, use_bias=False)(
            input_inception))

    max_pool_1 = tf.keras.layers.MaxPool1D(pool_size=3, strides=stride, padding='same')(input_tensor)

    conv_6 = tf.keras.layers.Conv1D(filters=nb_filters, kernel_size=1,
                                  padding='same', activation=activation, use_bias=False)(max_pool_1)

    conv_list.append(conv_6)

    x = tf.keras.layers.Concatenate(axis=2)(conv_list)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation(activation='relu')(x)
    return x

def _shortcut_layer(input_tensor, out_tensor):
    shortcut_y = tf.keras.layers.Conv1D(filters=int(out_tensor.shape[-1]), kernel_size=1,
                                      padding='same', use_bias=False)(input_tensor)
    shortcut_y = tf.keras.layers.BatchNormalization()(shortcut_y)

    x = tf.keras.layers.Add()([shortcut_y, out_tensor])
    x = tf.keras.layers.Activation('relu')(x)
    return x

def build_inception_model(input_shape, num_classes, clf, depth=6, use_residual=True, lr_init = 0.001, kernel_size=40, bottleneck_size=32, nb_filters=32, lossfunc=tf.keras.losses.BinaryFocalCrossentropy(),parallel_b=3):
    if ((clf == "task1")|(clf == "task2")|(clf == "task3")|(clf == "task6")):
        clf = "binary"
    elif clf == "task4":
        clf = "ordinal"
    elif clf == "task5":
        clf = "cat"
    else:
        raise NameError('Undefined classification task')
    
    input_layer = tf.keras.layers.Input(input_shape)
    print("classes: " , num_classes)
    x = input_layer
    # Stem block
    if input_shape[0] > 1000:
        x = layers.Conv1D(64, kernel_size=4, strides=4, name="stem_conv")(x)
        x = layers.LayerNormalization(epsilon=1e-6, name="stem_layernorm")(x)
    input_res = x

    for d in range(depth):

        x = _inception_module(x,kernel_size = kernel_size, bottleneck_size=bottleneck_size, nb_filters=nb_filters, parallel_b=parallel_b)

        if use_residual and d % 3 == 2:
            x = _shortcut_layer(input_res, x)
            input_res = x

    gap_layer = tf.keras.layers.GlobalAveragePooling1D(name="feature_vector")(x)
    #dropout_layer_1 = tf.keras.layers.Dropout(0.5)(gap_layer)
    #dense_layer_1 = tf.keras.layers.Dense(128, activation="relu")(dropout_layer_1)
    #dropout_layer_2 = tf.keras.layers.Dropout(0.5)(dense_layer_1)
    #dense_layer_2 = tf.keras.layers.Dense(64, activation="relu")(dropout_layer_2)

    if clf == "binary":
        #output_layer = tf.keras.layers.Dense(units = num_classes ,activation="sigmoid")(dense_layer_2)
        output_layer = tf.keras.layers.Dense(units = num_classes ,activation="sigmoid")(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
        model.compile(optimizer = tf.keras.optimizers.AdamW(learning_rate = lr_init), loss = lossfunc, #loss = tf.keras.losses.CategoricalCrossentropy(), 
            metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC"),tf.keras.metrics.AUC(curve='PR',name="AUPRC"),
                    tf.keras.metrics.RecallAtPrecision(0.9, name="SensAtPrec"),tf.keras.metrics.SensitivityAtSpecificity(0.95, name="SensAtSpec")])

    elif clf == "cat":
        #output_layer = tf.keras.layers.Dense(units = num_classes ,activation="softmax")(dense_layer_2)
        output_layer = tf.keras.layers.Dense(units = num_classes ,activation="softmax")(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
        
        model.compile(optimizer = tf.keras.optimizers.AdamW(learning_rate = lr_init), loss = tf.keras.losses.CategoricalFocalCrossentropy(), #loss = tf.keras.losses.CategoricalCrossentropy(), 
            metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC", multi_label=True, num_labels=num_classes),tf.keras.metrics.AUC(curve='PR',name="AUPRC", multi_label=True, num_labels=num_classes)])

    elif clf == "ordinal":
        #output_layer = coral.CoralOrdinal(num_classes = 4)(dense_layer_2)
        output_layer = coral.CoralOrdinal(num_classes = 4)(gap_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
        
        model.compile(optimizer = tf.keras.optimizers.AdamW(learning_rate = lr_init), loss = coral.OrdinalCrossEntropy(), 
            metrics = [coral.MeanAbsoluteErrorLabels(name="mae"),ROCMetric(num_classes=4, name="AUROC", curve="ROC"),
                       ROCMetric(num_classes=4, name="AUPRC", curve="PR")])
    else:
        raise NameError('Undefined classification task')
        
    print("Inception model built.")
    print("num classes: ", num_classes)
    return model


class StochasticDepth(layers.Layer):
    def __init__(self, drop_path_rate, **kwargs):
        super().__init__(**kwargs)
        self.drop_path_rate = drop_path_rate

    def call(self, x, training=None):
        if training:
            keep_prob = 1 - self.drop_path_rate
            shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            random_tensor = keep_prob + tf.random.uniform(shape, 0, 1)
            random_tensor = tf.floor(random_tensor)
            return (x / keep_prob) * random_tensor
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"drop_path_rate": self.drop_path_rate})
        return config

class LayerScale(layers.Layer):
    def __init__(self, init_values, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.init_values = init_values
        self.projection_dim = projection_dim

    def build(self, input_shape):
        self.gamma = self.add_weight(
            shape=(self.projection_dim,),
            initializer=tf.keras.initializers.Constant(self.init_values),
            trainable=True,
        )

    def call(self, x):
        return x * self.gamma

    def get_config(self):
        config = super().get_config()
        config.update({"init_values": self.init_values, "projection_dim": self.projection_dim})
        return config



def ConvNeXtBlock(projection_dim, drop_path_rate=0.0, layer_scale_init_value=1e-6, name=None):
    def apply(inputs):
        x = inputs
        x = tf.keras.layers.DepthwiseConv1D(kernel_size=7, depth_multiplier = projection_dim//12, padding="same")(x)
        #x = tf.keras.layers.Permute((2,1))(x)
        #x = layers.Conv1D(
        #    filters=projection_dim,
        #    kernel_size=7,
        #    padding="same",
        #    groups=projection_dim,
        #    name=name + "_depthwise_conv",
        #)(x)
        #x = tf.keras.layers.Permute((2,1))(x)
        x = layers.LayerNormalization(epsilon=1e-6, name=name + "_layernorm")(x)
        x = layers.Dense(projection_dim * 4, name=name + "_pointwise_conv_1")(x)
        #x = layers.Conv1D(filters=projection_dim,kernel_size=1, padding="same",name=name + "_pointwise_conv_1")(x)
        x = layers.Activation("gelu", name=name + "_gelu")(x)
        x = layers.Dense(projection_dim, name=name + "_pointwise_conv_2")(x)
        #x = layers.Conv1D(filters=projection_dim,kernel_size=1, padding="same",name=name + "_pointwise_conv_2")(x)

        if layer_scale_init_value is not None:
            x = LayerScale(layer_scale_init_value, projection_dim, name=name + "_layer_scale")(x)
        if drop_path_rate:
            x = StochasticDepth(drop_path_rate, name=name + "_stochastic_depth")(x)
        return inputs + x

    return apply

def Head(num_classes=1000, classifier_activation=None, name=None):
    def apply(x):
        x = layers.GlobalAveragePooling1D(name=name + "_head_gap")(x)
        x = layers.LayerNormalization(epsilon=1e-6, name=name + "_head_layernorm")(x)
        x = layers.Dense(num_classes, activation=classifier_activation, name=name + "_head_dense")(x)
        return x

    return apply
#TODO: add option for ordinal clf also
def ConvNeXt1D(depths, projection_dims, drop_path_rate=0.0, layer_scale_init_value=6.6484e-06,
               input_shape=None, num_classes=4, classifier_activation="sigmoid"):
    
    inputs = layers.Input(shape=input_shape)
    x = inputs
    
    # Stem block
    x = layers.Conv1D(projection_dims[0], kernel_size=4, strides=4, name="stem_conv")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="stem_layernorm")(x)
    
    # Stochastic depth schedule
    depth_drop_rates = [float(x) for x in tf.linspace(0.0, drop_path_rate, sum(depths))]
    
    # Downsampling and ConvNeXt stages
    cur = 0
    for i, depth in enumerate(depths):
        if i > 0:
            x = layers.LayerNormalization(epsilon=1e-6, name=f"downsampling_layernorm_{i}")(x)
            x = layers.Conv1D(projection_dims[i], kernel_size=2, strides=2, name=f"downsampling_conv_{i}")(x)
        for j in range(depth):
            x = ConvNeXtBlock(projection_dim=projection_dims[i], 
                              drop_path_rate=depth_drop_rates[cur + j], 
                              layer_scale_init_value=layer_scale_init_value, 
                              name=f"stage_{i}_block_{j}")(x)
        cur += depth

    x = Head(num_classes=num_classes, classifier_activation=classifier_activation, name="head")(x)

    return Model(inputs, x, name="convnext_1d")

def build_convNeXt_model(input_shape, num_classes, clf="binary", lr_init = 0.001, drop_path_rate=0.15):
    if clf == "binary":
        model = ConvNeXt1D(
            depths=[1, 1, 3, 1], 
            projection_dims=[24, 48, 96, 192], 
            #projection_dims=[250, 125, 750, 1000], 
            drop_path_rate=drop_path_rate, 
            input_shape=input_shape,  
            num_classes=num_classes,
            classifier_activation="sigmoid"
        )

  
        return model

    elif clf == "cat":
        model = ConvNeXt1D(
        depths=[2, 2, 6, 2], 
        projection_dims=[48, 96 ,192, 384], 
        #projection_dims=[250, 125, 750, 1000], 
        drop_path_rate=drop_path_rate, 
        input_shape=input_shape,  
        num_classes=num_classes,
        classifier_activation="softmax"
    )
    
        model.compile(optimizer = tf.keras.optimizers.Adam(learning_rate = lr_init), loss = tf.keras.losses.CategoricalFocalCrossentropy(), #loss = tf.keras.losses.CategoricalCrossentropy(), 
            metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC", multi_label=True, num_labels=num_classes),tf.keras.metrics.AUC(curve='PR',name="AUPRC", multi_label=True, num_labels=num_classes)])

        return model
        
        
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import Activation

def se_block(input_tensor, reduction=16):
    """Squeeze-and-Excitation block."""
    filters = input_tensor.shape[-1]
    se = layers.GlobalAveragePooling1D()(input_tensor)
    se = layers.Reshape((1, filters))(se)
    se = layers.Dense(filters // reduction, activation='gelu', use_bias=False)(se)
    se = layers.Dense(filters, activation='sigmoid', use_bias=False)(se)
    return layers.multiply([input_tensor, se])


def residual_block(x, filters, stride=1):
    """Basic residual block with two 3x1 conv layers and identity shortcut."""
    shortcut = x
    
    # Check if we need to adjust the shortcut connection
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    
    # First convolution
    x = layers.Conv1D(filters, 5, strides=stride, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = Activation('gelu')(x)
    #x = GELU()(x)
    
    # Second convolution
    x = layers.Conv1D(filters, 3, strides=1, padding='same')(x)
    x = layers.BatchNormalization()(x)

    x = se_block(x)
    
    # Add shortcut and activate
    x = layers.Add()([x, shortcut])
    x = Activation('gelu')(x)
    #x = GELU()(x)
    
    return x

def build_xresnet101(input_shape, num_classes):
    """Build xresnet101 model for 1D ECG signal classification."""
    inputs = layers.Input(shape=input_shape)
    
    # Initial convolution
    x = layers.Conv1D(64, 9, strides=2, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = Activation('gelu')(x)
    #x = GELU()(x)
    #x = layers.MaxPool1D(3, strides=2, padding='same')(x)

    # Residual stages
    # Stage 1 (3 blocks)
    for _ in range(3):
        x = residual_block(x, 64)
    
    # Stage 2 (4 blocks)
    x = residual_block(x, 128, stride=2)
    for _ in range(3):
        x = residual_block(x, 128)
    
    # Stage 3 (23 blocks)
    x = residual_block(x, 256, stride=2)
    for _ in range(22):
        x = residual_block(x, 256)
    
    # Stage 4 (3 blocks)
    x = residual_block(x, 512, stride=2)
    for _ in range(2):
        x = residual_block(x, 512)
    
    # Final layers
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation='sigmoid')(x)
    
    return Model(inputs, outputs)



def build_inception_model_coronary(input_shape, depth=6, use_residual=True, lr_init = 0.001, kernel_size=40, bottleneck_size=32, nb_filters=32, lossfunc=tf.keras.losses.BinaryFocalCrossentropy(),parallel_b=3):

    
    input_layer = tf.keras.layers.Input(input_shape)
    x = input_layer
    # Stem block
    if input_shape[0] > 1000:
        x = layers.Conv1D(64, kernel_size=4, strides=4, name="stem_conv")(x)
        x = layers.LayerNormalization(epsilon=1e-6, name="stem_layernorm")(x)
    input_res = x

    for d in range(depth):

        x = _inception_module(x,kernel_size = kernel_size, bottleneck_size=bottleneck_size, nb_filters=nb_filters, parallel_b=parallel_b)

        if use_residual and d % 3 == 2:
            x = _shortcut_layer(input_res, x)
            input_res = x

    gap_layer = tf.keras.layers.GlobalAveragePooling1D(name="feature_vector")(x)



    stenosis_output = tf.keras.layers.Dense(units = 20 ,activation="sigmoid",name="stenosis")(gap_layer)
    culprit_output = tf.keras.layers.Dense(units = 5 ,activation="sigmoid",name="culprit")(gap_layer)

    model = tf.keras.models.Model(inputs=input_layer, outputs=[stenosis_output, culprit_output])

    # Compile with multi-loss
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=0.001),
        loss={
            "stenosis": tf.keras.losses.MeanSquaredError(),   # regression loss
            "culprit": tf.keras.losses.BinaryFocalCrossentropy()   # classification loss
        },
        loss_weights={"stenosis": 1.0, "culprit": 1.0},       # tune if needed
        metrics={
            "stenosis": [tf.keras.metrics.MeanAbsoluteError()],
            "culprit": [
                tf.keras.metrics.AUC(curve="ROC", name="AUROC",multi_label=True, num_labels=5),
                tf.keras.metrics.AUC(curve="PR", name="AUPRC",multi_label=True, num_labels=5),
            ],
        },
    )
    print("Inception model built.")

    return model

