import os
os.environ["KERAS_BACKEND"] = "jax"
from qg_closure.precision import configure_keras_precision
import jax
import keras as k  # noqa

configure_keras_precision(k)
jnp = jax.numpy
kl = k.layers


@k.saving.register_keras_serializable()
class PeriodicPad2D(kl.Layer):
    def __init__(self, pad, data_format, **kwargs):
        super().__init__(**kwargs)
        self.pad = pad
        self.data_format = data_format

    def get_config(self):
        config = super().get_config()
        config.update({"pad": self.pad, "data_format": self.data_format})
        return config

    def call(self, inputs):
        batch_shape_len = len(inputs.shape) - 3
        if self.data_format == 'channels_last':
            return jnp.pad(inputs,
                           ((0, 0), ) * batch_shape_len
                           + ((self.pad, self.pad), ) * 2 + ((0, 0), ),
                           mode='wrap')
        elif self.data_format == 'channels_first':
            return jnp.pad(inputs,
                           ((0, 0), ) * batch_shape_len + ((0, 0), )
                           + ((self.pad, self.pad), ) * 2, mode='wrap')


def JamesNet(input_shape, output_channels, data_format='channels_first',
             batch_normalisation=False, hidden_layers=6, kernel_size=5):
    if batch_normalisation:
        use_bias = False
    else:
        use_bias = True

    network_input = kl.Input(input_shape)
    network_output = network_input
    layers = [network_output]
    for i in range(hidden_layers + 1):
        network_output = PeriodicPad2D((kernel_size - 1) // 2,
                                       data_format=data_format)(network_output)
        network_output = kl.Conv2D(
            64, kernel_size, activation=None, padding="valid",
            data_format=data_format, use_bias=use_bias)(network_output)
        if i > 0:
            if batch_normalisation:
                network_output = kl.BatchNormalization(axis=1)(network_output)
        if i < hidden_layers:
            network_output = kl.ReLU()(network_output)
        layers.append(network_output)
    layers = [kl.Conv2D(output_channels, 1, activation=None,
                        data_format=data_format)(layer) for layer in layers]
    network_output = kl.Add()(layers)
    model = k.models.Model(inputs=network_input, outputs=network_output)
    return model
