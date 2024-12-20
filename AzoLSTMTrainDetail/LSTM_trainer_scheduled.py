import os
import time
from datetime import date
import numpy as np
import tensorflow
import matplotlib.pyplot as plt
import keras
import math
import tensorflow as tf
import gc

def create_directory(path):
    os.makedirs(path)

nowday = date.today()
nowday = str(nowday)+"-r0"
for round in range(0,16):
    if (os.path.exists(str(nowday)) == False):
        create_directory(str(nowday))
        fdate = open("date.txt","w")
        fdate.write(str(nowday))
        break
    else:
        nowday = nowday[:-1]
        nowday = nowday + str(round)

f10 = open("./" + str(nowday) + "/loss.log", "w")
dataset_x = np.load("./data_storage/data_rho.npy")
dataset_y = np.load("./data_storage/data_y.npy")
dataset_descirbe = np.load("./data_storage/data_describe.npy")
dataset_velo = np.load("./data_storage/data_velo.npy")
dataset_new_rho = dataset_x[:, 31:32, 0:4]
dataset_new_rho = dataset_new_rho.reshape(dataset_new_rho.shape[0], 4)
print(dataset_descirbe.shape, dataset_velo.shape, dataset_x.shape, dataset_y.shape)
print(dataset_x[0][0])

# 下面开始网络搭建

desc_input = keras.Input(shape=(dataset_descirbe.shape[1], dataset_descirbe.shape[2], dataset_descirbe.shape[3]),
                            name="describe")
desc_features = keras.layers.Dense(units=3, input_dim=3, activation="tanh", name="desc_SOAP")(desc_input)
desc_features = keras.layers.Reshape(target_shape=(dataset_descirbe.shape[1], 3*dataset_descirbe.shape[2]  ))(desc_features)
desc_features = keras.layers.Dense(units=15, input_dim=2, activation="tanh", name="desc_dense")(desc_features)

rho_input = keras.Input(shape=(dataset_x.shape[1], dataset_x.shape[2]), name="rho_and_Epot")

velo_input = keras.Input(shape=(dataset_velo.shape[1], dataset_velo.shape[2], dataset_velo.shape[3]),
                         name="velocity_and_mass")
velo_features = keras.layers.Dense(units=3, input_dim=3, activation="tanh", name="velo")(
    velo_input)
velo_features = keras.layers.Reshape(target_shape=(dataset_velo.shape[1], 3*dataset_velo.shape[2] ))(velo_features)
velo_features = keras.layers.Dense(units=15, input_dim=2, activation="tanh", name="velo_dense")(velo_features)
LSTM_size = 96
x = keras.layers.concatenate([desc_features, rho_input, velo_features])

x_transposed = tf.transpose(x, perm=[0, 2, 1])
Q = x_transposed
K = x_transposed
V = x_transposed
layer = keras.layers.MultiHeadAttention(num_heads=4, key_dim=int(dataset_velo.shape[1]))
x_transposed = layer(Q, K, V)
x = tf.transpose(x_transposed, perm=[0, 2, 1])

x = keras.layers.LSTM(units=LSTM_size, return_sequences="Ture", activation="tanh", name="First_LSTM", )(x)
# x = keras.layers.Attention(use_scale="Ture")([x, x])
x = keras.layers.LSTM(units=LSTM_size, return_sequences="Ture", activation="tanh", name="Second_LSTM", )(x)
# x = keras.layers.Attention(use_scale="Ture")([x, x])
x = keras.layers.LSTM(units=LSTM_size, return_sequences="Ture", activation="tanh", name="Extra_LSTM", )(x)
# x = keras.layers.Attention(use_scale="Ture")([x, x])
#x = keras.layers.LSTM(units=LSTM_size, return_sequences="Ture", activation="tanh", name="Extra2_LSTM")(x)
# x = keras.layers.Attention(use_scale="Ture")([x, x])
x = keras.layers.LSTM(units=LSTM_size, return_sequences="Ture", activation="tanh", name="Third_LSTM", )(x)
# x = keras.layers.Attention(use_scale="Ture")([x, x])
x = keras.layers.Dense(4, )(x)

x_transposed = tf.transpose(x, perm=[0, 2, 1])
Q = x_transposed
K = x_transposed
V = x_transposed
layer = keras.layers.MultiHeadAttention(num_heads=4, key_dim=int(dataset_velo.shape[1]))
x_transposed = layer(Q, K, V)
x = tf.transpose(x_transposed, perm=[0, 2, 1])

x = keras.layers.Reshape(target_shape=(4 * dataset_velo.shape[1],))(x)
priority_pred = keras.layers.Dense(4, name="priority_pred", )(x)
model = keras.Model(inputs=[desc_input, rho_input, velo_input],
                    outputs={"priority": priority_pred}, )
model.summary()
# tensorflow.keras.utils.plot_model(model, to_file='model_last.png', show_shapes=True)
# 下面开始训练
# Adam?
'''model.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=1e-3, epsilon=1e-7),
    loss=[tf.keras.losses.mse], loss_weights=[1.0], )'''
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=[tf.keras.losses.mse], loss_weights=[1.0], )

epo = 6
history = model.fit(
    {"describe": dataset_descirbe, "rho_and_Epot": dataset_x, "velocity_and_mass": dataset_velo},
    {"priority": dataset_y},
    epochs=epo,
    batch_size=6,verbose=2

)
model.save("./" + str(nowday) + "/model" + str(0) + ".h5")
f10.write("model"+str(0)+" loss:"+str(history.history['loss'])+"\n")
del history
gc.collect()
for round in range(1, 15):
    epo = 1
    history = model.fit(
        {"describe": dataset_descirbe, "rho_and_Epot": dataset_x, "velocity_and_mass": dataset_velo},
        {"priority": dataset_y},
        epochs=epo,
        batch_size=6, verbose=2)
    model.save("./" + str(nowday) + "/model" + str(round) + ".h5")
    f10.write("model" + str(round) + " loss:" + str(history.history['loss']) + "\n")
    del history
    gc.collect()