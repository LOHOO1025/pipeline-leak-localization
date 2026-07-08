"""
LSTM-based Time Series Prediction Model for Flow Anomaly Detection.

This module provides an LSTM model that can be configured via a JSON
config file to stack LSTM, Dense, and Dropout layers for time series
forecasting. The prediction residuals are used with dynamic thresholds
for anomaly detection.

Usage:
    import json
    from lstm_transformer import Model, DataLoader

    configs = json.load(open('config.json', 'r'))
    data = DataLoader('data/flow.csv', split=0.8, cols=['flow'])
    model = Model()
    model.build_model(configs)
    model.train(x, y, epochs=50, batch_size=32, save_dir='./saved_models')
    predictions = model.predict_point_by_point(x_test)
"""

import os
import datetime as dt
import numpy as np
import pandas as pd
from numpy import newaxis

from keras.layers import Dense, Activation, Dropout, LSTM
from keras.models import Sequential, load_model
from keras.callbacks import EarlyStopping, ModelCheckpoint


class Timer:
    """Simple timer for measuring elapsed wall-clock time."""

    def __init__(self):
        self.start_dt = None

    def start(self):
        self.start_dt = dt.datetime.now()

    def stop(self):
        end_dt = dt.datetime.now()
        print('Time taken: %s' % (end_dt - self.start_dt))


class DataLoader:
    """
    Data loader for time series CSV files.

    Splits data into train/test sets, normalizes via percentage change,
    and generates sliding-window sequences for LSTM training.

    Args:
        filename: Path to CSV file.
        split:    Train/test split ratio (e.g., 0.8).
        cols:     Column names to use as features.
    """

    def __init__(self, filename, split, cols):
        dataframe = pd.read_csv(filename)
        i_split = int(len(dataframe) * split)
        self.data_train = dataframe.get(cols).values[:i_split]
        self.data_test = dataframe.get(cols).values[i_split:]
        self.len_train = len(self.data_train)
        self.len_test = len(self.data_test)
        self.len_train_windows = None

    def get_test_data(self, seq_len, normalise):
        data_windows = []
        for i in range(self.len_test - seq_len):
            data_windows.append(self.data_test[i:i + seq_len])

        data_windows = np.array(data_windows).astype(float)
        data_windows = self.normalise_windows(
            data_windows, single_window=False
        ) if normalise else data_windows

        x = data_windows[:, :-1]
        y = data_windows[:, -1, [0]]
        return x, y

    def get_train_data(self, seq_len, normalise):
        data_x, data_y = [], []
        for i in range(self.len_train - seq_len):
            x, y = self._next_window(i, seq_len, normalise)
            data_x.append(x)
            data_y.append(y)
        return np.array(data_x), np.array(data_y)

    def generate_train_batch(self, seq_len, batch_size, normalise):
        i = 0
        while i < (self.len_train - seq_len):
            x_batch, y_batch = [], []
            for b in range(batch_size):
                if i >= (self.len_train - seq_len):
                    yield np.array(x_batch), np.array(y_batch)
                    i = 0
                x, y = self._next_window(i, seq_len, normalise)
                x_batch.append(x)
                y_batch.append(y)
                i += 1
            yield np.array(x_batch), np.array(y_batch)

    def _next_window(self, i, seq_len, normalise):
        window = self.data_train[i:i + seq_len]
        window = self.normalise_windows(
            window, single_window=True
        )[0] if normalise else window
        x = window[:-1]
        y = window[-1, [0]]
        return x, y

    def normalise_windows(self, window_data, single_window=False):
        """
        Normalise each window by percentage change relative to its first value.
        """
        normalised_data = []
        window_data = [window_data] if single_window else window_data
        for window in window_data:
            normalised_window = []
            for col_i in range(window.shape[1]):
                if window[0, col_i] == 0:
                    baseline = np.mean(window[:, col_i])
                    normalised_col = [
                        ((float(p) / baseline) - 1) if baseline != 0 else 0.0
                        for p in window[:, col_i]
                    ]
                else:
                    normalised_col = [
                        ((float(p) / float(window[0, col_i])) - 1)
                        for p in window[:, col_i]
                    ]
                normalised_window.append(normalised_col)
            normalised_window = np.array(normalised_window).T
            normalised_data.append(normalised_window)
        return np.array(normalised_data)


class Model:
    """
    Configurable LSTM model for time series prediction.

    Architecture is defined via a JSON config with a list of layer specs.
    Supports training with early stopping and model checkpointing.

    Example config snippet:
        {
            "model": {
                "layers": [
                    {"type": "lstm", "neurons": 50, "input_timesteps": 30,
                     "input_dim": 1, "return_seq": true},
                    {"type": "dropout", "rate": 0.2},
                    {"type": "lstm", "neurons": 100, "return_seq": false},
                    {"type": "dense", "neurons": 1, "activation": "linear"}
                ],
                "loss": "mse",
                "optimizer": "adam",
                "save_dir": "./saved_models"
            },
            "data": { ... },
            "training": { ... }
        }
    """

    def __init__(self):
        self.model = Sequential()

    def load_model(self, filepath):
        print('[Model] Loading model from file %s' % filepath)
        self.model = load_model(filepath)

    def build_model(self, configs):
        timer = Timer()
        timer.start()

        for layer in configs['model']['layers']:
            neurons = layer.get('neurons')
            dropout_rate = layer.get('rate')
            activation = layer.get('activation')
            return_seq = layer.get('return_seq')
            input_timesteps = layer.get('input_timesteps')
            input_dim = layer.get('input_dim')

            if layer['type'] == 'dense':
                self.model.add(Dense(neurons, activation=activation))
            if layer['type'] == 'lstm':
                self.model.add(LSTM(
                    neurons,
                    input_shape=(input_timesteps, input_dim),
                    return_sequences=return_seq
                ))
            if layer['type'] == 'dropout':
                self.model.add(Dropout(dropout_rate))

        self.model.compile(
            loss=configs['model']['loss'],
            optimizer=configs['model']['optimizer']
        )

        print('[Model] Model Compiled')
        timer.stop()
        return self.model

    def train(self, x, y, epochs, batch_size, save_dir):
        timer = Timer()
        timer.start()
        print('[Model] Training Started')
        print('[Model] %s epochs, %s batch size' % (epochs, batch_size))

        save_fname = os.path.join(
            save_dir,
            '%s-e%s.h5' % (
                dt.datetime.now().strftime('%d%m%Y-%H%M%S'), str(epochs)
            )
        )
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=2),
            ModelCheckpoint(
                filepath=save_fname, monitor='val_loss', save_best_only=True
            )
        ]
        self.model.fit(
            x, y,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            validation_split=0.1
        )
        self.model.save(save_fname)

        print('[Model] Training Completed. Model saved as %s' % save_fname)
        timer.stop()
        return save_fname

    def predict_point_by_point(self, data, debug=False):
        if debug:
            print('[Model] Predicting Point-by-Point...')
            print('Input shape:', np.array(data).shape)

        predicted = self.model.predict(data)

        if debug:
            print('Output shape:', np.array(predicted).shape)

        predicted = np.reshape(predicted, (predicted.size,))
        return predicted

    def predict_sequences_multiple(self, data, window_size, prediction_len,
                                   debug=False):
        """
        Multi-step recursive prediction: each prediction is fed back as
        input for the next time step.
        """
        if not debug:
            print('[Model] Predicting Sequences Multiple...')
            prediction_seqs = []
            for i in range(int(len(data) / prediction_len)):
                curr_frame = data[i * prediction_len]
                predicted = []
                for j in range(prediction_len):
                    predicted.append(
                        self.model.predict(curr_frame[newaxis, :, :])[0, 0]
                    )
                    curr_frame = curr_frame[1:]
                    curr_frame = np.insert(
                        curr_frame, [window_size - 2], predicted[-1], axis=0
                    )
                prediction_seqs.append(predicted)
            return prediction_seqs
        else:
            print('[Model] Predicting Sequences Multiple...')
            prediction_seqs = []
            for i in range(int(len(data) / prediction_len)):
                print(data.shape)
                curr_frame = data[i * prediction_len]
                print(curr_frame)
                predicted = []
                for j in range(prediction_len):
                    predict_result = self.model.predict(
                        curr_frame[newaxis, :, :]
                    )
                    print(predict_result)
                    final_result = predict_result[0, 0]
                    predicted.append(final_result)
                    curr_frame = curr_frame[1:]
                    print(curr_frame)
                    curr_frame = np.insert(
                        curr_frame, [window_size - 2], predicted[-1], axis=0
                    )
                    print(curr_frame)
                prediction_seqs.append(predicted)
            return prediction_seqs

    def predict_sequence_full(self, data, window_size):
        print('[Model] Predicting Sequences Full...')
        curr_frame = data[0]
        predicted = []
        for i in range(len(data)):
            predicted.append(
                self.model.predict(curr_frame[newaxis, :, :])[0, 0]
            )
            curr_frame = curr_frame[1:]
            curr_frame = np.insert(
                curr_frame, [window_size - 2], predicted[-1], axis=0
            )
        return predicted

    def calculate_residuals(self, y_true, y_pred):
        """Compute residuals: Rt = X_observed - X_predicted."""
        return y_true.flatten() - y_pred.flatten()
