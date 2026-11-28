import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.preprocessing import MinMaxScaler

LOOKBACK = 14

def build_model(kind, n_features):
    inputs = layers.Input((LOOKBACK, n_features))
    if kind == 'LSTM':
        x = layers.LSTM(32)(inputs)
    else:
        x = layers.Dense(16)(inputs)
        # Flatten retains time order; attention also receives an explicit time feature.
        attention = layers.MultiHeadAttention(num_heads=2, key_dim=8)(x, x)
        x = layers.LayerNormalization()(x + attention)
        ff = layers.Dense(32, activation='relu')(x)
        ff = layers.Dense(16)(ff)
        x = layers.LayerNormalization()(x + ff)
        x = layers.Flatten()(x)
    outputs = layers.Dense(3)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

def window(values):
    # A normalized position feature lets attention distinguish time steps.
    return np.column_stack([values, np.linspace(0, 1, LOOKBACK)])

def forecast(values, kind, horizon=14):
    tf.keras.utils.set_random_seed(42)
    values = np.asarray(values, dtype=np.float32)
    split = int(len(values)*0.8)
    scaler = MinMaxScaler().fit(values[:split])
    scaled = scaler.transform(values)
    X = np.array([window(scaled[i-LOOKBACK:i]) for i in range(LOOKBACK,len(values))], dtype=np.float32)
    y = scaled[LOOKBACK:]
    cut = split-LOOKBACK
    model = build_model(kind, X.shape[-1])
    model.fit(X[:cut], y[:cut], epochs=20, batch_size=32, verbose=0, shuffle=False)
    predictions = np.maximum(0, scaler.inverse_transform(model.predict(X[cut:], verbose=0)))
    actual = values[split:]
    baseline = values[split-1:-1]
    rmse = np.sqrt(np.mean((actual-predictions)**2, axis=0))
    baseline_rmse = np.sqrt(np.mean((actual-baseline)**2, axis=0))
    # Refit on all observed history only after measuring holdout performance.
    scaler = MinMaxScaler().fit(values)
    scaled = scaler.transform(values)
    X = np.array([window(scaled[i-LOOKBACK:i]) for i in range(LOOKBACK,len(values))], dtype=np.float32)
    model = build_model(kind, X.shape[-1])
    model.fit(X, scaled[LOOKBACK:], epochs=20, batch_size=32, verbose=0, shuffle=False)
    history = scaled[-LOOKBACK:].copy()
    future = []
    for _ in range(horizon):
        pred = model(window(history)[None].astype(np.float32), training=False).numpy()[0]
        raw = np.maximum(0, scaler.inverse_transform(pred[None])[0])
        future.append(raw)
        history = np.vstack([history[1:], scaler.transform(raw[None])[0]])
    return np.array(future), rmse, baseline_rmse
