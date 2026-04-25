import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# 设置随机种子保证结果可复现
tf.random.set_seed(42)
np.random.seed(42)

# ==================== 1. 加载数据 ====================
data = pd.read_csv('LSTM-Multivariate_pollution.csv')

# ==================== 2. 数据预处理 ====================

# 2.1 处理缺失值
data['pollution'] = data['pollution'].ffill().bfill()

# 2.2 处理风向（类别变量 -> 独热编码）
data = pd.get_dummies(data, columns=['wnd_dir'], prefix='wind')

# 2.3 提取时间特征
data['date'] = pd.to_datetime(data['date'])
data['hour'] = data['date'].dt.hour
data['month'] = data['date'].dt.month

data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)
data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)

# 2.4 选择用于训练的特征列
feature_columns = [
    'pollution', 'dew', 'temp', 'press', 'wnd_spd', 'snow', 'rain',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
]
# 添加风向独热编码列
wind_cols = [col for col in data.columns if col.startswith('wind_')]
feature_columns.extend(wind_cols)

# 提取特征数据
features = data[feature_columns].copy()

# 2.5 检查并处理剩余缺失值
features = features.ffill().bfill()

# 2.6 归一化
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)

scaled_df = pd.DataFrame(scaled_features, columns=feature_columns)

# ==================== 3. 构造监督学习样本 ====================

def create_sequences(data, time_steps=24):
    """
    将时间序列数据转换为监督学习样本
    X: 过去time_steps小时的所有特征
    y: 下一小时的pollution值
    """
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data.iloc[i:i+time_steps].values)
        y.append(data.iloc[i+time_steps]['pollution'])
    return np.array(X), np.array(y)

TIME_STEPS = 24

X, y = create_sequences(scaled_df, TIME_STEPS)

# ==================== 4. 划分训练集、验证集、测试集 ====================
train_size = int(len(X) * 0.7)
val_size = int(len(X) * 0.15)

X_train = X[:train_size]
y_train = y[:train_size]

X_val = X[train_size:train_size+val_size]
y_val = y[train_size:train_size+val_size]

X_test = X[train_size+val_size:]
y_test = y[train_size+val_size:]

# ==================== 5. 构建LSTM模型 ====================

model = Sequential()

model.add(LSTM(units=64, return_sequences=True, input_shape=(TIME_STEPS, X_train.shape[2])))
model.add(Dropout(0.2))

model.add(LSTM(units=32, return_sequences=False))
model.add(Dropout(0.2))

model.add(Dense(units=16, activation='relu'))
model.add(Dropout(0.2))

model.add(Dense(units=1, activation='linear'))

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

model.summary()

# ==================== 6. 训练模型 ====================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# ==================== 7. 模型评估 ====================

y_pred = model.predict(X_test)

# 反归一化
pm25_scaler = MinMaxScaler()
pm25_scaler.fit(features[['pollution']])

y_test_original = pm25_scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_original = pm25_scaler.inverse_transform(y_pred)

mae = mean_absolute_error(y_test_original, y_pred_original)
rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
mse = mean_squared_error(y_test_original, y_pred_original)

print("\n========== Test Set Evaluation Results ==========")
print(f"MAE: {mae:.2f} ug/m^3")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f} ug/m^3")

# ==================== 8. 可视化 ====================

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(y_test_original[:200], label='True Value', alpha=0.7)
plt.plot(y_pred_original[:200], label='Predicted Value', alpha=0.7)
plt.xlabel('Time Step')
plt.ylabel('PM2.5 Concentration (ug/m^3)')
plt.title('Predicted vs True Values (First 200 Test Samples)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('lstm_air_quality_results.png', dpi=150)
plt.show()

plt.figure(figsize=(10, 4))
residuals = y_test_original.flatten() - y_pred_original.flatten()
plt.hist(residuals, bins=50, edgecolor='black')
plt.xlabel('Prediction Error (ug/m^3)')
plt.ylabel('Frequency')
plt.title('Prediction Residuals Distribution')
plt.grid(True)
plt.savefig('residuals_distribution.png', dpi=150)
plt.show()

# ==================== 9. 保存模型 ====================
model.save('lstm_air_quality_model.h5')
print("Model saved.")