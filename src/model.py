from data_pre_processing import X_train, X_test, y_train, y_test
from tensorflow.keras import layers, models
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping


print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print(X_train.shape[1])

num_classes = len(np.unique(y_train))

early_stopping = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)


model = models.Sequential([
    layers.Input(shape=(X_train.shape[1],)),  
    layers.Dense(44, activation="relu"),
    layers.Dense(88, activation="relu"),
    layers.Dense(num_classes, activation="softmax") 
])


model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

model.fit(X_train, y_train, validation_split=0.2, epochs=30, batch_size=32, callbacks=[early_stopping])

