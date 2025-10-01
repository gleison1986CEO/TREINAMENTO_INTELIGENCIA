import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

with open('../JSON/data.json', 'r') as f:
    data = json.load(f)

X = np.array([item['features'] for item in data])
y = np.array([item['label'] for item in data])

num_classes = len(set(y))
if num_classes > 2:
    y = to_categorical(y, num_classes)

model = Sequential([
    Dense(22, activation='relu', input_shape=(X.shape[1],)),
    Dense(8, activation='relu'),
    Dense(num_classes if num_classes > 2 else 1, activation='softmax' if num_classes > 2 else 'sigmoid')
])


model.compile(
    optimizer='adam',
    loss='categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy',
    metrics=['accuracy']
)


model.fit(X, y, epochs=150, batch_size=2, verbose=1)

model.save('../MODEL/my_model.h5')

_, accuracy = model.evaluate(X, y)
print('EXATIDÃO: %.2f' % (accuracy*100))
