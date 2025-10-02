import os
import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

with open('../JSON/alunos.json', 'r') as f:
    data = json.load(f)

X = []
y = []
aluno_info = []

for aluno in data:
    nome = aluno['nome']
    idade = aluno['idade']
    sexo = aluno['sexo']
    media = aluno['media']


    if 2.0 <= media <= 5.0:
        label = 0
    elif 5.5 <= media <= 6.0:
        label = 1
    else:
        continue 
        


    sexo_cod = 1 if sexo.upper() == 'M' else 0



    X.append([idade, sexo_cod, media])
    y.append(label)
    aluno_info.append((nome, idade, sexo))
    

X = np.array(X)
y = np.array(y)

# LOAD MODEL IF I NEED
model = load_model("../MODEL/school.keras")

# model = Sequential([
#     Dense(12, activation='relu', input_shape=(3,)),
#     Dense(8, activation='relu'),
#     Dense(1, activation='sigmoid')
# ])

# model.compile(optimizer=Adam(0.01),
#               loss='binary_crossentropy',
#               metrics=['accuracy'])

history = model.fit(X, y, epochs=100, batch_size=4, validation_split=0.2)

# model.save('../MODEL/school.keras')



print("\n📊 Resultado das previsões:\n")
for i, entrada in enumerate(X):
    nome, idade, sexo = aluno_info[i]
    pred = model.predict(np.array([entrada]), verbose=0)[0][0]
    status = "Aprovado ✅" if pred >= 0.6 else "Reprovado ❌"
    print(f"Nome: {nome}, Sexo: ({sexo}), Idade: {idade} → {status} ({pred:.2f})")

# PLOTAR
plt.plot(history.history['loss'], label='Loss - Treino')
plt.plot(history.history['val_loss'], label='Loss - Validação')
plt.title('Curva de Perda')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

plt.plot(history.history['accuracy'], label='Acurácia - Treino')
plt.plot(history.history['val_accuracy'], label='Acurácia - Validação')
plt.title('Curva de Acurácia')
plt.xlabel('Épocas')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()