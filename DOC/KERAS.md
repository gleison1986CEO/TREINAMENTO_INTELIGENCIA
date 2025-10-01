# Exemplos comuns de funções de ativação usadas em Dense:

relu (Rectified Linear Unit):

f(x)=max⁡(0,x)
f(x)=max(0,x)
Muito usada em camadas ocultas. É rápida e ajuda com o problema do gradiente.

sigmoid:

f(x)=11+e−x
f(x)=
1+e
−x
1
	​


Saída entre 0 e 1, usada para problemas de classificação binária.

softmax:
Usada na última camada para classificação multiclasse. Converte valores em probabilidades que somam 1.

tanh:

f(x)=tanh⁡(x)
f(x)=tanh(x), saída entre -1 e 1, também para camadas ocultas.

# epochs

Mais epochs significa que o modelo tem mais chances de aprender os padrões dos dados.

Mas epochs demais podem causar overfitting (o modelo “decorar” demais os dados e não generalizar bem).

Poucos epochs podem causar underfitting (modelo não aprende o suficiente).