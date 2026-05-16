import numpy as np
import tensorflow as tf

def prever_jogada_segura(tabuleiro_atual, modelo):

    tabuleiro = np.array(tabuleiro_atual)
    linhas, colunas = tabuleiro.shape
    total_celulas = linhas * colunas
    celulas_ocultas = int(np.sum(tabuleiro == -1))
    densidade_global = celulas_ocultas / total_celulas
    celula_escolhida = None
    maior_probabilidade = -1.0

    for i in range(linhas):

        for j in range(colunas):

            if tabuleiro[i, j] != -1:
                continue

            vizinhos = []

            for di in range(-2, 3):
                for dj in range(-2, 3):
                    if di == 0 and dj == 0:
                        continue  
                    ni, nj = i + di, j + dj
                    if 0 <= ni < linhas and 0 <= nj < colunas:
                        vizinhos.append(int(tabuleiro[ni, nj]))
                    else:
                        vizinhos.append(-1) 

            vizinhos.insert(12, -1)

            janela_5x5 = np.array(vizinhos).reshape(5, 5)

            valores_adaptados = janela_5x5 + 2

            tabuleiro_codificado = tf.keras.utils.to_categorical(
                valores_adaptados, num_classes=11
            )

            entrada_tabuleiro = tabuleiro_codificado.reshape(1, 5, 5, 11).astype(np.float32)
            entrada_densidade  = np.array([[densidade_global]], dtype=np.float32)

            predicao = modelo.predict(
                {'matriz_tabuleiro': entrada_tabuleiro,
                 'densidade_global': entrada_densidade},
                verbose=0
            )
            probabilidade_segura = float(predicao[0][0])

            if probabilidade_segura > maior_probabilidade:
                maior_probabilidade = probabilidade_segura
                celula_escolhida = (j, i) 

    if celula_escolhida is None:
        celula_escolhida = (colunas // 2, linhas // 2)

    print(f"Jogada: {celula_escolhida} | Prob segura: {maior_probabilidade:.3f}")
    return celula_escolhida