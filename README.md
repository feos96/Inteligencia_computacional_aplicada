# Meus trabalhos de Inteligência Computacional Aplicada

Este repositório reúne os projetos desenvolvidos na disciplina de **Inteligência Computacional Aplicada**. Os trabalhos foram organizados em três frentes: sistemas de inferência fuzzy, classificadores baseados em distância e redes neurais artificiais.

Os notebooks foram desenvolvidos em Python, principalmente no Google Colab, utilizando bibliotecas como NumPy, pandas, Matplotlib, scikit-learn e scikit-fuzzy.

## 1. Lógica fuzzy

A pasta [`logica_fuzzy`](logica_fuzzy/) contém dois sistemas de controle baseados em regras fuzzy. Em ambos, as variáveis de entrada são convertidas em graus de pertinência, as regras são avaliadas e a saída é obtida por defuzzificação.

### Sistema fuzzy para estacionamento

No primeiro trabalho, foi proposto simular um sistema de inferência fuzzy para estacionamento. O modelo recebe duas entradas:

- `x`, no intervalo de 0 a 100;
- `phi`, no intervalo de -136 a 315.

A saída é `theta`, definida no intervalo de -30 a 30. Foram utilizados cinco conjuntos fuzzy para `x`, sete para `phi` e sete para `theta`, com funções de pertinência triangulares e trapezoidais. A combinação dos conjuntos de entrada forma **35 regras fuzzy**.

Na simulação salva no notebook, com `x = 35` e `phi = -10`, os resultados foram:

| Versão | Defuzzificação | Saída `theta` |
|---|---|---:|
| Original | Centroide | 9,6116 |
| Modificada | Bissetriz | 7,9789 |

Portanto, para a mesma entrada, a troca do método de defuzzificação alterou o valor final calculado pelo sistema.

Arquivos:

- [`Sistema_Inferência_Fuzzy_Estacionamento.ipynb`](logica_fuzzy/Sistema_Infer%C3%AAncia_Fuzzy_Estacionamento.ipynb)
- [`Sistema_Inferência_Fuzzy_Estacionamento_Modified.ipynb`](logica_fuzzy/Sistema_Infer%C3%AAncia_Fuzzy_Estacionamento_Modified.ipynb)

### Sistema fuzzy para guindaste

O segundo sistema fuzzy calcula uma potência a partir de duas entradas:

- `distancia`, no intervalo de 0 a 10;
- `angulo`, no intervalo de -45 a 45.

A saída `potencia` varia de 0 a 25. Na versão original, foram definidos três conjuntos para cada variável. As funções de pertinência da distância são gaussianas; as do ângulo, trapezoidais; e as da potência, triangulares. O sistema possui três regras principais e utiliza o método do centroide.

Para `distancia = 3` e `angulo = 30`, a saída salva foi **16,7345**.

Na versão modificada, a distância e o ângulo passaram a ter cinco conjuntos fuzzy cada, e uma quarta regra foi acrescentada. Nessa simulação, as entradas também foram alteradas para `distancia = 2` e `angulo = -45`, resultando em uma potência de **4,5542**. Como as entradas não são as mesmas, esse valor não deve ser interpretado como uma comparação direta entre as duas versões.

Arquivos:

- [`Sistema_de_Inferência_Fuzzy_Guindaste.ipynb`](logica_fuzzy/Sistema_de_Infer%C3%AAncia_Fuzzy_Guindaste.ipynb)
- [`Sistema_de_Inferência_Fuzzy_Guindaste_With__Modifications_.ipynb`](logica_fuzzy/Sistema_de_Infer%C3%AAncia_Fuzzy_Guindaste_With__Modifications_.ipynb)

## 2. Classificadores DMC, NN e KNN

A pasta [`classificadores_knn`](classificadores_knn/) contém experimentos de classificação com os conjuntos de dados **Iris** e **Wine**. Foram comparados:

- **DMC**, implementado com `NearestCentroid`;
- **Nearest Neighbor (NN)**, equivalente ao KNN com `k = 1`;
- **KNN** com `k = 3`, `k = 5` e `k = 7`.

Todos utilizaram distância euclidiana. Em cada experimento, o procedimento de divisão entre treino e teste foi repetido **50 vezes**, com 80% dos dados para treinamento e 20% para teste, mantendo a proporção das classes por estratificação. O desempenho foi avaliado pela média e pelo desvio-padrão da acurácia, além das matrizes de confusão somadas ao longo das repetições.

### Iris

O conjunto Iris possui **150 amostras**, quatro atributos e três classes: *setosa*, *versicolor* e *virginica*. O experimento foi realizado com os quatro atributos e, depois, somente com dois atributos.

| Classificador | 4 atributos | 2 atributos |
|---|---:|---:|
| DMC | 92,60% ± 3,94% | **96,73% ± 2,90%** |
| NN (`k = 1`) | 95,60% ± 3,59% | 95,93% ± 3,71% |
| KNN (`k = 3`) | 96,00% ± 3,01% | 95,47% ± 3,74% |
| KNN (`k = 5`) | 96,27% ± 3,13% | 96,20% ± 3,37% |
| KNN (`k = 7`) | **97,00% ± 2,80%** | 96,20% ± 3,37% |

Com todos os atributos, o melhor resultado médio foi do KNN com `k = 7`. Com dois atributos, o DMC apresentou a maior acurácia média.

Arquivo: [`IRIS_DATA.ipynb`](classificadores_knn/IRIS_DATA.ipynb)

### Wine

O conjunto Wine possui **178 amostras**, 13 atributos químicos e três classes. Além do experimento com todos os atributos, foi preparada uma versão com cinco atributos selecionados: `malic_acid`, `alcalinity_of_ash`, `ash`, `nonflavanoid_phenols` e `color_intensity`.

Na execução salva, a normalização com `StandardScaler` estava comentada, portanto os classificadores utilizaram os valores originais dos atributos.

| Classificador | Todos os atributos | Versão chamada de “5 features” |
|---|---:|---:|
| DMC | 72,17% ± 6,39% | 78,67% ± 6,03% |
| NN (`k = 1`) | **74,72% ± 7,17%** | **94,22% ± 3,07%** |
| KNN (`k = 3`) | 71,44% ± 6,23% | 93,78% ± 3,48% |
| KNN (`k = 5`) | 70,06% ± 6,90% | 93,39% ± 3,96% |
| KNN (`k = 7`) | 70,78% ± 6,90% | 92,11% ± 4,60% |

> **Observação sobre a execução salva:** na matriz chamada de “5 features”, a coluna `target` também foi mantida entre as entradas do classificador. Por isso, os valores dessa coluna estão influenciados pela própria resposta e **não devem ser comparados diretamente** com os resultados obtidos com todos os atributos. Para uma comparação válida, o experimento precisa ser executado novamente removendo `target` da matriz de entrada.

Arquivo: [`WINE_DATA.ipynb`](classificadores_knn/WINE_DATA.ipynb)

## 3. Perceptron simples e MLP

A pasta [`PS_MLP`](PS_MLP/) contém a implementação manual de um **perceptron simples (PS)** e de uma rede **MLP** (*Multilayer Perceptron*), sem utilizar os estimadores prontos de redes neurais do scikit-learn.

Os experimentos foram preparados para dois conjuntos de dados:

- **Coluna vertebral** (`column_3C.csv`): 310 amostras, seis atributos e três classes — Normal, Hérnia e Espondilolistese.
- **Dermatologia** (`derm.csv`): 366 amostras, 34 atributos e seis classes. No código específico desse conjunto, as oito amostras sem idade são removidas.

### Perceptron simples

O perceptron foi implementado com função de ativação degrau e uma saída para cada classe. A taxa de aprendizado foi de `0,01`. O código define 100 épocas para o conjunto da coluna vertebral e 500 épocas para o conjunto de dermatologia.

Depois do treinamento inicial, o modelo salvo foi avaliado em 50 novas divisões dos dados, com 70% para treino e 30% para teste. Na tabela final registrada no notebook, os resultados foram:

| Conjunto avaliado | Acurácia média | Desvio-padrão |
|---|---:|---:|
| Treino | 96,04% | 0,67% |
| Teste | 96,20% | 1,54% |

Arquivo: [`PS.ipynb`](PS_MLP/PS.ipynb)

### Rede MLP

A MLP foi implementada manualmente com NumPy. A arquitetura possui uma camada oculta com ativação sigmoide e camada de saída com softmax. O treinamento utiliza entropia cruzada e gradiente descendente. Antes do treinamento, os atributos são padronizados com `StandardScaler` e as classes são convertidas para o formato *one-hot*.

As configurações definidas no notebook foram:

| Conjunto | Neurônios ocultos | Taxa de aprendizado | Épocas |
|---|---:|---:|---:|
| Coluna vertebral | 16 | 0,01 | 500 |
| Dermatologia | 10 | 0,001 | 500 |

Após o treinamento, os pesos obtidos foram avaliados em 50 novas divisões com 80% dos dados para treino e 20% para teste. A tabela final salva no notebook apresentou:

| Conjunto avaliado | Acurácia média | Desvio-padrão |
|---|---:|---:|
| Treino | 87,45% | 0,87% |
| Teste | 87,29% | 3,48% |

Arquivo: [`MLP.ipynb`](PS_MLP/MLP.ipynb)

## Estrutura do repositório

```text
.
├── logica_fuzzy/
│   ├── Sistema_Inferência_Fuzzy_Estacionamento.ipynb
│   ├── Sistema_Inferência_Fuzzy_Estacionamento_Modified.ipynb
│   ├── Sistema_de_Inferência_Fuzzy_Guindaste.ipynb
│   └── Sistema_de_Inferência_Fuzzy_Guindaste_With__Modifications_.ipynb
├── classificadores_knn/
│   ├── IRIS_DATA.ipynb
│   └── WINE_DATA.ipynb
└── PS_MLP/
    ├── PS.ipynb
    ├── MLP.ipynb
    ├── column_3C.csv
    └── derm.csv
```

## Como executar

Os notebooks foram preparados para execução no Google Colab. Em geral, basta abrir o notebook desejado e executar as células na ordem.

Alguns cuidados são necessários:

- nos notebooks fuzzy, a primeira célula instala o `scikit-fuzzy`;
- no notebook Iris, os arquivos de entrada utilizados no Colab não estão incluídos neste repositório;
- nos notebooks `PS.ipynb` e `MLP.ipynb`, é preciso enviar os arquivos `column_3C.csv` e `derm.csv` para o ambiente de execução e escolher qual conjunto será utilizado;
- como algumas divisões e inicializações são aleatórias e nem todas possuem semente fixa, os resultados podem variar entre execuções.
