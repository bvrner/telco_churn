# Análise e Predição de Churn de Clientes — Telecomunicações

## Sobre

Este projeto tem como objetivo investigar os fatores associados ao cancelamento de serviços por clientes de uma empresa de telecomunicações  e desenvolver modelos de Machine Learning capazes de identificar clientes com maior probabilidade estimada de cancelamento.

A partir de técnicas de análise exploratória, estatística e classificação supervisionada, buscamos compreender os padrões de comportamento associados ao churn e gerar informações que possam apoiar estratégias de retenção de clientes.

## Problema de Negócio

A perda de clientes representa um desafio para empresas de telecomunicações, pois pode comprometer a receita e aumentar os custos relacionados à aquisição de novos consumidores.

Nesse contexto, identificar características associadas ao cancelamento pode ajudar a empresa a reconhecer segmentos que merecem maior atenção e investigar oportunidades de melhoria na experiência dos clientes.

As principais questões investigadas foram:

-   Quais características estão mais associadas ao cancelamento?
    
-   O tempo de relacionamento influencia os padrões observados de churn?
    
-   Existem diferenças nas taxas de cancelamento entre os tipos de contrato e serviços de internet?
    
-   É possível desenvolver modelos capazes de identificar clientes com maior probabilidade estimada de cancelamento?
    
-   Como os resultados podem apoiar possíveis estratégias de retenção?
    

## Dataset

Foi utilizado o dataset **Telco Customer Churn**, disponibilizado pela IBM e distribuído por meio do Kaggle.

**Fonte:**  [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)


## Tecnologias e bibliotecas

As principais ferramentas utilizadas foram:

-   **Python:** linguagem de programação
    
-   **Pandas e NumPy:** manipulação e análise dos dados
    
-   **Matplotlib e Seaborn:** visualização de dados
    
-   **SciPy e Statsmodels:** análises e testes estatísticos
    
-   **Scikit-learn:** preparação dos dados, treinamento, validação e avaliação dos modelos
    
-   **Jupyter Notebook:** desenvolvimento e documentação das análises
    
-   **Git e GitHub:** versionamento e disponibilização do projeto
    

## Estrutura do projeto

```
telco_churn/
│
├── data/
│   └── raw/
│
├── src/
│   ├── 01_preparacao.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_modelagem.ipynb
│   └── 04_conclusao.ipynb
│
├── README.md
└── requirements.txt
```

## Metodologia

O desenvolvimento foi organizado em cinco etapas.

### 1. Entendimento e Processamento dos Dados

Inspeção inicial do conjunto de dados, identificação das variáveis, análise dos tipos de dados e verificação da qualidade das informações.

### 2. Análise Exploratória de Dados (EDA)

Investigação da distribuição das variáveis e das relações entre as características dos clientes e o churn.

Foram utilizadas estatísticas descritivas, visualizações e testes estatísticos para identificar diferenças e associações relevantes.

### 3. Preparação dos dados

Realização das transformações necessárias para utilização dos dados nos modelos de Machine Learning.

Entre os procedimentos adotados:

-   Conversão de `TotalCharges` para formato numérico
    
-   Tratamento dos 11 valores ausentes identificados após a conversão
    
-   Remoção da variável identificadora `customerID` do conjunto de preditores
    
-   Tratamento de variáveis categóricas e numéricas
    
-   Divisão estratificada entre treino e teste, com 80% dos dados para treino e 20% para teste
    

O pré-processamento foi implementado utilizando pipelines do Scikit-learn, incluindo imputação, padronização das variáveis numéricas e codificação das variáveis categóricas.

### 4. Modelagem

Foram desenvolvidos e comparados três modelos de classificação:

-   Regressão Logística
    
-   Árvore de Decisão
    
-   Random Forest
    

### 5. Avaliação dos modelos

A avaliação considerou as seguintes métricas:

-   Accuracy
    
-   Precision
    
-   Recall
    
-   F1-score
    
-   ROC-AUC
    
-   PR-AUC
    

Além disso, foram analisadas as matrizes de confusão, os coeficientes da Regressão Logística, os odds ratios e a importância das variáveis por permutação no Random Forest.

Também foi investigado o efeito de diferentes limiares de classificação sobre o equilíbrio entre precision e recall.

## Resultados

O Random Forest apresentou o melhor desempenho geral entre os modelos avaliados, embora tenha apresentado resultados próximos aos da Regressão Logística.

| Modelo | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|--------| ----------|--------|----------|---------|--------|
| Regressão Logística |	0,51 | 0,79 | 0,62 | 0,842 | 0,634  |
| Árvore de Decisão | 0,50 | 0,81 | 0,61 | 0,830 | 0,601    |
| Random Forest | 0,53 | 0,80 | 0,63 | 0,846 | 0,655        |

Por esse motivo, foi mantido como principal candidato para a identificação de clientes com maior probabilidade estimada de churn, enquanto a Regressão Logística foi considerada uma referência importante pela facilidade de interpretação.

### Avaliação Final do Random Forest

Com o limiar de classificação de 0,50, o modelo apresentou:

- Accuracy: 76%

- Precision: 53%

- Recall: 80%

- F1-score: 63%

- ROC-AUC: 0,846

- PR-AUC: 0,655

O modelo identificou 298 dos 374 clientes que efetivamente cancelaram o serviço no conjunto de teste, deixando de identificar 76 cancelamentos.


### Principais Variáveis Identificadas

A análise dos coeficientes da Regressão Logística e da importância por permutação do Random Forest destacou principalmente:

1.  `tenure`
    
2.  `InternetService`
    
3.  `Contract`
    
4.  `TotalCharges`
    

Essas variáveis apresentaram contribuições relevantes para a identificação do churn, reforçando os padrões observados durante a análise exploratória.

### Observações

É importante destacar limitações da nossa análise:
- o conjunto de dados oferece um retrato do comportamento de clientes sem um histórico de como estas variaram no tempo, o que limita a possibilidade de predição com base nestas informações.
- apesar dos bons resultados, nosso modelo apresentou uma taxa considerável de falsos positivos, o que poderia acarretar custos ao adota-lo num negócio real.
- por último e não menos importate, correlação não significa causalidade, os fatores encontrados não necessariamente são as fontes ou causas reais do churn.    

## Como executar o projeto

### Pré-requisitos

-   Python 3.14.11 ou superior
    
-   Git
    
-   Jupyter Notebook ou JupyterLab
    

### 1. Clonar o repositório

```
git clone https://github.com/bvrner/telco_churn
cd telco_churn
```

### 2. Criar e ativar um ambiente virtual

```
python -m venv .venv
```

No Linux/macOS:

```
source .venv/bin/activate
```

No Windows:

```
.venv\Scripts\activate
```

### 3. Instalar as dependências

```
pip install -r requirements.txt
```

### 4. Obter o dataset

Faça o download do dataset na página do [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) e coloque o arquivo CSV original na pasta `data/raw/`.

### 5. Executar os notebooks

Abra o Jupyter:

```
jupyter notebook
```

Execute os notebooks conforme a sequência numerada, começando pelo preparação dos dados e terminando na conclusão.
