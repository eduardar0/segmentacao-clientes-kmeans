# Segmentação de Clientes com Machine Learning

Este projeto implementa um sistema de **segmentação de clientes utilizando Machine Learning não supervisionado**.

O objetivo é identificar grupos de clientes com características semelhantes com base em informações como:

- Idade;
- Renda anual;
- Índice de gastos;
- Região.

Para realizar a segmentação, o projeto utiliza o algoritmo **K-Means**, combinado com técnicas de **padronização dos dados**, **redução de dimensionalidade com PCA** e **avaliação de clusters utilizando Silhouette Score**.

---

# Funcionalidades

- Leitura de uma base de dados de clientes.
- Conversão de variáveis categóricas em variáveis numéricas.
- Visualização da distribuição das principais características dos clientes.
- Padronização dos dados utilizando `StandardScaler`.
- Redução de dimensionalidade utilizando PCA.
- Análise de diferentes quantidades de clusters.
- Avaliação dos clusters utilizando Silhouette Score.
- Análise do número ideal de clusters através do Método do Cotovelo.
- Segmentação dos clientes utilizando K-Means.
- Visualização gráfica dos grupos de clientes.

---

# Estrutura do Projeto

```text
segmentacao-clientes/
│
├── main.py
├── segmentacao.csv
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Tecnologias Utilizadas

- Python 3
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

---

# Bibliotecas Utilizadas

## Pandas

Utilizada para:

- Leitura do arquivo CSV;
- Manipulação dos dados;
- Criação e manipulação de DataFrames.

---

## NumPy

Utilizada para operações numéricas e manipulação de arrays.

---

## Matplotlib

Utilizada para:

- Criação de histogramas;
- Visualização do Silhouette Score;
- Visualização do Método do Cotovelo;
- Visualização dos clusters de clientes.

---

## Scikit-Learn

Utilizada para:

- Padronização dos dados;
- Redução de dimensionalidade;
- Aplicação do algoritmo K-Means;
- Avaliação dos clusters.

---

# Base de Dados

O projeto utiliza o arquivo:

```text
segmentacao.csv
```

A base de dados deve conter informações sobre clientes.

Exemplo de colunas:

```text
customer_id
age
income
spending_score
region
```

Onde:

- `customer_id`: identificador único do cliente;
- `age`: idade do cliente;
- `income`: renda anual do cliente;
- `spending_score`: índice de gastos do cliente;
- `region`: região do cliente.

---

# Pré-processamento dos Dados

Antes da aplicação do algoritmo de clusterização, os dados passam por algumas etapas de preparação.

---

## Conversão de Variáveis Categóricas

A coluna `region` contém valores categóricos.

Para que o algoritmo consiga trabalhar com esses dados, é utilizado o One-Hot Encoding através de:

```python
pd.get_dummies()
```

Exemplo:

```python
df = pd.get_dummies(
    df,
    columns=["region"],
    drop_first=True
)
```

Esse processo transforma categorias em valores numéricos.

---

# Visualização Inicial dos Dados

O projeto gera histogramas para analisar a distribuição das principais características dos clientes.

São analisadas:

- Distribuição de idades;
- Distribuição de renda anual;
- Distribuição do índice de gastos.

Essas visualizações ajudam a entender o comportamento geral dos dados antes da aplicação do algoritmo de Machine Learning.

---

# Seleção das Variáveis

A coluna `customer_id` é removida antes do treinamento:

```python
X = df.drop(
    columns=["customer_id"]
)
```

O identificador do cliente não possui valor relevante para a formação dos grupos, portanto não deve influenciar a segmentação.

---

# Padronização dos Dados

Os dados são padronizados utilizando:

```python
StandardScaler()
```

Exemplo:

```python
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

A padronização é importante porque as variáveis possuem escalas diferentes.

Por exemplo:

```text
Idade              → dezenas
Renda              → milhares
Índice de gastos   → valores menores
```

Sem a padronização, variáveis com números maiores poderiam influenciar desproporcionalmente o resultado do K-Means.

---

# Redução de Dimensionalidade com PCA

O projeto utiliza:

```python
PCA(n_components=0.95)
```

O PCA reduz a quantidade de dimensões mantendo aproximadamente **95% da variância dos dados**.

```python
pca = PCA(
    n_components=0.95
)

X_pca = pca.fit_transform(
    X_scaled
)
```

O número de componentes principais é exibido:

```python
print(
    f"Número de componentes principais: {X_pca.shape[1]}"
)
```

O PCA ajuda a:

- Reduzir a dimensionalidade dos dados;
- Remover redundâncias;
- Facilitar a visualização;
- Melhorar a eficiência do processamento.

---

# Algoritmo K-Means

O algoritmo utilizado para realizar a segmentação é o:

```text
K-Means
```

O K-Means agrupa clientes com características semelhantes em diferentes clusters.

Cada cliente é associado ao cluster cujo centroide está mais próximo.

---

# Escolha do Número de Clusters

O projeto testa diferentes quantidades de clusters:

```python
cluster_range = range(
    2,
    10
)
```

Isso significa que são avaliadas quantidades de:

```text
2 clusters
3 clusters
4 clusters
5 clusters
6 clusters
7 clusters
8 clusters
9 clusters
```

---

# Silhouette Score

Para avaliar a qualidade dos agrupamentos, é utilizado o:

```python
silhouette_score()
```

O Silhouette Score mede o quão bem cada cliente está posicionado dentro do seu cluster.

De forma geral:

- Valores próximos de `1`: boa separação entre os clusters;
- Valores próximos de `0`: clusters sobrepostos;
- Valores negativos: possíveis clientes posicionados em clusters inadequados.

O código calcula o score para cada quantidade de clusters:

```python
silhouette_scores.append(
    silhouette_score(
        X_pca,
        kmeans.labels_
    )
)
```

Os resultados são exibidos:

```python
for k, sil_score in zip(
    cluster_range,
    silhouette_scores
):

    print(
        f"Clusters: {k}, "
        f"Silhouette Score: {sil_score:.4f}"
    )
```

---

# Método do Cotovelo

Também é calculada a inércia dos clusters.

A inércia representa a soma das distâncias entre os pontos e os centroides de seus respectivos clusters.

```python
inertia.append(
    kmeans.inertia_
)
```

O gráfico do Método do Cotovelo ajuda a identificar um ponto em que o aumento da quantidade de clusters deixa de gerar uma melhora significativa.

---

# Definição do Número de Clusters

Após analisar os resultados, o projeto define:

```python
k = 4
```

Isso significa que os clientes serão divididos em quatro grupos.

O modelo é criado:

```python
kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)
```

E aplicado aos dados:

```python
df["cluster"] = kmeans.fit_predict(
    X_pca
)
```

Cada cliente recebe um número de cluster.

Exemplo:

```text
Cliente 1 → Cluster 0
Cliente 2 → Cluster 2
Cliente 3 → Cluster 1
Cliente 4 → Cluster 3
```

---

# Visualização dos Clusters

Após a segmentação, os clientes são visualizados em um gráfico utilizando os dois primeiros componentes principais do PCA.

```python
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df["cluster"],
    cmap="viridis",
    alpha=0.7,
    edgecolors="black"
)
```

Cada cor representa um cluster diferente.

O gráfico permite visualizar como os grupos de clientes estão distribuídos.

---

# Fluxo do Projeto

```text
Leitura do CSV
      │
      ▼
Conversão de Variáveis Categóricas
      │
      ▼
Visualização dos Dados
      │
      ▼
Remoção do Customer ID
      │
      ▼
Padronização dos Dados
      │
      ▼
Aplicação do PCA
      │
      ▼
Teste de Diferentes Quantidades de Clusters
      │
      ▼
Cálculo do Silhouette Score
      │
      ▼
Análise do Método do Cotovelo
      │
      ▼
Escolha do Número de Clusters
      │
      ▼
Aplicação do K-Means
      │
      ▼
Segmentação dos Clientes
      │
      ▼
Visualização dos Clusters
```

---

# Como Configurar o Projeto

## 1. Clonar o Repositório

```bash
git clone https://github.com/SEU_USUARIO/segmentacao-clientes.git

cd segmentacao-clientes
```

---

# 2. Criar um Ambiente Virtual

Como distribuições Linux baseadas em Debian podem impedir a instalação de pacotes diretamente no Python do sistema devido ao PEP 668, é recomendado utilizar um ambiente virtual.

## Linux/macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

## Windows

```bash
python -m venv venv

venv\Scripts\activate
```

---

# 3. Instalar as Dependências

Com o ambiente virtual ativado:

```bash
pip install -r requirements.txt
```

O arquivo `requirements.txt` deve conter:

```text
pandas
numpy
matplotlib
scikit-learn
```

---

# 4. Executar o Projeto

Execute:

```bash
python main.py
```

Ou, no Linux:

```bash
python3 main.py
```

O programa irá:

1. Carregar o arquivo `segmentacao.csv`;
2. Converter a variável categórica `region`;
3. Exibir histogramas das variáveis;
4. Padronizar os dados;
5. Aplicar PCA;
6. Testar diferentes quantidades de clusters;
7. Calcular o Silhouette Score;
8. Exibir o gráfico do Silhouette Score;
9. Exibir o gráfico do Método do Cotovelo;
10. Aplicar o algoritmo K-Means;
11. Adicionar o cluster de cada cliente ao DataFrame;
12. Exibir a visualização final da segmentação.

---

# Exemplo de Saída

O programa exibe os resultados do Silhouette Score:

```text
Clusters: 2, Silhouette Score: 0.XXXX
Clusters: 3, Silhouette Score: 0.XXXX
Clusters: 4, Silhouette Score: 0.XXXX
Clusters: 5, Silhouette Score: 0.XXXX
```

Também são gerados:

- Histograma de distribuição de idades;
- Histograma de distribuição de renda;
- Histograma do índice de gastos;
- Gráfico do Silhouette Score;
- Gráfico do Método do Cotovelo;
- Gráfico final da segmentação dos clientes.

---

# Possíveis Aplicações

A segmentação de clientes pode ser utilizada para:

- Marketing direcionado;
- Criação de campanhas personalizadas;
- Identificação de clientes de alto valor;
- Estratégias de retenção;
- Análise de comportamento de consumo;
- Personalização de ofertas;
- Identificação de diferentes perfis de clientes.

---

# Autor

Projeto desenvolvido para fins de estudo e prática de Machine Learning não supervisionado utilizando Python, K-Means, PCA e técnicas de análise de clusters.# segmentacao-clientes-kmeans
