# PCV - Estrutura Modular em Python
---

### P-VND x B-VND:
* Teste de Wilcoxon pareado não rejeita a igualdade das médias de custo. Consideramos as abordagens iguais.
* O teste aponta diferença nos tempos médios. P-VND tem tempo médio menor em todas as instâncias menos uma. Consideramos mais eficiente
**Escolhemos o P-VND**


## 📁 Estrutura de Arquivos

```text
src/
├── __init__.py                 # Exportações do pacote principal
├── config.py                   # Caminhos, sementes (1000 a 1019) e parâmetros padrão
├── data_loader.py              # Leitura da planilha Excel e montagem das 12 instâncias
├── cost.py                     # Funções de custo (calcular_custo e calcular_custo_opt)
├── constructive.py             # Heurísticas Construtivas (VMP e IMB)
├── local_search.py             # Vizinhanças (shift, swap, inversão), Primeira Melhoria e VND
├── wrappers.py                 # Funções auxiliares de chamada (m_vmp, m_imb, m_ga, etc.)
├── metaheuristics/
│   ├── __init__.py             # Exportações das metaheurísticas
│   ├── gvns.py                 # Perturbações (shaking) e loop principal do GVNS
│   ├── genetic.py              # Operadores (seleção, OX, inversão, renovação) e Algoritmo Genético
│   └── memetic.py              # Algoritmo Memético (GA + Busca Local em descendentes)
├── experiments/
│   ├── __init__.py             # Exportações dos módulos de experimentação
│   ├── exp_hc_bl.py            # Experimento 1: HC + Buscas Locais Sequenciais (Pipe-VND)
│   ├── exp_hc_buscas_locais.py # Experimento 2: HC + Buscas Locais Individuais (swap, shift, inversão)
│   ├── exp_hc_pipe_vnd.py      # Experimento 3: HC + Pipe-VND
│   ├── exp_hc_vnd.py           # Experimento 4: HC + Basic-VND
│   ├── exp_gvns.py             # Experimento 5: GVNS com múltiplas sementes
│   ├── exp_ga_memetico.py      # Experimento 6: Comparativo GA vs. Memético
│   └── exp_consolidado.py      # Experimento 7: Tabela Consolidada (CSV e Excel)
├── main.py                     # CLI central para execução dos experimentos
└── README.md                   # Esta documentação
```

---

## Como Executar

### 1. Executando via CLI Central (`main.py`)

O script `main.py` permite executar qualquer etapa individual ou todo o fluxo:

```bash
# Execução rápida de teste (instâncias km_6 e min_6 com 2 seeds)
python src/main.py --quick --exp all

# Executar apenas Heurísticas Construtivas + Buscas Locais
python src/main.py --exp hc_bl

# Executar apenas Heurísticas Construtivas + Buscas Locais Individuais
python src/main.py --exp hc_buscas_locais

# Executar apenas Heurísticas Construtivas + Pipe-VND
python src/main.py --exp hc_pipe_vnd

# Executar apenas Heurísticas Construtivas + Basic-VND
python src/main.py --exp hc_basic_vnd

# Executar apenas GVNS (todas as 12 instâncias, 20 seeds)
python src/main.py --exp gvns

# Executar GVNS em instâncias específicas (ex: instâncias 11 e 12)
python src/main.py --exp gvns --instances 11 12

# Executar Comparativo GA vs Memético
python src/main.py --exp ga_memetico

# Gerar tabela consolidada a partir dos resultados salvos
python src/main.py --exp consolidado
```

### 2. Executando os Módulos de Experimento Individualmente

Cada script em `src/experiments/` pode ser executado diretamente como script autônomo:

```bash
# Experimento HC + BL
python src/experiments/exp_hc_bl.py

# Experimento HC + Buscas Locais Individuais
python src/experiments/exp_hc_buscas_locais.py

# Experimento HC + Pipe-VND
python src/experiments/exp_hc_pipe_vnd.py

# Experimento HC + Basic-VND
python src/experiments/exp_hc_vnd.py

# Experimento GVNS (suporta flags --instances, --seeds, --quick)
python src/experiments/exp_gvns.py --quick

# Experimento GA vs Memético (suporta flags --tags, --seeds, --quick)
python src/experiments/exp_ga_memetico.py --quick

# Consolidação Final
python src/experiments/exp_consolidado.py
```

---

## Mapeamento das Instâncias

| ID | Nome Interno | Tag | Vértices | Matriz |
|---|---|---|---|---|
| 1 | `problema_1_km` | `km_48` | 48 | Distância (Km) |
| 2 | `problema_2_min` | `min_48` | 48 | Tempo (Minutos) |
| 3 | `problema_3_km` | `km_36` | 36 | Distância (Km) |
| 4 | `problema_4_min` | `min_36` | 36 | Tempo (Minutos) |
| 5 | `problema_5_km` | `km_24` | 24 | Distância (Km) |
| 6 | `problema_6_min` | `min_24` | 24 | Tempo (Minutos) |
| 7 | `problema_7_km` | `km_12` | 12 | Distância (Km) |
| 8 | `problema_8_min` | `min_12` | 12 | Tempo (Minutos) |
| 9 | `problema_9_km` | `km_7` | 7 | Distância (Km) |
| 10 | `problema_10_min` | `min_7` | 7 | Tempo (Minutos) |
| 11 | `problema_11_km` | `km_6` | 6 | Distância (Km) |
| 12 | `problema_12_min` | `min_6` | 6 | Tempo (Minutos) |

---

## ⚙️ Métodos e Parâmetros Implementados

1. **Heurísticas Construtivas:**
   - **VMP (Vizinho Mais Próximo):** escolhe gulosamente o vértice de menor custo a partir do vértice atual.
   - **IMB (Inserção Mais Barata):** constrói subciclo e insere o vértice na posição de menor acréscimo de custo.

2. **Buscas Locais:**
   - Vizinhanças: `shift`, `swap`, `inversao` (estilo 2-opt).
   - Estratégia: Primeira Melhoria (*First Improvement*).
   - Pipe-VND: percorre sequencialmente as vizinhanças sem reiniciar em $k=0$ ao encontrar melhoria.
   - Basic-VND: reinicia na vizinhança $k=0$ sempre que há melhoria.

3. **GVNS (General Variable Neighborhood Search):**
   - Perturbações (Shaking): `swap_random`, `shift_random`, `inversao_random` aplicados aleatoriamente $k$ vezes.
   - $k_{max} = 3$, iterações = 20, 20 seeds (1000 a 1019).

4. **Algoritmo Genético (GA):**
   - População Inicial: 40 indivíduos (composta pelos melhores de VMP, IMB, VMP+BL, IMB+BL e soluções aleatórias sem duplicatas).
   - Seleção: Elitismo e Torneio.
   - Crossover: Order Crossover (OX) com suporte a 1-ponto e uniforme.
   - Mutação: Mutação por inversão com taxa de $0.4$ (40%).
   - Renovação: Elitismo, Torneio e Roleta.
   - Execução padrão: 100 gerações.

5. **Algoritmo Memético (AM):**
   - População Inicial e Crossover idênticos ao GA.
   - Mutação com taxa de $0.3$ (30%).
   - Probabilidade de busca local no descendente: $0.2$ (20%) via buscas locais de primeira melhoria.
   - Execução padrão: 20 gerações.
