#!/bin/zsh
# run_tuning_ag_am.zsh
#
# Executa o tuning irace para o Algoritmo Genético (AG) e o Algoritmo
# Memético (AM) em sequência, salvando saídas isoladas por algoritmo.
#
# Uso:
#   ./run_tuning_ag_am.zsh                    # executa os dois
#   ./run_tuning_ag_am.zsh ag                 # executa só o AG
#   ./run_tuning_ag_am.zsh am                 # executa só o AM
#   ./run_tuning_ag_am.zsh ag am              # executa os dois (igual ao padrão)
#
# Para execuções longas (horas), rode em tmux:
#   tmux new -s tuning
#   ./run_tuning_ag_am.zsh
#   # Ctrl+B, D para desanexar; tmux attach -t tuning para retomar

set -euo pipefail
zmodload zsh/datetime
# ============================================================================
# Configuração
# ============================================================================

PROJECT_ROOT="${HOME}/ufrn/tcc/PCV/src"
TUNING_DIR="${PROJECT_ROOT}/tuning"
OUTPUT_DIR="${TUNING_DIR}/output"

# Mapeamento nome → arquivo de cenário
typeset -A SCENARIO_MAP
SCENARIO_MAP=(
    ag  "scenario_genetic.txt"
    am  "scenario_memetic.txt"
)

# Quais algoritmos rodar (padrão: todos, na ordem definida)
if (( $# == 0 )); then
    TARGETS=(ag am)
else
    TARGETS=("$@")
fi

# ============================================================================
# Verificações iniciais
# ============================================================================

echo "============================================="
echo " Tuning irace — AG e AM"
echo "============================================="
echo " Projeto:     ${PROJECT_ROOT}"
echo " Tuning dir:  ${TUNING_DIR}"
echo " Output dir:  ${OUTPUT_DIR}"
echo " Algoritmos:  ${TARGETS[*]}"
echo ""

# irace disponível?
if ! command -v irace >/dev/null 2>&1; then
    echo "ERRO: 'irace' não encontrado no PATH." >&2
    echo "Instale com: R -e 'install.packages(\"irace\")'" >&2
    exit 1
fi

# target-runner executável?
if [[ ! -x "${TUNING_DIR}/target-runner" ]]; then
    echo "ERRO: ${TUNING_DIR}/target-runner não é executável." >&2
    echo "Execute: chmod +x ${TUNING_DIR}/target-runner" >&2
    exit 1
fi

# instances-list.txt presente?
if [[ ! -f "${TUNING_DIR}/instances-list.txt" ]]; then
    echo "ERRO: ${TUNING_DIR}/instances-list.txt não encontrado." >&2
    exit 1
fi

# Cada alvo válido?
for name in "${TARGETS[@]}"; do
    if (( ! ${+SCENARIO_MAP[$name]} )); then
        echo "ERRO: alvo desconhecido '$name'. Use: ag, am" >&2
        exit 1
    fi
    if [[ ! -f "${TUNING_DIR}/${SCENARIO_MAP[$name]}" ]]; then
        echo "ERRO: cenário não encontrado: ${TUNING_DIR}/${SCENARIO_MAP[$name]}" >&2
        exit 1
    fi
done

mkdir -p "${OUTPUT_DIR}"

# ============================================================================
# Execução sequencial
# ============================================================================

typeset -i TOTAL_START=${EPOCHSECONDS}
typeset -a RESULTS_SUMMARY

for name in "${TARGETS[@]}"; do
    scenario_file="${SCENARIO_MAP[$name]}"
    scenario_path="${TUNING_DIR}/${scenario_file}"
    out_dir="${OUTPUT_DIR}/${name}"
    stdout_log="${out_dir}/stdout.log"

    mkdir -p "${out_dir}"

    echo "---------------------------------------------"
    echo " Tuning: ${name}"
    echo "   Cenário:  ${scenario_path}"
    echo "   Saída:    ${out_dir}"
    echo "   Início:   $(date '+%Y-%m-%d %H:%M:%S')"
    echo "---------------------------------------------"

    typeset -i START=${EPOCHSECONDS}

    # Executa a partir do TUNING_DIR (por causa dos paths relativos no
    # scenario.txt), mas redireciona a saída do irace (irace.Rdata,
    # irace_results.txt, etc.) para out_dir via --exec-dir.
    # O stdout/stderr do irace é capturado por tee para stdout.log.
    (
        cd "${TUNING_DIR}"
        irace --scenario "${scenario_path}" \
              --exec-dir "${out_dir}" 2>&1 \
            | tee "${stdout_log}"
    )

    typeset -i ELAPSED=$(( EPOCHSECONDS - START ))
    typeset elapsed_fmt=$(printf '%02d:%02d:%02d' \
        $(( ELAPSED / 3600 )) \
        $(( (ELAPSED % 3600) / 60 )) \
        $(( ELAPSED % 60 )))

    echo ""
    echo " Concluído em ${ELAPSED}s (${elapsed_fmt})"
    echo ""

    RESULTS_SUMMARY+=("${name}: ${out_dir} (${ELAPSED}s)")
done

# ============================================================================
# Sumário final
# ============================================================================

typeset -i TOTAL_ELAPSED=$(( EPOCHSECONDS - TOTAL_START ))
typeset total_fmt=$(printf '%02d:%02d:%02d' \
    $(( TOTAL_ELAPSED / 3600 )) \
    $(( (TOTAL_ELAPSED % 3600) / 60 )) \
    $(( TOTAL_ELAPSED % 60 )))

echo "============================================="
echo " Todos os tunings concluídos"
echo " Tempo total: ${TOTAL_ELAPSED}s (${total_fmt})"
echo "============================================="
for line in "${RESULTS_SUMMARY[@]}"; do
    echo "  ${line}"
done
echo ""

# ============================================================================
# Resumo dos melhores parâmetros (extração de irace_results.txt)
# ============================================================================

echo "---------------------------------------------"
echo " Melhores configurações encontradas"
echo "---------------------------------------------"

for name in "${TARGETS[@]}"; do
    out_dir="${OUTPUT_DIR}/${name}"
    results_file="${out_dir}/irace_results.txt"
    if [[ -f "${results_file}" ]]; then
        echo ""
        echo ">>> ${name} <<<"
        # Mostra apenas o bloco de descrição da melhor configuração
        sed -n '/Best-so-far configuration/,/^$/p' "${results_file}" \
            | head -20
    else
        echo ""
        echo ">>> ${name} <<<  (sem irace_results.txt — verifique ${out_dir})"
    fi
done

echo ""
echo "Para inspecionar os logs completos:"
for name in "${TARGETS[@]}"; do
    echo "  ${OUTPUT_DIR}/${name}/stdout.log"
done
