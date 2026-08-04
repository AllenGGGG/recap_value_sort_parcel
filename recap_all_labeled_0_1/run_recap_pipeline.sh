#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPORTER="${SCRIPT_DIR}/export_cvt_binary_datasets.py"

ask() {
  local prompt="$1"
  local default_value="$2"
  local answer
  read -r -p "${prompt} [${default_value}]: " answer
  printf '%s' "${answer:-${default_value}}"
}

ask_yes_no() {
  local prompt="$1"
  local default_value="$2"
  local answer
  read -r -p "${prompt} [${default_value}]: " answer
  answer="${answer:-${default_value}}"
  [[ "${answer,,}" == "y" || "${answer,,}" == "yes" ]]
}

resolve_path() {
  local input_path="$1"
  if [[ "${input_path}" == "~" ]]; then
    printf '%s' "${HOME}"
  elif [[ "${input_path}" == "~/"* ]]; then
    printf '%s/%s' "${HOME}" "${input_path:2}"
  else
    realpath -m -- "${input_path}"
  fi
}

validate_source() {
  local label="$1"
  local path="$2"
  if [[ ! -f "${path}/meta/info.json" || ! -d "${path}/data" || ! -d "${path}/videos" ]]; then
    echo "错误：${label} 不是完整 LeRobot 根目录：${path}" >&2
    exit 2
  fi
}

prepare_output() {
  local path="$1"
  local source_a="$2"
  local source_b="$3"
  case "${path}" in
    /|"${HOME}"|"${HOME}/data")
      echo "错误：拒绝使用过宽的输出路径：${path}" >&2
      exit 2
      ;;
  esac
  if [[ "${path}" == "${source_a}" || "${path}" == "${source_b}" ]]; then
    echo "错误：输出路径不能覆盖输入数据：${path}" >&2
    exit 2
  fi
  if [[ -e "${path}" && ! -d "${path}" ]]; then
    echo "错误：输出路径已经是一个文件：${path}" >&2
    exit 2
  fi
  if [[ -d "${path}" && -n "$(find "${path}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    if ask_yes_no "输出目录已存在，是否移入回收站后重新生成？ ${path}" "N"; then
      gio trash -- "${path}"
    else
      echo "已取消，未修改现有输出。"
      exit 1
    fi
  fi
}

echo ""
echo "=== LeRobot 二值 RECAP 一键导出 ==="
echo "数据中保存 advantage=0/1；Prompt 选项只负责生成 FluxVLA 配置。"
echo ""

GOOD_SOURCE="$(resolve_path "$(ask "正常 LeRobot 数据路径" "${HOME}/data/recap/lerobot_data")")"
FAIL_SOURCE="$(resolve_path "$(ask "已完成逐帧 0/1 标注的数据路径" "${SCRIPT_DIR}")")"
GOOD_OUTPUT="$(resolve_path "$(ask "全 1 数据输出路径" "${HOME}/data/recap_data")")"
FAIL_OUTPUT="$(resolve_path "$(ask "含错误数据输出路径" "${HOME}/data/fail_data")")"
REPORT_PATH="$(resolve_path "$(ask "导出报告路径" "${SCRIPT_DIR}/cvt_binary_export_report.json")")"

ADD_PROMPT=false
PROMPT_ARGS=()
if ask_yes_no "是否生成 FluxVLA Advantage Prompt 配置？" "Y"; then
  ADD_PROMPT=true
  FAIL_REPEAT="$(ask "fail_data 训练重复倍数" "20")"
  if ! [[ "${FAIL_REPEAT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "错误：重复倍数必须是正整数。" >&2
    exit 2
  fi
  PROMPT_OUTPUT="$(resolve_path "$(ask "Prompt 配置输出路径" "${SCRIPT_DIR}/generated_fluxvla_advantage_config.py")")"
  PROMPT_ARGS=(--prompt-config-output "${PROMPT_OUTPUT}" --fail-repeat "${FAIL_REPEAT}")
fi

PYTHON_BIN="$(ask "Python 可执行文件" "python3")"
validate_source "正常数据" "${GOOD_SOURCE}"
validate_source "错误标注数据" "${FAIL_SOURCE}"
prepare_output "${GOOD_OUTPUT}" "${GOOD_SOURCE}" "${FAIL_SOURCE}"
prepare_output "${FAIL_OUTPUT}" "${GOOD_SOURCE}" "${FAIL_SOURCE}"

echo ""
echo "开始导出，请稍候……"
"${PYTHON_BIN}" -B "${EXPORTER}" \
  --good-source "${GOOD_SOURCE}" \
  --fail-source "${FAIL_SOURCE}" \
  --good-output "${GOOD_OUTPUT}" \
  --fail-output "${FAIL_OUTPUT}" \
  --report "${REPORT_PATH}" \
  "${PROMPT_ARGS[@]}"

echo ""
echo "完成："
echo "  正常数据：${GOOD_OUTPUT}"
echo "  问题数据：${FAIL_OUTPUT}"
echo "  验证报告：${REPORT_PATH}"
if [[ "${ADD_PROMPT}" == true ]]; then
  echo "  Prompt 配置：${PROMPT_OUTPUT}"
  echo "  将 RECAP_TRAIN_DATA_ROOTS 和 RECAP_TRAIN_PROMPTER 放入训练配置。"
  echo "  推理配置使用 RECAP_INFERENCE_PROMPTER（desired_advantage=True）。"
fi
