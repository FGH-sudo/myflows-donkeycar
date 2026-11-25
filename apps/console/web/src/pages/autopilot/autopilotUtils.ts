import type { ExperimentArm, IrreversibleCategory, RetentionPresetKey, StrategyName } from '../../api'
import { fmtNum } from '../../format'

export const STRATEGY_LABELS: Record<StrategyName, string> = {
  candidate_list: '分层抽样（CandidateList）',
  tpe: 'TPE（Optuna）',
  random_search: '同分布随机搜索（RandomSearch）',
}

export const EXPERIMENT_KIND_LABELS: Record<string, string> = {
  feedback_ablation: '实验 A：逐轮反馈消融',
  search_ablation: '实验 B：TPE vs 随机搜索',
  calibration: '小规模联调校准',
}

export const ARM_LABELS: Record<ExperimentArm, { label: string; color: string }> = {
  control: { label: '对照组', color: 'default' },
  treatment: { label: '实验组', color: 'blue' },
  reference: { label: '附加参照', color: 'gold' },
}

export const PROVENANCE_META: Record<string, { label: string; color: string; tip: string }> = {
  recorded: {
    label: '实时记录',
    color: 'green',
    tip: '本次尝试结束、清理恢复状态前实时落盘的 attempt_verdict.json',
  },
  historical_record: {
    label: '历史记录',
    color: 'default',
    tip: '直接取自历史档案保存的原始记录',
  },
  replayed_by_current_rules: {
    label: '当前规则回放',
    color: 'purple',
    tip: '只读按当前规则从历史原始文件重放构造，未改动磁盘档案',
  },
  mixed: {
    label: '历史 + 规则回放',
    color: 'geekblue',
    tip: '部分字段来自历史记录，部分字段按当前规则只读重放',
  },
}

export const DECISION_META: Record<string, { label: string; color: string }> = {
  pass: { label: 'pass（通过）', color: 'success' },
  early_stop: { label: 'early_stop（策略早停）', color: 'cyan' },
  fail: { label: 'fail（失败）', color: 'error' },
  user_cancelled: { label: '用户取消', color: 'default' },
  precheck_rejected: { label: '预检拒绝', color: 'warning' },
  budget_skipped: { label: '预算跳过', color: 'default' },
}

export const FAILURE_CATEGORY_LABELS: Record<string, { label: string; color: string }> = {
  platform: { label: '平台 platform', color: 'orange' },
  code: { label: '代码 code', color: 'magenta' },
  training: { label: '训练 training', color: 'red' },
  config: { label: '配置 config', color: 'gold' },
}

export const VERIFIER_CHECK_LABELS: Record<string, string> = {
  completeness: '完整性（Completeness）',
  consistency: '一致性（Consistency）',
  anomaly: '异常（Anomaly）',
  reproduction: '复现（Reproduction）',
  archiving: '归档（Archiving）',
}

export const IRREVERSIBLE_CATEGORY_LABELS: Record<IrreversibleCategory, { label: string; color: string }> = {
  delete_or_overwrite: { label: '删除/覆盖数据与检查点', color: 'red' },
  expand_quota_or_gpu: { label: '扩大配额/GPU 占用', color: 'orange' },
  change_objective_or_metric: { label: '更改评测口径/目标', color: 'purple' },
  modify_split_or_test: { label: '改动划分/测试集', color: 'volcano' },
}

export const RETENTION_PRESET_OPTIONS: { value: RetentionPresetKey; label: string; desc: string }[] = [
  {
    value: 'keep_baseline_and_top_k',
    label: '保留基线与前 K 名（默认）',
    desc: 'trial 结束清理临时 TrainingState；campaign 结束保留基线与前 K 名模型',
  },
  {
    value: 'keep_all',
    label: '全部保留（不自动清理）',
    desc: '保留所有 TrainingState 与模型检查点，任何删除均需确认',
  },
  {
    value: 'keep_states_prune_models',
    label: '保留回滚状态、裁剪非前 K 模型',
    desc: '保留所有 TrainingState 供复核，仅裁剪非基线且非前 K 名的模型',
  },
  {
    value: 'require_confirmation',
    label: '全部清理均需人工确认',
    desc: '不提前授权删除，所有清理生成待确认项并展示影响范围',
  },
]

export const formatParams = (p: Record<string, unknown> | null | undefined): string => {
  if (!p) return '—'
  const entries = Object.entries(p)
  if (!entries.length) return '—'
  return entries
    .map(([k, v]) => `${k}=${typeof v === 'number' ? fmtNum(v, 6) : String(v)}`)
    .join('、')
}

export const comparePath = (groupId?: string | null) =>
  groupId ? `/autopilot/compare/${encodeURIComponent(groupId)}` : '/autopilot/compare'
