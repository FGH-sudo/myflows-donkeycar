import { ExperimentOutlined, EyeOutlined, RocketOutlined } from '@ant-design/icons'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Alert,
  App,
  Button,
  Checkbox,
  Col,
  Collapse,
  Descriptions,
  Form,
  Input,
  InputNumber,
  Row,
  Segmented,
  Select,
  Space,
  Spin,
  Switch,
  Tag,
  Tooltip,
} from 'antd'
import type { ReactNode } from 'react'
import { useEffect, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { autopilot } from '../../api'
import type {
  CampaignSpec,
  PairedExperimentConfig,
  PairedExperimentPreview,
  RetentionPresetKey,
  SingleCampaignPreview,
} from '../../api'
import EmptyState from '../../components/EmptyState'
import { Panel } from '../../components/Panel'
import { campaignPath, datasetLabel, fmtDuration, fmtNum } from '../../format'
import {
  ARM_LABELS,
  EXPERIMENT_KIND_LABELS,
  RETENTION_PRESET_OPTIONS,
  STRATEGY_LABELS,
  comparePath,
} from './autopilotUtils'

const CONV_BACKENDS = [
  { value: 'cuda_native_register', label: '原生 · 寄存器分块（默认）' },
  { value: 'cuda_native_cublas', label: '原生 · cuBLAS' },
  { value: 'cupy', label: 'CuPy' },
  { value: 'numpy', label: 'NumPy（CPU）' },
]

function Section({ index, title, description, children }: { index: number; title: string; description?: ReactNode; children: ReactNode }) {
  return (
    <section className="form-section">
      <div className="form-section-head">
        <span className="form-section-index">{index}</span>
        <div>
          <div className="form-section-title">{title}</div>
          {description ? <div className="form-section-desc">{description}</div> : null}
        </div>
      </div>
      {children}
    </section>
  )
}

const toNumbers = (values: (string | number)[] | undefined) =>
  Array.from(new Set((values ?? []).map((v) => Number(v)).filter((v) => Number.isFinite(v)))).sort((a, b) => a - b)

const toOrderedInts = (values: (string | number)[] | undefined) =>
  Array.from(new Set((values ?? []).map((v) => Math.trunc(Number(v))).filter((v) => Number.isFinite(v) && v >= 0)))

type FormValues = CampaignSpec & {
  space_lr: (string | number)[]
  space_batch: (string | number)[]
  space_weight_decay?: (string | number)[]
  space_dropout?: (string | number)[]
  space_augment?: string[]
  space_freeze_stages?: number[]
  seeds: (string | number)[]
  confirm_seeds?: (string | number)[]
  retention_preset?: RetentionPresetKey
  retention_keep_baseline?: boolean
  retention_keep_top_k?: number | null
  retention_cleanup_temp_states?: boolean
  retention_prune_unranked_checkpoints?: boolean
  retention_confirmed_by_operator?: boolean
}

interface PairedFormValues {
  kind: 'feedback_ablation' | 'search_ablation'
  group_id?: string
  title?: string
  mode: 'dev' | 'formal'
  search_seeds: (string | number)[]
  baseline_seeds: (string | number)[]
  screen_seed: number
  confirm_seeds: (string | number)[]
  lr_min: number
  lr_max: number
  lr_grid_count: number
  batches: (string | number)[]
  search_trial_budget: number
  search_seconds_budget?: number | null
  confirm_seconds_budget?: number | null
  trial_timeout_s: number
  wall_time_s?: number | null
  confirm_top_k: number
  warm_start_count: number
  include_reference: boolean
  allow_early_stop_ranking: boolean
  max_judgment_rounds: number
  retention_preset: RetentionPresetKey
  retention_confirmed_by_operator: boolean
  fixed: Record<string, string | number | boolean | null | undefined>
  specialists: string[]
}

const ARCH_OPTIONS = [
  { value: 'resnet18', label: 'ResNet18' },
  { value: 'resnet34', label: 'ResNet34' },
  { value: 'mobilenet_v2', label: 'MobileNetV2' },
  { value: 'alexnet', label: 'AlexNet' },
]
const FREEZE_OPTIONS = [0, 1, 2, 3, 4, 5].map((v) => ({ value: v, label: v === 0 ? '0（全部微调）' : `${v}` }))
const AUGMENT_OPTIONS = [
  { value: 'off', label: '不增强' },
  { value: 'on', label: '增强' },
]

export default function NewCampaign() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const queryClient = useQueryClient()
  const { message, modal } = App.useApp()
  const defaults = useQuery({ queryKey: ['autopilot', 'defaults'], queryFn: autopilot.defaults })
  const [builderMode, setBuilderMode] = useState<'single' | 'paired'>(
    searchParams.get('mode') === 'paired' ? 'paired' : 'single',
  )

  // Single campaign form state
  const [form] = Form.useForm<FormValues>()
  const [submitting, setSubmitting] = useState(false)
  const [singlePreview, setSinglePreview] = useState<SingleCampaignPreview | null>(null)
  const [singlePreviewErr, setSinglePreviewErr] = useState<string | null>(null)
  const [previewingSingle, setPreviewingSingle] = useState(false)

  // Paired experiment form state
  const [pairedForm] = Form.useForm<PairedFormValues>()
  const [pairedPreview, setPairedPreview] = useState<PairedExperimentPreview | null>(null)
  const [pairedPreviewErr, setPairedPreviewErr] = useState<string | null>(null)
  const [previewingPaired, setPreviewingPaired] = useState(false)

  const mode = Form.useWatch('mode', form)
  const maxSamples = Form.useWatch(['fixed', 'max_samples'], form)
  const llmEnabled = Form.useWatch(['llm', 'enabled'], form)
  const strategyName = Form.useWatch(['strategy', 'name'], form)
  const splitKind = Form.useWatch(['fixed', 'split_kind'], form)
  const pretrained = Form.useWatch(['fixed', 'pretrained'], form)
  const arch = Form.useWatch(['fixed', 'arch'], form)
  const fixedBackboneShape = Boolean(pretrained) || arch === 'mobilenet_v2' || arch === 'alexnet'
  const rollbackEnabled = Form.useWatch(['rollback', 'enabled'], { form, preserve: true })

  const pairedKind = Form.useWatch('kind', pairedForm)
  const pairedSplitKind = Form.useWatch(['fixed', 'split_kind'], pairedForm)
  const pairedMaxSamples = Form.useWatch(['fixed', 'max_samples'], pairedForm)

  useEffect(() => {
    if (!defaults.data) return
    const spec = defaults.data.spec
    const ret = defaults.data.retention_presets?.keep_baseline_and_top_k
    form.setFieldsValue({
      ...spec,
      campaign_id: undefined as unknown as null,
      space_lr: spec.space.lr as number[],
      space_batch: spec.space.batch as number[],
      space_weight_decay: (spec.space.weight_decay as number[] | undefined) ?? [],
      space_dropout: (spec.space.dropout as number[] | undefined) ?? [],
      space_augment: ((spec.space.augment as boolean[] | undefined) ?? []).map((a) => (a ? 'on' : 'off')),
      space_freeze_stages: (spec.space.freeze_stages as number[] | undefined) ?? [],
      seeds: spec.baseline.seeds,
      confirm_seeds: spec.confirm?.seeds ?? [],
      llm: { ...spec.llm, enabled: spec.llm.enabled && defaults.data.llm_available },
      retention_preset: 'keep_baseline_and_top_k',
      retention_keep_baseline: ret?.keep_baseline ?? true,
      retention_keep_top_k: ret?.keep_top_k ?? 2,
      retention_cleanup_temp_states: ret?.cleanup_temp_states ?? true,
      retention_prune_unranked_checkpoints: ret?.prune_unranked_checkpoints ?? true,
      retention_confirmed_by_operator: ret?.confirmed_by_operator ?? true,
    })

    const expA = defaults.data.experiment_presets?.feedback_ablation
    const initialPaired: PairedFormValues = {
      kind: 'feedback_ablation',
      mode: 'dev',
      search_seeds: expA?.search_seeds ?? [0, 1, 2],
      baseline_seeds: expA?.baseline_seeds ?? [1, 2],
      screen_seed: expA?.screen_seed ?? 1,
      confirm_seeds: expA?.confirm_seeds ?? [101, 102],
      lr_min: expA?.lr_min ?? 1e-4,
      lr_max: expA?.lr_max ?? 1e-3,
      lr_grid_count: expA?.lr_grid_count ?? 21,
      batches: expA?.batches ?? [1, 2, 4],
      search_trial_budget: expA?.search_trial_budget ?? 6,
      search_seconds_budget: null,
      confirm_seconds_budget: null,
      trial_timeout_s: expA?.trial_timeout_s ?? 1800,
      wall_time_s: null,
      confirm_top_k: expA?.confirm_top_k ?? 1,
      warm_start_count: 3,
      include_reference: false,
      allow_early_stop_ranking: false,
      max_judgment_rounds: 3,
      retention_preset: 'keep_baseline_and_top_k',
      retention_confirmed_by_operator: true,
      fixed: { ...spec.fixed, best_metric: 'val_angle_mae' },
      specialists: ['gpu_monitor', 'benchmark'],
    }
    pairedForm.setFieldsValue(initialPaired)
    void autopilot
      .previewPaired({
        kind: initialPaired.kind,
        mode: initialPaired.mode,
        search_seeds: [0, 1, 2],
        baseline_seeds: [1, 2],
        screen_seed: initialPaired.screen_seed,
        confirm_seeds: [101, 102],
        lr_min: initialPaired.lr_min,
        lr_max: initialPaired.lr_max,
        lr_grid_count: initialPaired.lr_grid_count,
        batches: [1, 2, 4],
        search_trial_budget: initialPaired.search_trial_budget,
        trial_timeout_s: initialPaired.trial_timeout_s,
        confirm_top_k: initialPaired.confirm_top_k,
        retention: initialPaired.retention_preset,
        fixed: Object.fromEntries(
          Object.entries(spec.fixed).filter(([k, val]) => k !== 'split_file' && val !== undefined && val !== null && val !== ''),
        ),
      })
      .then((res) => setPairedPreview(res))
      .catch(() => {
        /* manual refresh remains available */
      })
  }, [defaults.data, form, pairedForm])

  if (defaults.isLoading) return <Spin style={{ display: 'block', marginTop: 80 }} />
  if (!defaults.data) {
    return (
      <Panel>
        <EmptyState title="无法加载默认配置" description="请确认控制台后端正在运行" />
      </Panel>
    )
  }
  const d = defaults.data
  const task = d.tasks[0]

  const applyRetentionPreset = (preset: RetentionPresetKey) => {
    const cfg = d.retention_presets?.[preset]
    if (!cfg) return
    form.setFieldsValue({
      retention_preset: preset,
      retention_keep_baseline: cfg.keep_baseline,
      retention_keep_top_k: cfg.keep_top_k,
      retention_cleanup_temp_states: cfg.cleanup_temp_states,
      retention_prune_unranked_checkpoints: cfg.prune_unranked_checkpoints,
      retention_confirmed_by_operator: cfg.confirmed_by_operator,
    })
  }

  const buildSingle = (): Partial<CampaignSpec> => {
    const v = form.getFieldsValue(true) as FormValues
    const space: CampaignSpec['space'] = { lr: toNumbers(v.space_lr), batch: toNumbers(v.space_batch) }
    if (v.strategy?.name === 'tpe' || v.strategy?.name === 'random_search') {
      const weightDecay = toNumbers(v.space_weight_decay).filter((x) => x > 0)
      const dropout = toNumbers(v.space_dropout).filter((x) => x > 0 && x < 1)
      if (weightDecay.length) space.weight_decay = weightDecay
      if (dropout.length) space.dropout = dropout
      if (v.space_augment?.length) space.augment = Array.from(new Set(v.space_augment)).map((a) => a === 'on')
    }
    if (v.fixed?.pretrained && v.space_freeze_stages?.length) space.freeze_stages = toNumbers(v.space_freeze_stages)
    const confirmSeedsVal = toOrderedInts(v.confirm_seeds)
    return {
      ...(v.campaign_id ? { campaign_id: v.campaign_id } : {}),
      title: v.title ?? '',
      mode: v.mode,
      task: v.task,
      objective: v.objective,
      baseline: { ...v.baseline, seeds: toOrderedInts(v.seeds) },
      fixed: Object.fromEntries(
        Object.entries(v.fixed ?? {}).filter(
          ([k, val]) =>
            k !== 'split_file' &&
            !(fixedBackboneShape && k === 'regression_head') &&
            val !== undefined &&
            val !== null &&
            val !== '',
        ),
      ),
      space,
      strategy: v.strategy,
      budget: v.budget,
      online: v.online,
      confirm: {
        top_k: v.confirm?.top_k ?? 2,
        seeds: confirmSeedsVal.length ? confirmSeedsVal : null,
      },
      specialists: v.specialists,
      llm: v.llm,
      rollback: v.rollback,
      experiment: v.experiment,
      retention: {
        preset: v.retention_preset ?? 'keep_baseline_and_top_k',
        keep_baseline: v.retention_keep_baseline ?? true,
        keep_top_k: v.retention_keep_top_k === undefined ? 2 : v.retention_keep_top_k,
        cleanup_temp_states: v.retention_cleanup_temp_states ?? true,
        prune_unranked_checkpoints: v.retention_prune_unranked_checkpoints ?? true,
        confirmed_by_operator: v.retention_confirmed_by_operator ?? true,
      },
    }
  }

  const buildPaired = (): PairedExperimentConfig => {
    const v = pairedForm.getFieldsValue(true) as PairedFormValues
    const presetRet = d.retention_presets?.[v.retention_preset ?? 'keep_baseline_and_top_k']
    const fixedClean = Object.fromEntries(
      Object.entries(v.fixed ?? {}).filter(([k, val]) => k !== 'split_file' && val !== undefined && val !== null && val !== ''),
    )
    return {
      kind: v.kind ?? 'feedback_ablation',
      ...(v.group_id ? { group_id: v.group_id.trim() } : {}),
      ...(v.title ? { title: v.title } : {}),
      mode: v.mode ?? 'dev',
      search_seeds: toOrderedInts(v.search_seeds),
      baseline_seeds: toOrderedInts(v.baseline_seeds),
      screen_seed: v.screen_seed ?? 1,
      confirm_seeds: toOrderedInts(v.confirm_seeds),
      lr_min: Number(v.lr_min ?? 1e-4),
      lr_max: Number(v.lr_max ?? 1e-3),
      lr_grid_count: Number(v.lr_grid_count ?? 21),
      batches: toNumbers(v.batches),
      search_trial_budget: Number(v.search_trial_budget ?? 6),
      search_seconds_budget: v.search_seconds_budget ?? null,
      confirm_seconds_budget: v.confirm_seconds_budget ?? null,
      trial_timeout_s: Number(v.trial_timeout_s ?? 1800),
      wall_time_s: v.wall_time_s ?? null,
      confirm_top_k: Number(v.confirm_top_k ?? 1),
      warm_start_count: Number(v.warm_start_count ?? 3),
      include_reference: Boolean(v.include_reference),
      allow_early_stop_ranking: Boolean(v.allow_early_stop_ranking),
      max_judgment_rounds: Number(v.max_judgment_rounds ?? 3),
      fixed: fixedClean,
      specialists: v.specialists ?? ['gpu_monitor', 'benchmark'],
      retention: {
        preset: v.retention_preset ?? 'keep_baseline_and_top_k',
        keep_baseline: presetRet?.keep_baseline ?? true,
        keep_top_k: presetRet ? presetRet.keep_top_k : 2,
        cleanup_temp_states: presetRet?.cleanup_temp_states ?? true,
        prune_unranked_checkpoints: presetRet?.prune_unranked_checkpoints ?? true,
        confirmed_by_operator: Boolean(v.retention_confirmed_by_operator),
      },
    }
  }

  const runSinglePreview = async () => {
    setPreviewingSingle(true)
    setSinglePreviewErr(null)
    try {
      const res = await autopilot.previewSingle(buildSingle())
      setSinglePreview(res)
    } catch (e) {
      setSinglePreviewErr((e as Error).message)
    } finally {
      setPreviewingSingle(false)
    }
  }

  const runPairedPreview = async () => {
    setPreviewingPaired(true)
    setPairedPreviewErr(null)
    try {
      const res = await autopilot.previewPaired(buildPaired())
      setPairedPreview(res)
    } catch (e) {
      setPairedPreviewErr((e as Error).message)
    } finally {
      setPreviewingPaired(false)
    }
  }

  const submitSingle = async (start: boolean) => {
    try {
      await form.validateFields()
    } catch {
      return
    }
    const spec = buildSingle()
    const run = async () => {
      setSubmitting(true)
      try {
        const created = await autopilot.create(spec)
        if (start) await autopilot.action(created.campaign_id, 'start')
        message.success(start ? 'campaign 已创建并启动' : 'campaign 已创建')
        queryClient.invalidateQueries({ queryKey: ['autopilot'] })
        navigate(campaignPath(created.campaign_id))
      } catch (e) {
        message.error((e as Error).message)
      } finally {
        setSubmitting(false)
      }
    }
    if (start && (!spec.fixed?.max_samples || Number(spec.fixed.max_samples) > 5000)) {
      modal.confirm({
        title: '全量数据会长时间占用 GPU',
        content: '开发与验证请用小规模数据；跑全量之前先确认机器已经空出来。确定现在启动？',
        okText: '确认启动',
        onOk: run,
      })
    } else {
      await run()
    }
  }

  const submitPaired = async (autoStart: boolean) => {
    const cfg = { ...buildPaired(), auto_start: autoStart }
    const run = async () => {
      setSubmitting(true)
      try {
        const created = await autopilot.createPaired(cfg)
        message.success(
          autoStart
            ? `已创建并排队启动配对实验 ${created.group_id}（${created.campaigns.length} 个 campaign）`
            : `已创建配对实验 ${created.group_id}（${created.campaigns.length} 个草稿 campaign）`,
        )
        queryClient.invalidateQueries({ queryKey: ['autopilot'] })
        navigate(comparePath(created.group_id))
      } catch (e) {
        message.error((e as Error).message)
      } finally {
        setSubmitting(false)
      }
    }
    if (autoStart && (!cfg.fixed?.max_samples || Number(cfg.fixed.max_samples) > 5000)) {
      modal.confirm({
        title: '全量配对实验会长时间占用 GPU',
        content: '建议先用 1,000 帧小样测得占卡时间再启动全量 49-trial 配对对照。确定立即排队启动？',
        okText: '确认启动',
        onOk: run,
      })
    } else {
      await run()
    }
  }

  const pickDataset = (data?: string) => {
    const chosen = d.datasets.find((s) => s.data === data)
    form.setFieldValue(['fixed', 'image_size'], chosen?.image_size ?? undefined)
  }

  const switchMode = (value: string) => {
    const spec = value === 'formal' ? d.formal : d.spec
    const { max_samples, val_size, test_size, split_kind, block_size } = spec.fixed
    form.setFieldsValue({
      mode: value as CampaignSpec['mode'],
      seeds: spec.baseline.seeds,
      fixed: { ...form.getFieldValue('fixed'), max_samples, val_size, test_size, split_kind, block_size },
      rollback: spec.rollback,
    })
  }

  const switchPairedMode = (value: 'dev' | 'formal') => {
    const spec = value === 'formal' ? d.formal : d.spec
    const { max_samples, val_size, test_size, split_kind, block_size } = spec.fixed
    pairedForm.setFieldsValue({
      mode: value,
      baseline_seeds: value === 'formal' ? [1, 2, 3] : [1, 2],
      confirm_seeds: value === 'formal' ? [101, 102, 103] : [101, 102],
      search_trial_budget: value === 'formal' ? 40 : 6,
      fixed: { ...pairedForm.getFieldValue('fixed'), max_samples, val_size, test_size, split_kind, block_size },
    })
  }

  const switchBuilderMode = (next: 'single' | 'paired') => {
    setBuilderMode(next)
    setSearchParams(next === 'paired' ? { mode: 'paired' } : {})
    if (next === 'paired' && !pairedPreview) {
      setTimeout(() => void runPairedPreview(), 0)
    }
  }

  return (
    <div>
      <div className="page-title">
        <div>
          <h2>新建 campaign / 配对实验</h2>
          <div className="page-subtitle">
            支持单个调优（含同分布随机基线）与成对受控实验（实验 A 反馈消融 / 实验 B TPE vs 随机搜索），创建前可干跑预览预算与保留策略
          </div>
        </div>
        <Segmented
          value={builderMode}
          onChange={(v) => switchBuilderMode(v as 'single' | 'paired')}
          options={[
            { value: 'single', label: '单个 Campaign' },
            { value: 'paired', label: '配对对照实验（实验 A / B）' },
          ]}
        />
      </div>

      {builderMode === 'single' ? (
        <div className="checkout">
          <Panel>
            <Form form={form} layout="vertical" requiredMark={false}>
              <Section index={1} title="目标与模式" description="联调用 2 个 seed，正式用 3 个；正式 campaign 前需要按时间段划分并留出测试集">
                <Row gutter={16}>
                  <Col xs={24} md={12}>
                    <Form.Item name="title" label="标题">
                      <Input placeholder="例如：ResNet18 lr × batch 小规模搜索" />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={12}>
                    <Form.Item name="campaign_id" label="campaign_id（可选）" tooltip="留空则按任务与时间自动生成；小写字母、数字、- 与 _">
                      <Input placeholder="donkey-r18-lr-batch-001" />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={8}>
                    <Form.Item name="mode" label="模式">
                      <Segmented
                        block
                        options={Object.entries(d.modes).map(([value, label]) => ({ value, label }))}
                        onChange={(v) => switchMode(String(v))}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={8}>
                    <Form.Item name="task" label="任务">
                      <Select options={d.tasks.map((t) => ({ value: t.task, label: t.label }))} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={8}>
                    <Form.Item name={['objective', 'metric']} label="目标指标">
                      <Select
                        options={Object.entries(task.metrics).map(([m, dir]) => ({
                          value: m,
                          label: `${m}（${dir === 'minimize' ? '越低越好' : '越高越好'}）`,
                        }))}
                      />
                    </Form.Item>
                  </Col>
                </Row>
              </Section>

              <Section
                index={2}
                title="数据与固定参数"
                description="所有 trial 用同一个固定划分的验证集；样本数 0 表示全量；测试集只在 campaign 结束时评估一次"
              >
                <Row gutter={16}>
                  <Col xs={24}>
                    <Form.Item name={['fixed', 'data']} label="数据集">
                      <Select
                        allowClear
                        placeholder={datasetLabel(d.datasets.find((s) => s.default))}
                        options={d.datasets
                          .filter((s) => !s.default)
                          .map((s) => ({ value: s.data, label: datasetLabel(s), disabled: !s.ready }))}
                        onChange={pickDataset}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'max_samples']} label="样本数">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'epochs']} label="Epoch">
                      <InputNumber min={1} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'val_size']} label="验证集条数">
                      <InputNumber min={1} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'split_seed']} label="划分种子">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={10}>
                    <Form.Item name={['fixed', 'split_kind']} label="划分方式">
                      <Select
                        options={[
                          { value: 'random', label: '随机抽样' },
                          { value: 'time_block', label: '按时间段（正式 campaign）' },
                        ]}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={7}>
                    <Form.Item name={['fixed', 'block_size']} label="时间块帧数">
                      <InputNumber min={1} style={{ width: '100%' }} disabled={splitKind !== 'time_block'} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={7}>
                    <Form.Item name={['fixed', 'test_size']} label="测试集条数">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'device']} label="设备">
                      <Select options={['cuda', 'auto', 'cpu'].map((v) => ({ value: v, label: v }))} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={10}>
                    <Form.Item name={['fixed', 'conv_backend']} label="卷积后端">
                      <Select options={CONV_BACKENDS} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={4}>
                    <Form.Item name={['fixed', 'base_width']} label="ResNet 宽度">
                      <InputNumber min={1} style={{ width: '100%' }} disabled={fixedBackboneShape} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={4}>
                    <Form.Item name={['fixed', 'stem']} label="Stem">
                      <Select options={['cifar', 'imagenet'].map((v) => ({ value: v, label: v }))} disabled={fixedBackboneShape} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'arch']} label="网络结构">
                      <Select options={ARCH_OPTIONS} placeholder="ResNet18" allowClear />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={10}>
                    <Form.Item name={['fixed', 'pretrained']} label="预训练权重">
                      <Select
                        allowClear
                        placeholder="不使用（随机初始化）"
                        options={[{ value: 'imagenet', label: 'ImageNet（torchvision 官方）' }]}
                        disabled={d.specialists.transfer && !d.specialists.transfer.available}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['fixed', 'image_size']} label="输入尺寸 HxW">
                      <Input placeholder="例如 224x224" allowClear />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'regression_head']} label="转向回归头" initialValue="global">
                      <Select
                        disabled={fixedBackboneShape}
                        options={[
                          { value: 'global', label: '全局平均' },
                          { value: 'spatial', label: '空间特征' },
                        ]}
                      />
                    </Form.Item>
                  </Col>
                </Row>
                {!maxSamples || Number(maxSamples) > 5000 ? (
                  <Alert type="warning" showIcon message="全量或大规模数据：开发与验证请用小规模数据，跑全量之前先确认机器已空出。" />
                ) : null}
              </Section>

              <Section index={3} title="人工基线" description="基线 × 每个 seed 各跑一次，得到基线与噪声水平">
                <Row gutter={16}>
                  <Col xs={12} md={6}>
                    <Form.Item name={['baseline', 'lr']} label="lr">
                      <InputNumber min={1e-7} step={1e-4} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['baseline', 'batch']} label="batch">
                      <InputNumber min={1} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['baseline', 'num_workers']} label="num_workers">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="seeds" label={`基线 seed（${mode === 'formal' ? '正式 3 个' : '联调 2 个'}）`}>
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                </Row>
              </Section>

              <Section
                index={4}
                title="搜索空间与策略"
                description="支持分层抽样、TPE 与同分布随机搜索基线（RandomSearch）；随机搜索与 TPE 共享连续对数均匀 lr 分布与去重规则"
              >
                <Row gutter={16}>
                  <Col xs={24} md={12}>
                    <Form.Item name="space_lr" label="lr 候选 / 上下界">
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={12}>
                    <Form.Item name="space_batch" label="batch 候选">
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['strategy', 'name']} label="策略">
                      <Select
                        options={d.strategies.map((s) => ({
                          value: s,
                          label: STRATEGY_LABELS[s] ?? s,
                        }))}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['strategy', 'max_candidates']} label="最多候选数">
                      <InputNumber min={1} max={500} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['strategy', 'seed']} label="抽样种子">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                </Row>
                {pretrained ? (
                  <Row gutter={16}>
                    <Col xs={24} md={12}>
                      <Form.Item name="space_freeze_stages" label="冻结阶段数候选">
                        <Select mode="multiple" options={FREEZE_OPTIONS} placeholder="留空则不搜（全部微调）" />
                      </Form.Item>
                    </Col>
                  </Row>
                ) : null}
                {strategyName === 'tpe' || strategyName === 'random_search' ? (
                  <Row gutter={16}>
                    <Col xs={24} md={8}>
                      <Form.Item name="space_weight_decay" label="weight_decay 范围">
                        <Select mode="tags" tokenSeparators={[',', ' ']} placeholder="留空则不搜" />
                      </Form.Item>
                    </Col>
                    <Col xs={24} md={8}>
                      <Form.Item name="space_dropout" label="dropout 范围">
                        <Select mode="tags" tokenSeparators={[',', ' ']} placeholder="留空则不搜" />
                      </Form.Item>
                    </Col>
                    <Col xs={24} md={8}>
                      <Form.Item name="space_augment" label="数据增强">
                        <Select mode="multiple" options={AUGMENT_OPTIONS} placeholder="留空则不搜" />
                      </Form.Item>
                    </Col>
                  </Row>
                ) : null}
              </Section>

              <Section index={5} title="预算与显式阶段拆分" description="可单独设置搜索预算与确认预留额度，避免 explore 阶段被提前截断">
                <Row gutter={16}>
                  <Col xs={12} md={6}>
                    <Form.Item name={['budget', 'max_trials']} label="最多 trial 数">
                      <InputNumber min={1} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['budget', 'trial_timeout_s']} label="单 trial 上限（秒）">
                      <InputNumber min={10} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['budget', 'wall_time_s']} label="总时长（秒）">
                      <InputNumber min={60} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['budget', 'max_retries']} label="基础设施失败重试">
                      <InputNumber min={0} max={3} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                </Row>
                <Collapse
                  ghost
                  size="small"
                  items={[
                    {
                      key: 'phase_budget',
                      forceRender: true,
                      label: '显式搜索 / 确认预算与受控选项（可选）',
                      children: (
                        <Row gutter={16}>
                          <Col xs={12} md={6}>
                            <Form.Item name={['budget', 'search_trial_budget']} label="搜索候选上限">
                              <InputNumber min={1} style={{ width: '100%' }} placeholder="默认随策略" />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['budget', 'search_seconds_budget']} label="搜索时限（秒）">
                              <InputNumber min={10} style={{ width: '100%' }} placeholder="可空" />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['budget', 'confirm_trial_budget']} label="确认预留 trial">
                              <InputNumber min={0} style={{ width: '100%' }} placeholder="可空" />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['budget', 'confirm_seconds_budget']} label="确认预留时限（秒）">
                              <InputNumber min={0} style={{ width: '100%' }} placeholder="可空" />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={8}>
                            <Form.Item name="confirm_seeds" label="确认 seed（留空自动）">
                              <Select mode="tags" tokenSeparators={[',', ' ']} placeholder="如 101, 102, 103" />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={8}>
                            <Form.Item name={['experiment', 'allow_early_stop_ranking']} label="策略早停可参与排名" valuePropName="checked">
                              <Switch />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={8}>
                            <Form.Item name={['experiment', 'max_judgment_rounds']} label="单问题最多判定轮次">
                              <InputNumber min={1} max={10} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                        </Row>
                      ),
                    },
                    {
                      key: 'online',
                      label: '在线检查阈值',
                      children: (
                        <Row gutter={16}>
                          <Col xs={12} md={6}>
                            <Form.Item name={['online', 'hang_timeout_s']} label="卡死判定（秒）">
                              <InputNumber min={5} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['online', 'divergence_windows']} label="发散：连续上升窗口">
                              <InputNumber min={1} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['online', 'divergence_factor']} label="发散：超过初始值倍数">
                              <InputNumber min={1} step={0.5} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['online', 'explosion_factor']} label="爆炸：超过首步倍数">
                              <InputNumber min={0} step={10} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['online', 'gpu_idle_pct']} label="GPU 空闲阈值（%）">
                              <InputNumber min={0} max={100} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['budget', 'max_gpu_memory_mb']} label="显存预算（MB）">
                              <InputNumber min={1} style={{ width: '100%' }} />
                            </Form.Item>
                          </Col>
                        </Row>
                      ),
                    },
                    {
                      key: 'rollback',
                      forceRender: true,
                      label: `异常回滚（E3）${rollbackEnabled ? '：已开启' : ''}`,
                      children: (
                        <Row gutter={16}>
                          <Col xs={12} md={6}>
                            <Form.Item name={['rollback', 'enabled']} label="精确回滚" valuePropName="checked">
                              <Switch />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['rollback', 'max_rollbacks']} label="每个 trial 最多回滚">
                              <InputNumber min={0} max={5} style={{ width: '100%' }} disabled={!rollbackEnabled} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['rollback', 'lr_factor']} label="回滚后 lr 乘以">
                              <InputNumber min={0.01} max={0.99} step={0.1} style={{ width: '100%' }} disabled={!rollbackEnabled} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['rollback', 'state_every']} label="TrainingState 间隔（步）">
                              <InputNumber min={1} style={{ width: '100%' }} disabled={!rollbackEnabled} />
                            </Form.Item>
                          </Col>
                          <Col xs={12} md={6}>
                            <Form.Item name={['rollback', 'oom_half_batch']} label="OOM 后派生半 batch" valuePropName="checked">
                              <Switch disabled={!rollbackEnabled} />
                            </Form.Item>
                          </Col>
                        </Row>
                      ),
                    },
                  ]}
                />
              </Section>

              <Section
                index={6}
                title="保留范围与清理策略"
                description="预先确认临时 TrainingState 与模型检查点的保留范围；未获授权的删除不会静默执行，而是生成待确认项"
              >
                <Row gutter={16}>
                  <Col xs={24} md={12}>
                    <Form.Item name="retention_preset" label="保留预设">
                      <Select
                        onChange={(val) => applyRetentionPreset(val as RetentionPresetKey)}
                        options={RETENTION_PRESET_OPTIONS.map((o) => ({ value: o.value, label: o.label }))}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="retention_keep_top_k" label="保留前 K 名模型">
                      <InputNumber min={0} max={999} placeholder="全部保留" style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item
                      name="retention_confirmed_by_operator"
                      label="操作者已确认清理范围"
                      valuePropName="checked"
                      tooltip="关闭时，任何清理或裁剪操作均先生成待确认项"
                    >
                      <Switch />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={8}>
                    <Form.Item name="retention_keep_baseline" valuePropName="checked" style={{ marginBottom: 4 }}>
                      <Checkbox>始终保留人工基线最佳模型</Checkbox>
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={8}>
                    <Form.Item name="retention_cleanup_temp_states" valuePropName="checked" style={{ marginBottom: 4 }}>
                      <Checkbox>trial 结束后自动清理临时 TrainingState</Checkbox>
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={8}>
                    <Form.Item name="retention_prune_unranked_checkpoints" valuePropName="checked" style={{ marginBottom: 4 }}>
                      <Checkbox>campaign 结束后裁剪非基线/非前 K 模型</Checkbox>
                    </Form.Item>
                  </Col>
                </Row>
              </Section>

              <Section index={7} title="子 Agent 与 LLM" description="子 Agent 是确定性规则；课程演示与对照实验建议关闭 LLM">
                <Form.Item name="specialists" label="专业子 Agent">
                  <Checkbox.Group>
                    <Space wrap>
                      {Object.entries(d.specialists).map(([name, s]) => (
                        <Tooltip key={name} title={s.available ? undefined : s.reason}>
                          <Checkbox value={name} disabled={name === 'transfer' && (!s.available || !pretrained)}>
                            {s.label}
                            {s.available ? '' : '（不可用）'}
                          </Checkbox>
                        </Tooltip>
                      ))}
                    </Space>
                  </Checkbox.Group>
                </Form.Item>
                <Row gutter={16} align="middle">
                  <Col xs={12} md={6}>
                    <Form.Item name={['llm', 'enabled']} label="LLM 顾问" valuePropName="checked">
                      <Switch />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['llm', 'max_calls']} label="后台调用上限">
                      <InputNumber min={0} max={30} style={{ width: '100%' }} disabled={!llmEnabled} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={12}>
                    {!d.llm_available ? (
                      <Alert type="info" showIcon message="LLM 层当前不可用（未配置 Key 或 dsh 未就绪）：campaign 将按规则策略运行。" />
                    ) : null}
                  </Col>
                </Row>
              </Section>
            </Form>
          </Panel>

          <aside className="checkout-side">
            <Panel
              title="干跑预览"
              subtitle="提交前核对空间、种子、阶段预算与清理策略"
              extra={
                <Button size="small" icon={<EyeOutlined />} loading={previewingSingle} onClick={() => void runSinglePreview()}>
                  预览
                </Button>
              }
            >
              <div className="panel-body" style={{ display: 'grid', gap: 10 }}>
                {singlePreviewErr ? <Alert type="error" showIcon message={singlePreviewErr} /> : null}
                {singlePreview ? (
                  <Descriptions size="small" column={1} layout="vertical" bordered style={{ tableLayout: 'fixed', width: '100%' }}>
                    <Descriptions.Item label="搜索策略">
                      {STRATEGY_LABELS[singlePreview.search_space.strategy] ?? singlePreview.search_space.strategy}
                    </Descriptions.Item>
                    <Descriptions.Item label="搜索空间">
                      {singlePreview.search_space.continuous
                        ? `连续对数 lr [${fmtNum(singlePreview.search_space.lr_bounds[0], 5)}, ${fmtNum(singlePreview.search_space.lr_bounds[1], 5)}] × batch ${JSON.stringify(singlePreview.search_space.batch)}`
                        : `${singlePreview.search_space.grid_size} 个离散组合（最多 ${singlePreview.search_space.max_candidates} 个）`}
                    </Descriptions.Item>
                    <Descriptions.Item label="种子">
                      基线 {JSON.stringify(singlePreview.seeds.baseline_seeds)} · 确认 {JSON.stringify(singlePreview.seeds.confirm_seeds)}
                    </Descriptions.Item>
                    <Descriptions.Item label="阶段预算">
                      基线 {singlePreview.phase_budget.baseline_trials} · 搜索 {singlePreview.phase_budget.search_trial_budget} · 确认预留{' '}
                      {singlePreview.phase_budget.confirm_trial_budget}（总上限 {singlePreview.phase_budget.total_max_trials} trial /{' '}
                      {fmtDuration(singlePreview.phase_budget.total_wall_time_s)}）
                    </Descriptions.Item>
                    <Descriptions.Item label="保留范围">
                      {singlePreview.retention.label ?? singlePreview.retention.preset}（
                      {singlePreview.retention.confirmed_by_operator ? '已授权' : '删除均需确认'}）
                    </Descriptions.Item>
                  </Descriptions>
                ) : (
                  <div className="muted" style={{ fontSize: 13, lineHeight: 1.6 }}>
                    点击右上角「预览」验证当前配置并查看精确搜索空间、确认种子与清理范围，不会写入磁盘。
                  </div>
                )}
              </div>
              <div className="submit-box">
                <Button type="primary" block size="large" icon={<RocketOutlined />} loading={submitting} onClick={() => void submitSingle(true)}>
                  创建并启动
                </Button>
                <Button block icon={<ExperimentOutlined />} disabled={submitting} onClick={() => void submitSingle(false)}>
                  只创建（草稿）
                </Button>
              </div>
            </Panel>
          </aside>
        </div>
      ) : (
        <div className="checkout">
          <Panel>
            <Form form={pairedForm} layout="vertical" requiredMark={false}>
              <Section
                index={1}
                title="对照实验协议"
                description="固定主指标 val_angle_mae、固定人工基线 lr=0.001 / batch=2 / num_workers=0、关闭 LLM 与参数变更型回滚/OOM 派生，只改变唯一变量"
              >
                <Row gutter={16}>
                  <Col xs={24}>
                    <Form.Item name="kind" label="实验类型">
                      <Segmented
                        block
                        options={[
                          { value: 'feedback_ablation', label: EXPERIMENT_KIND_LABELS.feedback_ablation },
                          { value: 'search_ablation', label: EXPERIMENT_KIND_LABELS.search_ablation },
                        ]}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={9}>
                    <Form.Item name="group_id" label="实验组 group_id（可选）" tooltip="留空自动生成；所有配对 campaign 以此前缀命名">
                      <Input placeholder={pairedKind === 'search_ablation' ? 'exp-b-tpe-vs-random' : 'exp-a-feedback-ablation'} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={9}>
                    <Form.Item name="title" label="实验标题（可选）">
                      <Input placeholder="留空按实验类型自动填写" />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={6}>
                    <Form.Item name="mode" label="规模预设">
                      <Segmented
                        block
                        options={[
                          { value: 'dev', label: '联调' },
                          { value: 'formal', label: '正式' },
                        ]}
                        onChange={(v) => switchPairedMode(v as 'dev' | 'formal')}
                      />
                    </Form.Item>
                  </Col>
                </Row>
              </Section>

              <Section index={2} title="共享搜索空间与配对种子" description="每个搜索 seed 按相同条件配对并轮换对照组与实验组的执行顺序">
                <Row gutter={16}>
                  <Col xs={12} md={6}>
                    <Form.Item name="lr_min" label="lr 下界">
                      <InputNumber min={1e-7} step={1e-4} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="lr_max" label="lr 上界">
                      <InputNumber min={1e-7} step={1e-4} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  {pairedKind === 'feedback_ablation' ? (
                    <Col xs={12} md={6}>
                      <Form.Item name="lr_grid_count" label="对数等距 lr 个数" tooltip="21 个 lr × 3 个 batch 排除人工基线 = 62 组候选池">
                        <InputNumber min={2} max={100} style={{ width: '100%' }} />
                      </Form.Item>
                    </Col>
                  ) : (
                    <Col xs={12} md={6}>
                      <Form.Item name="warm_start_count" label="共同预热样本数" tooltip="TPE 与随机搜索从完全相同的起始样本出发">
                        <InputNumber min={0} max={20} style={{ width: '100%' }} />
                      </Form.Item>
                    </Col>
                  )}
                  <Col xs={12} md={6}>
                    <Form.Item name="batches" label="batch 集合">
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={6}>
                    <Form.Item name="search_seeds" label="配对搜索 seed">
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={6}>
                    <Form.Item name="baseline_seeds" label="基线训练 seed">
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={4}>
                    <Form.Item name="screen_seed" label="筛选 seed">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name="confirm_seeds" label="全新确认 seed">
                      <Select mode="tags" tokenSeparators={[',', ' ']} />
                    </Form.Item>
                  </Col>
                  {pairedKind === 'search_ablation' ? (
                    <Col xs={24}>
                      <Form.Item name="include_reference" valuePropName="checked" style={{ marginBottom: 0 }}>
                        <Checkbox>附加分层 candidate_list 作为第三参照组（Reference）</Checkbox>
                      </Form.Item>
                    </Col>
                  ) : null}
                </Row>
              </Section>

              <Section
                index={3}
                title="显式搜索与确认预算"
                description="对照模式单独预留确认预算（例如 3 基线 + 40 搜索 + 3 候选确认 + 3 基线确认 = 49 trial），不使用旧 70% 截断"
              >
                <Row gutter={16}>
                  <Col xs={12} md={6}>
                    <Form.Item name="search_trial_budget" label="搜索候选名额">
                      <InputNumber min={1} max={500} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="confirm_top_k" label="确认前 K 名">
                      <InputNumber min={1} max={2} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="trial_timeout_s" label="单次超时（秒）">
                      <InputNumber min={10} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="wall_time_s" label="单组总时限（秒，可空）">
                      <InputNumber min={30} style={{ width: '100%' }} placeholder="自动按阶段估算" />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="search_seconds_budget" label="搜索阶段时限（秒）">
                      <InputNumber min={10} style={{ width: '100%' }} placeholder="自动预留确认" />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="confirm_seconds_budget" label="确认预留时限（秒）">
                      <InputNumber min={10} style={{ width: '100%' }} placeholder="自动计算" />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="allow_early_stop_ranking" label="合法早停参评" valuePropName="checked">
                      <Switch />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name="max_judgment_rounds" label="最多判定轮次">
                      <InputNumber min={1} max={10} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                </Row>
              </Section>

              <Section index={4} title="共享数据、划分与保留策略" description="所有对照组与实验组强制共用同一份数据、时间块划分与清理策略">
                <Row gutter={16}>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'max_samples']} label="样本数（0=全量）">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'epochs']} label="Epoch">
                      <InputNumber min={1} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'val_size']} label="验证集条数">
                      <InputNumber min={1} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={6}>
                    <Form.Item name={['fixed', 'test_size']} label="测试集条数">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['fixed', 'split_kind']} label="划分方式">
                      <Select
                        options={[
                          { value: 'random', label: '随机抽样（联调小样）' },
                          { value: 'time_block', label: '按时间段（正式对照）' },
                        ]}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['fixed', 'block_size']} label="时间块帧数">
                      <InputNumber min={1} style={{ width: '100%' }} disabled={pairedSplitKind !== 'time_block'} />
                    </Form.Item>
                  </Col>
                  <Col xs={12} md={8}>
                    <Form.Item name={['fixed', 'split_seed']} label="划分种子">
                      <InputNumber min={0} style={{ width: '100%' }} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={14}>
                    <Form.Item name="retention_preset" label="保留范围预设（创建前确认清理策略）">
                      <Select options={RETENTION_PRESET_OPTIONS.map((o) => ({ value: o.value, label: `${o.label}` }))} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} md={10}>
                    <Form.Item name="retention_confirmed_by_operator" label="操作者已确认清理范围" valuePropName="checked">
                      <Switch />
                    </Form.Item>
                  </Col>
                </Row>
                {!pairedMaxSamples || Number(pairedMaxSamples) > 5000 ? (
                  <Alert type="warning" showIcon message="当前为全量或大规模数据；正式跑全量前请先完成小样占卡时间校准。" />
                ) : null}
              </Section>
            </Form>
          </Panel>

          <aside className="checkout-side">
            <Panel
              title="配对实验干跑预览"
              subtitle="确认唯一变化因素、空间、种子与阶段预算"
              extra={
                <Button size="small" type="primary" ghost icon={<EyeOutlined />} loading={previewingPaired} onClick={() => void runPairedPreview()}>
                  刷新预览
                </Button>
              }
            >
              <div className="panel-body" style={{ display: 'grid', gap: 12 }}>
                {pairedPreviewErr ? <Alert type="error" showIcon message={pairedPreviewErr} /> : null}
                {pairedPreview ? (
                  <>
                    <Alert
                      type="info"
                      showIcon
                      message="唯一变化因素"
                      description={pairedPreview.varying_factor}
                    />
                    <Descriptions size="small" column={1} layout="vertical" bordered style={{ tableLayout: 'fixed', width: '100%' }}>
                      <Descriptions.Item label="实验组 ID">
                        <span className="mono">{pairedPreview.group_id}</span>
                      </Descriptions.Item>
                      <Descriptions.Item label="搜索空间">
                        {pairedPreview.search_space.pool_size !== null ? (
                          <span>
                            固定候选池 <strong>{pairedPreview.search_space.pool_size}</strong> 组（lr ∈ [
                            {fmtNum(pairedPreview.search_space.lr_bounds[0], 5)}, {fmtNum(pairedPreview.search_space.lr_bounds[1], 5)}]，batch{' '}
                            {JSON.stringify(pairedPreview.search_space.batch)}）
                          </span>
                        ) : (
                          <span>
                            连续对数均匀 lr ∈ [{fmtNum(pairedPreview.search_space.lr_bounds[0], 5)},{' '}
                            {fmtNum(pairedPreview.search_space.lr_bounds[1], 5)}] × batch {JSON.stringify(pairedPreview.search_space.batch)} · 共同预热{' '}
                            <strong>{pairedPreview.search_space.warm_start_count}</strong> 组
                          </span>
                        )}
                      </Descriptions.Item>
                      <Descriptions.Item label="配对种子">
                        <div>搜索 seed：{JSON.stringify(pairedPreview.seeds.search_seeds)}</div>
                        <div>
                          基线 {JSON.stringify(pairedPreview.seeds.baseline_seeds)} · 筛选 {pairedPreview.seeds.screen_seed} · 确认{' '}
                          {JSON.stringify(pairedPreview.seeds.confirm_seeds)}
                        </div>
                      </Descriptions.Item>
                      <Descriptions.Item label="显式阶段预算（单组）">
                        <div>
                          基线 <strong>{pairedPreview.phase_budget.baseline_trials}</strong> + 搜索{' '}
                          <strong>{pairedPreview.phase_budget.search_trial_budget}</strong> + 确认预留{' '}
                          <strong>{pairedPreview.phase_budget.confirm_trial_budget}</strong>（候选{' '}
                          {pairedPreview.phase_budget.confirm_candidate_trials} + 基线新 seed{' '}
                          {pairedPreview.phase_budget.confirm_baseline_extra_trials}）= 总计{' '}
                          <strong>{pairedPreview.phase_budget.total_max_trials}</strong> trial
                        </div>
                        <div className="muted" style={{ fontSize: 12 }}>
                          搜索时限 {fmtDuration(pairedPreview.phase_budget.search_seconds_budget)} · 确认预留{' '}
                          {fmtDuration(pairedPreview.phase_budget.confirm_seconds_budget)} · 单次上限{' '}
                          {fmtDuration(pairedPreview.phase_budget.trial_timeout_s)}
                        </div>
                      </Descriptions.Item>
                      <Descriptions.Item label={`轮换执行顺序（共 ${pairedPreview.campaigns.length} 个 campaign）`}>
                        <div style={{ display: 'grid', gap: 4 }}>
                          {pairedPreview.execution_order.map((block) => (
                            <div key={block.search_seed} style={{ fontSize: 12 }}>
                              <span className="mono">seed={block.search_seed}: </span>
                              {block.arm_order.map((arm, idx) => (
                                <span key={`${block.search_seed}-${arm}`}>
                                  {idx > 0 ? '→ ' : ''}
                                  <Tag color={ARM_LABELS[arm]?.color} style={{ marginInlineEnd: 2 }}>
                                    {ARM_LABELS[arm]?.label ?? arm}
                                  </Tag>
                                </span>
                              ))}
                            </div>
                          ))}
                        </div>
                      </Descriptions.Item>
                      <Descriptions.Item label="受控不变量">
                        <Space wrap size={[4, 4]}>
                          <Tag color="green">best_metric=val_angle_mae</Tag>
                          <Tag>rollback=关</Tag>
                          <Tag>OOM派生=关</Tag>
                          <Tag>LLM=关</Tag>
                        </Space>
                      </Descriptions.Item>
                    </Descriptions>
                  </>
                ) : (
                  <div className="muted" style={{ fontSize: 13, lineHeight: 1.6 }}>
                    点击「刷新预览」计算本次配对实验的精确候选池大小、配对轮换顺序、搜索/确认预算拆分和唯一变化因素。
                  </div>
                )}
              </div>
              <div className="submit-box">
                <Button type="primary" block size="large" icon={<ExperimentOutlined />} loading={submitting} onClick={() => void submitPaired(false)}>
                  创建配对实验（草稿）
                </Button>
                <Button block icon={<RocketOutlined />} disabled={submitting} onClick={() => void submitPaired(true)}>
                  创建并按轮换顺序排队启动
                </Button>
                <div className="submit-note">
                  将自动创建所有配对 campaign 并保存跨组清单 manifest.json；单 GPU 上按轮换顺序串行执行。
                </div>
              </div>
            </Panel>
          </aside>
        </div>
      )}
    </div>
  )
}
