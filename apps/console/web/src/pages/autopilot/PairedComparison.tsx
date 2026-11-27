import {
  ArrowLeftOutlined,
  CheckCircleOutlined,
  ExperimentOutlined,
  ReloadOutlined,
  SaveOutlined,
  WarningOutlined,
} from '@ant-design/icons'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, App, Button, Collapse, Descriptions, Select, Space, Spin, Table, Tag } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import type { EChartsOption } from 'echarts'
import { useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { autopilot } from '../../api'
import type { ComparisonArmSummary, ComparisonPair, ComparisonResult } from '../../api'
import ChartPanel from '../../components/ChartPanel'
import EmptyState from '../../components/EmptyState'
import { Panel, SectionHeader } from '../../components/Panel'
import StatStrip from '../../components/StatStrip'
import StatusTag from '../../components/StatusTag'
import { campaignPath, fmtDuration, fmtNum } from '../../format'
import Markdown from './Markdown'
import { ARM_LABELS, EXPERIMENT_KIND_LABELS, comparePath, formatParams } from './autopilotUtils'

const ARM_COLORS: Record<string, string> = {
  control: '#64748b',
  treatment: '#3b6fd8',
  reference: '#d4892a',
}

function buildCurveOption(result: ComparisonResult): EChartsOption {
  const byArm = result.curves?.by_arm ?? {}
  const series: EChartsOption['series'] = []
  for (const arm of ['control', 'treatment', 'reference'] as const) {
    const runs = byArm[arm] ?? []
    runs.forEach((run) => {
      const pts = (run.points ?? [])
        .filter((p) => p.best_so_far !== null && p.best_so_far !== undefined)
        .map((p) => [Number(p.cumulative_gpu_s.toFixed(2)), p.best_so_far] as [number, number])
      if (!pts.length) return
      const armLabel = ARM_LABELS[arm]?.label ?? arm
      series.push({
        name: `${armLabel} · seed=${run.search_seed}`,
        type: 'line',
        step: 'end',
        showSymbol: true,
        symbolSize: 5,
        lineStyle: { width: 2, color: ARM_COLORS[arm] ?? '#3b6fd8' },
        itemStyle: { color: ARM_COLORS[arm] ?? '#3b6fd8' },
        data: pts,
      })
    })
  }
  return {
    tooltip: { trigger: 'axis' },
    legend: { top: 0, left: 0, type: 'scroll' },
    grid: { top: 38, left: 60, right: 24, bottom: 44 },
    xAxis: {
      type: 'value',
      name: '累计训练 GPU 秒 (s)',
      nameLocation: 'middle',
      nameGap: 28,
    },
    yAxis: {
      type: 'value',
      name: `截至当前最佳 ${result.metric}`,
      scale: true,
    },
    series,
  }
}

export function ComparisonView({ groupId, embedded = false }: { groupId: string; embedded?: boolean }) {
  const { message } = App.useApp()
  const queryClient = useQueryClient()
  const [saving, setSaving] = useState(false)

  const comp = useQuery({
    queryKey: ['autopilot', 'comparison', groupId],
    queryFn: () => autopilot.comparison(groupId, true),
    enabled: Boolean(groupId),
  })

  const chartOption = useMemo(() => (comp.data ? buildCurveOption(comp.data) : null), [comp.data])

  if (comp.isLoading) return <Spin style={{ display: 'block', marginTop: 48 }} />
  if (comp.isError || !comp.data) {
    return (
      <Alert
        type="error"
        showIcon
        message="无法加载配对对照结果"
        description={String((comp.error as Error)?.message ?? '')}
      />
    )
  }

  const data = comp.data
  const s = data.summary
  const provChecks = (data.manifest?.provenance_checks ?? {}) as Record<
    string,
    { values?: string[]; present?: number; total?: number; consistent?: boolean } | boolean
  >

  const saveReport = async () => {
    setSaving(true)
    try {
      await autopilot.evaluateComparison({
        ...data.manifest,
        title: data.title,
        varying_factor: data.varying_factor,
        save: true,
      })
      message.success('已写入 comparison.json、manifest.json、report.md 与图表')
      await queryClient.invalidateQueries({ queryKey: ['autopilot', 'comparisons'] })
      await queryClient.invalidateQueries({ queryKey: ['autopilot', 'comparison', groupId] })
    } catch (e) {
      message.error((e as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const pairCols: ColumnsType<ComparisonPair> = [
    { title: '搜索 Seed', dataIndex: 'search_seed', width: 92, render: (v: number) => <span className="num">{v}</span> },
    {
      title: '轮换顺序',
      dataIndex: 'arm_order',
      render: (order: string[]) => (
        <Space size={4}>
          {order.map((a, i) => (
            <span key={`${a}-${i}`}>
              {i > 0 ? '→ ' : ''}
              <Tag color={ARM_LABELS[a as keyof typeof ARM_LABELS]?.color}>
                {ARM_LABELS[a as keyof typeof ARM_LABELS]?.label ?? a}
              </Tag>
            </span>
          ))}
        </Space>
      ),
    },
    {
      title: `对照组均值 (${data.metric})`,
      key: 'ctrl',
      render: (_, r) => <span className="num">{fmtNum(r.control?.confirm_mean, 5)}</span>,
    },
    {
      title: `实验组均值 (${data.metric})`,
      key: 'treat',
      render: (_, r) => <span className="num">{fmtNum(r.treatment?.confirm_mean, 5)}</span>,
    },
    {
      title: '实验组 − 对照组',
      dataIndex: 'paired_diff',
      render: (v: number | null) =>
        v === null || v === undefined ? (
          <span className="muted">—</span>
        ) : (
          <Tag color={data.direction === 'minimize' ? (v < 0 ? 'green' : v > 0 ? 'red' : 'default') : v > 0 ? 'green' : 'red'}>
            <span className="num">{v >= 0 ? `+${v.toFixed(5)}` : v.toFixed(5)}</span>
          </Tag>
        ),
    },
    {
      title: '末轮 MAE（对 / 实）',
      key: 'final_mae',
      render: (_, r) => (
        <span className="num">
          {fmtNum(r.control?.confirm_final_mean, 5)} / {fmtNum(r.treatment?.confirm_final_mean, 5)}
        </span>
      ),
    },
    {
      title: '确认完整度',
      key: 'comp',
      render: (_, r) => (
        <Tag color={r.complete_pair ? 'green' : 'orange'}>
          对 {r.control.n_confirm_actual}/{r.control.n_confirm_expected} · 实 {r.treatment.n_confirm_actual}/
          {r.treatment.n_confirm_expected}
          {r.n_confirm_pairs !== undefined && ` · 共同 ${r.n_confirm_pairs}/${r.n_confirm_pairs_expected}`}
        </Tag>
      ),
    },
    {
      title: '实际改序',
      key: 'reorders',
      width: 90,
      render: (_, r) => <span className="num">{r.treatment?.feedback_reorder_count ?? 0}</span>,
    },
  ]

  const armRows: (ComparisonArmSummary & { search_seed: number; rowKey: string })[] = []
  for (const pair of data.pairs ?? []) {
    for (const key of ['control', 'treatment', 'reference'] as const) {
      const a = pair[key]
      if (a) armRows.push({ ...a, search_seed: pair.search_seed, rowKey: `${pair.search_seed}-${key}-${a.campaign_id}` })
    }
  }

  const armCols: ColumnsType<ComparisonArmSummary & { search_seed: number; rowKey: string }> = [
    { title: 'Seed', dataIndex: 'search_seed', width: 64, render: (v: number) => <span className="num">{v}</span> },
    {
      title: '组别',
      dataIndex: 'arm',
      width: 96,
      render: (arm: keyof typeof ARM_LABELS) => <Tag color={ARM_LABELS[arm]?.color}>{ARM_LABELS[arm]?.label ?? arm}</Tag>,
    },
    {
      title: 'Campaign',
      dataIndex: 'campaign_id',
      render: (cid: string, r) => (
        <div className="cell-stack">
          <Link to={campaignPath(cid)} className="table-link cell-title mono">
            {cid}
          </Link>
          <span className="cell-sub">
            {r.strategy} · <StatusTag status={r.status} />
          </span>
        </div>
      ),
    },
    {
      title: '推荐配置',
      key: 'rec',
      render: (_, r) =>
        r.recommended_is_baseline ? (
          <Tag color="blue">人工基线（复用实测）</Tag>
        ) : (
          <span className="mono">{formatParams(r.recommended_params)}</span>
        ),
    },
    { title: '训练 GPU', dataIndex: 'gpu_run_s', render: (v: number) => <span className="num">{fmtDuration(v)}</span> },
    { title: '排队等锁', dataIndex: 'queue_wait_s', render: (v: number) => <span className="num">{fmtDuration(v)}</span> },
    { title: '独立评测', dataIndex: 'eval_gpu_s', render: (v: number) => <span className="num">{fmtDuration(v)}</span> },
    { title: '总 GPU', dataIndex: 'total_gpu_s', render: (v: number) => <strong className="num">{fmtDuration(v)}</strong> },
    {
      title: '有效 / 失败 / 无效 / 早停',
      key: 'counts',
      render: (_, r) => (
        <span className="num">
          {r.valid_trials} / {r.failed_trials} / {r.invalid_trials} / {r.early_stop_trials}
        </span>
      ),
    },
    {
      title: '预检拒绝 (0s)',
      dataIndex: 'precheck_rejected',
      render: (v: number) => <span className="num">{v}</span>,
    },
    {
      title: '回滚 / 重试 / 人工',
      key: 'ops',
      render: (_, r) => (
        <span className="num">
          {r.rollbacks} / {r.infra_retries} / {r.human_interventions}
        </span>
      ),
    },
  ]

  const fileHashRows = Object.entries(data.manifest?.file_hashes ?? {}).map(([rel, sha]) => ({
    rel,
    sha,
  }))

  const hasCurvePoints = Object.values(data.curves?.by_arm ?? {}).some((runs) =>
    runs.some((r) => (r.points ?? []).some((p) => p.best_so_far !== null && p.best_so_far !== undefined)),
  )

  return (
    <div style={{ display: 'grid', gap: 20 }}>
      {!embedded ? (
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
          <div>
            <Space wrap>
              <Tag color="blue">{EXPERIMENT_KIND_LABELS[data.kind] ?? data.kind}</Tag>
              <span className="mono muted">{data.group_id}</span>
            </Space>
            {data.varying_factor ? (
              <div className="muted" style={{ marginTop: 4 }}>
                唯一变化因素：{data.varying_factor}
              </div>
            ) : null}
          </div>
          <Space>
            <Button icon={<ReloadOutlined />} onClick={() => comp.refetch()}>
              重新计算
            </Button>
            <Button type="primary" icon={<SaveOutlined />} loading={saving} onClick={saveReport}>
              保存对比报告与清单
            </Button>
          </Space>
        </div>
      ) : null}

      <Alert
        type={s.n_complete_pairs === 0 ? 'info' : s.within_baseline_noise ? 'warning' : 'success'}
        showIcon
        message="配对实验结论"
        description={s.conclusion}
      />

      {s.caveats?.length ? (
        <Alert
          type="warning"
          showIcon
          icon={<WarningOutlined />}
          message="限制与核验说明"
          description={
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              {s.caveats.map((c, idx) => (
                <li key={idx}>{c}</li>
              ))}
            </ul>
          }
        />
      ) : null}

      <StatStrip
        items={[
          {
            label: '配对差值（实验 − 对照）',
            value: s.diff_mean !== null && s.diff_mean !== undefined ? `${s.diff_mean >= 0 ? '+' : ''}${fmtNum(s.diff_mean, 5)}` : '—',
            hint: `样本标准差 ${fmtNum(s.diff_std, 5)} · 完整配对 ${s.n_complete_pairs}/${s.n_search_seeds_planned}`,
          },
          {
            label: `对照组均值 (${data.metric})`,
            value: fmtNum(s.control_mean, 5),
            hint: `± ${fmtNum(s.control_std, 5)}`,
          },
          {
            label: `实验组均值 (${data.metric})`,
            value: fmtNum(s.treatment_mean, 5),
            hint: `± ${fmtNum(s.treatment_std, 5)}`,
          },
          {
            label: '基线噪声水平 (std)',
            value: fmtNum(s.baseline_noise_std, 5),
            hint:
              s.within_baseline_noise === true
                ? '差值落在基线噪声内'
                : s.within_baseline_noise === false
                  ? '超过基线噪声'
                  : '待确认',
          },
          {
            label: '总 GPU 占卡耗时',
            value: fmtDuration(
              (s.gpu_cost_summary?.control?.total_gpu_s ?? 0) +
                (s.gpu_cost_summary?.treatment?.total_gpu_s ?? 0) +
                (s.gpu_cost_summary?.reference?.total_gpu_s ?? 0),
            ),
            hint:
              data.kind === 'feedback_ablation'
                ? `反馈实际改序 ${s.feedback_total_reorders} 次`
                : `共 ${data.manifest?.campaign_ids?.length ?? 0} 个 campaign`,
          },
        ]}
      />

      {chartOption && hasCurvePoints ? (
        <ChartPanel
          title="预算内最佳验证值曲线（Best-so-far vs Cumulative GPU Seconds）"
          subtitle={`横轴为累计训练占卡秒数（含失败与重试，不含排队等锁）；纵轴为截至当时的最佳 ${data.metric}`}
          option={chartOption}
          height={320}
        />
      ) : (
        <Panel title="预算内最佳验证值曲线">
          <EmptyState compact title="尚无有效搜索曲线点" description="待各组运行并产生有效 trial 后自动绘制" />
        </Panel>
      )}

      <div>
        <SectionHeader title="逐搜索 Seed 配对确认差值" description="按搜索 seed 配对计算“实验组减对照组”，重复或确认不全均标出实际确认数" />
        <Panel>
          <Table rowKey="search_seed" columns={pairCols} dataSource={data.pairs ?? []} pagination={false} size="middle" scroll={{ x: true }} />
        </Panel>
      </div>

      <div>
        <SectionHeader title="各组 GPU 成本、有效/失败统计与人工介入" description="训练占卡、排队等锁、独立评测与预检拒绝（0s）分列统计" />
        <Panel>
          <Table rowKey="rowKey" columns={armCols} dataSource={armRows} pagination={false} size="middle" scroll={{ x: true }} />
        </Panel>
      </div>

      <div>
        <SectionHeader
          title="跨组一致性核验与 Manifest SHA-256 清单"
          description="核对 split_hash、val_hash、data_hash、image_content_digest、code_hash 与经验库快照哈希"
          extra={
            <Tag color={provChecks.all_consistent ? 'green' : 'red'} icon={provChecks.all_consistent ? <CheckCircleOutlined /> : <WarningOutlined />}>
              {provChecks.all_consistent ? '跨组不变量全部一致' : '存在不一致项'}
            </Tag>
          }
        />
        <Panel padded>
          <Descriptions size="small" bordered column={{ xs: 1, sm: 2 }}>
            {['split_hash', 'val_hash', 'data_hash', 'image_content_digest', 'code_hash', 'experience_snapshot_sha256'].map((key) => {
              const info = provChecks[key] as
                | { values?: string[]; present?: number; total?: number; consistent?: boolean }
                | undefined
              return (
                <Descriptions.Item key={key} label={<span className="mono">{key}</span>}>
                  <Space wrap>
                    <Tag color={info?.consistent ? 'green' : 'red'}>{info?.consistent ? '一致' : '不一致'}</Tag>
                    <span className="muted">
                      ({info?.present ?? 0}/{info?.total ?? 0})
                    </span>
                    {(info?.values ?? []).map((v) => (
                      <code key={v}>{v.slice(0, 16)}</code>
                    ))}
                    {!(info?.values ?? []).length ? <span className="muted">—</span> : null}
                  </Space>
                </Descriptions.Item>
              )
            })}
          </Descriptions>

          <Collapse
            ghost
            size="small"
            style={{ marginTop: 12 }}
            items={[
              {
                key: 'hashes',
                label: `原始档案文件 SHA-256 清单（${fileHashRows.length} 个文件）`,
                children: (
                  <Table
                    size="small"
                    rowKey="rel"
                    pagination={{ pageSize: 15, hideOnSinglePage: true }}
                    dataSource={fileHashRows}
                    columns={[
                      { title: '相对路径', dataIndex: 'rel', render: (v: string) => <span className="mono">{v}</span> },
                      { title: 'SHA-256', dataIndex: 'sha', render: (v: string) => <span className="mono">{v}</span> },
                    ]}
                  />
                ),
              },
              ...(data.markdown
                ? [
                    {
                      key: 'markdown',
                      label: '可复算 Markdown 对照报告预览',
                      children: (
                        <Markdown
                          text={data.markdown}
                          resolveImage={(src) => autopilot.comparisonFigureUrl(groupId, src.replace(/^figures\//, ''))}
                        />
                      ),
                    },
                  ]
                : []),
            ]}
          />
        </Panel>
      </div>
    </div>
  )
}

export default function PairedComparison() {
  const { groupId } = useParams()
  const navigate = useNavigate()
  const list = useQuery({
    queryKey: ['autopilot', 'comparisons'],
    queryFn: autopilot.comparisons,
  })

  const items = list.data ?? []
  const activeGroupId = groupId ?? items[0]?.group_id ?? null

  return (
    <div>
      <div className="page-title">
        <div>
          <Space>
            <Button type="text" icon={<ArrowLeftOutlined />} onClick={() => navigate('/autopilot')} aria-label="返回" />
            <h2>配对对照实验汇总</h2>
          </Space>
          <div className="page-subtitle">
            同 GPU、同数据、同预算下比较实验 A（逐轮反馈消融）与实验 B（TPE vs 随机搜索）的配对差值、GPU 成本与可复算清单
          </div>
        </div>
        <Space>
          {items.length ? (
            <Select
              style={{ minWidth: 280 }}
              value={activeGroupId ?? undefined}
              onChange={(gid) => navigate(comparePath(gid))}
              options={items.map((item) => ({
                value: item.group_id,
                label: `${item.group_id} · ${EXPERIMENT_KIND_LABELS[item.kind ?? ''] ?? item.kind ?? ''} (${item.n_pairs} 组)`,
              }))}
            />
          ) : null}
          <Button type="primary" icon={<ExperimentOutlined />} onClick={() => navigate('/autopilot/new?mode=paired')}>
            新建配对实验
          </Button>
        </Space>
      </div>

      {list.isLoading ? <Spin style={{ display: 'block', marginTop: 60 }} /> : null}
      {!list.isLoading && !activeGroupId ? (
        <Panel>
          <EmptyState
            title="还没有配对对照实验"
            description="在“新建 campaign”页面切换到“配对对照实验”，可预览搜索空间、配对种子与显式阶段预算并一键创建实验 A / B"
            action={
              <Button type="primary" icon={<ExperimentOutlined />} onClick={() => navigate('/autopilot/new?mode=paired')}>
                新建配对实验
              </Button>
            }
          />
        </Panel>
      ) : null}
      {activeGroupId ? <ComparisonView groupId={activeGroupId} /> : null}
    </div>
  )
}
