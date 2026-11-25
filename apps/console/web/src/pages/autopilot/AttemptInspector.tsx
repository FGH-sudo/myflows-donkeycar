import {
  AlertOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  ExclamationCircleOutlined,
  HistoryOutlined,
  MinusCircleOutlined,
  RollbackOutlined,
  SafetyCertificateOutlined,
} from '@ant-design/icons'
import { useQuery } from '@tanstack/react-query'
import { Alert, Card, Col, Descriptions, Row, Select, Space, Spin, Switch, Table, Tag, Tooltip } from 'antd'
import { useState } from 'react'
import { autopilot } from '../../api'
import type { AttemptVerdict, EvidenceRef, Trial, TriggeredRuleItem, VerifierCheckItem } from '../../api'
import EmptyState from '../../components/EmptyState'
import { Panel, SectionHeader } from '../../components/Panel'
import StatusTag from '../../components/StatusTag'
import { PHASE_TEXT, fmtDuration, fmtNum, fmtTime } from '../../format'
import { EvidenceRefChip } from './EvidenceDrawer'
import {
  DECISION_META,
  FAILURE_CATEGORY_LABELS,
  PROVENANCE_META,
  VERIFIER_CHECK_LABELS,
  formatParams,
} from './autopilotUtils'

function ProvenanceBadge({ value, field }: { value?: string | null; field?: string }) {
  if (!value) return null
  const meta = PROVENANCE_META[value] ?? { label: value, color: 'default', tip: value }
  return (
    <Tooltip title={field ? `${field}：${meta.tip}` : meta.tip}>
      <Tag color={meta.color} style={{ marginInlineEnd: 0 }}>
        {meta.label}
      </Tag>
    </Tooltip>
  )
}

function CheckIcon({ item }: { item?: VerifierCheckItem }) {
  if (!item) return <MinusCircleOutlined style={{ color: 'var(--text-faint)' }} />
  const st = item.status
  if (st === 'pass' || item.passed === true || item.ok === true) {
    if (st === 'not_applicable' || st === 'skip') {
      return <MinusCircleOutlined style={{ color: 'var(--text-muted)' }} />
    }
    return <CheckCircleOutlined style={{ color: 'var(--green)' }} />
  }
  if (st === 'fail' || item.passed === false || item.ok === false) {
    return <CloseCircleOutlined style={{ color: 'var(--red)' }} />
  }
  if (st === 'warn') return <ExclamationCircleOutlined style={{ color: 'var(--orange)' }} />
  return <MinusCircleOutlined style={{ color: 'var(--text-muted)' }} />
}

function AttemptCard({
  attempt,
  onOpenRef,
}: {
  attempt: AttemptVerdict
  onOpenRef: (ref: EvidenceRef) => void
}) {
  const fp = attempt.field_provenance ?? {}
  const facts = attempt.observation?.facts ?? {}
  const citations = attempt.observation?.citations ?? []
  const metrics = attempt.metrics ?? {}
  const inference = attempt.inference ?? {}
  const unknowns = attempt.unknowns ?? []
  const decision = attempt.decision ?? {}
  const verification = attempt.verification ?? {}
  const checks = verification.checks ?? {}
  const stop = attempt.stop ?? {}
  const rollback = attempt.rollback_target
  const counters = attempt.counters ?? {}

  const decisionMeta = decision.verdict ? DECISION_META[decision.verdict] : undefined
  const schedMeta = decision.scheduler_status ? DECISION_META[decision.scheduler_status] : undefined
  const failCat = verification.failure_category ? FAILURE_CATEGORY_LABELS[verification.failure_category] : undefined

  const reasoningList: string[] = Array.isArray(inference.reasoning)
    ? inference.reasoning
    : inference.reasoning
      ? [inference.reasoning]
      : []

  const triggeredRules = inference.triggered_rules ?? []

  const metricRows = Object.entries(metrics).map(([key, entry]) => ({
    key,
    name: key,
    value: entry?.value,
    unit: entry?.unit ?? '',
    source: entry?.source ?? '—',
    evidence_ref: entry?.evidence_ref ?? null,
  }))

  const orderedChecks = ['completeness', 'consistency', 'anomaly', 'reproduction', 'archiving']
  const extraChecks = Object.keys(checks).filter((k) => !orderedChecks.includes(k))
  const allCheckKeys = [...orderedChecks, ...extraChecks]

  const factEntries: [string, string][] = [
    ['尝试状态', String(facts.status ?? '—')],
    ['来源/原因', String(facts.cause ?? '—')],
    ['进程退出码', facts.exit_code !== null && facts.exit_code !== undefined ? String(facts.exit_code) : '—'],
    [
      '训练步数',
      facts.steps_completed !== null && facts.steps_completed !== undefined
        ? `${String(facts.steps_completed)}（step ${String(facts.first_step ?? '—')} → ${String(facts.last_step ?? '—')}）`
        : '—',
    ],
    [
      '首步 / 末步 / 峰值 loss',
      `${fmtNum(facts.first_loss as number | null, 4)} / ${fmtNum(facts.last_loss as number | null, 4)} / ${fmtNum(facts.peak_loss as number | null, 4)}${
        facts.peak_loss_step !== null && facts.peak_loss_step !== undefined ? ` (step ${String(facts.peak_loss_step)})` : ''
      }`,
    ],
    [
      '训练样本数（实测 / 计划）',
      facts.samples_trained !== null && facts.samples_trained !== undefined
        ? `${String(facts.samples_trained)} / ${String(facts.samples_expected ?? '—')}`
        : '—',
    ],
    [
      'GPU 峰值显存 / 利用率中位数',
      `${facts.gpu_mem_peak_mb != null ? `${fmtNum(facts.gpu_mem_peak_mb as number, 1)} MB` : '—'} / ${
        facts.gpu_util_median_pct != null ? `${fmtNum(facts.gpu_util_median_pct as number, 0)}%` : '—'
      }`,
    ],
    [
      '占卡耗时 / 等锁耗时',
      `${fmtDuration(facts.run_s as number | null)} / ${fmtDuration(facts.lock_wait_s as number | null)}`,
    ],
    ['策略早停 / STOP_TRAINING', `${facts.stopped_early ? '是' : '否'} / ${facts.stopped_by_file ? '是' : '否'}`],
  ]

  const rbSummary =
    rollback?.verification_summary && typeof rollback.verification_summary === 'object'
      ? (rollback.verification_summary as Record<string, unknown>)
      : null

  return (
    <Card
      size="small"
      style={{ marginBottom: 16 }}
      title={
        <Space wrap>
          <span className="mono" style={{ fontWeight: 600 }}>
            Attempt #{attempt.attempt}
          </span>
          <Tag className="mono">{attempt.run_id}</Tag>
          <ProvenanceBadge value={attempt.provenance} />
          {decisionMeta ? <Tag color={decisionMeta.color}>{decisionMeta.label}</Tag> : null}
          {schedMeta && decision.scheduler_status !== decision.verdict ? (
            <Tag color={schedMeta.color}>调度：{schedMeta.label}</Tag>
          ) : null}
          {verification.status ? (
            verification.status === 'early_stop' ? (
              <Tag color="cyan">策略早停</Tag>
            ) : (
              <StatusTag status={verification.status} />
            )
          ) : null}
          <Tag color={verification.ranking_eligible ? 'green' : 'default'}>
            {verification.ranking_eligible ? '可参与排名' : '不参与排名'}
          </Tag>
          {failCat ? <Tag color={failCat.color}>{failCat.label}</Tag> : null}
        </Space>
      }
      extra={
        <Space size={8} wrap>
          <Tooltip title="复核轮次 / 基础设施重试 / 参数修正恢复（分别计数）">
            <span className="muted mono" style={{ fontSize: 12 }}>
              轮次 {counters.judgment_round ?? attempt.judgment_round} · 重试 {counters.infra_retries ?? 0} · 恢复{' '}
              {counters.recovery_attempts ?? 0}
            </span>
          </Tooltip>
        </Space>
      }
    >
      <Row gutter={[16, 16]}>
        {/* Config & Stop Banner */}
        <Col xs={24} style={{ minWidth: 0 }}>
          <Descriptions size="small" bordered column={{ xs: 1, sm: 2, lg: 3 }} style={{ tableLayout: 'fixed' }}>
            <Descriptions.Item label="请求参数">
              <span className="mono">{formatParams(attempt.config?.requested_params)}</span>
            </Descriptions.Item>
            <Descriptions.Item label="本次生效参数">
              <span className="mono" style={{ fontWeight: 600 }}>
                {formatParams(attempt.config?.effective_params)}
              </span>
            </Descriptions.Item>
            <Descriptions.Item label="训练 Seed / Job">
              <span className="mono">
                seed={attempt.config?.train_seed ?? '—'} · job={attempt.job_id ?? '—'}
              </span>
            </Descriptions.Item>
            <Descriptions.Item label="停止状态 (stop)">
              <Space wrap size={4}>
                <Tag color={stop.stopped ? 'orange' : 'default'}>
                  {stop.stopped ? `${stop.source ?? 'stopped'}${stop.kind ? `:${stop.kind}` : ''}` : '正常退出'}
                </Tag>
                {stop.step !== null && stop.step !== undefined ? <Tag>检测步 {stop.step}</Tag> : null}
                {stop.since_step !== null && stop.since_step !== undefined ? <Tag color="red">异常起点步 {stop.since_step}</Tag> : null}
                {stop.exit_code !== null && stop.exit_code !== undefined ? (
                  <Tag color={stop.exit_code === 0 ? 'green' : 'red'}>exit_code={stop.exit_code}</Tag>
                ) : null}
                <EvidenceRefChip evidenceRef={stop.evidence_ref} onOpen={onOpenRef} />
              </Space>
            </Descriptions.Item>
            <Descriptions.Item label="预算快照 (budget)">
              <span className="mono">
                阶段 {PHASE_TEXT[attempt.budget?.phase ?? ''] ?? attempt.budget?.phase ?? '—'} · 剩余 trial{' '}
                {attempt.budget?.remaining_trials ?? '—'} · 剩余 {fmtDuration(attempt.budget?.remaining_seconds)}
              </span>
            </Descriptions.Item>
            <Descriptions.Item label="判定动作 (decision)">
              <span>{decision.action ?? '—'}</span>
              {decision.reason ? <div className="muted">{decision.reason}</div> : null}
            </Descriptions.Item>
          </Descriptions>
        </Col>

        {/* Observation & Metrics */}
        <Col xs={24} lg={12}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <strong>观测事实与原始引用（Observation）</strong>
            <ProvenanceBadge value={fp.observation} field="observation" />
          </div>
          <Descriptions size="small" column={1} bordered>
            {factEntries.map(([label, val]) => (
              <Descriptions.Item key={label} label={label}>
                <span className="mono">{val}</span>
              </Descriptions.Item>
            ))}
          </Descriptions>
          {citations.length ? (
            <div style={{ marginTop: 10 }}>
              <div className="muted" style={{ fontSize: 12, marginBottom: 4 }}>
                原始证据引用（点击查看原始文件行）：
              </div>
              <Space wrap size={[4, 4]}>
                {citations.map((ref, idx) => (
                  <EvidenceRefChip key={`${ref.file}-${ref.line ?? idx}-${idx}`} evidenceRef={ref} onOpen={onOpenRef} />
                ))}
              </Space>
            </div>
          ) : null}
        </Col>

        {/* Metrics & Unknowns */}
        <Col xs={24} lg={12}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <strong>结构化指标（Metrics）</strong>
            <ProvenanceBadge value={fp.metrics} field="metrics" />
          </div>
          <Table
            size="small"
            pagination={false}
            scroll={{ x: true }}
            rowKey="key"
            dataSource={metricRows}
            columns={[
              { title: '指标', dataIndex: 'name', render: (v: string) => <span className="mono">{v}</span> },
              {
                title: '数值',
                dataIndex: 'value',
                render: (v: number | null, row) =>
                  v === null || v === undefined ? (
                    <Tag color="default">null（缺测）</Tag>
                  ) : (
                    <span className="num">
                      {fmtNum(v, 5)} {row.unit ? <span className="muted">{row.unit}</span> : null}
                    </span>
                  ),
              },
              {
                title: '依据',
                key: 'ref',
                render: (_, row) =>
                  row.evidence_ref ? (
                    <EvidenceRefChip evidenceRef={row.evidence_ref} onOpen={onOpenRef} />
                  ) : (
                    <span className="muted mono">{row.source}</span>
                  ),
              },
            ]}
          />

          <div style={{ marginTop: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <strong>未知 / 缺测项（Unknowns · {unknowns.length}）</strong>
            </div>
            {unknowns.length ? (
              <Table
                size="small"
                pagination={false}
                rowKey={(r, i) => `${r.field}-${i}`}
                dataSource={unknowns}
                columns={[
                  { title: '字段', dataIndex: 'field', render: (v: string) => <span className="mono">{v}</span> },
                  { title: '值', key: 'val', width: 64, render: () => <Tag>null</Tag> },
                  { title: '缺测原因', dataIndex: 'reason' },
                ]}
              />
            ) : (
              <div className="muted" style={{ fontSize: 12 }}>
                无缺测项
              </div>
            )}
          </div>
        </Col>

        {/* Critic Inference */}
        <Col xs={24} lg={12}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <Space size={6}>
              <AlertOutlined />
              <strong>Critic 推断与规则依据（Inference）</strong>
            </Space>
            <ProvenanceBadge value={fp.inference} field="inference" />
          </div>
          <div
            style={{
              border: '1px solid var(--border)',
              borderRadius: 8,
              padding: 12,
              background: 'var(--bg-subtle)',
              display: 'grid',
              gap: 8,
            }}
          >
            <Space wrap>
              {inference.detection_step !== null && inference.detection_step !== undefined ? (
                <Tag color="orange">检测触发步：{inference.detection_step}</Tag>
              ) : null}
              {inference.anomaly_start_step !== null && inference.anomaly_start_step !== undefined ? (
                <Tag color="red">异常起始步：{inference.anomaly_start_step}</Tag>
              ) : null}
            </Space>
            {reasoningList.length ? (
              <div>
                {reasoningList.map((line, i) => (
                  <div key={i} style={{ marginBottom: 4 }}>
                    {line}
                  </div>
                ))}
              </div>
            ) : (
              <div className="muted">无额外异常推断</div>
            )}
            {triggeredRules.length ? (
              <div style={{ display: 'grid', gap: 6 }}>
                <div className="muted" style={{ fontSize: 12 }}>
                  命中规则：
                </div>
                {triggeredRules.map((item, idx) => {
                  if (typeof item === 'string') {
                    return <Tag key={idx}>{item}</Tag>
                  }
                  const ruleObj = item as TriggeredRuleItem
                  return (
                    <div
                      key={`${ruleObj.rule}-${idx}`}
                      style={{
                        border: '1px solid var(--border)',
                        borderRadius: 6,
                        padding: '6px 10px',
                        background: 'var(--bg-surface)',
                      }}
                    >
                      <Space wrap size={6}>
                        <Tag color="blue" className="mono">
                          {ruleObj.rule}
                        </Tag>
                        {ruleObj.category ? <Tag>{ruleObj.category}</Tag> : null}
                      </Space>
                      {ruleObj.message ? <div style={{ marginTop: 4 }}>{ruleObj.message}</div> : null}
                      {ruleObj.evidence_refs?.length ? (
                        <Space wrap size={[4, 4]} style={{ marginTop: 4 }}>
                          {ruleObj.evidence_refs.map((ref, rIdx) => (
                            <EvidenceRefChip key={rIdx} evidenceRef={ref} onOpen={onOpenRef} />
                          ))}
                        </Space>
                      ) : null}
                    </div>
                  )
                })}
              </div>
            ) : null}
          </div>
        </Col>

        {/* Verifier 5-Dimension Checklist */}
        <Col xs={24} lg={12}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <Space size={6}>
              <SafetyCertificateOutlined />
              <strong>Verifier 五维核验清单（Verification）</strong>
            </Space>
            <ProvenanceBadge value={fp.verification} field="verification" />
          </div>
          <div style={{ border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden' }}>
            {allCheckKeys.map((dim) => {
              const item = checks[dim]
              const reasons = item?.reasons?.filter(Boolean) ?? (item?.reason ? [item.reason] : [])
              return (
                <div
                  key={dim}
                  style={{
                    display: 'flex',
                    alignItems: 'flex-start',
                    gap: 10,
                    padding: '8px 12px',
                    borderBottom: '1px solid var(--border)',
                    background: 'var(--bg-surface)',
                  }}
                >
                  <span style={{ marginTop: 2 }}>
                    <CheckIcon item={item} />
                  </span>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                      <span style={{ fontWeight: 500 }}>{VERIFIER_CHECK_LABELS[dim] ?? dim}</span>
                      <Tag>{item?.status ?? 'unknown'}</Tag>
                    </div>
                    {reasons.length ? (
                      <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>
                        {reasons.join('；')}
                      </div>
                    ) : null}
                  </div>
                </div>
              )
            })}
          </div>
          {verification.missing_evidence?.length ? (
            <Alert
              style={{ marginTop: 8 }}
              type="warning"
              showIcon
              message={`缺少必需证据：${verification.missing_evidence.join('、')}`}
            />
          ) : null}
        </Col>

        {/* Rollback Target */}
        {rollback ? (
          <Col xs={24}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
              <Space size={6}>
                <RollbackOutlined />
                <strong>恢复点与回退决策（Rollback Target）</strong>
              </Space>
              <ProvenanceBadge value={fp.rollback_target} field="rollback_target" />
            </div>
            <Descriptions size="small" bordered column={{ xs: 1, sm: 2, lg: 3 }}>
              <Descriptions.Item label="恢复模式">
                <Tag color="purple">{rollback.mode ?? 'training_state'}</Tag>
              </Descriptions.Item>
              <Descriptions.Item label="目标恢复点">
                <span className="mono">
                  {rollback.target_trial_id ?? attempt.trial_id} / attempt-{rollback.target_attempt ?? '—'} / step{' '}
                  {rollback.target_step ?? '—'}
                </span>
                {rollback.resulting_attempt ? (
                  <Tag color="blue" style={{ marginLeft: 8 }}>
                    → Attempt #{rollback.resulting_attempt}
                  </Tag>
                ) : null}
              </Descriptions.Item>
              <Descriptions.Item label="参数改动">
                {rollback.param_changes ? (
                  <Space wrap size={4}>
                    {Object.entries(rollback.param_changes).map(([k, v]) => {
                      if (v && typeof v === 'object' && ('before' in v || 'after' in v)) {
                        const pair = v as { before?: unknown; after?: unknown }
                        return (
                          <Tag key={k} color="geekblue" className="mono">
                            {k}: {String(pair.before)} → {String(pair.after)}
                          </Tag>
                        )
                      }
                      return (
                        <Tag key={k} className="mono">
                          {k}={String(v)}
                        </Tag>
                      )
                    })}
                  </Space>
                ) : (
                  '—'
                )}
              </Descriptions.Item>
              <Descriptions.Item label="选择原因" span={3}>
                {rollback.reason ?? '—'}
              </Descriptions.Item>
              {rbSummary ? (
                <Descriptions.Item label="恢复点校验信息" span={3}>
                  <Space wrap>
                    <Tag color={rbSummary.verified ? 'green' : 'red'}>
                      {rbSummary.verified ? '已通过完整性校验' : '未通过校验'}
                    </Tag>
                    {rbSummary.cleaned ? <Tag color="default">临时断点已清理（保留校验摘要）</Tag> : null}
                    {rbSummary.manifest_sha256 ? (
                      <span className="mono">manifest: {String(rbSummary.manifest_sha256).slice(0, 16)}</span>
                    ) : null}
                    <span>{String(rbSummary.reason ?? '')}</span>
                  </Space>
                </Descriptions.Item>
              ) : null}
              {rollback.verified_config_ref ? (
                <Descriptions.Item label="已验证配置回退引用" span={3}>
                  <span className="mono">{JSON.stringify(rollback.verified_config_ref)}</span>
                </Descriptions.Item>
              ) : null}
            </Descriptions>
          </Col>
        ) : null}
      </Row>
    </Card>
  )
}

export default function AttemptInspector({
  cid,
  trials,
  selectedTrialId,
  onSelectTrial,
  onOpenRef,
}: {
  cid: string
  trials: Trial[]
  selectedTrialId: string | null
  onSelectTrial: (tid: string) => void
  onOpenRef: (ref: EvidenceRef) => void
}) {
  const [forceReplay, setForceReplay] = useState(false)
  const fallbackTrialId =
    selectedTrialId && trials.some((t) => t.trial_id === selectedTrialId)
      ? selectedTrialId
      : trials.find((t) => (t.attempts?.length ?? 0) > 1)?.trial_id ?? trials[0]?.trial_id ?? null

  const replay = useQuery({
    queryKey: ['autopilot', cid, 'trial-attempts', fallbackTrialId, forceReplay],
    queryFn: () => autopilot.trialAttempts(cid, fallbackTrialId!, forceReplay),
    enabled: Boolean(fallbackTrialId),
  })

  if (!trials.length) {
    return (
      <Panel>
        <EmptyState title="暂无 trial 尝试记录" description="campaign 开始执行后，每次尝试的事实、推断、核验与回滚记录会展示在这里" />
      </Panel>
    )
  }

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <Panel padded>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
          <Space wrap>
            <HistoryOutlined />
            <span>选择 Trial：</span>
            <Select
              style={{ minWidth: 280 }}
              value={fallbackTrialId ?? undefined}
              onChange={onSelectTrial}
              options={trials.map((t) => ({
                value: t.trial_id,
                label: `${t.trial_id} · ${PHASE_TEXT[t.phase] ?? t.phase} · ${t.attempts.length} 次尝试 · ${formatParams(t.params)}`,
              }))}
            />
            {replay.data ? <ProvenanceBadge value={replay.data.provenance} /> : null}
          </Space>
          <Space>
            <Tooltip title="强制按当前规则只读重放原始文件，不修改磁盘上的任何历史档案">
              <Space size={6}>
                <span className="muted" style={{ fontSize: 12 }}>
                  按当前规则强制重放（只读）
                </span>
                <Switch size="small" checked={forceReplay} onChange={setForceReplay} />
              </Space>
            </Tooltip>
          </Space>
        </div>
        {replay.data ? (
          <div className="muted" style={{ marginTop: 10, fontSize: 12 }}>
            原始参数：<span className="mono">{formatParams(replay.data.params)}</span> · 最终生效参数：
            <span className="mono">{formatParams(replay.data.effective_params)}</span>
            {replay.data.provenance === 'replayed_by_current_rules' ? (
              <span> · 只读视图：历史原始文件未被修改</span>
            ) : null}
          </div>
        ) : null}
      </Panel>

      {replay.isLoading ? <Spin /> : null}
      {replay.isError ? (
        <Alert type="error" showIcon message="无法加载尝试证据" description={(replay.error as Error).message} />
      ) : null}

      {replay.data ? (
        <>
          {replay.data.attempts.length ? (
            replay.data.attempts.map((a) => (
              <AttemptCard key={`${a.trial_id}-${a.attempt}`} attempt={a} onOpenRef={onOpenRef} />
            ))
          ) : (
            <Panel>
              <EmptyState compact title="该 trial 尚无执行尝试" description={replay.data.skip_reason ?? undefined} />
            </Panel>
          )}

          {replay.data.events?.length ? (
            <div>
              <SectionHeader
                title={`关联事件链（${replay.data.trial_id} · ${replay.data.events.length} 条）`}
                description="每条判定、在线停止与回滚事件均关联 run_id、判定轮次与原始证据引用"
              />
              <Panel>
                <div style={{ maxHeight: 360, overflowY: 'auto' }}>
                  {replay.data.events.map((ev) => (
                    <div
                      key={ev.seq}
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        alignItems: 'center',
                        gap: 8,
                        padding: '7px 16px',
                        borderTop: '1px solid var(--border)',
                      }}
                    >
                      <span className="muted mono">#{ev.seq}</span>
                      <span className="muted mono">{fmtTime(ev.unix_s)}</span>
                      <Tag>{ev.kind}</Tag>
                      {ev.source ? <Tag color="default">{ev.source}</Tag> : null}
                      {ev.judgment_round ? <Tag color="cyan">R{ev.judgment_round}</Tag> : null}
                      <span style={{ flex: 1, minWidth: 200 }}>{ev.summary ?? JSON.stringify(ev).slice(0, 120)}</span>
                      <EvidenceRefChip evidenceRef={ev.evidence_ref} onOpen={onOpenRef} />
                    </div>
                  ))}
                </div>
              </Panel>
            </div>
          ) : null}
        </>
      ) : null}
    </div>
  )
}
