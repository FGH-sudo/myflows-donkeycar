import {
  ArrowLeftOutlined,
  AuditOutlined,
  BulbOutlined,
  CaretRightOutlined,
  CheckOutlined,
  CloseOutlined,
  DashboardOutlined,
  EditOutlined,
  ExclamationCircleOutlined,
  ExperimentOutlined,
  FileSearchOutlined,
  FileTextOutlined,
  FundOutlined,
  HistoryOutlined,
  LinkOutlined,
  MessageOutlined,
  PauseOutlined,
  RobotOutlined,
  SettingOutlined,
  StopOutlined,
  TrophyOutlined,
} from '@ant-design/icons'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Alert,
  App,
  Badge,
  Button,
  Descriptions,
  Form,
  Input,
  InputNumber,
  Modal,
  Popconfirm,
  Select,
  Space,
  Spin,
  Switch,
  Table,
  Tabs,
  Tag,
  Tooltip,
} from 'antd'
import type { ColumnsType } from 'antd/es/table'
import type { ReactNode } from 'react'
import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { autopilot } from '../../api'
import type {
  CampaignDetail as Detail,
  CampaignEvent,
  DiagnosisChain,
  EvidenceRef,
  Finding,
  IrreversibleCategory,
  PendingItem,
  Trial,
} from '../../api'
import EmptyState from '../../components/EmptyState'
import { Panel, SectionHeader } from '../../components/Panel'
import StatStrip from '../../components/StatStrip'
import StatusTag from '../../components/StatusTag'
import { ACTIVE_CAMPAIGN, PHASE_TEXT, campaignPath, fmtBytes, fmtDuration, fmtNum, fmtShare, fmtTime } from '../../format'
import { useEventSource } from '../../hooks/useEventSource'
import AttemptInspector from './AttemptInspector'
import { EvidenceDrawer, EvidenceRefChip } from './EvidenceDrawer'
import Markdown from './Markdown'
import { ComparisonView } from './PairedComparison'
import {
  ARM_LABELS,
  IRREVERSIBLE_CATEGORY_LABELS,
  STRATEGY_LABELS,
  comparePath,
  formatParams,
} from './autopilotUtils'

const PHASES = ['baseline', 'explore', 'exploit', 'confirm', 'done']

const tabLabel = (icon: ReactNode, text: string, count?: number) => (
  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
    {icon}
    {text}
    {count ? <Badge count={count} size="small" color="#c47a12" /> : null}
  </span>
)

const params = (p: Record<string, number>) =>
  Object.entries(p)
    .map(([k, v]) => `${k}=${typeof v === 'number' ? fmtNum(v, 6) : v}`)
    .join('、')

function PhaseTrack({ phase }: { phase: string }) {
  const at = PHASES.indexOf(phase)
  return (
    <div className="phase-track">
      {PHASES.map((p, i) => (
        <span key={p} className={`phase-step${i < at || phase === 'done' ? ' done' : i === at ? ' current' : ''}`}>
          {i < at || phase === 'done' ? <CheckOutlined /> : null}
          {PHASE_TEXT[p]}
        </span>
      ))}
    </div>
  )
}

const EVENT_TEXT: Record<string, (e: CampaignEvent) => string> = {
  campaign: (e) => `campaign ${String(e.status)}${e.reason ? `：${String(e.reason)}` : ''}${e.source ? `（${String(e.source)}）` : ''}`,
  phase: (e) => `进入阶段 ${PHASE_TEXT[String(e.phase)] ?? e.phase}${e.note ? `：${String(e.note)}` : ''}`,
  proposal: (e) => `建议（${String((e.origin as { strategy?: string })?.strategy ?? '')}）：${params((e.params as Record<string, number>) ?? {})}`,
  precheck: (e) => (e.passed ? '预检通过' : `预检拒绝：${((e.reasons as string[]) ?? []).join('；')}`),
  dispatch: (e) => `派发 ${String(e.trial_id)}（第 ${String(e.attempt)} 次尝试）`,
  verdict: (e) =>
    `${String(e.trial_id)} → ${String(e.status)}${e.verdict_kind ? `:${String(e.verdict_kind)}` : ''}${
      e.objective !== undefined && e.objective !== null ? ` · ${fmtNum(e.objective as number, 5)}` : ''
    }`,
  attempt_verdict: (e) => `${String(e.run_id ?? e.trial_id ?? '')}：${String(e.summary ?? e.decision ?? '')}`,
  online_stop: (e) => `在线停止 ${String(e.trial_id)}：${String(e.message)}`,
  retry: (e) => `重试 ${String(e.trial_id)}（${String(e.retry_kind ?? e.kind)}）`,
  skip: (e) => `跳过 ${String(e.trial_id)}：${String(e.reason)}`,
  finding: (e) => `[${String(e.agent)}] ${String(e.message)}`,
  pending: (e) =>
    `待确认 ${String(e.pending_id)}（${String(e.category ?? e.pending_kind)}，来自 ${String(e.source)}）${e.summary ? `：${String(e.summary)}` : ''}`,
  confirmation: (e) =>
    `${String(e.pending_id)} ${e.status === 'confirmed' ? '已确认' : '已拒绝'}${e.linked_campaign_id ? ` → 关联新 campaign ${String(e.linked_campaign_id)}` : ''}`,
  note: (e) => `${String(e.title ?? '说明')}${e.text ? `：${String(e.text).slice(0, 120)}` : ''}`,
  llm_call: (e) => {
    const usage = e.usage as { total_tokens?: number } | undefined
    const tools = ((e.tool_calls as { tool?: string; status?: string }[] | undefined) ?? [])
      .map((c) => `${String(c.tool ?? '').replace('mcp__autopilot__', '')}${c.status === 'error' ? '✗' : ''}`)
      .join(', ')
    const state = e.status === 'started' ? '开始' : e.status === 'ok' ? '完成' : `失败：${String(e.error ?? '')}`
    return `顾问调用（${String(e.reason ?? '')}）${state}${usage?.total_tokens ? ` · ${usage.total_tokens} token` : ''}${tools ? ` · ${tools}` : ''}`
  },
  llm_action: (e) =>
    `[${String(e.source ?? 'llm')}] ${String(e.tool)} ${String(e.args ?? '')}${e.ok === false ? ` → 被拒绝：${String(e.error ?? '')}` : ''}`,
  llm_error: (e) => `LLM 出错：${String(e.error)}`,
  llm_skip: (e) => `跳过顾问调用（${String(e.reason ?? '')}）：${String(e.why ?? '')}`,
  llm_disabled: (e) => `本 campaign 关闭 LLM：${String(e.why ?? '')}`,
  trial_stop: (e) => `停止 ${String(e.trial_id)}（${String(e.source)}）`,
  rollback: (e) =>
    `精确回滚 ${String(e.trial_id)}（${String(e.failure)}）：回到 attempt ${String(e.from_attempt)} 第 ${String(e.from_step)} 步，lr ${fmtNum(
      e.lr_before as number,
      3,
    )} → ${fmtNum(e.lr as number, 3)}`,
  rollback_skipped: (e) => `不回滚 ${String(e.trial_id)}（${String(e.failure)}）：${String(e.reason ?? '')}`,
  retry_skipped: (e) => `不重试 ${String(e.trial_id)}：${String(e.reason ?? '')}`,
  oom_derived: (e) =>
    e.derived
      ? `${String(e.trial_id)} 显存不足 → 派生 ${String(e.derived)}（${params((e.delta as Record<string, number>) ?? {})}）`
      : `${String(e.trial_id)} 显存不足，派生的半 batch trial 未通过预检`,
  test_eval: (e) => {
    if (e.status === 'started') return `独立测试集评估开始（${String(e.items)} 个 checkpoint）`
    const groups = Object.entries((e.groups as Record<string, number | null>) ?? {})
      .map(([g, v]) => `${g === 'baseline' ? '基线' : '最佳候选'} ${v === null || v === undefined ? '—' : fmtNum(v, 5)}`)
      .join('，')
    return e.status === 'done' ? `独立测试集评估完成：${groups}` : '独立测试集评估失败'
  },
}

function EventList({ events, onOpenRef }: { events: CampaignEvent[]; onOpenRef?: (ref: EvidenceRef) => void }) {
  if (!events.length) return <EmptyState compact title="暂无事件" />
  return (
    <div style={{ maxHeight: 420, overflowY: 'auto' }}>
      {[...events].reverse().map((e) => (
        <div
          key={e.seq}
          style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8, padding: '7px 20px', borderTop: '1px solid var(--border)' }}
        >
          <span className="muted mono" style={{ flexShrink: 0 }}>
            #{e.seq} · {fmtTime(e.unix_s)}
          </span>
          <Tag style={{ flexShrink: 0, marginInlineEnd: 0 }}>{e.kind}</Tag>
          {e.source ? (
            <Tag color="default" style={{ flexShrink: 0, marginInlineEnd: 0 }}>
              {String(e.source)}
            </Tag>
          ) : null}
          {e.judgment_round ? (
            <Tag color="cyan" style={{ flexShrink: 0, marginInlineEnd: 0 }}>
              R{e.judgment_round}
            </Tag>
          ) : null}
          <span style={{ flex: 1, minWidth: 200 }}>
            {e.summary ? String(e.summary) : (EVENT_TEXT[e.kind] ?? ((x) => JSON.stringify(x).slice(0, 160)))(e)}
          </span>
          {onOpenRef && e.evidence_ref ? <EvidenceRefChip evidenceRef={e.evidence_ref} onOpen={onOpenRef} /> : null}
        </div>
      ))}
    </div>
  )
}

function Overview({ c, events, onOpenRef }: { c: Detail; events: CampaignEvent[]; onOpenRef: (ref: EvidenceRef) => void }) {
  const noise = c.state.noise
  return (
    <div style={{ display: 'grid', gap: 'calc(24px * var(--s))' }}>
      <StatStrip
        items={[
          {
            label: `最佳 ${c.objective.metric}`,
            value: c.best ? fmtNum(c.best.value, 5) : '—',
            hint: c.best ? `${c.best.trial_id} · ${params(c.best.params)}` : '还没有有效 trial',
          },
          {
            label: 'trial',
            value: `${c.used.trials_started} / ${c.budget.max_trials}`,
            hint: `有效 ${c.valid} 个 · 尝试 ${c.used.attempts} 次${c.used.precheck_rejected_count ? ` · 预检拒绝 ${c.used.precheck_rejected_count}` : ''}`,
          },
          {
            label: 'GPU 占卡时长',
            value: fmtDuration(c.used.total_gpu_s ?? c.used.run_s),
            hint: `预算 ${fmtDuration(c.budget.wall_time_s)}${c.used.queue_wait_s ? ` · 等锁 ${fmtDuration(c.used.queue_wait_s)}` : ''}`,
          },
          {
            label: '噪声水平',
            value: noise ? fmtNum(noise.std, 4) : '—',
            hint: noise ? `基线 ${noise.seeds.length} 个 seed：${fmtNum(noise.mean, 5)} ± ${fmtNum(noise.std, 4)}` : '基线完成后计算',
          },
          {
            label: '策略 / LLM',
            value: c.spec.strategy?.name ?? 'candidate_list',
            hint: c.spec.llm.enabled
              ? `LLM ${c.state.llm.calls}/${c.spec.llm.max_calls}`
              : c.spec.experiment?.controlled
                ? '受控对照模式（规则内核）'
                : '规则策略（LLM 关）',
          },
        ]}
      />
      <div>
        <SectionHeader title="阶段" description={c.state.phase_log.length ? c.state.phase_log[c.state.phase_log.length - 1].note : undefined} />
        <PhaseTrack phase={c.phase} />
        {Object.keys(c.state.adopted ?? {}).length ? (
          <div className="muted" style={{ marginTop: 10 }}>
            吞吐参数已沿用：{params(c.state.adopted)}
          </div>
        ) : null}
      </div>
      <div>
        <SectionHeader title="事件时间线" description="包含 seq、来源、判定轮次与可点击的原始证据引用（点击可直接查看文件行）" />
        <Panel>
          <EventList events={events.slice(-200)} onOpenRef={onOpenRef} />
        </Panel>
      </div>
    </div>
  )
}

function Leaderboard({
  c,
  trials,
  onStop,
  onInspectTrial,
}: {
  c: Detail
  trials: Trial[]
  onStop: (tid: string) => void
  onInspectTrial: (tid: string) => void
}) {
  const columns: ColumnsType<Trial> = [
    { title: '名次', dataIndex: 'rank', width: 64, render: (r: number | null) => (r ? <span className="num">{r}</span> : <span className="muted">—</span>) },
    {
      title: 'trial',
      dataIndex: 'trial_id',
      render: (tid: string, t) => {
        const job = t.attempts[t.attempts.length - 1]?.job_id
        return (
          <div className="cell-stack">
            {job ? (
              <Link className="table-link cell-title" to={`/run/console/${job}`}>
                {tid}
              </Link>
            ) : (
              <span className="cell-title">{tid}</span>
            )}
            <span className="cell-sub">
              {PHASE_TEXT[t.phase] ?? t.phase} · {t.origin.strategy}
              {t.origin.source === 'llm' || t.origin.source?.startsWith('llm') ? ' · LLM' : ''}
              {t.origin.source_trial_id ? ` · 复测 ${t.origin.source_trial_id}#${t.origin.repeat_index ?? 1}` : ''}
            </span>
          </div>
        )
      },
    },
    { title: '参数', dataIndex: 'params', render: (p: Record<string, number>) => <span className="mono">{params(p)}</span> },
    {
      title: c.objective.metric,
      dataIndex: 'objective',
      sorter: (a, b) => (a.objective ?? Infinity) - (b.objective ?? Infinity),
      render: (v: number | null) => <span className="num">{fmtNum(v, 5)}</span>,
    },
    { title: 'samples/s', key: 'tp', render: (_, t) => <span className="num">{fmtNum(t.result?.summary.throughput_sps, 1)}</span> },
    { title: '数据读取', key: 'ds', render: (_, t) => fmtShare(t.result?.summary.data_share) },
    { title: 'GPU 利用率', key: 'gu', render: (_, t) => (t.result?.summary.gpu_util_median != null ? `${fmtNum(t.result.summary.gpu_util_median, 0)}%` : '—') },
    {
      title: 'Verdict',
      key: 'verdict',
      render: (_, t) => {
        const reasons = t.verdict?.reasons?.filter(Boolean) ?? []
        const label = t.verdict ? t.verdict.status : t.status
        return (
          <Tooltip title={reasons.join('；') || t.skip_reason}>
            <Space size={4} wrap>
              {label === 'early_stop' ? <Tag color="cyan">策略早停</Tag> : <StatusTag status={label} />}
              {t.verdict?.kind ? <Tag>{t.verdict.kind}</Tag> : null}
              {t.attempts.filter((a) => a.cause === 'rollback').length ? (
                <Tag color="purple">回滚 {t.attempts.filter((a) => a.cause === 'rollback').length}</Tag>
              ) : null}
              {t.attempts.filter((a) => a.cause !== 'rollback').length > 1 ? (
                <Tag>重试 {t.attempts.filter((a) => a.cause !== 'rollback').length - 1}</Tag>
              ) : null}
            </Space>
          </Tooltip>
        )
      },
    },
    {
      title: '证据 / 操作',
      key: 'act',
      width: 140,
      render: (_, t) => (
        <Space size={4}>
          <Button size="small" type="link" icon={<FileSearchOutlined />} onClick={() => onInspectTrial(t.trial_id)}>
            尝试 ({t.attempts.length})
          </Button>
          {t.status === 'running' || t.status === 'queued' ? (
            <Popconfirm title={`停止 ${t.trial_id}？`} onConfirm={() => onStop(t.trial_id)} okButtonProps={{ danger: true }}>
              <Button size="small" danger type="text" icon={<StopOutlined />} aria-label="停止" />
            </Popconfirm>
          ) : null}
        </Space>
      ),
    },
  ]
  return (
    <Panel>
      <Table rowKey="trial_id" columns={columns} dataSource={trials} pagination={false} size="middle" scroll={{ x: true }} />
    </Panel>
  )
}

function ChainCard({ chain, findings }: { chain: DiagnosisChain; findings: Record<string, Finding> }) {
  const rows = [
    ['目标指标', fmtNum(chain.before.objective, 5), fmtNum(chain.after.objective, 5)],
    ['samples/s（含数据读取）', fmtNum(chain.before.throughput_sps, 1), fmtNum(chain.after.throughput_sps, 1)],
    ['数据读取占比', fmtShare(chain.before.data_share), fmtShare(chain.after.data_share)],
    ['GPU 利用率中位数', fmtNum(chain.before.gpu_util_median, 0), fmtNum(chain.after.gpu_util_median, 0)],
  ]
  const color = chain.decision === 'adopted' || chain.decision === 'better' || chain.decision === 'recovered' ? 'success' : chain.decision === 'failed' ? 'error' : 'default'
  return (
    <div className="chain">
      <div className="chain-head">
        <Tag color="blue">{chain.proposal.agent}</Tag>
        <span>
          {chain.base_trial} → {chain.trial_id}
        </span>
        <Tag color={color}>{chain.decision}</Tag>
      </div>
      <ol className="chain-steps">
        {chain.finding_ids.map((fid) => (
          <li key={fid}>
            发现：{findings[fid]?.message ?? fid}
            {(findings[fid]?.evidence ?? []).map((e, i) => (
              <div key={i} className="chain-evidence">
                证据：{e.metric} = {fmtNum(e.value, 4)}
                {e.threshold !== undefined ? `（阈值 ${e.threshold}）` : ''} · <span className="mono">{e.file}</span>
              </div>
            ))}
          </li>
        ))}
        <li>
          建议：{chain.proposal.rationale}（{params(chain.proposal.delta)}）
        </li>
        <li>
          派生 trial {chain.trial_id}，与 {chain.base_trial} 同 seed 配对
        </li>
        <li>结论：{chain.reason}</li>
      </ol>
      <table className="markdown-body" style={{ display: 'table' }}>
        <thead>
          <tr>
            <th />
            <th>基准 {chain.base_trial}</th>
            <th>派生 {chain.trial_id}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([k, a, b]) => (
            <tr key={k}>
              <td>{k}</td>
              <td className="num">{a}</td>
              <td className="num">{b}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Diagnosis({ cid }: { cid: string }) {
  const data = useQuery({ queryKey: ['autopilot', cid, 'findings'], queryFn: () => autopilot.findings(cid) })
  if (!data.data) return <Spin />
  const byId = Object.fromEntries(data.data.findings.map((f) => [f.id, f]))
  const others = data.data.findings.filter((f) => f.severity !== 'action')
  return (
    <div style={{ display: 'grid', gap: 'calc(24px * var(--s))' }}>
      <div>
        <SectionHeader title="诊断链" description="发现 → 建议 → 派生 trial → 前后对照 → 决定" />
        <Panel>
          {data.data.chains.length ? (
            data.data.chains.map((chain) => <ChainCard key={chain.trial_id} chain={chain} findings={byId} />)
          ) : (
            <EmptyState compact title="还没有由诊断派生的 trial" description="GPU Monitor 等子 Agent 在 exploit 阶段根据证据提出建议" />
          )}
        </Panel>
      </div>
      <div>
        <SectionHeader title="其他发现" />
        <Panel>
          {others.length ? (
            <Table
              rowKey="id"
              size="small"
              pagination={false}
              dataSource={others}
              columns={[
                { title: '来源', dataIndex: 'agent', width: 130 },
                { title: '类型', dataIndex: 'kind', width: 170, render: (k: string) => <Tag>{k}</Tag> },
                { title: 'trial', dataIndex: 'trial_id', width: 80 },
                { title: '内容', dataIndex: 'message' },
              ]}
            />
          ) : (
            <EmptyState compact title="暂无" />
          )}
        </Panel>
      </div>
      {Object.keys(data.data.unavailable ?? {}).length ? (
        <Alert
          type="info"
          showIcon
          message="不可用的子 Agent"
          description={Object.entries(data.data.unavailable).map(([k, v]) => (
            <div key={k}>
              {k}：{v}
            </div>
          ))}
        />
      ) : null}
    </div>
  )
}

function Pending({
  cid,
  items,
  onResolve,
  onRequestIrreversible,
}: {
  cid: string
  items: PendingItem[]
  onResolve: (pid: string, ok: boolean) => void
  onRequestIrreversible: () => void
}) {
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
        <Button icon={<ExclamationCircleOutlined />} onClick={onRequestIrreversible}>
          提交不可逆变更 / 清理申请
        </Button>
      </div>
      {!items.length ? (
        <Panel>
          <EmptyState
            title="没有待确认项"
            description="LLM 发起的训练以及四类不可逆操作（删除/覆盖、扩大配额、更改目标、改动划分）会在此展示影响范围并等待确认"
          />
        </Panel>
      ) : (
        <Panel>
          {[...items].reverse().map((item) => {
            const isIrreversible = item.kind === 'irreversible_operation' || Boolean(item.category)
            const catMeta = item.category ? IRREVERSIBLE_CATEGORY_LABELS[item.category] : undefined
            const impact = item.impact_preview
            const linkedCid = item.linked_campaign_id ?? (item.outcome?.linked_campaign_id as string | undefined)
            return (
              <div className="pending-card" key={`${cid}-${item.id}`}>
                <div className="chain-head">
                  <span className="mono">{item.id}</span>
                  {isIrreversible ? (
                    <Tag color={catMeta?.color ?? 'volcano'}>
                      {catMeta?.label ?? item.category_label ?? item.category ?? '不可逆操作'}
                    </Tag>
                  ) : (
                    <Tag>{item.kind === 'trials' ? '提交 trial' : '启动 campaign'}</Tag>
                  )}
                  {item.operation ? <Tag className="mono">{item.operation}</Tag> : null}
                  {item.creates_linked_campaign ? <Tag color="purple">确认后创建关联新 campaign</Tag> : null}
                  <span className="muted">
                    来自 {item.source} · {fmtTime(item.created_unix_s)}
                  </span>
                  <StatusTag status={item.status} />
                </div>

                {isIrreversible && impact ? (
                  <div style={{ marginBottom: 12 }}>
                    <Alert
                      type={item.status === 'pending_confirmation' ? 'warning' : 'info'}
                      showIcon
                      message={impact.summary}
                      description={impact.recommendation}
                      style={{ marginBottom: 10 }}
                    />
                    <Descriptions size="small" bordered column={{ xs: 1, sm: 2 }}>
                      {impact.before && Object.keys(impact.before).length ? (
                        <Descriptions.Item label="变更前 (before)">
                          <span className="mono">{JSON.stringify(impact.before)}</span>
                        </Descriptions.Item>
                      ) : null}
                      {impact.after && Object.keys(impact.after).length ? (
                        <Descriptions.Item label="变更后 (after)">
                          <span className="mono">{JSON.stringify(impact.after)}</span>
                        </Descriptions.Item>
                      ) : null}
                      {impact.affected_trials?.length ? (
                        <Descriptions.Item label="涉及 Trial">
                          <span className="mono">{impact.affected_trials.join(', ')}</span>
                        </Descriptions.Item>
                      ) : null}
                      {impact.affected_files?.length ? (
                        <Descriptions.Item label={`影响路径（${impact.affected_files.length} 项）`}>
                          <div className="mono" style={{ maxHeight: 96, overflowY: 'auto', fontSize: 12 }}>
                            {impact.affected_files.map((p) => (
                              <div key={p}>{p}</div>
                            ))}
                          </div>
                        </Descriptions.Item>
                      ) : null}
                      {impact.estimated_bytes ? (
                        <Descriptions.Item label="预计释放/影响体积">{fmtBytes(impact.estimated_bytes)}</Descriptions.Item>
                      ) : null}
                      {linkedCid ? (
                        <Descriptions.Item label="关联新 Campaign">
                          <Link to={campaignPath(linkedCid)} className="table-link mono">
                            <LinkOutlined /> {linkedCid}
                          </Link>
                        </Descriptions.Item>
                      ) : null}
                    </Descriptions>
                  </div>
                ) : null}

                {(item.proposals ?? []).map((p, i) => (
                  <div key={i} style={{ marginBottom: 8 }}>
                    <div>
                      <span className="mono">{params(p.delta)}</span>
                      {p.base_trial ? <span className="muted">（基于 {p.base_trial}）</span> : null}
                      {p.precheck.passed ? (
                        <Tag color="success" style={{ marginLeft: 8 }}>
                          预检通过
                        </Tag>
                      ) : (
                        <Tag color="error" style={{ marginLeft: 8 }}>
                          预检未通过
                        </Tag>
                      )}
                    </div>
                    {p.rationale ? <div className="muted">理由：{p.rationale}</div> : null}
                    {p.expected ? <div className="muted">预期：{p.expected}</div> : null}
                    {p.precheck.reasons.length ? <div style={{ color: 'var(--red)' }}>{p.precheck.reasons.join('；')}</div> : null}
                  </div>
                ))}

                {item.status === 'pending_confirmation' ? (
                  <Space>
                    <Button
                      type="primary"
                      icon={<CheckOutlined />}
                      onClick={() => onResolve(item.id, true)}
                      disabled={item.kind === 'trials' && !item.proposals.some((p) => p.precheck.passed)}
                    >
                      {item.creates_linked_campaign ? '确认并创建关联 Campaign' : '确认执行'}
                    </Button>
                    <Button icon={<CloseOutlined />} onClick={() => onResolve(item.id, false)}>
                      拒绝
                    </Button>
                  </Space>
                ) : null}
              </div>
            )
          })}
        </Panel>
      )}
    </div>
  )
}

function Report({ cid, available }: { cid: string; available: boolean }) {
  const { message } = App.useApp()
  const queryClient = useQueryClient()
  const [regenerating, setRegenerating] = useState(false)
  const report = useQuery({ queryKey: ['autopilot', cid, 'report', available], queryFn: () => autopilot.report(cid), enabled: available, retry: false })
  if (!available)
    return (
      <Panel>
        <EmptyState title="报告尚未生成" description="campaign 结束（完成、停止或预算用完）时自动生成 report.md、leaderboard.csv 与图表" />
      </Panel>
    )
  if (!report.data) return <Spin />
  const regenerate = async () => {
    setRegenerating(true)
    try {
      await autopilot.regenerateReport(cid)
      await queryClient.invalidateQueries({ queryKey: ['autopilot', cid] })
      message.success('已按当前规则重新生成报告（保留原有 trial / attempt 追溯记录）')
    } catch (e) {
      message.error((e as Error).message)
    } finally {
      setRegenerating(false)
    }
  }
  return (
    <Panel padded>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 12 }}>
        <div className="muted mono" style={{ flex: 1, minWidth: 0, overflowWrap: 'anywhere' }}>
          {report.data.path}
        </div>
        <Tooltip title="按当前规则重新诊断已记录的证据并重写报告；不会启动新的 trial，也不改变原有 trial/attempt 索引">
          <Button size="small" loading={regenerating} onClick={() => void regenerate()}>
            重新生成
          </Button>
        </Tooltip>
      </div>
      <Markdown text={report.data.markdown} resolveImage={(src) => autopilot.figureUrl(cid, src.replace(/^figures\//, ''))} />
    </Panel>
  )
}

interface EditFormValues {
  title: string
  max_trials: number
  wall_time_s: number
  trial_timeout_s: number
  max_candidates: number
  llm_enabled: boolean
  llm_max_calls: number
}

interface IrreversibleFormValues {
  category: IrreversibleCategory
  new_metric?: string
  new_direction?: 'minimize' | 'maximize'
  new_val_size?: number
  new_split_seed?: number
  new_test_size?: number
  new_max_trials?: number
  new_wall_time_s?: number
  new_campaign_id?: string
  reason?: string
}

export default function CampaignDetail() {
  const { cid = '' } = useParams()
  const navigate = useNavigate()
  const [search, setSearch] = useSearchParams()
  const tab = search.get('tab') || 'overview'
  const selectedTrial = search.get('trial')
  const { message } = App.useApp()
  const queryClient = useQueryClient()
  const [editOpen, setEditOpen] = useState(false)
  const [savingEdit, setSavingEdit] = useState(false)
  const [editForm] = Form.useForm<EditFormValues>()
  const [irrevOpen, setIrrevOpen] = useState(false)
  const [savingIrrev, setSavingIrrev] = useState(false)
  const [irrevForm] = Form.useForm<IrreversibleFormValues>()
  const irrevCategory = Form.useWatch('category', irrevForm)
  const [activeRef, setActiveRef] = useState<EvidenceRef | null>(null)
  const [streamAnchor, setStreamAnchor] = useState<{ cid: string; since: number } | null>(null)
  const refreshTimer = useRef<number | null>(null)

  useEffect(
    () => () => {
      if (refreshTimer.current !== null) window.clearTimeout(refreshTimer.current)
    },
    [],
  )

  const campaign = useQuery({
    queryKey: ['autopilot', cid, 'detail'],
    queryFn: () => autopilot.campaign(cid),
    refetchInterval: (q) => (q.state.data && ACTIVE_CAMPAIGN.includes(q.state.data.status) ? 4000 : false),
  })
  const active = !!campaign.data && ACTIVE_CAMPAIGN.includes(campaign.data.status)
  const trials = useQuery({ queryKey: ['autopilot', cid, 'trials'], queryFn: () => autopilot.trials(cid), refetchInterval: active ? 4000 : false })
  const pendingQuery = useQuery({
    queryKey: ['autopilot', cid, 'pending'],
    queryFn: () => autopilot.pending(cid),
    refetchInterval: active ? 4000 : false,
  })
  const events = useQuery({
    queryKey: ['autopilot', cid, 'events'],
    queryFn: async () => {
      const rows = await autopilot.events(cid, undefined, true)
      setStreamAnchor((prev) => (prev?.cid === cid ? prev : { cid, since: rows.length ? rows[rows.length - 1].seq : 0 }))
      return rows
    },
    refetchInterval: active ? 4000 : false,
  })
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['autopilot', cid] })
  const scheduleRefresh = () => {
    if (refreshTimer.current !== null) return
    refreshTimer.current = window.setTimeout(() => {
      refreshTimer.current = null
      refresh()
    }, 350)
  }
  const streamHref = active && streamAnchor?.cid === cid ? `${autopilot.streamUrl(cid)}?since=${streamAnchor.since}` : null
  useEventSource(streamHref, { event: scheduleRefresh, summary: scheduleRefresh, end: refresh })

  if (campaign.isLoading) return <Spin style={{ display: 'block', marginTop: 80 }} />
  if (!campaign.data) return <Alert type="error" showIcon message="无法加载 campaign" description={String((campaign.error as Error)?.message ?? '')} />
  const c = campaign.data

  const act = async (action: 'start' | 'pause' | 'resume' | 'stop') => {
    try {
      await autopilot.action(cid, action)
      refresh()
    } catch (e) {
      message.error((e as Error).message)
    }
  }
  const resolve = async (pid: string, ok: boolean) => {
    try {
      const updated = await autopilot.resolve(cid, pid, ok)
      const linked = updated.linked_campaign_id ?? (updated.outcome?.linked_campaign_id as string | undefined)
      if (ok && linked) {
        message.success(`已确认并创建关联新 campaign：${linked}`)
        queryClient.invalidateQueries({ queryKey: ['autopilot', 'campaigns'] })
      } else {
        message.success(ok ? '已确认' : '已拒绝')
      }
      refresh()
    } catch (e) {
      message.error((e as Error).message)
    }
  }
  const stopTrial = async (tid: string) => {
    try {
      await autopilot.stopTrial(cid, tid)
      refresh()
    } catch (e) {
      message.error((e as Error).message)
    }
  }
  const llmEvents = (events.data ?? []).filter(
    (e) => e.kind.startsWith('llm') || (typeof e.source === 'string' && e.source.startsWith('llm')),
  )
  const pending = pendingQuery.data ?? c.state.pending ?? []
  const waiting = pending.filter((p) => p.status === 'pending_confirmation').length
  const editable = c.status === 'draft' || c.status === 'paused'

  const openEdit = () => {
    editForm.setFieldsValue({
      title: c.title,
      max_trials: c.spec.budget.max_trials,
      wall_time_s: c.spec.budget.wall_time_s,
      trial_timeout_s: c.spec.budget.trial_timeout_s,
      max_candidates: c.spec.strategy.max_candidates,
      llm_enabled: c.spec.llm.enabled,
      llm_max_calls: c.spec.llm.max_calls,
    })
    setEditOpen(true)
  }

  const saveEdit = async () => {
    const v = await editForm.validateFields()
    setSavingEdit(true)
    try {
      await autopilot.update(cid, {
        title: v.title ?? '',
        budget: { ...c.spec.budget, max_trials: v.max_trials, wall_time_s: v.wall_time_s, trial_timeout_s: v.trial_timeout_s },
        strategy: { ...c.spec.strategy, max_candidates: v.max_candidates },
        llm: { ...c.spec.llm, enabled: v.llm_enabled, max_calls: v.llm_max_calls },
      })
      message.success('campaign 配置已更新')
      setEditOpen(false)
      refresh()
    } catch (e) {
      message.error((e as Error).message)
    } finally {
      setSavingEdit(false)
    }
  }

  const openIrreversibleModal = () => {
    irrevForm.setFieldsValue({
      category: 'change_objective_or_metric',
      new_metric: c.spec.objective.metric === 'val_angle_mae' ? 'val_loss' : 'val_angle_mae',
      new_direction: c.spec.objective.direction,
      new_val_size: Number(c.spec.fixed.val_size ?? 100),
      new_split_seed: Number(c.spec.fixed.split_seed ?? 42) + 1,
      new_test_size: Number(c.spec.fixed.test_size ?? 0),
      new_max_trials: c.spec.budget.max_trials + 5,
      new_wall_time_s: c.spec.budget.wall_time_s + 3600,
      new_campaign_id: '',
      reason: '',
    })
    setIrrevOpen(true)
  }

  const submitIrreversible = async () => {
    const v = await irrevForm.validateFields()
    setSavingIrrev(true)
    try {
      let payload: Record<string, unknown> = { reason: v.reason || '' }
      if (v.category === 'change_objective_or_metric') {
        payload = {
          ...payload,
          objective: { metric: v.new_metric ?? 'val_loss', direction: v.new_direction ?? 'minimize' },
          ...(v.new_campaign_id?.trim() ? { new_campaign_id: v.new_campaign_id.trim() } : {}),
        }
      } else if (v.category === 'modify_split_or_test') {
        payload = {
          ...payload,
          fixed: {
            val_size: v.new_val_size,
            split_seed: v.new_split_seed,
            test_size: v.new_test_size,
          },
          ...(v.new_campaign_id?.trim() ? { new_campaign_id: v.new_campaign_id.trim() } : {}),
        }
      } else if (v.category === 'expand_quota_or_gpu') {
        payload = {
          ...payload,
          budget: {
            max_trials: v.new_max_trials,
            wall_time_s: v.new_wall_time_s,
          },
        }
      } else if (v.category === 'delete_or_overwrite') {
        payload = { ...payload, target_kind: 'checkpoints' }
      }
      await autopilot.requestIrreversible(cid, {
        operation: v.category,
        category: v.category,
        payload,
        source: 'console',
      })
      message.success('已生成待确认项与影响范围预览，请在「待确认」中审批')
      setIrrevOpen(false)
      setSearch({ tab: 'pending' })
      refresh()
    } catch (e) {
      message.error((e as Error).message)
    } finally {
      setSavingIrrev(false)
    }
  }

  const inspectTrial = (tid: string) => {
    setSearch({ tab: 'attempts', trial: tid })
  }

  const groupId = c.experiment?.group_id ?? c.spec.experiment?.group_id
  const arm = c.experiment?.arm ?? c.spec.experiment?.arm
  const parentCid = c.lineage?.parent_campaign_id ?? c.spec.lineage?.parent_campaign_id

  const tabItems = [
    { key: 'overview', label: tabLabel(<DashboardOutlined />, '概览'), children: <Overview c={c} events={events.data ?? []} onOpenRef={setActiveRef} /> },
    {
      key: 'trials',
      label: tabLabel(<TrophyOutlined />, '排行榜'),
      children: <Leaderboard c={c} trials={trials.data ?? []} onStop={(tid) => void stopTrial(tid)} onInspectTrial={inspectTrial} />,
    },
    {
      key: 'attempts',
      label: tabLabel(<HistoryOutlined />, '证据与尝试回放'),
      children: (
        <AttemptInspector
          cid={cid}
          trials={trials.data ?? []}
          selectedTrialId={selectedTrial}
          onSelectTrial={(tid) => setSearch({ tab: 'attempts', trial: tid })}
          onOpenRef={setActiveRef}
        />
      ),
    },
    { key: 'diagnosis', label: tabLabel(<BulbOutlined />, '诊断链'), children: <Diagnosis cid={cid} /> },
    {
      key: 'pending',
      label: tabLabel(<AuditOutlined />, '待确认', waiting),
      children: <Pending cid={cid} items={pending} onResolve={(pid, ok) => void resolve(pid, ok)} onRequestIrreversible={openIrreversibleModal} />,
    },
    ...(groupId
      ? [
          {
            key: 'comparison',
            label: tabLabel(<FundOutlined />, '配对对照'),
            children: <ComparisonView groupId={groupId} />,
          },
        ]
      : []),
    {
      key: 'llm',
      label: tabLabel(<RobotOutlined />, 'LLM 操作记录'),
      children: (
        <Panel>
          <EventList events={llmEvents} onOpenRef={setActiveRef} />
        </Panel>
      ),
    },
    { key: 'report', label: tabLabel(<FileTextOutlined />, '报告'), children: <Report cid={cid} available={c.report_available} /> },
    {
      key: 'config',
      label: tabLabel(<SettingOutlined />, '配置'),
      children: (
        <Panel padded>
          <pre className="json-view">{JSON.stringify({ spec: c.spec, provenance: c.state.provenance }, null, 2)}</pre>
        </Panel>
      ),
    },
  ]

  return (
    <div>
      <div className="run-header">
        <div className="run-header-main">
          <Tooltip title="返回">
            <Button type="text" icon={<ArrowLeftOutlined />} onClick={() => navigate('/autopilot')} aria-label="返回" className="run-back" />
          </Tooltip>
          <div style={{ minWidth: 0 }}>
            <div className="run-title-row">
              <h2 className="run-title">{c.title || c.campaign_id}</h2>
              <StatusTag status={c.status} />
              {arm ? <Tag color={ARM_LABELS[arm]?.color}>{ARM_LABELS[arm]?.label ?? arm}</Tag> : null}
            </div>
            <div className="run-meta">
              <span>{c.campaign_id}</span>
              <span>{c.mode === 'formal' ? '正式' : '联调'}</span>
              <span>策略：{STRATEGY_LABELS[c.spec.strategy?.name] ?? c.spec.strategy?.name}</span>
              <span>阶段：{PHASE_TEXT[c.phase] ?? c.phase}</span>
              <span>目标：{c.objective.metric}</span>
              {groupId ? (
                <Link to={comparePath(groupId)} className="table-link">
                  <ExperimentOutlined /> 配对组 {groupId}
                </Link>
              ) : null}
              {parentCid ? (
                <Link to={campaignPath(parentCid)} className="table-link">
                  <LinkOutlined /> 源自 {parentCid}
                </Link>
              ) : null}
              {c.started_unix_s ? <span>开始于 {fmtTime(c.started_unix_s)}</span> : null}
            </div>
          </div>
        </div>
        <Space wrap>
          <Button icon={<MessageOutlined />} onClick={() => navigate(`/autopilot/assistant?campaign=${encodeURIComponent(cid)}`)}>
            助手
          </Button>
          <Button icon={<ExclamationCircleOutlined />} onClick={openIrreversibleModal}>
            不可逆变更
          </Button>
          {editable ? (
            <Button icon={<EditOutlined />} onClick={openEdit}>
              编辑配置
            </Button>
          ) : null}
          {c.status === 'draft' || c.status === 'paused' ? (
            <Button type="primary" icon={<CaretRightOutlined />} onClick={() => void act(c.status === 'draft' ? 'start' : 'resume')}>
              {c.status === 'draft' ? '启动' : '继续'}
            </Button>
          ) : null}
          {c.status === 'running' ? (
            <Button icon={<PauseOutlined />} onClick={() => void act('pause')}>
              暂停
            </Button>
          ) : null}
          {['draft', 'paused', 'running', 'pausing'].includes(c.status) ? (
            <Popconfirm title="停止 campaign？" description="正在运行的 trial 会先保存断点再停止，然后生成报告。" onConfirm={() => void act('stop')} okButtonProps={{ danger: true }}>
              <Button danger icon={<StopOutlined />}>
                停止
              </Button>
            </Popconfirm>
          ) : null}
        </Space>
      </div>
      {c.stop_reason && !active ? <Alert style={{ marginBottom: 16 }} type={c.status === 'failed' ? 'error' : 'info'} showIcon message={`结束原因：${c.stop_reason}`} /> : null}
      {waiting ? (
        <Alert
          style={{ marginBottom: 16 }}
          type="warning"
          showIcon
          message={`${waiting} 个待确认项等待操作者审批（含影响范围预览）`}
          action={
            <Button size="small" onClick={() => setSearch({ tab: 'pending' })}>
              查看并审批
            </Button>
          }
        />
      ) : null}
      <Tabs
        activeKey={tab}
        onChange={(k) => setSearch(k === 'attempts' && selectedTrial ? { tab: k, trial: selectedTrial } : { tab: k })}
        items={tabItems}
      />

      <EvidenceDrawer cid={cid} evidenceRef={activeRef} onClose={() => setActiveRef(null)} />

      <Modal
        open={editOpen}
        title="编辑 campaign 配置"
        okText="保存"
        confirmLoading={savingEdit}
        onOk={() => void saveEdit()}
        onCancel={() => setEditOpen(false)}
      >
        <Form form={editForm} layout="vertical">
          <Form.Item name="title" label="标题">
            <Input />
          </Form.Item>
          <Form.Item name="max_trials" label="最大 trial 数" rules={[{ required: true }]}>
            <InputNumber min={1} max={500} style={{ width: '100%' }} />
          </Form.Item>
          <Form.Item name="wall_time_s" label="总时间上限（秒）" rules={[{ required: true }]}>
            <InputNumber min={1} style={{ width: '100%' }} />
          </Form.Item>
          <Form.Item name="trial_timeout_s" label="单 trial 超时（秒）" rules={[{ required: true }]}>
            <InputNumber min={1} style={{ width: '100%' }} />
          </Form.Item>
          <Form.Item name="max_candidates" label="最多候选数" rules={[{ required: true }]}>
            <InputNumber min={1} max={500} style={{ width: '100%' }} />
          </Form.Item>
          <Form.Item name="llm_enabled" label="启用 LLM 顾问" valuePropName="checked">
            <Switch />
          </Form.Item>
          <Form.Item name="llm_max_calls" label="LLM 最大调用次数" rules={[{ required: true }]}>
            <InputNumber min={0} max={30} style={{ width: '100%' }} />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        open={irrevOpen}
        title="提交不可逆操作申请（生成待确认项与影响范围）"
        okText="提交待确认"
        confirmLoading={savingIrrev}
        onOk={() => void submitIrreversible()}
        onCancel={() => setIrrevOpen(false)}
      >
        <Alert
          type="info"
          showIcon
          style={{ marginBottom: 14 }}
          message="此申请不会立即修改数据或实验"
          description="提交后将在「待确认」面板展示影响范围；对已开跑实验更改目标或划分，确认后会创建关联的新 campaign 以保留原记录可追溯。"
        />
        <Form form={irrevForm} layout="vertical">
          <Form.Item name="category" label="不可逆操作类别" rules={[{ required: true }]}>
            <Select
              options={Object.entries(IRREVERSIBLE_CATEGORY_LABELS).map(([k, v]) => ({
                value: k,
                label: v.label,
              }))}
            />
          </Form.Item>
          {irrevCategory === 'change_objective_or_metric' ? (
            <>
              <Form.Item name="new_metric" label="新目标指标">
                <Select
                  options={[
                    { value: 'val_angle_mae', label: 'val_angle_mae' },
                    { value: 'val_loss', label: 'val_loss' },
                  ]}
                />
              </Form.Item>
              <Form.Item name="new_direction" label="优化方向">
                <Select
                  options={[
                    { value: 'minimize', label: 'minimize（越低越好）' },
                    { value: 'maximize', label: 'maximize（越高越好）' },
                  ]}
                />
              </Form.Item>
              <Form.Item name="new_campaign_id" label="关联新 campaign_id（可选）">
                <Input placeholder="留空自动生成" />
              </Form.Item>
            </>
          ) : null}
          {irrevCategory === 'modify_split_or_test' ? (
            <>
              <Form.Item name="new_val_size" label="新验证集条数">
                <InputNumber min={1} style={{ width: '100%' }} />
              </Form.Item>
              <Form.Item name="new_split_seed" label="新划分种子">
                <InputNumber min={0} style={{ width: '100%' }} />
              </Form.Item>
              <Form.Item name="new_test_size" label="新测试集条数">
                <InputNumber min={0} style={{ width: '100%' }} />
              </Form.Item>
              <Form.Item name="new_campaign_id" label="关联新 campaign_id（可选）">
                <Input placeholder="留空自动生成" />
              </Form.Item>
            </>
          ) : null}
          {irrevCategory === 'expand_quota_or_gpu' ? (
            <>
              <Form.Item name="new_max_trials" label="扩大后 max_trials">
                <InputNumber min={1} max={500} style={{ width: '100%' }} />
              </Form.Item>
              <Form.Item name="new_wall_time_s" label="扩大后总时长（秒）">
                <InputNumber min={60} style={{ width: '100%' }} />
              </Form.Item>
            </>
          ) : null}
          <Form.Item name="reason" label="变更理由 / 备注">
            <Input.TextArea rows={2} placeholder={`例如：${formatParams(c.spec.baseline)} 基线下切换目标指标复核`} />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}
