import { ExperimentOutlined, FundOutlined, LinkOutlined, MessageOutlined, PlusOutlined, RightOutlined } from '@ant-design/icons'
import { useQuery } from '@tanstack/react-query'
import { Button, Segmented, Space, Table, Tag, Tooltip } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { autopilot } from '../../api'
import type { CampaignSummary, ComparisonSummaryItem } from '../../api'
import EmptyState from '../../components/EmptyState'
import { Panel } from '../../components/Panel'
import StatusTag from '../../components/StatusTag'
import { ACTIVE_CAMPAIGN, PHASE_TEXT, campaignPath, fmtDuration, fmtNum, fmtTime } from '../../format'
import { ARM_LABELS, EXPERIMENT_KIND_LABELS, STRATEGY_LABELS, comparePath } from './autopilotUtils'

export default function CampaignList() {
  const navigate = useNavigate()
  const [view, setView] = useState<'campaigns' | 'comparisons'>('campaigns')

  const campaigns = useQuery({
    queryKey: ['autopilot', 'campaigns'],
    queryFn: autopilot.campaigns,
    refetchInterval: (query) => ((query.state.data ?? []).some((c) => ACTIVE_CAMPAIGN.includes(c.status)) ? 3000 : 15000),
  })

  const comparisons = useQuery({
    queryKey: ['autopilot', 'comparisons'],
    queryFn: autopilot.comparisons,
    refetchInterval: 15000,
  })

  const columns: ColumnsType<CampaignSummary> = [
    {
      title: 'Campaign',
      dataIndex: 'campaign_id',
      render: (cid: string, c) => (
        <div className="cell-stack">
          <Space size={6} wrap>
            <Link to={campaignPath(cid)} className="table-link cell-title">
              {c.title || cid}
            </Link>
            {c.experiment?.arm ? (
              <Tag color={ARM_LABELS[c.experiment.arm]?.color}>{ARM_LABELS[c.experiment.arm]?.label ?? c.experiment.arm}</Tag>
            ) : null}
          </Space>
          <span className="cell-sub">
            {c.title ? `${cid} · ` : ''}
            {c.mode === 'formal' ? '正式' : '联调'}
            {c.strategy?.name ? ` · ${STRATEGY_LABELS[c.strategy.name] ?? c.strategy.name}` : ''}
            {c.experiment?.group_id ? (
              <>
                {' · '}
                <Link to={comparePath(c.experiment.group_id)} className="table-link">
                  配对组 {c.experiment.group_id}
                </Link>
              </>
            ) : null}
            {c.lineage?.parent_campaign_id ? (
              <>
                {' · '}
                <Link to={campaignPath(c.lineage.parent_campaign_id)} className="table-link">
                  <LinkOutlined /> 源自 {c.lineage.parent_campaign_id}
                </Link>
              </>
            ) : null}
            {c.created_by === 'llm' ? ' · LLM 创建' : ''}
          </span>
        </div>
      ),
    },
    {
      title: '状态',
      dataIndex: 'status',
      width: 150,
      render: (status: string, c) => (
        <div className="cell-stack">
          <StatusTag status={status} />
          <span className="cell-sub">阶段：{PHASE_TEXT[c.phase] ?? c.phase}</span>
        </div>
      ),
    },
    {
      title: '最佳',
      key: 'best',
      render: (_, c) =>
        c.best ? (
          <div className="cell-stack">
            <span className="num">{fmtNum(c.best.value, 5)}</span>
            <span className="cell-sub">
              {c.objective.metric} · {c.best.trial_id}
            </span>
          </div>
        ) : (
          <span className="muted">—</span>
        ),
    },
    {
      title: '预算用量',
      key: 'budget',
      render: (_, c) => (
        <div className="cell-stack">
          <span className="num">
            {c.used.trials_started} / {c.budget.max_trials} trial
          </span>
          <span className="cell-sub">
            {fmtDuration(c.used.total_gpu_s ?? c.used.run_s)} / {fmtDuration(c.budget.wall_time_s)}
          </span>
        </div>
      ),
    },
    {
      title: '待确认',
      dataIndex: 'pending',
      width: 90,
      render: (n: number) => (n ? <Tag color="warning">{n}</Tag> : <span className="muted">—</span>),
    },
    {
      title: 'LLM',
      key: 'llm',
      width: 110,
      render: (_, c) =>
        c.llm.enabled ? (
          <Tooltip title={c.llm.disabled_reason ?? '后台顾问调用次数'}>
            <span className={c.llm.disabled_reason ? 'muted' : ''}>
              {c.llm.calls} 次{c.llm.disabled_reason ? '（已关闭）' : ''}
            </span>
          </Tooltip>
        ) : (
          <span className="muted">未启用</span>
        ),
    },
    { title: '创建', dataIndex: 'created_unix_s', width: 140, render: (t: number) => <span className="muted">{fmtTime(t)}</span> },
    {
      key: 'go',
      width: 48,
      render: (_, c) => (
        <Button type="text" icon={<RightOutlined />} onClick={() => navigate(campaignPath(c.campaign_id))} aria-label="打开" />
      ),
    },
  ]

  const comparisonColumns: ColumnsType<ComparisonSummaryItem> = [
    {
      title: '实验组',
      dataIndex: 'group_id',
      render: (gid: string, item) => (
        <div className="cell-stack">
          <Link to={comparePath(gid)} className="table-link cell-title">
            {item.title || gid}
          </Link>
          <span className="cell-sub mono">{gid}</span>
        </div>
      ),
    },
    {
      title: '协议类型',
      dataIndex: 'kind',
      render: (k: string | null) => <Tag color="blue">{EXPERIMENT_KIND_LABELS[k ?? ''] ?? k ?? '—'}</Tag>,
    },
    {
      title: '配对 Seed 数',
      dataIndex: 'n_pairs',
      width: 120,
      render: (n: number) => <span className="num">{n} 组</span>,
    },
    {
      title: '包含 Campaign',
      dataIndex: 'campaign_ids',
      render: (cids: string[]) => (
        <Space wrap size={[4, 4]}>
          {cids.slice(0, 6).map((cid) => (
            <Link key={cid} to={campaignPath(cid)}>
              <Tag className="mono">{cid}</Tag>
            </Link>
          ))}
          {cids.length > 6 ? <Tag>+{cids.length - 6}</Tag> : null}
        </Space>
      ),
    },
    {
      title: '报告状态',
      key: 'saved',
      width: 120,
      render: (_, item) =>
        item.has_saved_report ? <Tag color="green">已生成报告</Tag> : <Tag color="default">实时汇总</Tag>,
    },
    {
      key: 'open',
      width: 96,
      render: (_, item) => (
        <Button size="small" type="link" onClick={() => navigate(comparePath(item.group_id))}>
          查看对照
        </Button>
      ),
    },
  ]

  const compCount = (comparisons.data ?? []).length

  return (
    <div>
      <div className="page-title">
        <div>
          <h2>AutoPilot</h2>
          <div className="page-subtitle">
            支持证据回放、不可逆操作确认以及同预算配对消融实验（实验 A 逐轮反馈消融 / 实验 B TPE vs 随机搜索）
          </div>
        </div>
        <div className="header-actions">
          <Button icon={<FundOutlined />} onClick={() => navigate('/autopilot/compare')}>
            配对对照{compCount ? ` (${compCount})` : ''}
          </Button>
          <Button icon={<MessageOutlined />} onClick={() => navigate('/autopilot/assistant')}>
            AutoPilot 助手
          </Button>
          <Button icon={<ExperimentOutlined />} onClick={() => navigate('/autopilot/new?mode=paired')}>
            新建配对实验
          </Button>
          <Button type="primary" icon={<PlusOutlined />} onClick={() => navigate('/autopilot/new')}>
            新建 campaign
          </Button>
        </div>
      </div>

      <div style={{ marginBottom: 14 }}>
        <Segmented
          value={view}
          onChange={(v) => setView(v as 'campaigns' | 'comparisons')}
          options={[
            { value: 'campaigns', label: `全部 Campaign（${(campaigns.data ?? []).length}）` },
            { value: 'comparisons', label: `配对对照实验组（${compCount}）` },
          ]}
        />
      </div>

      {view === 'campaigns' ? (
        <Panel>
          <Table
            rowKey="campaign_id"
            columns={columns}
            dataSource={campaigns.data ?? []}
            loading={campaigns.isLoading}
            pagination={false}
            scroll={{ x: true }}
            locale={{
              emptyText: (
                <EmptyState
                  title="还没有 campaign"
                  description="新建一个 campaign 或配对受控实验（实验 A / B）"
                  action={
                    <Space>
                      <Button type="primary" icon={<PlusOutlined />} onClick={() => navigate('/autopilot/new')}>
                        新建 campaign
                      </Button>
                      <Button icon={<ExperimentOutlined />} onClick={() => navigate('/autopilot/new?mode=paired')}>
                        新建配对实验
                      </Button>
                    </Space>
                  }
                />
              ),
            }}
          />
        </Panel>
      ) : (
        <Panel>
          <Table
            rowKey="group_id"
            columns={comparisonColumns}
            dataSource={comparisons.data ?? []}
            loading={comparisons.isLoading}
            pagination={false}
            locale={{
              emptyText: (
                <EmptyState
                  title="还没有配对对照实验组"
                  description="创建实验 A（反馈消融）或实验 B（TPE vs 随机搜索）后，配对差值、GPU 曲线与文件哈希清单会汇总于此"
                  action={
                    <Button type="primary" icon={<ExperimentOutlined />} onClick={() => navigate('/autopilot/new?mode=paired')}>
                      新建配对实验
                    </Button>
                  }
                />
              ),
            }}
          />
        </Panel>
      )}
    </div>
  )
}
