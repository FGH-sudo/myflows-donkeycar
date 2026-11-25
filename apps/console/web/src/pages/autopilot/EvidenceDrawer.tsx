import { FileSearchOutlined } from '@ant-design/icons'
import { useQuery } from '@tanstack/react-query'
import { Alert, Button, Drawer, Space, Spin, Tag, Tooltip } from 'antd'
import { autopilot } from '../../api'
import type { EvidenceRef } from '../../api'
import { fmtNum } from '../../format'

export function EvidenceRefChip({
  evidenceRef,
  onOpen,
  label,
}: {
  evidenceRef: EvidenceRef | null | undefined
  onOpen: (ref: EvidenceRef) => void
  label?: string
}) {
  if (!evidenceRef?.file) return null
  const loc = [
    evidenceRef.file,
    evidenceRef.step !== null && evidenceRef.step !== undefined ? `step ${evidenceRef.step}` : null,
    evidenceRef.line !== null && evidenceRef.line !== undefined ? `L${evidenceRef.line}` : null,
  ]
    .filter(Boolean)
    .join(' · ')
  const rawValStr =
    typeof evidenceRef.value === 'number'
      ? fmtNum(evidenceRef.value, 5)
      : evidenceRef.value !== null && evidenceRef.value !== undefined && typeof evidenceRef.value !== 'object'
        ? String(evidenceRef.value)
        : null
  const valStr = rawValStr && rawValStr.length > 32 ? `${rawValStr.slice(0, 32)}…` : rawValStr
  return (
    <Tooltip title={evidenceRef.note ? `${evidenceRef.note}（点击查看原始行）` : '点击查看原始证据行'}>
      <Button
        size="small"
        type="link"
        icon={<FileSearchOutlined />}
        onClick={() => onOpen(evidenceRef)}
        style={{ padding: '0 4px', height: 'auto', fontSize: 12, maxWidth: '100%', whiteSpace: 'normal', textAlign: 'left' }}
      >
        <span className="mono" style={{ overflowWrap: 'anywhere' }}>
          {label ?? loc}
          {evidenceRef.field ? ` [${evidenceRef.field}${valStr ? `=${valStr}` : ''}]` : ''}
        </span>
      </Button>
    </Tooltip>
  )
}

export function EvidenceDrawer({
  cid,
  evidenceRef,
  onClose,
}: {
  cid: string
  evidenceRef: EvidenceRef | null
  onClose: () => void
}) {
  const slice = useQuery({
    queryKey: ['autopilot', cid, 'evidence-slice', evidenceRef?.file, evidenceRef?.line, evidenceRef?.step],
    queryFn: () => autopilot.evidenceSlice(cid, evidenceRef!, 4),
    enabled: Boolean(evidenceRef?.file),
    retry: false,
  })

  return (
    <Drawer
      open={Boolean(evidenceRef)}
      onClose={onClose}
      width={720}
      title={
        <Space wrap>
          <FileSearchOutlined />
          <span>原始证据片段</span>
          {evidenceRef?.file ? <Tag className="mono">{evidenceRef.file}</Tag> : null}
          {evidenceRef?.step !== null && evidenceRef?.step !== undefined ? <Tag color="blue">step {evidenceRef.step}</Tag> : null}
          {evidenceRef?.line !== null && evidenceRef?.line !== undefined ? <Tag color="purple">line {evidenceRef.line}</Tag> : null}
        </Space>
      }
    >
      {evidenceRef?.note ? (
        <Alert type="info" showIcon style={{ marginBottom: 12 }} message={evidenceRef.note} />
      ) : null}
      {slice.isLoading ? <Spin /> : null}
      {slice.isError ? (
        <Alert type="error" showIcon message="无法读取原始文件" description={(slice.error as Error).message} />
      ) : null}
      {slice.data ? (
        !slice.data.exists ? (
          <Alert
            type="warning"
            showIcon
            message="原始证据文件不存在或不可读"
            description={slice.data.error ?? `路径：${slice.data.file}`}
          />
        ) : (
          <div>
            <div className="muted" style={{ marginBottom: 8, fontSize: 12 }}>
              只读查看 · 共 {slice.data.total_lines ?? slice.data.lines.length} 行
              {slice.data.line ? ` · 高亮第 ${slice.data.line} 行` : ''}
            </div>
            <div
              style={{
                border: '1px solid var(--border)',
                borderRadius: 8,
                overflow: 'auto',
                background: 'var(--bg-subtle)',
                fontFamily: 'var(--font-mono)',
                fontSize: 12,
              }}
            >
              {slice.data.lines.map((row) => (
                <div
                  key={row.line_no}
                  style={{
                    display: 'flex',
                    gap: 12,
                    padding: '4px 10px',
                    background: row.highlighted ? 'rgba(59, 111, 216, 0.14)' : 'transparent',
                    borderLeft: row.highlighted ? '3px solid var(--accent)' : '3px solid transparent',
                    borderBottom: '1px solid var(--border)',
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-all',
                  }}
                >
                  <span className="muted" style={{ minWidth: 38, textAlign: 'right', userSelect: 'none' }}>
                    {row.line_no}
                  </span>
                  <span style={{ flex: 1 }}>{row.text}</span>
                </div>
              ))}
            </div>
          </div>
        )
      ) : null}
    </Drawer>
  )
}
