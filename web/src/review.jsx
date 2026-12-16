import React, { useState } from 'react'
import {
  ClipboardCheck,
  ChevronLeft,
  ChevronRight,
  ArrowUpRight,
  CheckCircle2,
  ListFilter,
  RotateCcw,
  Database,
  ShieldCheck,
  Search,
  ArrowRight,
} from 'lucide-react'
import {
  useData,
  Dialog,
  Loading,
  Original,
  Metric,
  IconButton,
  categories,
  methods,
  name,
  num,
  pct,
} from './common'

const key = 'dinomaly.review.v1'
function stored() {
  try {
    return JSON.parse(localStorage.getItem(key) || '{}') ?? {}
  } catch {
    return {}
  }
}
export default function Review({ data, choose }) {
  const [rows, error] = useData('/api/review')
  const [budget, setBudget] = useState(30),
    [scope, setScope] = useState('priority'),
    [page, setPage] = useState(0)
  const [filter, filterBy] = useState(''),
    [selected, open] = useState(null)
  const [decisions, setDecisions] = useState(stored)
  const [warning, warn] = useState(false)
  function decide(id, action) {
    const next = { ...decisions, [id]: action }
    try {
      localStorage.setItem(key, JSON.stringify(next))
    } catch {
      warn(true)
    }
    setDecisions(next)
    open(null)
  }
  if (!rows) return error || <Loading />
  const sorted = rows.map((r, i) => ({ ...r, i })).sort((a, b) => a.score_combined - b.score_combined)
  const n = Math.round((budget * sorted.length) / 100)
  const accepted = sorted.slice(n)
  const pass = accepted.filter((r) => r.pass).length / accepted.length
  const list = sorted.filter(
    (r, i) =>
      (scope === 'all' ||
        (scope === 'priority' && i < n) ||
        (scope === 'pending' && i < n && !decisions[r.image_id]) ||
        (scope === 'done' && decisions[r.image_id])) &&
      (r.image_id + ' ' + r.type_prediction).toLowerCase().includes(filter.trim().toLowerCase()),
  )
  const pages = Math.max(1, Math.ceil(list.length / 8)),
    current = Math.min(page, pages - 1)
  const histogram = Array.from(
    { length: 10 },
    (_, i) => sorted.filter((r) => Math.min(9, Math.floor(10 * r.score_combined)) === i).length,
  )
  const types = Object.entries(
    sorted.reduce((counts, r) => {
      const t = r.type_prediction || 'No type'
      counts[t] = (counts[t] || 0) + 1
      return counts
    }, {}),
  ).sort((a, b) => b[1] - a[1])
  return (
    <>
      <div className="heading">
        <h1>Intelligent review</h1>
        <span className="protocol">
          <ShieldCheck size={17} />
          5-fold cross-validation
        </span>
      </div>
      <div className="metrics card">
        <Metric title="Total images" value={sorted.length} icon={Database} tone="blue" />
        <Metric title="Priority cases" value={n} icon={ListFilter} tone="violet" />
        <Metric
          title="Reviewed locally"
          value={sorted.filter((r) => decisions[r.image_id]).length}
          icon={ClipboardCheck}
        />
        <Metric title="Pass rate of remaining" value={pct(pass)} icon={CheckCircle2} tone="green" />
      </div>
      <div className="charts">
        <section className="card">
          <h3>Reliability distribution</h3>
          <div className="hist">
            {histogram.map((v, i) => (
              <div key={i} title={i * 10 + '–' + (i + 1) * 10 + '%: ' + v + ' images'}>
                <b>{v}</b>
                <i
                  style={{
                    height: (90 * v) / Math.max(...histogram) + 'px',
                    background: i < 5 ? '#8aa4ce' : '#16a997',
                  }}
                />
              </div>
            ))}
          </div>
          <div className="ticks">
            <span>0%</span>
            <span>Combined score</span>
            <span>100%</span>
          </div>
        </section>
        <section className="card">
          <h3>Predicted types</h3>
          <div className="types">
            {types.map(([type, count]) => (
              <div key={type}>
                <span>{name(type)}</span>
                <div>
                  <i style={{ width: (100 * count) / types[0][1] + '%' }} />
                </div>
                <b>{count}</b>
              </div>
            ))}
          </div>
        </section>
        <section className="card budget">
          <h3>Review budget</h3>
          <strong>{budget}%</strong>
          <input
            aria-label="Review budget"
            type="range"
            min="0"
            max="50"
            step="5"
            style={{ '--fill': budget * 2 + '%' }}
            value={budget}
            onChange={(e) => {
              setBudget(+e.target.value)
              setPage(0)
              setScope('priority')
            }}
          />
          <p>
            Prioritize the {n} lowest scores. {accepted.length} images remain for automatic acceptance.
          </p>
        </section>
      </div>
      <div className="tools">
        <h2>Review queue</h2>
        <div className="right">
          <label className="search">
            <Search size={15} />
            <input
              type="search"
              placeholder="Search samples"
              value={filter}
              onChange={(e) => {
                filterBy(e.target.value)
                setPage(0)
              }}
            />
          </label>
          <select
            aria-label="Queue filter"
            value={scope}
            onChange={(e) => {
              setScope(e.target.value)
              setPage(0)
            }}
          >
            <option value="priority">Priority cases</option>
            <option value="pending">Pending priority</option>
            <option value="done">Reviewed</option>
            <option value="all">All images</option>
          </select>
        </div>
      </div>
      {warning && (
        <p className="notice">Storage unavailable. Decisions will only last for this session.</p>
      )}
      <section className="card table">
        <table>
          <thead>
            <tr>
              <th>Sample</th>
              <th>Predicted type</th>
              <th>Reliability ↑</th>
              <th>Selected method</th>
              <th>Decision</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {list.slice(current * 8, current * 8 + 8).map((r) => (
              <tr key={r.image_id}>
                <td>
                  <b>{categories[data.images[r.i].category]}</b> /{' '}
                  {r.image_id.split('/').slice(2).join('/')}
                </td>
                <td>{name(r.type_prediction)}</td>
                <td>
                  <span className={'score ' + (r.score_combined < 0.5 ? 'low' : '')}>
                    {pct(r.score_combined)}
                  </span>
                </td>
                <td>{methods[r.reward_choice]}</td>
                <td>{decisions[r.image_id] || 'Pending'}</td>
                <td>
                  <button className="link" onClick={() => open(r)}>
                    Review <ArrowUpRight size={14} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!list.length && <div className="notice">No cases in this selection.</div>}
        <div className="paging">
          {list.length} cases{' '}
          <span>
            {current + 1} / {pages}
          </span>
          <IconButton title="Previous page" disabled={!current} onClick={() => setPage(current - 1)}>
            <ChevronLeft />
          </IconButton>
          <IconButton
            title="Next page"
            disabled={current + 1 >= pages}
            onClick={() => setPage(current + 1)}
          >
            <ChevronRight />
          </IconButton>
        </div>
      </section>
      <p className="note">
        Pass requires CNN v2 area error ≤ 1 pp and a correct type for defective samples. Decisions are
        stored in this browser only.
      </p>
      {selected && (
        <Detail
          r={selected}
          close={() => open(null)}
          choose={choose}
          decide={decide}
          decision={decisions[selected.image_id]}
        />
      )}
    </>
  )
}
function Detail({ r, close, choose, decide, decision }) {
  const [sample, err] = useData('/api/sample/' + r.i)
  const selected = r.reward_choice
  return (
    <Dialog title="Review case" close={close}>
      <div className="detail">
        <h4>{r.image_id}</h4>
        {err ||
          (!sample ? (
            <Loading />
          ) : (
            <div className="previews">
              <Original src={sample.original} />
              <img src={sample.heat} alt="Anomaly heatmap" />
            </div>
          ))}
        <div className="detailrow">
          Predicted / annotated type{' '}
          <b>
            {name(r.type_prediction)} / {name(r.label)}
          </b>
        </div>
        <div className="detailrow">
          Combined reliability <b>{pct(r.score_combined)}</b>
        </div>
        <div className="detailrow">
          Area / type reliability{' '}
          <b>
            {pct(r.score_area)} / {pct(r.score_type)}
          </b>
        </div>
        <div className="detailrow">
          CNN v2 / annotated area{' '}
          <b>
            {num(r.cnn_v2_area_pct)}% / {num(r.gt_area_pct)}%
          </b>
        </div>
        <div className="detailrow">
          Reward model selection{' '}
          <b>
            {methods[selected]} · {num(r[selected + '_area_pct'])}%
          </b>
        </div>
        <p className="note">
          Fold {r.fold + 1} · Out-of-fold results. Inspection uses separate fixed checkpoints.
        </p>
        <button className="link" onClick={() => choose(r.i, 'inspection')}>
          Open in inspection <ArrowRight size={15} />
        </button>
        <div className="actions">
          {decision && (
            <IconButton title="Clear decision" onClick={() => decide(r.image_id, null)}>
              <RotateCcw />
            </IconButton>
          )}
          <button className="secondary" onClick={() => decide(r.image_id, 'Flagged')}>
            Flag for follow-up
          </button>
          <button className="primary" onClick={() => decide(r.image_id, 'Accepted')}>
            Accept result
          </button>
        </div>
      </div>
    </Dialog>
  )
}
