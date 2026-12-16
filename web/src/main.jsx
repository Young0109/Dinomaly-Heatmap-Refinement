import React, { useState, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ScanLine,
  Layers,
  ClipboardCheck,
  Database,
  ChevronRight,
  Download,
  PanelLeft,
  BookOpen,
  Image as Photo,
  ScanSearch,
  Flame,
  BoxSelect,
  Grid2X2,
  CheckCircle2,
  TriangleAlert,
  Focus,
  RotateCcw,
  Columns2,
  ArrowRight,
  Target,
} from 'lucide-react'
import {
  useData,
  IconButton,
  Select,
  Picker,
  Dialog,
  Tile,
  Loading,
  Metric,
  Original,
  Legend,
  Mask,
  categories,
  models,
  methods,
  name,
  num,
  fmt,
} from './common'
import Review from './review'
import './style.css'

const pages = {
  inspection: ['Inspection', ScanLine, 'Defect inspection'],
  comparison: ['Comparison', Columns2, 'Model comparison'],
  review: ['Review queue', ClipboardCheck, 'Intelligent review'],
}
const pagesByHash = () =>
  Object.hasOwn(pages, location.hash.slice(1)) ? location.hash.slice(1) : 'inspection'
const first = 'metal_nut/test/scratch/013.png'
function Logo() {
  return (
    <svg viewBox="0 0 40 40" width="36" height="36" fill="none" aria-hidden="true">
      <path
        stroke="#44dfc6"
        strokeWidth="3"
        strokeLinecap="round"
        d="M4 13V7q0-3 3-3h6m14 0h6q3 0 3 3v6M4 27v6q0 3 3 3h6m14 0h6q3 0 3-3v-6"
      />
      <path d="M7 20Q20 2 33 20Q20 38 7 20Z" fill="#48e0c6" />
      <circle cx="20" cy="20" r="6" fill="#102137" />
      <circle cx="20" cy="20" r="2.7" fill="white" />
    </svg>
  )
}
function App() {
  const [catalog, err] = useData('/api/catalog')
  const [page, setPage] = useState(pagesByHash)
  const [selected, setSelected] = useState(null)
  const [collapsed, collapse] = useState(false),
    [guide, showGuide] = useState(false)
  useEffect(() => {
    const navigate = () => {
      setPage(pagesByHash())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  const data = React.useMemo(
    () => catalog && { ...catalog, images: catalog.images.map((x, id) => ({ ...x, id })) },
    [catalog],
  )
  if (!data) return err || <Loading />
  const defaultId = data.images.find((x) => x.image_id === first)?.id ?? 0
  const id = selected ?? defaultId
  const testId =
    data.images[id].split === 'test'
      ? id
      : data.images.find((x) => x.category === data.images[id].category && x.split === 'test').id
  const choose = (i, dest) => {
    setSelected(i)
    if (dest) location.hash = dest
  }
  return (
    <div className={'shell ' + (collapsed ? 'compact' : '')}>
      <aside>
        <a href="#inspection" className="brand" aria-label="Dinomaly Vision">
          <Logo />
          <span>
            Dinomaly <b>Vision</b>
          </span>
        </a>
        <nav>
          <small>Workspace</small>
          {Object.entries(pages).map(([key, [label, Icon]]) => (
            <a
              href={'#' + key}
              key={key}
              className={page === key ? 'active' : ''}
              title={label}
              aria-current={page === key ? 'page' : undefined}
            >
              <Icon />
              <span>{label}</span>
            </a>
          ))}
        </nav>
        <div className="sidebottom">
          <div className="dataset">
            <div>
              <Database size={16} />
              MVTec AD
            </div>
            <span>{data.images.length} images · 3 categories</span>
            {Object.entries(categories).map(([c, n]) => (
              <button
                key={c}
                onClick={() =>
                  choose(
                    c === 'metal_nut'
                      ? defaultId
                      : data.images.find((x) => x.category === c && x.split === 'test').id,
                    'inspection',
                  )
                }
              >
                {n}
                <b>{data.images.filter((x) => x.category === c).length}</b>
              </button>
            ))}
          </div>
          <div className="online" title="Local data loaded">
            <i />
            <span>System online</span>
          </div>
        </div>
      </aside>
      <main>
        <div className="top">
          <IconButton title="Toggle sidebar" onClick={() => collapse(!collapsed)}>
            <PanelLeft />
          </IconButton>
          <span className="separator" />
          <span>Workspace</span>
          <ChevronRight size={14} />
          <b>{pages[page][0]}</b>
          <button className="guide" onClick={() => showGuide(true)}>
            <BookOpen size={16} />
            Guide
          </button>
        </div>
        <div className="content">
          {page === 'inspection' && <Inspection data={data} id={id} choose={choose} />}
          {page === 'comparison' && (
            <Comparison data={data} id={testId} choose={choose} redirected={testId !== id} />
          )}
          {page === 'review' && <Review data={data} choose={choose} />}
        </div>
      </main>
      {guide && (
        <Dialog title="Workspace guide" close={() => showGuide(false)}>
          <div className="guideText">
            <h4>Inspection · 311 samples</h4>
            <p>
              Choose a cached sample and adjust its pixel threshold. The heatmap shows smoothed Dinomaly
              scores normalized for display. CNNs use sigmoid scores. Regions use 8-connected pixels on
              the 392 × 392 crop. A single positive pixel triggers a defect flag.
            </p>
            <h4>Comparison · 63 test images</h4>
            <p>
              All methods use their validation settings. The two MLPs only estimate area. Dice is
              reported on defective images. Area error is measured in percentage points (pp).
            </p>
            <h4>Review · 311 cross-fitted predictions</h4>
            <p>
              Cases are ranked by the combined reliability score. Review decisions stay in this browser.
              Opening a case in Inspection switches to fixed model checkpoints, so estimates may differ.
            </p>
            <h4>Dataset</h4>
            <p>
              MVTec AD · CC BY-NC-SA 4.0. The project uses a custom split. Sample names include the
              dataset label. Exports and manual tuning leave the archived results unchanged.
            </p>
          </div>
        </Dialog>
      )}
    </div>
  )
}
function Inspection({ data, id, choose }) {
  const item = data.images[id]
  const [model, setModel] = useState('v2'),
    [custom, tune] = useState(null)
  const [truth, setTruth] = useState(false),
    [boxes, setBoxes] = useState(true),
    [highlight, setHighlight] = useState(null)
  const [sample, err] = useData('/api/sample/' + id)
  const fixed = data.thresholds[item.category][model]
  const threshold = custom?.id === id ? custom.value : fixed
  const params = id + '?model=' + model + (custom?.id === id ? '&threshold=' + threshold : '')
  const [measurement, failure] = useData('/api/measure/' + params)
  const [last, remember] = useState(null)
  useEffect(() => {
    if (measurement) remember(measurement)
  }, [measurement])
  const result = measurement ?? (last?.i === id && last.model === model ? last : null)
  const select = (i) => {
    choose(i)
    tune(null)
    setHighlight(null)
  }
  const max = model === 'baseline' ? Math.max(0.2, Math.ceil((sample?.hi || 0) * 100) / 100, fixed) : 1
  const type = data.types.find((x) => x.image_id === item.image_id)?.prediction
  return (
    <>
      <div className="heading">
        <h1>Defect inspection</h1>
        <a className="primary" href={'/api/export/' + params} download>
          <Download />
          Export results
        </a>
      </div>
      <div className="controls card">
        <Picker {...{ data, id }} choose={select} />
        <Select
          label="Model"
          icon={Layers}
          options={models}
          value={model}
          onChange={(v) => {
            setModel(v)
            tune(null)
          }}
        />
        <div className="slider">
          <div>
            <label htmlFor="threshold">Threshold</label>
            <IconButton title="Reset validation threshold" onClick={() => tune(null)}>
              <RotateCcw />
            </IconButton>
            <output>{num(threshold, 4)}</output>
          </div>
          <input
            id="threshold"
            type="range"
            min="0"
            max={max}
            step="0.0001"
            value={threshold}
            style={{ '--fill': (threshold / max) * 100 + '%' }}
            onChange={(e) => tune({ id, value: Number(e.target.value) })}
          />
        </div>
      </div>
      {err ||
        failure ||
        (!sample ? (
          <Loading />
        ) : (
          <>
            <div className="tools">
              <h2>Inspection views</h2>
              <span className="tag">{name(item.split)} split</span>
              <div className="toggles">
                <label>
                  <input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} />
                  Bounding boxes
                </label>
                <label>
                  <input type="checkbox" checked={truth} onChange={(e) => setTruth(e.target.checked)} />
                  Ground truth
                </label>
              </div>
            </div>
            <div className="tiles">
              <Tile
                title="Original image"
                icon={Photo}
                footer={
                  <>
                    <span>{item.image_id.split('/').slice(2).join('/')}</span>
                    <span>392 × 392 px</span>
                  </>
                }
              >
                <Original src={sample.original} />
              </Tile>
              <Tile
                title="Anomaly heatmap"
                icon={Flame}
                footer={
                  <>
                    <span>{num(sample.lo, 3)}</span>
                    <i className="scale" />
                    <span>{num(sample.hi, 3)}</span>
                  </>
                }
              >
                <img src={sample.heat} alt="Dinomaly anomaly heatmap" />
              </Tile>
              <Tile
                title="Detection overlay"
                icon={ScanSearch}
                footer={
                  <>
                    <Legend color="#ff6345">Prediction</Legend>
                    {truth ? (
                      <Legend color="#20d4a4">Ground truth</Legend>
                    ) : boxes ? (
                      <Legend color="#1ecbb9">Bounding box</Legend>
                    ) : (
                      <span>{models[model]}</span>
                    )}
                  </>
                }
              >
                {result ? (
                  <Mask
                    src={result.mask}
                    gt={truth ? sample.gt : null}
                    original={sample.original}
                    regions={result.regions}
                    boxes={boxes}
                    highlight={highlight}
                  />
                ) : (
                  <Original src={sample.original} />
                )}
              </Tile>
            </div>
            {result && (
              <>
                <div className="metrics card" aria-busy={!measurement}>
                  <Metric
                    title="Inspection status"
                    tone={result.pixels ? 'red' : 'green'}
                    icon={result.pixels ? TriangleAlert : CheckCircle2}
                    value={result.pixels ? 'Defective' : 'Normal'}
                  />
                  <Metric title="Defect area" icon={BoxSelect} value={num(result.area) + '%'} />
                  <Metric title="Defect pixels" tone="blue" icon={Grid2X2} value={fmt(result.pixels)} />
                  <Metric title="Regions" icon={Focus} tone="violet" value={result.regions.length} />
                </div>
                <div className="tools">
                  <h2>Detected regions</h2>
                  <div className="right">
                    {type && (
                      <span title="Linear probe on fixed CNN v2 regions">
                        CNN v2 type · {name(type)}
                      </span>
                    )}
                    {item.split === 'test' && (
                      <a href="#comparison">
                        Compare models <ArrowRight size={15} />
                      </a>
                    )}
                  </div>
                </div>
                <section className="card table">
                  <table>
                    <thead>
                      <tr>
                        <th>Region</th>
                        <th>Area (px)</th>
                        <th>Area (%)</th>
                        <th>Center (x, y)</th>
                        <th>Bounding box (x, y, w, h)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.regions.map((r) => (
                        <tr
                          key={r.id}
                          onMouseEnter={() => setHighlight(r.id)}
                          onMouseLeave={() => setHighlight(null)}
                        >
                          <td>
                            <b>#{String(r.id).padStart(2, '0')}</b>
                          </td>
                          <td>{fmt(r.pixels)}</td>
                          <td>{num(r.area, 3)}%</td>
                          <td>
                            {num(r.cx, 1)}, {num(r.cy, 1)}
                          </td>
                          <td>{[r.x, r.y, r.width, r.height].join(', ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {!result.pixels && <div className="notice">No pixels exceeded the threshold.</div>}
                </section>
                {truth && (
                  <p className="note">
                    Ground-truth area {num(result.gtArea)}% · Absolute error {num(result.error)} pp ·
                    Dice {num(result.dice, 4)}
                  </p>
                )}
              </>
            )}
          </>
        ))}
    </>
  )
}
function Comparison({ data, id, choose, redirected }) {
  const [sample, error] = useData('/api/sample/' + id)
  const [mode, setMode] = useState('errors'),
    [scope, setScope] = useState('pooled')
  const item = data.images[id]
  const rows = data.heldout.filter((x) => x.image_id === item.image_id)
  const group = scope === 'sample' ? rows : data.summary.filter((r) => r.category === scope)
  const chart = group.map((r) => ({
    ...r,
    area: r.area_mae_pp ?? r.area_error_pp,
    score: r.mean_dice_defective ?? r.dice,
  }))
  const peak = Math.max(...chart.map((r) => r.area), 0.001)
  const summary = scope !== 'sample'
  return (
    <>
      <div className="heading">
        <h1>Model comparison</h1>
        <button className="secondary" onClick={() => choose(id, 'inspection')}>
          <ScanLine />
          Inspect image
        </button>
      </div>
      <div className="controls card">
        <Picker {...{ data, id, choose }} onlyTest />
        <div className="protocol">
          <Target size={18} />
          63 test images · Validation thresholds
        </div>
      </div>
      {redirected && (
        <p className="note">
          The previous sample belongs to the training or validation split. Showing the first test image
          in this category.
        </p>
      )}
      <div className="tools">
        <h2>Segmentation</h2>
        <div className="segmented">
          {['errors', 'masks'].map((m) => (
            <button key={m} className={mode === m ? 'chosen' : ''} onClick={() => setMode(m)}>
              {m === 'errors' ? 'Error map' : 'Masks'}
            </button>
          ))}
        </div>
      </div>
      {error ||
        (!sample ? (
          <Loading />
        ) : (
          <div className="tiles four">
            <Tile
              title="Ground truth"
              footer={
                <>
                  <span>Annotated area</span>
                  <b>{num(rows[0].gt_area_pct)}%</b>
                </>
              }
            >
              <Mask src={sample.gt} mode="masks" />
            </Tile>
            {Object.entries(models).map(([m, label], idx) => {
              const r = rows.find(
                (x) => x.method === ['threshold_baseline', 'cnn_v1_heatmap', 'cnn_v2_heatmap_en0'][idx],
              )
              return (
                <Tile
                  key={m}
                  title={label}
                  footer={
                    <>
                      <span>Area {num(r.pred_area_pct)}%</span>
                      <span>Dice {num(r.dice, 3)}</span>
                    </>
                  }
                >
                  <Mask src={sample.masks[m]} gt={sample.gt} mode={mode} />
                </Tile>
              )
            })}
          </div>
        ))}
      {mode === 'errors' && (
        <div className="legends">
          <Legend color="#26cf9b">Matched</Legend>
          <Legend color="#f95652">False positive</Legend>
          <Legend color="#ffc134">Missed</Legend>
        </div>
      )}
      <div className="tools">
        <h2>Method performance</h2>
        <div className="right">
          <select
            aria-label="Performance scope"
            value={scope}
            onChange={(e) => setScope(e.target.value)}
          >
            <option value="pooled">All test images (63)</option>
            <option value="sample">Selected image</option>
            {Object.entries(categories).map(([k, n]) => (
              <option key={k} value={k}>
                {n} test images
              </option>
            ))}
          </select>
        </div>
      </div>
      <section className="card table">
        <table className="performance">
          <thead>
            <tr>
              <th>Method</th>
              <th>{summary ? 'Area MAE' : 'Area error'} (pp) ↓</th>
              <th>{summary ? 'Mean Dice' : 'Dice'} ↑</th>
              {summary ? (
                <>
                  <th>False alarms</th>
                  <th>Missed</th>
                </>
              ) : (
                <th>Predicted area</th>
              )}
            </tr>
          </thead>
          <tbody>
            {chart.map((r) => (
              <tr key={r.method}>
                <td>
                  <b>{methods[r.method]}</b>
                </td>
                <td>
                  <Bar value={r.area} max={peak} />
                </td>
                <td>
                  <Bar value={r.score} max={1} teal />
                </td>
                {summary ? (
                  <>
                    <td>
                      {r.normal_images_flagged == null
                        ? '—'
                        : r.normal_images_flagged + ' / ' + r.normal_images}
                    </td>
                    <td>
                      {r.defective_images_missed == null
                        ? '—'
                        : r.defective_images_missed + ' / ' + r.defective_images}
                    </td>
                  </>
                ) : (
                  <td>{num(r.pred_area_pct)}%</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <p className="note">
        Dice is measured on defective images only. The MLPs estimate area without producing a mask.
      </p>
    </>
  )
}
function Bar({ value, max, teal }) {
  return value == null ? (
    '—'
  ) : (
    <div className="bar">
      <div>
        <i style={{ width: (value / max) * 100 + '%', background: teal ? '#0eaa98' : '#7196df' }} />
      </div>
      {num(value, 3)}
    </div>
  )
}
createRoot(document.getElementById('root')).render(<App />)
