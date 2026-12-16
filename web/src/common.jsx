import React, { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronLeft, ChevronRight, Expand, X, Box, Image as ImageIcon } from 'lucide-react'

export const categories = { wood: 'Wood', tile: 'Tile', metal_nut: 'Metal nut' }
export const models = { baseline: 'Dinomaly baseline', v1: 'CNN v1', v2: 'CNN v2' }
export const methods = {
  threshold_baseline: 'Dinomaly',
  area_regression_v0: 'MLP original',
  area_regression: 'MLP improved',
  cnn_v1_heatmap: 'CNN v1',
  cnn_v2_heatmap_en0: 'CNN v2',
  cnn_v1: 'CNN v1',
  cnn_v2: 'CNN v2',
}
export const name = (s) => (s ? s.replaceAll('_', ' ').replace(/^./, (v) => v.toUpperCase()) : '—')
export const num = (v, n = 2) => (v == null ? '—' : Number(v).toFixed(n))
export const pct = (v) => (v == null ? '—' : num(100 * v, 1) + '%')
export const fmt = (v) => v.toLocaleString('en-US')
export function useData(path) {
  const [data, setData] = useState({})
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (!path) return
    const ctrl = new AbortController()
    fetch(path, { signal: ctrl.signal })
      .then(async (r) => {
        if (!r.ok) throw Error('Could not load results (' + r.status + ')')
        return r.json()
      })
      .then((value) => setData({ path, value }))
      .catch((e) => {
        if (!ctrl.signal.aborted) setData({ path, error: e.message })
      })
    return () => ctrl.abort()
  }, [path, retry])
  return [
    path && data.path === path ? data.value : null,
    data.path === path && data.error ? (
      <div className="notice">
        {data.error}{' '}
        <button
          onClick={() => {
            setData({})
            setRetry((r) => r + 1)
          }}
        >
          Retry
        </button>
      </div>
    ) : null,
  ]
}
export function IconButton({ title, children, ...props }) {
  return (
    <button title={title} aria-label={title} className="icon" {...props}>
      {children}
    </button>
  )
}
export function Select({ label, options, value, onChange, icon: Icon }) {
  return (
    <label className="select">
      <span>{label}</span>
      <div>
        {Icon && <Icon size={16} />}
        <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
          {Object.entries(options).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <ChevronDown size={15} />
      </div>
    </label>
  )
}
export function Picker({ data, id, choose, onlyTest = false }) {
  const rows = data.images.filter((x) => !onlyTest || x.split === 'test')
  const current = data.images[id]
  const group = rows.filter((x) => x.category === current.category)
  const ix = group.findIndex((x) => x.id === id)
  const step = (dir) => choose(group[(ix + dir + group.length) % group.length].id)
  const label = (x) => name(x.defect_category) + ' / ' + x.image_id.split('/').pop()
  return (
    <>
      <Select
        label="Category"
        icon={Box}
        value={current.category}
        options={categories}
        onChange={(c) => choose(rows.find((x) => x.category === c && x.split === 'test').id)}
      />
      <div className="picker">
        <Select
          label="Sample"
          icon={ImageIcon}
          value={id}
          options={Object.fromEntries(group.map((x) => [x.id, label(x)]))}
          onChange={(k) => choose(Number(k))}
        />
        <div className="pair">
          <IconButton title="Previous image" onClick={() => step(-1)}>
            <ChevronLeft />
          </IconButton>
          <IconButton title="Next image" onClick={() => step(1)}>
            <ChevronRight />
          </IconButton>
        </div>
      </div>
    </>
  )
}
export function Dialog({ title, children, close }) {
  const ref = useRef()
  useEffect(() => {
    const d = ref.current
    d.showModal()
    return () => d.close()
  }, [])
  return (
    <dialog
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <section>
        <header>
          <h3>{title}</h3>
          <IconButton title="Close" onClick={close}>
            <X />
          </IconButton>
        </header>
        {children}
      </section>
    </dialog>
  )
}
export function Tile({ title, icon: Icon, children, footer }) {
  const [open, setOpen] = useState(false)
  return (
    <section className="tile card">
      <header>
        <h3>
          {Icon && <Icon size={17} />}
          {title}
        </h3>
        <IconButton title={'Expand ' + title} onClick={() => setOpen(true)}>
          <Expand />
        </IconButton>
      </header>
      <div className="picture">{children}</div>
      {footer && <footer>{footer}</footer>}
      {open && (
        <Dialog title={title} close={() => setOpen(false)}>
          <div className="picture zoom">{children}</div>
        </Dialog>
      )}
    </section>
  )
}
export const Loading = () => (
  <div className="loading">
    <i />
    Loading inspection data…
  </div>
)
export function Metric({ title, value, icon: Icon, tone, unit }) {
  return (
    <div className="metric">
      <span className={'badge ' + (tone || '')}>
        <Icon size={21} />
      </span>
      <div>
        <span>{title}</span>
        <strong>
          {value}
          <small>{unit}</small>
        </strong>
      </div>
    </div>
  )
}
export function Original({ src }) {
  return src ? (
    <img src={src} alt="Original MVTec crop" />
  ) : (
    <div className="missing">
      Original unavailable
      <br />
      Check MVTEC_ROOT
    </div>
  )
}
export function Legend({ color, children }) {
  return (
    <span className="legend">
      <i style={{ background: color }} />
      {children}
    </span>
  )
}

// The API returns lossless one-bit PNG masks. Composite them on their native grid.
export function Mask({ src, gt, mode = 'overlay', original, regions = [], boxes = true, highlight }) {
  const ref = useRef()
  useEffect(() => {
    let active = true
    const load = async (url) => {
      if (!url) return null
      const image = new Image()
      image.src = url
      await image.decode()
      return image
    }
    Promise.all([src, gt, original].map(load)).then(([pred, truth, base]) => {
      if (!active) return
      const ctx = ref.current.getContext('2d', { willReadFrequently: true })
      const pixels = (bitmap) => {
        ctx.drawImage(bitmap, 0, 0)
        return ctx.getImageData(0, 0, 392, 392).data
      }
      const p = pixels(pred),
        t = truth && pixels(truth)
      if (base) ctx.drawImage(base, 0, 0)
      else {
        ctx.fillStyle = '#121c2c'
        ctx.fillRect(0, 0, 392, 392)
      }
      const frame = ctx.getImageData(0, 0, 392, 392),
        a = frame.data
      const edge = (arr, i) => !arr[i - 4] || !arr[i + 4] || !arr[i - 1568] || !arr[i + 1568]
      for (let i = 0; i < a.length; i += 4) {
        let col,
          alpha = 1
        if (mode === 'overlay') {
          if (p[i]) {
            col = [255, 84, 54]
            alpha = edge(p, i) ? 1 : 0.56
          }
          if (t?.[i] && edge(t, i)) {
            col = [55, 255, 198]
            alpha = 1
          }
        } else if (mode === 'errors' && t) {
          if (p[i] && t[i]) col = [38, 207, 155]
          else if (p[i]) col = [249, 86, 82]
          else if (t[i]) col = [255, 193, 52]
        } else if (p[i]) col = [246, 250, 255]
        if (col) for (let j = 0; j < 3; j++) a[i + j] = a[i + j] * (1 - alpha) + col[j] * alpha
      }
      ctx.putImageData(frame, 0, 0)
      if (boxes)
        for (const r of regions) {
          const color = highlight === r.id ? '#ffdc51' : '#29ffe0'
          ctx.lineWidth = 1.8
          ctx.strokeStyle = color
          const x = Math.max(1, r.x - 4),
            y = Math.max(1, r.y - 4)
          ctx.strokeRect(
            x,
            y,
            Math.min(391, r.x + r.width + 4) - x,
            Math.min(391, r.y + r.height + 4) - y,
          )
          ctx.beginPath()
          ctx.moveTo(r.cx - 4, r.cy)
          ctx.lineTo(r.cx + 4, r.cy)
          ctx.moveTo(r.cx, r.cy - 4)
          ctx.lineTo(r.cx, r.cy + 4)
          ctx.stroke()
          if (regions.length <= 15) {
            const lx = x > 362 ? x - 24 : x,
              ly = y < 22 ? y + 1 : y - 19
            const labelX = r.width < 18 && x >= 24 ? x - 24 : lx
            ctx.fillStyle = color
            ctx.fillRect(labelX, ly, 23, 19)
            ctx.fillStyle = '#032d34'
            ctx.font = 'bold 13px monospace'
            ctx.fillText(String(r.id).padStart(2, '0'), labelX + 4, ly + 14)
          }
        }
    })
    return () => {
      active = false
    }
  }, [src, gt, mode, original, regions, boxes, highlight])
  return <canvas width="392" height="392" ref={ref} aria-label="Segmentation mask" />
}
