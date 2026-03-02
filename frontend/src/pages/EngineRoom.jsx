import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from 'recharts'
import {
  Cpu, Layers, FlaskConical, Target, TrendingUp,
  Database, Zap, Award,
} from 'lucide-react'

// ── Framer variants ──────────────────────────────────────────────────────────
const fadeUp = {
  hidden:  { opacity: 0, y: 24 },
  visible: (i = 0) => ({
    opacity: 1, y: 0,
    transition: { delay: i * 0.08, duration: 0.55, ease: [0.16, 1, 0.3, 1] },
  }),
}

export default function EngineRoom() {
  const [metrics, setMetrics] = useState(null)
  const [error,   setError]   = useState(null)

  useEffect(() => {
    fetch('/metrics')
      .then(r => r.json())
      .then(setMetrics)
      .catch(() => setError('Could not load metrics. Is the backend running?'))
  }, [])

  return (
    <div className="min-h-screen pt-28 pb-24 px-6">
      <div className="max-w-6xl mx-auto space-y-10">

        {/* Page title */}
        <motion.div
          variants={fadeUp} initial="hidden" animate="visible"
          className="text-center"
        >
          <div className="inline-flex items-center gap-2 mb-4 px-4 py-1.5 glass rounded-full">
            <FlaskConical size={13} className="text-apple-gray" />
            <span className="text-[12px] font-medium text-apple-gray uppercase tracking-widest">
              Engine Room
            </span>
          </div>
          <h1 className="text-[42px] font-bold text-apple-charcoal tracking-tight">
            Under the Hood
          </h1>
          <p className="mt-3 text-[15px] text-apple-gray max-w-xl mx-auto leading-relaxed">
            Complete technical breakdown of the road segmentation pipeline —
            architecture, loss functions, training metrics and dataset details.
          </p>
        </motion.div>

        {error && (
          <motion.p
            variants={fadeUp} initial="hidden" animate="visible"
            className="text-center text-[13px] text-red-500"
          >
            {error}
          </motion.p>
        )}

        {metrics && (
          <>
            {/* Best metrics row */}
            <MetricsRow metrics={metrics} />

            {/* Architecture + Training config — 2 cols */}
            <div className="grid md:grid-cols-2 gap-5">
              <ArchCard model={metrics.model} />
              <TrainCard training={metrics.training} />
            </div>

            {/* Loss + IoU/F1 charts */}
            <ChartsSection history={metrics.epoch_history} best={metrics.training.best_epoch} />

            {/* Pipeline steps */}
            <PipelineSection />

            {/* Dataset info */}
            <DatasetSection />
          </>
        )}

        {!metrics && !error && (
          <div className="flex justify-center pt-20">
            <motion.div
              animate={{ rotate: 360 }}
              transition={{ repeat: Infinity, duration: 0.9, ease: 'linear' }}
              className="w-10 h-10 rounded-full"
              style={{ border: '2px solid #e0e0e0', borderTop: '2px solid #1D1D1F' }}
            />
          </div>
        )}
      </div>
    </div>
  )
}

// ── Best metrics row ──────────────────────────────────────────────────────────
function MetricsRow({ metrics }) {
  const bm = metrics.best_metrics
  const tg = metrics.targets
  const items = [
    { label: 'Val Loss',  value: bm.val_loss,  target: null,     icon: TrendingUp, fmt: v => v.toFixed(4) },
    { label: 'IoU',       value: bm.iou,       target: tg.iou,   icon: Target,     fmt: v => v.toFixed(4) },
    { label: 'F1 Score',  value: bm.f1,        target: tg.f1,    icon: Award,      fmt: v => v.toFixed(4) },
    { label: 'Precision', value: bm.precision, target: tg.precision, icon: Zap,    fmt: v => v.toFixed(4) },
    { label: 'Recall',    value: bm.recall,    target: tg.recall,    icon: Zap,    fmt: v => v.toFixed(4) },
  ]
  return (
    <motion.div
      variants={fadeUp} custom={1} initial="hidden" animate="visible"
      className="glass rounded-2xl px-8 py-6"
    >
      <p className="text-[11px] font-semibold text-apple-gray uppercase tracking-widest mb-5">
        Best Validation Metrics — Epoch {metrics.training.best_epoch}
      </p>
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-6">
        {items.map(({ label, value, target, icon: Icon, fmt }) => {
          const pct     = target ? Math.min(value / target, 1) : null
          const reached = pct !== null && pct >= 1
          return (
            <div key={label} className="flex flex-col gap-2">
              <div className="flex items-center gap-1.5">
                <Icon size={12} className="text-apple-gray" />
                <span className="text-[11px] text-apple-gray uppercase tracking-wider">{label}</span>
              </div>
              <p className="text-[26px] font-semibold text-apple-charcoal tracking-tight leading-none">
                {fmt(value)}
              </p>
              {target && (
                <>
                  <div className="h-1 bg-black/8 rounded-full overflow-hidden">
                    <motion.div
                      className={`h-full rounded-full ${reached ? 'bg-green-500' : 'bg-apple-charcoal'}`}
                      initial={{ width: 0 }}
                      animate={{ width: `${pct * 100}%` }}
                      transition={{ delay: 0.4, duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
                    />
                  </div>
                  <p className="text-[10px] text-apple-gray">
                    Target: {fmt(target)} &nbsp;
                    <span className={reached ? 'text-green-500' : 'text-amber-500'}>
                      {reached ? '✓ Reached' : `${(pct * 100).toFixed(0)}%`}
                    </span>
                  </p>
                </>
              )}
            </div>
          )
        })}
      </div>
    </motion.div>
  )
}

// ── Architecture card ─────────────────────────────────────────────────────────
function ArchCard({ model }) {
  const rows = [
    ['Backbone',    model.backbone],
    ['Decoder',     model.decoder],
    ['Parameters',  model.parameters.toLocaleString()],
    ['Loss',        model.loss],
    ['Input',       '256 × 256 × 3'],
    ['Output',      '256 × 256 × 1  (sigmoid)'],
    ['Framework',   'PyTorch 2.x  ·  smp 0.3.x'],
  ]
  return (
    <motion.div
      variants={fadeUp} custom={2} initial="hidden" animate="visible"
      className="glass rounded-3xl overflow-hidden"
    >
      <div className="flex items-center gap-2 px-6 py-4 border-b border-black/5">
        <Layers size={14} className="text-apple-gray" />
        <span className="text-[13px] font-semibold text-apple-charcoal">Model Architecture</span>
      </div>
      <div className="divide-y divide-black/[0.04]">
        {rows.map(([k, v]) => (
          <div key={k} className="flex items-start px-6 py-3 gap-4">
            <span className="text-[11px] font-semibold text-apple-gray uppercase tracking-wider w-24 shrink-0 pt-0.5">
              {k}
            </span>
            <span className="text-[13px] text-apple-charcoal leading-snug">{v}</span>
          </div>
        ))}
      </div>
    </motion.div>
  )
}

// ── Training config card ──────────────────────────────────────────────────────
function TrainCard({ training }) {
  const rows = [
    ['Epochs',      `${training.epochs_run} run / 50 max`],
    ['Best Epoch',  `Epoch ${training.best_epoch}`],
    ['Batch Size',  training.batch_size],
    ['Learning Rate', training.learning_rate],
    ['Optimiser',   training.optimizer],
    ['Scheduler',   training.scheduler],
    ['Train Patches', training.train_patches.toLocaleString()],
    ['Val Patches', training.val_patches.toLocaleString()],
  ]
  return (
    <motion.div
      variants={fadeUp} custom={3} initial="hidden" animate="visible"
      className="glass rounded-3xl overflow-hidden"
    >
      <div className="flex items-center gap-2 px-6 py-4 border-b border-black/5">
        <Cpu size={14} className="text-apple-gray" />
        <span className="text-[13px] font-semibold text-apple-charcoal">Training Config</span>
      </div>
      <div className="divide-y divide-black/[0.04]">
        {rows.map(([k, v]) => (
          <div key={k} className="flex items-center px-6 py-3 gap-4">
            <span className="text-[11px] font-semibold text-apple-gray uppercase tracking-wider w-28 shrink-0">
              {k}
            </span>
            <span className="text-[13px] text-apple-charcoal">{v}</span>
          </div>
        ))}
      </div>
    </motion.div>
  )
}

// ── Charts section ────────────────────────────────────────────────────────────

const tooltipStyle = {
  contentStyle: {
    background:   'rgba(255,255,255,0.88)',
    backdropFilter: 'blur(16px)',
    border:       '0.5px solid rgba(0,0,0,0.1)',
    borderRadius: 12,
    boxShadow:    '0 8px 24px rgba(0,0,0,0.08)',
    fontSize:     12,
    color:        '#1D1D1F',
  },
  labelStyle: { color: '#86868b', fontWeight: 600 },
  cursor:      { stroke: 'rgba(29,29,31,0.15)', strokeWidth: 1.5 },
}

function ChartsSection({ history, best }) {
  return (
    <motion.div
      variants={fadeUp} custom={4} initial="hidden" animate="visible"
      className="grid md:grid-cols-2 gap-5"
    >
      {/* Validation Loss */}
      <div className="glass rounded-3xl p-6">
        <p className="text-[13px] font-semibold text-apple-charcoal mb-4">
          Validation Loss per Epoch
        </p>
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={history} margin={{ top: 4, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,0,0,0.06)" vertical={false} />
            <XAxis
              dataKey="epoch"
              tick={{ fontSize: 10, fill: '#86868b' }}
              tickLine={false}
              axisLine={false}
              label={{ value: 'Epoch', position: 'insideBottom', offset: -2, fontSize: 10, fill: '#86868b' }}
            />
            <YAxis
              tick={{ fontSize: 10, fill: '#86868b' }}
              tickLine={false}
              axisLine={false}
              domain={['auto', 'auto']}
              width={40}
            />
            <Tooltip {...tooltipStyle} formatter={v => [v.toFixed(4), 'Val Loss']} />
            <ReferenceLine
              x={best}
              stroke="rgba(29,29,31,0.25)"
              strokeDasharray="4 3"
              label={{ value: `Best (ep ${best})`, fontSize: 9, fill: '#86868b', position: 'top' }}
            />
            <Line
              type="monotone"
              dataKey="val_loss"
              stroke="#1D1D1F"
              strokeWidth={2}
              dot={{ r: 2.5, fill: '#1D1D1F', strokeWidth: 0 }}
              activeDot={{ r: 5, fill: '#1D1D1F' }}
              name="Val Loss"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* IoU & F1 */}
      <div className="glass rounded-3xl p-6">
        <p className="text-[13px] font-semibold text-apple-charcoal mb-4">
          IoU & F1 Score per Epoch
        </p>
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={history} margin={{ top: 4, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,0,0,0.06)" vertical={false} />
            <XAxis
              dataKey="epoch"
              tick={{ fontSize: 10, fill: '#86868b' }}
              tickLine={false}
              axisLine={false}
              label={{ value: 'Epoch', position: 'insideBottom', offset: -2, fontSize: 10, fill: '#86868b' }}
            />
            <YAxis
              tick={{ fontSize: 10, fill: '#86868b' }}
              tickLine={false}
              axisLine={false}
              domain={[0.50, 0.80]}
              width={40}
            />
            <Tooltip
              {...tooltipStyle}
              formatter={(v, name) => [v.toFixed(4), name === 'iou' ? 'IoU' : 'F1']}
            />
            <Legend
              iconType="circle"
              iconSize={7}
              wrapperStyle={{ fontSize: 11, color: '#86868b', paddingTop: 8 }}
            />
            <ReferenceLine
              x={best}
              stroke="rgba(29,29,31,0.25)"
              strokeDasharray="4 3"
            />
            <Line
              type="monotone" dataKey="iou"
              stroke="#1D1D1F" strokeWidth={2}
              dot={{ r: 2.5, fill: '#1D1D1F', strokeWidth: 0 }}
              activeDot={{ r: 5 }} name="IoU"
            />
            <Line
              type="monotone" dataKey="f1"
              stroke="#6B8CFF" strokeWidth={2}
              dot={{ r: 2.5, fill: '#6B8CFF', strokeWidth: 0 }}
              activeDot={{ r: 5 }} name="F1"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </motion.div>
  )
}

// ── Pipeline steps ────────────────────────────────────────────────────────────
const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'Pad & Patch',
    desc:  'Input is padded to the nearest 256× multiple (e.g. 1500 → 1536 px), then tiled into non-overlapping 256×256 patches.',
  },
  {
    step: '02',
    title: 'Normalise',
    desc:  'Each patch is normalised with ImageNet mean/std (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]) to match pretrained encoder expectations.',
  },
  {
    step: '03',
    title: 'Encode',
    desc:  'EfficientNet-B0 (pretrained on ImageNet) encodes each patch into a rich multi-scale feature pyramid: B0 extracts 5 feature levels (stride 2→32).',
  },
  {
    step: '04',
    title: 'Decode',
    desc:  'The U-Net decoder upsamples with skip connections (256→128→64→32→16 channels), merging encoder features at each scale.',
  },
  {
    step: '05',
    title: 'Sigmoid & Threshold',
    desc:  'A final 1×1 conv + sigmoid produces a [0,1] probability map. Pixels ≥ 0.5 are classified as road.',
  },
  {
    step: '06',
    title: 'Stitch & Overlay',
    desc:  'Patches are stitched back into the original image dimensions. A cyan overlay is generated on a greyscale copy for visual inspection.',
  },
]

function PipelineSection() {
  return (
    <motion.div
      variants={fadeUp} custom={5} initial="hidden" animate="visible"
      className="glass rounded-3xl overflow-hidden"
    >
      <div className="flex items-center gap-2 px-6 py-4 border-b border-black/5">
        <Zap size={14} className="text-apple-gray" />
        <span className="text-[13px] font-semibold text-apple-charcoal">Inference Pipeline</span>
      </div>
      <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-0 divide-y sm:divide-y-0 sm:divide-x divide-black/[0.04]">
        {PIPELINE_STEPS.map(({ step, title, desc }) => (
          <div key={step} className="px-6 py-5">
            <p className="text-[11px] font-bold text-apple-gray/60 tracking-widest mb-1">{step}</p>
            <p className="text-[13px] font-semibold text-apple-charcoal mb-2">{title}</p>
            <p className="text-[12px] text-apple-gray leading-relaxed">{desc}</p>
          </div>
        ))}
      </div>
    </motion.div>
  )
}

// ── Dataset info ──────────────────────────────────────────────────────────────
function DatasetSection() {
  const items = [
    { label: 'Name',        value: 'Massachusetts Roads Dataset' },
    { label: 'Source',      value: 'Volodymyr Mnih, ICML 2013' },
    { label: 'Resolution',  value: '1 px ≈ 1 m  (1500 × 1500 px / image)' },
    { label: 'Train',       value: '~1,100 images  →  39,888 patches  →  8,000 used' },
    { label: 'Validation',  value: '14 images  →  504 patches  (all used)' },
    { label: 'Test',        value: '49 images' },
    { label: 'Class Ratio', value: 'Road ≈ 5 % of pixels  (strong imbalance)' },
    { label: 'Mitigation',  value: 'BCE + Dice combined loss  (α = 0.5 each)' },
  ]
  return (
    <motion.div
      variants={fadeUp} custom={6} initial="hidden" animate="visible"
      className="glass rounded-3xl overflow-hidden"
    >
      <div className="flex items-center gap-2 px-6 py-4 border-b border-black/5">
        <Database size={14} className="text-apple-gray" />
        <span className="text-[13px] font-semibold text-apple-charcoal">Dataset & Training Details</span>
      </div>
      <div className="grid sm:grid-cols-2 divide-y divide-black/[0.04]">
        {items.map(({ label, value }) => (
          <div key={label} className="flex items-start px-6 py-3.5 gap-4">
            <span className="text-[11px] font-semibold text-apple-gray uppercase tracking-wider w-28 shrink-0 pt-0.5">
              {label}
            </span>
            <span className="text-[13px] text-apple-charcoal">{value}</span>
          </div>
        ))}
      </div>
    </motion.div>
  )
}
