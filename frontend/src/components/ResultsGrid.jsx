import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Maximize2, X, Info, Route, Map, Layers } from 'lucide-react'
import BeforeAfterSlider from './BeforeAfterSlider'
import PDFGenerator from './PDFGenerator'

const cardVariants = {
  hidden:  { opacity: 0, y: 24 },
  visible: (i) => ({ opacity: 1, y: 0, transition: { delay: i * 0.12, duration: 0.5, ease: [0.16, 1, 0.3, 1] } }),
}

const CARDS = [
  { key: 'road_mask',    label: 'Road Mask',      icon: Route,  desc: 'Binary segmentation — white pixels are detected roads.' },
  { key: 'road_overlay', label: 'Road Overlay',   icon: Map,    desc: 'Cyan-highlighted roads overlaid on greyscale satellite image.' },
  { key: 'inference_strip', label: 'Inference Strip', icon: Layers, desc: 'Side-by-side: raw satellite vs. predicted road network.' },
]

export default function ResultsGrid({ result }) {
  const [fullscreen, setFullscreen] = useState(null)
  const [infoCard,   setInfoCard]   = useState(null)

  const { stats } = result

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="w-full max-w-6xl mx-auto space-y-8"
    >
      {/* Stats bar */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass rounded-2xl px-8 py-5 flex flex-wrap items-center justify-center gap-8"
      >
        <Stat label="Road Coverage"  value={`${stats.road_pixels_pct} %`} />
        <Stat label="Image Size"     value={stats.image_size} />
        <Stat label="Patches Used"   value={stats.patches} />
        <Stat label="Model IoU"      value="0.5998" />
        <Stat label="Model F1"       value="0.7498" />
      </motion.div>

      {/* Before / After slider */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="max-w-2xl mx-auto w-full"
      >
        <BeforeAfterSlider
          before={result.original}
          after={result.road_mask}
          beforeLabel="Original"
          afterLabel="Road Mask"
        />
      </motion.div>

      {/* 3-column grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {CARDS.map((card, i) => (
          <motion.div
            key={card.key}
            custom={i}
            variants={cardVariants}
            initial="hidden"
            animate="visible"
            className="glass rounded-3xl overflow-hidden group"
          >
            {/* Card header */}
            <div className="flex items-center justify-between px-5 py-3 border-b border-black/5">
              <div className="flex items-center gap-2">
                <card.icon size={14} className="text-apple-gray" />
                <span className="text-[13px] font-medium text-apple-charcoal">{card.label}</span>
              </div>
              <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                <button
                  onClick={() => setInfoCard(infoCard === card.key ? null : card.key)}
                  className="p-1.5 rounded-full hover:bg-black/5 transition-colors"
                >
                  <Info size={13} className="text-apple-gray" />
                </button>
                <button
                  onClick={() => setFullscreen(card.key)}
                  className="p-1.5 rounded-full hover:bg-black/5 transition-colors"
                >
                  <Maximize2 size={13} className="text-apple-gray" />
                </button>
              </div>
            </div>

            {/* Info tooltip */}
            <AnimatePresence>
              {infoCard === card.key && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  className="overflow-hidden"
                >
                  <p className="px-5 py-3 text-[12px] text-apple-gray bg-black/[0.02] border-b border-black/5">
                    {card.desc}
                  </p>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Image */}
            <img
              src={`data:image/png;base64,${result[card.key]}`}
              alt={card.label}
              className="w-full object-cover"
              style={{ aspectRatio: card.key === 'inference_strip' ? '2/1' : '1/1' }}
            />
          </motion.div>
        ))}
      </div>

      {/* PDF Button */}
      <PDFGenerator result={result} />

      {/* Fullscreen modal */}
      <AnimatePresence>
        {fullscreen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center p-8"
            style={{ background: 'rgba(0,0,0,0.7)', backdropFilter: 'blur(12px)' }}
            onClick={() => setFullscreen(null)}
          >
            <motion.div
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1,   opacity: 1 }}
              exit={{ scale: 0.9,    opacity: 0 }}
              transition={{ type: 'spring', stiffness: 400, damping: 30 }}
              className="relative max-w-4xl w-full"
              onClick={(e) => e.stopPropagation()}
            >
              <button
                onClick={() => setFullscreen(null)}
                className="absolute -top-4 -right-4 w-8 h-8 glass rounded-full flex items-center justify-center z-10"
              >
                <X size={14} className="text-apple-charcoal" />
              </button>
              <img
                src={`data:image/png;base64,${result[fullscreen]}`}
                alt={fullscreen}
                className="w-full rounded-2xl"
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}

function Stat({ label, value }) {
  return (
    <div className="text-center">
      <p className="text-[22px] font-semibold text-apple-charcoal tracking-tight">{value}</p>
      <p className="text-[11px] text-apple-gray mt-0.5 uppercase tracking-widest">{label}</p>
    </div>
  )
}
