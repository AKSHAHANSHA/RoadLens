import { useRef, useState, useCallback } from 'react'
import { motion } from 'framer-motion'
import { SplitSquareHorizontal } from 'lucide-react'

export default function BeforeAfterSlider({ before, after, beforeLabel = 'Original', afterLabel = 'Road Mask' }) {
  const [position, setPosition]   = useState(50)
  const [dragging, setDragging]   = useState(false)
  const containerRef              = useRef(null)

  const getPos = useCallback((clientX) => {
    const rect = containerRef.current.getBoundingClientRect()
    const pct  = ((clientX - rect.left) / rect.width) * 100
    return Math.min(Math.max(pct, 0), 100)
  }, [])

  const onMouseMove = useCallback((e) => {
    if (!dragging) return
    setPosition(getPos(e.clientX))
  }, [dragging, getPos])

  const onTouchMove = useCallback((e) => {
    setPosition(getPos(e.touches[0].clientX))
  }, [getPos])

  return (
    <div className="glass rounded-3xl overflow-hidden">
      {/* Header */}
      <div className="flex items-center gap-2 px-6 py-4 border-b border-black/5">
        <SplitSquareHorizontal size={16} className="text-apple-gray" />
        <span className="text-[13px] font-medium text-apple-gray">
          Drag to compare
        </span>
      </div>

      {/* Slider container */}
      <div
        ref={containerRef}
        className="relative select-none overflow-hidden"
        style={{ aspectRatio: '1 / 1', cursor: 'ew-resize' }}
        onMouseMove={onMouseMove}
        onMouseUp={() => setDragging(false)}
        onMouseLeave={() => setDragging(false)}
        onTouchMove={onTouchMove}
        onTouchEnd={() => setDragging(false)}
      >
        {/* AFTER image (bottom layer — full width) */}
        <img
          src={`data:image/png;base64,${after}`}
          alt="Road mask"
          className="absolute inset-0 w-full h-full object-cover"
          draggable={false}
        />

        {/* BEFORE image (clipped to left side) */}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ width: `${position}%` }}
        >
          <img
            src={`data:image/png;base64,${before}`}
            alt="Original"
            className="absolute inset-0 w-full h-full object-cover"
            style={{ width: `${100 / (position / 100)}%`, maxWidth: 'none' }}
            draggable={false}
          />
        </div>

        {/* Divider line */}
        <div
          className="absolute top-0 bottom-0 w-px bg-white/80"
          style={{ left: `${position}%` }}
        />

        {/* Drag handle */}
        <motion.div
          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-10 h-10
            rounded-full glass flex items-center justify-center shadow-lg"
          style={{ left: `${position}%` }}
          onMouseDown={(e) => { e.preventDefault(); setDragging(true) }}
          onTouchStart={() => setDragging(true)}
          whileHover={{ scale: 1.1 }}
          whileTap={{ scale: 0.95 }}
        >
          <SplitSquareHorizontal size={16} className="text-apple-charcoal" />
        </motion.div>

        {/* Labels */}
        <div className="absolute bottom-3 left-3 px-2 py-1 glass rounded-full">
          <span className="text-[11px] font-medium text-apple-charcoal">{beforeLabel}</span>
        </div>
        <div className="absolute bottom-3 right-3 px-2 py-1 glass rounded-full">
          <span className="text-[11px] font-medium text-apple-charcoal">{afterLabel}</span>
        </div>
      </div>
    </div>
  )
}
