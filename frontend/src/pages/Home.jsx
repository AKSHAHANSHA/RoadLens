import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { ChevronDown } from 'lucide-react'
import UploadZone from '../components/UploadZone'
import ResultsGrid from '../components/ResultsGrid'

export default function Home() {
  const [result,  setResult]  = useState(null)
  const [loading, setLoading] = useState(false)

  return (
    <div className="min-h-screen pt-20">
      {/* Hero */}
      <AnimatePresence>
        {!result && (
          <motion.section
            key="hero"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, y: -30, transition: { duration: 0.4 } }}
            className="flex flex-col items-center justify-center px-6 pt-20 pb-10 text-center"
          >
            {/* Badge */}
            <motion.div
              initial={{ opacity: 0, scale: 0.85 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.1, type: 'spring', stiffness: 500, damping: 30 }}
              className="mb-6 px-4 py-1.5 glass rounded-full inline-flex items-center gap-2"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
              <span className="text-[12px] font-medium text-apple-gray">
                EfficientNet-B0 · U-Net · Massachusetts Roads Dataset
              </span>
            </motion.div>

            {/* Headline */}
            <motion.h1
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.15, duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
              className="text-[52px] sm:text-[64px] font-bold text-apple-charcoal
                tracking-tight leading-[1.08] max-w-3xl"
            >
              See Every Road<br />
              <span className="text-transparent bg-clip-text"
                style={{ backgroundImage: 'linear-gradient(135deg,#1D1D1F 0%,#555 100%)' }}
              >
                From Space.
              </span>
            </motion.h1>

            {/* Subheadline */}
            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.25, duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
              className="mt-5 text-[17px] text-apple-gray max-w-xl leading-relaxed"
            >
              Upload a satellite image and let a deep neural network instantly
              segment every road — from highways to footpaths.
            </motion.p>

            {/* Scroll cue */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.6 }}
              className="mt-10 flex flex-col items-center gap-1 text-apple-gray"
            >
              <span className="text-[12px] uppercase tracking-widest">Upload below</span>
              <motion.div
                animate={{ y: [0, 5, 0] }}
                transition={{ repeat: Infinity, duration: 1.6, ease: 'easeInOut' }}
              >
                <ChevronDown size={18} />
              </motion.div>
            </motion.div>
          </motion.section>
        )}
      </AnimatePresence>

      {/* Upload zone — always visible until results appear */}
      <AnimatePresence>
        {!result && (
          <motion.section
            key="upload"
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, transition: { duration: 0.35 } }}
            transition={{ delay: 0.35, duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
            className="px-6 pb-24"
          >
            <UploadZone
              onResult={setResult}
              loading={loading}
              setLoading={setLoading}
            />
          </motion.section>
        )}
      </AnimatePresence>

      {/* Results */}
      <AnimatePresence>
        {result && (
          <motion.section
            key="results"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="px-6 pb-24"
          >
            {/* "New scan" button */}
            <motion.div
              initial={{ opacity: 0, y: -12 }}
              animate={{ opacity: 1, y: 0 }}
              className="flex justify-center mb-8"
            >
              <motion.button
                onClick={() => setResult(null)}
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                className="px-5 py-2 glass rounded-full text-[13px] font-medium
                  text-apple-gray border border-black/10 hover:text-apple-charcoal
                  transition-colors"
              >
                ← New scan
              </motion.button>
            </motion.div>

            <ResultsGrid result={result} />
          </motion.section>
        )}
      </AnimatePresence>

      {/* Loading overlay */}
      <AnimatePresence>
        {loading && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-40 flex items-center justify-center"
            style={{ background: 'rgba(245,245,247,0.6)', backdropFilter: 'blur(8px)' }}
          >
            <motion.div
              initial={{ scale: 0.85, opacity: 0 }}
              animate={{ scale: 1,    opacity: 1 }}
              exit={{ scale: 0.85,    opacity: 0 }}
              className="glass rounded-3xl px-12 py-10 flex flex-col items-center gap-4"
            >
              <LoadingRing />
              <p className="text-[16px] font-semibold text-apple-charcoal">
                Detecting roads…
              </p>
              <p className="text-[13px] text-apple-gray">
                Patching → Inference → Stitching
              </p>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

function LoadingRing() {
  return (
    <motion.div
      className="w-12 h-12 rounded-full"
      style={{
        border:      '2.5px solid rgba(29,29,31,0.1)',
        borderTop:   '2.5px solid #1D1D1F',
      }}
      animate={{ rotate: 360 }}
      transition={{ repeat: Infinity, duration: 0.9, ease: 'linear' }}
    />
  )
}
