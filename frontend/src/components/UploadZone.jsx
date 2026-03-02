import { useCallback, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, ImagePlus, Loader2 } from 'lucide-react'

export default function UploadZone({ onResult, loading, setLoading }) {
  const [dragging, setDragging] = useState(false)
  const [error,    setError]    = useState(null)

  const runInference = useCallback(async (file) => {
    setError(null)
    setLoading(true)
    const fd = new FormData()
    fd.append('image', file)

    try {
      const res  = await fetch('/predict', { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Server error')
      onResult(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [onResult, setLoading])

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) runInference(file)
  }, [runInference])

  const handleChange = (e) => {
    const file = e.target.files[0]
    if (file) runInference(file)
  }

  return (
    <div className="w-full max-w-2xl mx-auto">
      <motion.label
        htmlFor="file-upload"
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        animate={{
          scale:       dragging ? 1.02 : 1,
          borderColor: dragging ? '#0071E3' : 'rgba(0,0,0,0.1)',
        }}
        className={`glass upload-pulse flex flex-col items-center justify-center gap-4
          rounded-3xl border-2 border-dashed p-16 cursor-pointer transition-colors
          ${loading ? 'pointer-events-none opacity-60' : ''}`}
        style={{ borderColor: dragging ? '#0071E3' : 'rgba(0,0,0,0.12)' }}
      >
        <input
          id="file-upload"
          type="file"
          accept="image/*,.tiff,.tif"
          className="hidden"
          onChange={handleChange}
          disabled={loading}
        />

        <AnimatePresence mode="wait">
          {loading ? (
            <motion.div
              key="loading"
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.8 }}
              className="flex flex-col items-center gap-3"
            >
              <Loader2 size={40} className="text-apple-blue animate-spin" />
              <p className="text-[15px] font-medium text-apple-charcoal">
                Detecting roads…
              </p>
              <p className="text-[13px] text-apple-gray">
                Patching → Inference → Stitching
              </p>
            </motion.div>
          ) : (
            <motion.div
              key="idle"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="flex flex-col items-center gap-3"
            >
              <div className="w-16 h-16 rounded-2xl glass flex items-center justify-center">
                <ImagePlus size={28} className="text-apple-charcoal" />
              </div>
              <div className="text-center">
                <p className="text-[17px] font-semibold text-apple-charcoal">
                  Drop a satellite image
                </p>
                <p className="text-[13px] text-apple-gray mt-1">
                  PNG, JPG, TIFF supported · Any resolution
                </p>
              </div>
              <div className="flex items-center gap-2 px-4 py-2 btn-pearl rounded-full">
                <Upload size={14} className="text-apple-charcoal" />
                <span className="text-[13px] font-medium text-apple-charcoal">
                  Choose file
                </span>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.label>

      <AnimatePresence>
        {error && (
          <motion.p
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="mt-3 text-center text-[13px] text-red-500"
          >
            {error}
          </motion.p>
        )}
      </AnimatePresence>
    </div>
  )
}
