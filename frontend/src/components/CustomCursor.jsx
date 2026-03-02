import { useEffect, useRef } from 'react'
import { motion, useMotionValue, useSpring } from 'framer-motion'

export default function CustomCursor() {
  const mouseX = useMotionValue(-100)
  const mouseY = useMotionValue(-100)

  // Spring physics for smooth 60fps tracking
  const springX = useSpring(mouseX, { stiffness: 800, damping: 40, mass: 0.5 })
  const springY = useSpring(mouseY, { stiffness: 800, damping: 40, mass: 0.5 })

  // Slower glow for trailing effect
  const glowX = useSpring(mouseX, { stiffness: 200, damping: 30, mass: 1 })
  const glowY = useSpring(mouseY, { stiffness: 200, damping: 30, mass: 1 })

  const isHovering = useRef(false)
  const ringRef    = useRef(null)

  useEffect(() => {
    const move = (e) => {
      mouseX.set(e.clientX)
      mouseY.set(e.clientY)
    }

    const onEnter = () => { isHovering.current = true }
    const onLeave = () => { isHovering.current = false }

    window.addEventListener('mousemove', move)
    document.querySelectorAll('a, button, [role="button"], input, label')
      .forEach(el => {
        el.addEventListener('mouseenter', onEnter)
        el.addEventListener('mouseleave', onLeave)
      })

    return () => window.removeEventListener('mousemove', move)
  }, [])

  return (
    <>
      {/* Fire glow — larger, slower, warm amber */}
      <motion.div
        className="cursor-glow grain"
        style={{
          width:  120,
          height: 120,
          x: glowX,
          y: glowY,
          translateX: '-50%',
          translateY: '-50%',
        }}
      />

      {/* Dial cursor — hollow ring */}
      <motion.div
        ref={ringRef}
        style={{
          position:       'fixed',
          top:            0,
          left:           0,
          width:          24,
          height:         24,
          x:              springX,
          y:              springY,
          translateX:     '-50%',
          translateY:     '-50%',
          borderRadius:   '50%',
          border:         '1.5px solid #1D1D1F',
          pointerEvents:  'none',
          zIndex:         9999,
          mixBlendMode:   'difference',
        }}
        animate={{ scale: isHovering.current ? 1.8 : 1 }}
        transition={{ type: 'spring', stiffness: 600, damping: 30 }}
      />

      {/* Centre dot */}
      <motion.div
        style={{
          position:      'fixed',
          top:           0,
          left:          0,
          width:         4,
          height:        4,
          x:             springX,
          y:             springY,
          translateX:    '-50%',
          translateY:    '-50%',
          borderRadius:  '50%',
          background:    '#1D1D1F',
          pointerEvents: 'none',
          zIndex:        9999,
          mixBlendMode:  'difference',
        }}
      />
    </>
  )
}
