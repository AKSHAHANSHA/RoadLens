import { Link, useLocation } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Satellite, FlaskConical } from 'lucide-react'

export default function Navbar() {
  const { pathname } = useLocation()

  return (
    <motion.nav
      initial={{ y: -60, opacity: 0 }}
      animate={{ y: 0,   opacity: 1 }}
      transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
      className="fixed top-0 left-0 right-0 z-50 flex items-center justify-between px-8 py-4"
      style={{
        background:           'rgba(245,245,247,0.82)',
        backdropFilter:       'blur(20px)',
        WebkitBackdropFilter: 'blur(20px)',
        borderBottom:         '0.5px solid rgba(0,0,0,0.08)',
      }}
    >
      {/* Brand */}
      <Link to="/" className="flex items-center gap-2 group">
        <div className="w-7 h-7 rounded-lg bg-apple-charcoal flex items-center justify-center">
          <Satellite size={14} className="text-white" />
        </div>
        <span className="text-[15px] font-semibold text-apple-charcoal tracking-tight">
          RoadLens
        </span>
      </Link>

      {/* Nav links */}
      <div className="flex items-center gap-1">
        <NavLink to="/"            active={pathname === '/'}>
          Detect
        </NavLink>
        <NavLink to="/engine-room" active={pathname === '/engine-room'}>
          <FlaskConical size={13} className="inline mr-1 mb-0.5" />
          Engine Room
        </NavLink>
      </div>
    </motion.nav>
  )
}

function NavLink({ to, active, children }) {
  return (
    <Link
      to={to}
      className={`px-4 py-1.5 rounded-full text-[13px] font-medium transition-all duration-200
        ${active
          ? 'bg-apple-charcoal text-white'
          : 'text-apple-gray hover:text-apple-charcoal hover:bg-black/5'
        }`}
    >
      {children}
    </Link>
  )
}
