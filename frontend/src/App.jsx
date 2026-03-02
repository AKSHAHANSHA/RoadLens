import { Routes, Route } from 'react-router-dom'
import CustomCursor from './components/CustomCursor'
import Navbar from './components/Navbar'
import Home from './pages/Home'
import EngineRoom from './pages/EngineRoom'

export default function App() {
  return (
    <>
      <CustomCursor />
      <Navbar />
      <Routes>
        <Route path="/"            element={<Home />} />
        <Route path="/engine-room" element={<EngineRoom />} />
      </Routes>
    </>
  )
}
