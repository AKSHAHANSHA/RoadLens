/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        apple: {
          white:    '#F5F5F7',
          charcoal: '#1D1D1F',
          gray:     '#86868B',
          blue:     '#0071E3',
          amber:    '#FFC107',
        },
      },
      fontFamily: {
        sans: ['-apple-system', 'BlinkMacSystemFont', 'SF Pro Display',
               'Segoe UI', 'sans-serif'],
      },
      backdropBlur: { glass: '20px' },
      boxShadow: {
        glass: '0 8px 32px rgba(0,0,0,0.08), inset 0 1px 0 rgba(255,255,255,0.6)',
        glow:  '0 0 40px rgba(255,193,7,0.25)',
      },
    },
  },
  plugins: [],
}
