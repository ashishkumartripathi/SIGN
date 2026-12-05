/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        paper: {
          DEFAULT: '#F6F4EF',
          deep: '#EFEBE3',
          card: '#FFFFFF',
        },
        ink: {
          DEFAULT: '#121417',
          soft: '#33383F',
          muted: '#6B7076',
          faint: '#94999F',
        },
        line: {
          DEFAULT: '#E2DCD1',
          strong: '#CFC7B8',
        },
        forest: {
          50: '#EDF3F1',
          100: '#D8E7E2',
          200: '#B4CFC7',
          300: '#84AEA3',
          400: '#4E8579',
          500: '#2F6257',
          600: '#1F4B43',
          700: '#193C36',
          800: '#142F2B',
          900: '#102421',
        },
        signal: {
          DEFAULT: '#D9542B',
          soft: '#F6E4DC',
          deep: '#A83C18',
        },
        warn: { DEFAULT: '#B67A0F', soft: '#F7EDD9' },
        danger: { DEFAULT: '#B4342A', soft: '#F7E2E0' },
      },
      fontFamily: {
        display: ['"Instrument Serif"', '"Iowan Old Style"', '"Palatino Linotype"', 'Palatino', 'Georgia', 'serif'],
        sans: ['Inter', '"Segoe UI Variable Text"', '"Segoe UI"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"Cascadia Mono"', 'Consolas', 'ui-monospace', 'monospace'],
      },
      fontSize: {
        'display-xl': ['clamp(2.75rem, 6.2vw, 5.25rem)', { lineHeight: '0.98', letterSpacing: '-0.022em' }],
        'display-lg': ['clamp(2.25rem, 4.4vw, 3.5rem)', { lineHeight: '1.03', letterSpacing: '-0.018em' }],
        'display-md': ['clamp(1.75rem, 2.8vw, 2.5rem)', { lineHeight: '1.1', letterSpacing: '-0.012em' }],
        eyebrow: ['0.6875rem', { lineHeight: '1', letterSpacing: '0.16em' }],
      },
      boxShadow: {
        card: '0 1px 2px rgba(18,20,23,0.04), 0 8px 24px -12px rgba(18,20,23,0.12)',
        lift: '0 2px 4px rgba(18,20,23,0.05), 0 24px 48px -24px rgba(18,20,23,0.22)',
        inset: 'inset 0 1px 0 rgba(255,255,255,0.6)',
      },
      borderRadius: {
        xl2: '1.25rem',
      },
      transitionTimingFunction: {
        out: 'cubic-bezier(0.22, 1, 0.36, 1)',
      },
      keyframes: {
        rise: {
          '0%': { opacity: '0', transform: 'translateY(14px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        breathe: {
          '0%, 100%': { opacity: '0.35' },
          '50%': { opacity: '0.8' },
        },
        sweep: {
          '0%': { transform: 'translateY(-100%)' },
          '100%': { transform: 'translateY(240%)' },
        },
      },
      animation: {
        rise: 'rise 0.7s cubic-bezier(0.22,1,0.36,1) both',
        breathe: 'breathe 3.2s ease-in-out infinite',
        sweep: 'sweep 2.4s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
